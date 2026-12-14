"""Resilient Colab session supervisor pairing foreground execution with WS JWT keepalive."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from colabutils.connectivity import wait_online
from colabutils.fisher import AcceleratorSpec, fish_until_allocated
from colabutils.passive_watcher import watch_until_done
from colabutils.usage import query_usage, resolve_colab_bin
from colabutils.ws_keepalive import find_colab_cli_python

_WS_DROP_PATTERNS: tuple[str, ...] = (
    "connection was lost",
    "websocket",
    "connectionclosed",
    "broken pipe",
    "eof occurred in violation of protocol",
    "remote end closed connection",
)


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


@dataclass(frozen=True)
class UploadSpec:
    """Local -> remote file mapping uploaded before launching a Colab job."""

    local_path: Path
    remote_path: str

    @classmethod
    def parse(cls, raw: str) -> UploadSpec:
        """Parse ``LOCAL_PATH::REMOTE_PATH`` or ``LOCAL_PATH:/remote/path``."""
        if "::" in raw:
            local_s, remote_s = raw.split("::", 1)
        else:
            # Handle Windows drive letters (e.g. C:\foo\bar:/content/bar) safely
            idx = raw.rfind(":/")
            if idx == -1:
                raise ValueError(
                    f"Invalid upload spec {raw!r}; expected LOCAL::REMOTE or LOCAL:/remote/path"
                )
            local_s, remote_s = raw[:idx], raw[idx + 1 :]
        if not local_s.strip() or not remote_s.strip():
            raise ValueError(f"Invalid upload spec {raw!r}; both local and remote paths are required")
        return cls(local_path=Path(local_s.strip()), remote_path=remote_s.strip())


_IPYTHON_SYSEXIT_RE = re.compile(r"(?m)^SystemExit:\s*(.*)$")
_IPYTHON_TRACEBACK_RE = re.compile(r"(?m)^Traceback \(most recent call last\):")
_IPYTHON_DASHED_ERR_RE = re.compile(
    r"(?m)^-{4,}\s*\n([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Interrupt))\b"
)
_IPYTHON_EXC_BANNER = "An exception has occurred, use %tb to see the full traceback."
_CLEAN_WATCH_REASONS: frozenset[str] = frozenset({"kernel_idle", "assignments_zero", "session_not_found"})


def looks_like_ws_disconnect(output_text: str) -> bool:
    """Return True if `colab exec` exited due to a proxy JWT / WebSocket disconnect."""
    lower = output_text.lower()
    return any(pat in lower for pat in _WS_DROP_PATTERNS)


def detect_ipython_failure(output_text: str) -> str | None:
    """Detect failures swallowed by IPython when `colab exec -f` still exits rc=0.

    `colab exec -f entry.py` executes inside IPython, where `sys.exit(1)` or an uncaught
    exception can print a traceback / `SystemExit: 1` while the CLI process itself exits 0.
    Returns a human-readable failure reason, or ``None`` if no IPython failure was observed.
    """
    m_exit = _IPYTHON_SYSEXIT_RE.search(output_text)
    if m_exit:
        val = m_exit.group(1).strip()
        if val not in ("", "0", "None"):
            return f"SystemExit: {val}"
    if _IPYTHON_TRACEBACK_RE.search(output_text):
        return "Python traceback in IPython output"
    m_dash = _IPYTHON_DASHED_ERR_RE.search(output_text)
    if m_dash:
        return f"IPython {m_dash.group(1)}"
    if _IPYTHON_EXC_BANNER in output_text:
        if m_exit and m_exit.group(1).strip() in ("", "0", "None"):
            return None
        return "IPython exception banner detected"
    return None


def upload_file(
    config_path: str | Path,
    session_name: str,
    local_path: str | Path,
    remote_path: str,
    *,
    retries: int = 3,
    timeout_s: float = 120.0,
    colab_bin: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> None:
    """Upload a local file to a Colab session with retry on transient errors."""
    src = Path(local_path)
    if not src.is_file():
        raise FileNotFoundError(f"Upload source does not exist: {src}")
    exe = resolve_colab_bin(colab_bin)
    env = dict(os.environ)
    env["COLAB_CLI_REQUEST_TIMEOUT"] = str(int(timeout_s))
    cmd = [exe, "--config", str(config_path), "upload", "-s", session_name, str(src), remote_path]

    last_err = ""
    for attempt in range(1, retries + 1):
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 30.0, env=env)
        if proc.returncode == 0:
            log(f"[{_ts()}] [supervisor] Uploaded {src.name} -> {remote_path}")
            return
        last_err = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        if attempt < retries:
            wait = 5 * attempt
            log(f"[{_ts()}] [supervisor] Upload retry {attempt}/{retries} in {wait}s: {last_err[:160]}")
            time.sleep(wait)
    raise RuntimeError(f"Failed to upload {src} -> {remote_path} after {retries} tries: {last_err[:300]}")


def stop_session(
    config_path: str | Path,
    session_name: str,
    *,
    timeout_s: float = 60.0,
    colab_bin: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> bool:
    """Stop and unassign a Colab session cleanly (best effort)."""
    exe = resolve_colab_bin(colab_bin)
    cmd = [exe, "--config", str(config_path), "stop", "-s", session_name]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        ok = proc.returncode == 0
        log(f"[{_ts()}] [supervisor] stop {session_name}: rc={proc.returncode}")
        return ok
    except Exception as exc:
        log(f"[{_ts()}] [supervisor] stop {session_name} error: {exc}")
        return False


def spawn_ws_keepalive_process(
    config_path: str | Path,
    session_name: str,
    *,
    rotate_minutes: float = 40.0,
    log_path: str | Path | None = None,
) -> tuple[subprocess.Popen[str], object | None]:
    """Launch `colabutils.ws_keepalive` in the `colab_cli` Python interpreter as a child process."""
    py = find_colab_cli_python() or Path(sys.executable)
    env = dict(os.environ)
    pkg_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = pkg_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [
        str(py),
        "-u",
        "-m",
        "colabutils.ws_keepalive",
        "--config",
        str(config_path),
        "--session",
        session_name,
        "--rotate-minutes",
        str(rotate_minutes),
    ]
    fh = None
    if log_path is not None:
        lp = Path(log_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        fh = lp.open("a", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, text=True, env=env)
    else:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, text=True, env=env)
    return proc, fh


@dataclass(frozen=True)
class SessionOutcome:
    session_name: str
    exec_returncode: int
    fell_back_to_watch: bool
    watch_reason: str | None
    elapsed_s: float
    failure_reason: str | None = None
    stopped_session: bool = False

    @property
    def succeeded(self) -> bool:
        return (self.exec_returncode == 0 and self.failure_reason is None) or (
            self.fell_back_to_watch and self.watch_reason in _CLEAN_WATCH_REASONS
        )


def run_resilient_session(
    config_path: str | Path,
    session_name: str,
    entry_script: str | Path,
    *,
    uploads: Sequence[UploadSpec] = (),
    enable_ws_keepalive: bool = True,
    ws_rotate_minutes: float = 40.0,
    ws_log_path: str | Path | None = None,
    remote_progress_path: str | None = None,
    local_progress_path: str | Path | None = None,
    poll_interval_s: float = 300.0,
    stale_polls_before_probe: int = 4,
    max_wall_s: float | None = 79200.0,
    stop_on_exit: bool = True,
    stop_on_failure: bool = False,
    colab_bin: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> SessionOutcome:
    """Execute ``entry_script`` on ``session_name`` with WS JWT keepalive and drop recovery.

    If `colab exec --timeout 0` disconnects mid-run due to its ~60-75m proxy JWT expiring,
    the paired `ws_keepalive` child keeps the Colab container alive via 40m-rotating read-only
    `iopub` WebSocket connections while this supervisor transitions smoothly into passive
    progress watching (`watch_until_done`) rather than killing the live remote workload.

    By default (``stop_on_failure=False``), a failed run (including IPython-swallowed
    ``SystemExit`` or tracebacks where `colab exec` still exits 0) will **never** auto-stop
    the Colab session so scarce GPU/TPU slots are preserved for inspection and relaunch.
    """
    entry = Path(entry_script)
    if not entry.is_file():
        raise FileNotFoundError(f"Entry script does not exist: {entry}")

    wait_online(log=log)
    for spec in uploads:
        upload_file(
            config_path,
            session_name,
            spec.local_path,
            spec.remote_path,
            colab_bin=colab_bin,
            log=log,
        )

    exe = resolve_colab_bin(colab_bin)
    env = dict(os.environ)
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "300")
    exec_cmd = [
        exe,
        "--config",
        str(config_path),
        "exec",
        "-s",
        session_name,
        "--timeout",
        "0",
        "-f",
        str(entry),
    ]

    t0 = time.monotonic()
    ws_proc: subprocess.Popen[str] | None = None
    ws_fh = None
    fell_back = False
    watch_reason: str | None = None
    failure_reason: str | None = None
    hit_wall = False
    stopped = False
    rc = -1

    try:
        if enable_ws_keepalive:
            ws_proc, ws_fh = spawn_ws_keepalive_process(
                config_path,
                session_name,
                rotate_minutes=ws_rotate_minutes,
                log_path=ws_log_path,
            )
            log(
                f"[{_ts()}] [supervisor] Spawned ws_keepalive pid={ws_proc.pid} "
                f"(rotate={ws_rotate_minutes:.0f}m)"
            )

        log(f"[{_ts()}] [supervisor] Launching exec on {session_name}: {entry.name}")
        proc = subprocess.Popen(
            exec_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        tail_lines: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            line_stripped = line.rstrip("\r\n")
            log(line_stripped)
            tail_lines.append(line_stripped)
            if len(tail_lines) > 80:
                tail_lines.pop(0)
            if max_wall_s is not None and (time.monotonic() - t0) >= max_wall_s:
                hit_wall = True
                log(
                    f"[{_ts()}] [supervisor] Reached max_wall_s={max_wall_s:.0f}s; "
                    "terminating local exec client."
                )
                proc.terminate()
                break
        rc = proc.wait(timeout=30)
        tail_blob = "\n".join(tail_lines)
        log(f"[{_ts()}] [supervisor] colab exec exited rc={rc} after {(time.monotonic() - t0) / 60.0:.1f}m")

        if rc == 0:
            ipy_err = detect_ipython_failure(tail_blob)
            if ipy_err is not None:
                failure_reason = ipy_err
                rc = 1
                log(
                    f"[{_ts()}] [supervisor] Detected IPython-swallowed failure ({ipy_err}) "
                    "despite colab exec rc=0; treating run as failed (rc=1)."
                )
        elif (
            not hit_wall
            and looks_like_ws_disconnect(tail_blob)
            and remote_progress_path
            and local_progress_path
        ):
            fell_back = True
            log(
                f"[{_ts()}] [supervisor] Detected proxy JWT / WS disconnect while ws_keepalive protects VM; "
                "transitioning to passive watcher until remote job completes..."
            )
            watch_reason = watch_until_done(
                config_path,
                session_name,
                remote_progress_path,
                local_progress_path,
                poll_interval_s=poll_interval_s,
                stale_polls_before_probe=stale_polls_before_probe,
                colab_bin=colab_bin,
                log=log,
            )
            log(f"[{_ts()}] [supervisor] Passive watch completed with reason={watch_reason}")
        elif not hit_wall:
            failure_reason = detect_ipython_failure(tail_blob) or f"colab exec exited rc={rc}"
    finally:
        if ws_proc is not None:
            try:
                ws_proc.terminate()
                ws_proc.wait(timeout=10)
            except Exception:
                try:
                    ws_proc.kill()
                except Exception:
                    pass
        if ws_fh is not None:
            try:
                ws_fh.close()
            except Exception:
                pass
        succeeded = (
            hit_wall
            or (rc == 0 and failure_reason is None)
            or (fell_back and watch_reason in _CLEAN_WATCH_REASONS)
        )
        already_gone = watch_reason in {"assignments_zero", "session_not_found"}
        if stop_on_exit and not already_gone:
            if succeeded or stop_on_failure:
                stopped = stop_session(config_path, session_name, colab_bin=colab_bin, log=log)
            else:
                log(
                    f"[{_ts()}] [supervisor] Run failed ({failure_reason or f'rc={rc}'}); "
                    f"HOLDING live session '{session_name}' (stop_on_failure=False) "
                    "so you can inspect logs and relaunch without losing the accelerator. "
                    "Pass --stop-on-failure to auto-stop on errors."
                )

    return SessionOutcome(
        session_name=session_name,
        exec_returncode=rc,
        fell_back_to_watch=fell_back,
        watch_reason=watch_reason,
        elapsed_s=time.monotonic() - t0,
        failure_reason=failure_reason,
        stopped_session=stopped,
    )


def run_multi_session_loop(
    specs: Sequence[AcceleratorSpec],
    *,
    config_path: str | Path,
    entry_script: str | Path,
    session_prefix: str = "job",
    uploads: Sequence[UploadSpec] = (),
    max_sessions: int = 1,
    fish_interval_s: float = 900.0,
    fish_max_attempts: int = 48,
    min_cu_floor: float = 12.0,
    enable_ws_keepalive: bool = True,
    ws_rotate_minutes: float = 40.0,
    remote_progress_path: str | None = None,
    local_progress_path: str | Path | None = None,
    max_wall_s: float | None = 79200.0,
    stop_on_exit: bool = True,
    stop_on_failure: bool = False,
    continue_on_failure: bool = False,
    should_continue: Callable[[], bool] | None = None,
    colab_bin: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> list[SessionOutcome]:
    """Fish for an accelerator, run ``entry_script`` with WS keepalive, recycle cleanly across sessions."""
    outcomes: list[SessionOutcome] = []
    for idx in range(1, max_sessions + 1):
        if should_continue is not None and not should_continue():
            log(f"[{_ts()}] [loop] Stop condition satisfied before session {idx}; exiting.")
            break

        wait_online(log=log)
        usage = query_usage(config_path=config_path, colab_bin=colab_bin)
        if usage.below_floor(min_cu_floor):
            log(
                f"[{_ts()}] [loop] Balance {usage.balance_cu:.2f} CU < floor {min_cu_floor:.2f} CU; stopping."
            )
            break

        log(f"[{_ts()}] [loop] === Session {idx}/{max_sessions} (balance={usage.balance_cu:.2f} CU) ===")
        alloc = fish_until_allocated(
            specs,
            config_path=config_path,
            session_prefix=f"{session_prefix}-s{idx}",
            interval_s=fish_interval_s,
            max_attempts=fish_max_attempts,
            min_cu_floor=min_cu_floor,
            colab_bin=colab_bin,
            log=log,
        )
        if alloc is None:
            log(f"[{_ts()}] [loop] Exhausted fishing attempts without allocation; stopping.")
            break

        outcome = run_resilient_session(
            config_path,
            alloc.session_name,
            entry_script,
            uploads=uploads,
            enable_ws_keepalive=enable_ws_keepalive,
            ws_rotate_minutes=ws_rotate_minutes,
            remote_progress_path=remote_progress_path,
            local_progress_path=local_progress_path,
            max_wall_s=max_wall_s,
            stop_on_exit=stop_on_exit,
            stop_on_failure=stop_on_failure,
            colab_bin=colab_bin,
            log=log,
        )
        outcomes.append(outcome)
        if not outcome.succeeded and not continue_on_failure:
            log(
                f"[{_ts()}] [loop] Session {alloc.session_name} failed "
                f"({outcome.failure_reason or f'rc={outcome.exec_returncode}'}); "
                "stopping loop so the failure does not burn further sessions."
            )
            break
    return outcomes
