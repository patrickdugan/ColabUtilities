"""Persistent Jupyter WebSocket JWT auto-reconnector for Google Colab sessions.

Why this exists:
`colab exec --timeout 0` fetches the runtime proxy JWT once at launch. Around ~60-75 minutes
later the proxy JWT expires, closing the WebSocket (`RuntimeError: Connection was lost.`).
Read-only HTTP `/api/contents` downloads (`colab download`) do NOT reset Colab's disconnected-
client timer: ~20-25 minutes after the WebSocket drops with no reconnect, Colab resets the
container and terminates the VM even at 100% GPU/TPU utilization.

This module mirrors a live Colab browser tab: it refreshes the runtime proxy JWT via
`colab_cli`'s `list_assignments()`, holds a read-only Jupyter `iopub` WebSocket attached to
the existing `kernel_id` (`_own_kernel = False`, executing zero code), and proactively rotates
the JWT + reconnects every ~40 minutes (or within seconds if the socket drops).
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from colabutils.connectivity import wait_online


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def find_colab_cli_python() -> Path | None:
    """Locate the Python interpreter belonging to the installed `google-colab-cli` uv/pipx/venv tool."""
    # Check if current interpreter already imports colab_cli
    try:
        import colab_cli  # noqa: F401

        return Path(sys.executable)
    except ImportError:
        pass

    home = Path.home()
    candidates = [
        # Windows uv tool install
        home / "AppData" / "Roaming" / "uv" / "tools" / "google-colab-cli" / "Scripts" / "python.exe",
        # POSIX uv tool install
        home / ".local" / "share" / "uv" / "tools" / "google-colab-cli" / "bin" / "python",
        # pipx installs
        home / ".local" / "pipx" / "venvs" / "google-colab-cli" / "bin" / "python",
        home / "pipx" / "venvs" / "google-colab-cli" / "Scripts" / "python.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    # Fallback: resolve from `colab` executable sibling
    colab_exe = shutil.which("colab")
    if colab_exe:
        p = Path(colab_exe).resolve()
        for pyname in ("python.exe", "python3", "python"):
            sib = p.parent / pyname
            if sib.is_file():
                return sib
    return None


def refresh_session_proxy_token(state_obj: Any, session_name: str) -> Any | None:
    """Force-refresh a SessionState's runtime proxy JWT directly from Colab's backend."""
    from colab_cli.common import _apply_proxy_info

    sess = state_obj.store.get(session_name)
    if sess is None:
        return None
    assignments = state_obj.client.list_assignments()
    by_ep = {a.endpoint: a for a in assignments}
    if sess.endpoint not in by_ep:
        return None
    _apply_proxy_info(sess, by_ep[sess.endpoint].runtime_proxy_info)
    state_obj.store.add(sess)
    return sess


def should_rotate_connection(
    conn_age_s: float,
    *,
    rotate_after_s: float,
    token_expires_at: datetime | None,
    expiry_margin_s: float = 360.0,
    now_utc: datetime | None = None,
) -> bool:
    """Pure predicate deciding whether to proactively rotate the proxy JWT + WebSocket."""
    if conn_age_s >= rotate_after_s:
        return True
    if token_expires_at is not None:
        ref = now_utc or datetime.now(timezone.utc)
        if token_expires_at.tzinfo is None:
            token_expires_at = token_expires_at.replace(tzinfo=timezone.utc)
        if (token_expires_at - ref).total_seconds() <= expiry_margin_s:
            return True
    return False


def run_ws_keepalive(
    config_path: str | Path,
    session_name: str,
    *,
    rotate_minutes: float = 40.0,
    expiry_margin_s: float = 360.0,
    wait_kernel_s: float = 120.0,
    heartbeat_log_s: float = 300.0,
    log: Callable[[str], None] = print,
) -> int:
    """Run blocking Jupyter WebSocket JWT auto-reconnector until session terminates on Colab."""
    try:
        from colab_cli.common import State
        from colab_cli.runtime import ColabRuntime
    except ImportError:
        py = find_colab_cli_python()
        if py is None or py.resolve() == Path(sys.executable).resolve():
            raise RuntimeError(
                "Could not import `colab_cli` and could not find google-colab-cli's Python interpreter."
            ) from None
        # Re-exec inside colab_cli's interpreter with PYTHONPATH pointing to colabutils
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
        log(f"[{_ts()}] [ws-keepalive] Delegating to colab-cli interpreter: {py}")
        return subprocess.call(cmd, env=env)

    st = State()
    st.config_path = str(config_path)
    rotate_s = max(60.0, rotate_minutes * 60.0)
    log(f"[{_ts()}] [ws-keepalive] Starting for session={session_name} rotate={rotate_minutes:.0f}m")

    # Wait briefly for `kernel_id` to be populated after `colab exec` launches
    deadline = time.monotonic() + wait_kernel_s
    while time.monotonic() < deadline:
        s = st.store.get(session_name)
        if s and s.kernel_id:
            break
        time.sleep(2.0)

    attempt = 0
    while True:
        runtime = None
        try:
            wait_online(log=log)
            s = refresh_session_proxy_token(st, session_name)
            if s is None:
                log(
                    f"[{_ts()}] [ws-keepalive] Session '{session_name}' gone on Colab backend; "
                    "exiting cleanly."
                )
                return 0

            attempt += 1
            exp_str = s.token_expires_at.isoformat() if s.token_expires_at else "unknown"
            log(f"[{_ts()}] [ws-keepalive] Connecting WS #{attempt} kernel_id={s.kernel_id} exp={exp_str}")
            runtime = ColabRuntime(
                s.url,
                s.token,
                kernel_id=s.kernel_id,
                session_id=s.session_id,
            )
            kc = runtime.kernel_client
            client = kc._manager.client
            t_conn = time.monotonic()
            last_log = t_conn
            msgs_seen = 0
            log(f"[{_ts()}] [ws-keepalive] Connected OK (ready={client.connection_ready.is_set()})")

            while True:
                if not client.connection_ready.is_set():
                    age_m = (time.monotonic() - t_conn) / 60.0
                    log(
                        f"[{_ts()}] [ws-keepalive] WS dropped after {age_m:.1f}m; "
                        "reconnecting with fresh JWT..."
                    )
                    break

                age = time.monotonic() - t_conn
                if should_rotate_connection(
                    age,
                    rotate_after_s=rotate_s,
                    token_expires_at=s.token_expires_at,
                    expiry_margin_s=expiry_margin_s,
                ):
                    log(
                        f"[{_ts()}] [ws-keepalive] Proactive JWT/WS rotation at "
                        f"{age / 60.0:.1f}m (msgs={msgs_seen})"
                    )
                    break

                try:
                    msg = client.get_iopub_msg(timeout=5.0)
                    msgs_seen += 1
                    if msg.get("header", {}).get("msg_type") == "status":
                        estate = msg.get("content", {}).get("execution_state", "")
                        if estate in ("dead", "restarting"):
                            log(f"[{_ts()}] [ws-keepalive] Kernel announced state={estate}")
                except queue.Empty:
                    pass

                now_m = time.monotonic()
                if now_m - last_log >= heartbeat_log_s:
                    last_log = now_m
                    log(
                        f"[{_ts()}] [ws-keepalive] ALIVE age={age / 60.0:.1f}m "
                        f"ready={client.connection_ready.is_set()} iopub_msgs={msgs_seen}"
                    )
        except KeyboardInterrupt:
            log(f"[{_ts()}] [ws-keepalive] Interrupted by user; leaving remote kernel running.")
            return 0
        except Exception as exc:
            log(f"[{_ts()}] [ws-keepalive] Error ({type(exc).__name__}): {exc}; retrying in 15s...")
            time.sleep(15.0)
        finally:
            if runtime is not None:
                try:
                    runtime.stop(shutdown_kernel=False)
                except Exception:
                    pass
            time.sleep(2.0)


def _cli() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Colab Jupyter WebSocket JWT auto-reconnector")
    ap.add_argument("--config", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--rotate-minutes", type=float, default=40.0)
    args = ap.parse_args()
    raise SystemExit(
        run_ws_keepalive(args.config, args.session, rotate_minutes=args.rotate_minutes)
    )


if __name__ == "__main__":
    _cli()
