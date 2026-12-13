"""Non-destructive passive progress watcher & clean-exit detector for live Colab sessions."""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from colabutils.usage import query_usage, resolve_colab_bin


def download_file_readonly(
    config_path: str | Path,
    session_name: str,
    remote_path: str,
    local_path: str | Path,
    *,
    colab_bin: str | Path | None = None,
    timeout_s: float = 60.0,
) -> tuple[bool, str]:
    """Download ``remote_path`` from ``session_name`` without touching the running kernel."""
    dst = Path(local_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    exe = resolve_colab_bin(colab_bin)
    env = dict(os.environ)
    env["COLAB_CLI_REQUEST_TIMEOUT"] = str(int(timeout_s))
    cmd = [exe, "--config", str(config_path), "download", "-s", session_name, remote_path, str(dst)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 20.0, env=env)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    ok = proc.returncode == 0 and dst.is_file()
    return ok, combined


def probe_kernel_idle(
    config_path: str | Path,
    session_name: str,
    *,
    colab_bin: str | Path | None = None,
    timeout_s: float = 30.0,
) -> bool:
    """Safely test whether a session's Jupyter kernel has finished executing (`KERNEL_IDLE_OK`).

    Only call this after multiple consecutive stale polls (e.g. 20m with no remote file change)
    so we never queue behind an active long-running execution unnecessarily.
    """
    exe = resolve_colab_bin(colab_bin)
    cmd = [
        exe,
        "--config",
        str(config_path),
        "exec",
        "-s",
        session_name,
        "--timeout",
        str(int(timeout_s)),
    ]
    proc = subprocess.run(
        cmd,
        input="print('KERNEL_IDLE_OK')\n",
        capture_output=True,
        text=True,
        timeout=timeout_s + 20.0,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return proc.returncode == 0 and "KERNEL_IDLE_OK" in combined


def watch_until_done(
    config_path: str | Path,
    session_name: str,
    remote_progress_path: str,
    local_progress_path: str | Path,
    *,
    poll_interval_s: float = 300.0,
    stale_polls_before_probe: int = 4,
    on_update: Callable[[Path], None] | None = None,
    colab_bin: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> str:
    """Passively monitor a running Colab session until it exits or its kernel goes idle.

    Returns one of ``"assignments_zero"``, ``"session_not_found"``, or ``"kernel_idle"``.
    """
    local_p = Path(local_progress_path)
    last_digest = ""
    stale_polls = 0

    while True:
        ts = datetime.now().strftime("%H:%M:%S")
        try:
            usage = query_usage(config_path=config_path, colab_bin=colab_bin)
            if usage.active_assignments == 0:
                log(f"[{ts}] [watch] Active assignments: 0 — session already terminated.")
                return "assignments_zero"
        except Exception as exc:
            log(f"[{ts}] [watch] usage check transient error: {exc}")

        ok, out = download_file_readonly(
            config_path,
            session_name,
            remote_progress_path,
            local_p,
            colab_bin=colab_bin,
        )
        if not ok and f"Session '{session_name}' not found" in out:
            log(f"[{ts}] [watch] Session '{session_name}' no longer exists.")
            return "session_not_found"

        digest = hashlib.sha256(local_p.read_bytes()).hexdigest() if ok and local_p.is_file() else ""
        if digest and digest != last_digest:
            last_digest = digest
            stale_polls = 0
            log(f"[{ts}] [watch] Progress updated ({local_p.name} sha256={digest[:12]})")
            if on_update is not None:
                on_update(local_p)
        else:
            stale_polls += 1
            log(f"[{ts}] [watch] No delta (stale_polls={stale_polls}/{stale_polls_before_probe})")

        if stale_polls >= stale_polls_before_probe:
            log(f"[{ts}] [watch] Probing kernel idle state (30s timeout)...")
            if probe_kernel_idle(config_path, session_name, colab_bin=colab_bin):
                log(f"[{ts}] [watch] Confirmed KERNEL_IDLE_OK — workload finished cleanly.")
                return "kernel_idle"
            log(f"[{ts}] [watch] Kernel still busy (compile/upload/checkpoint); resuming passive watch.")
            stale_polls = max(0, stale_polls_before_probe - 2)

        time.sleep(poll_interval_s)
