"""Helpers for generating IPython-safe streaming entry scripts for `colab exec -f`.

Why this exists:
  1. `colab exec -f script.py` runs inside IPython, where bare `subprocess.run(...)` writes
     child stdout/stderr to OS file descriptors 1/2 instead of Jupyter `iopub`, causing
     silent log/traceback blackouts in local supervisor logs.
  2. Running GPU/CUDA code directly inside the parent orchestrator process pins CUDA memory
     (typically 1–4 GiB) in the parent and can trip strict child free-VRAM preflights.

`render_streaming_entry` generates a thin 0-VRAM parent wrapper that runs the workload in
an isolated child process, tees output to a remote log file, streams non-noisy lines to
Jupyter `iopub` via `print(..., flush=True)`, and echoes a failure tail before exiting
non-zero so `colabutils.supervisor` detects the failure and preserves the live VM.
"""

from __future__ import annotations

import json
import shlex
from typing import Sequence

DEFAULT_QUIET_SUBSTRINGS: tuple[str, ...] = (
    "Fetching ",
    "it/s]",
    "MB/s]",
    "GB/s]",
)


def render_streaming_entry(
    command: str | Sequence[str],
    *,
    log_path: str = "/content/job_stream.log",
    tail_lines: int = 40,
    quiet_substrings: Sequence[str] = DEFAULT_QUIET_SUBSTRINGS,
    banner: str = "COLABUTILS_ENTRY",
) -> str:
    """Return a standalone Python entry script suitable for `colab exec -f`."""
    argv = shlex.split(command) if isinstance(command, str) else [str(x) for x in command]
    if not argv:
        raise ValueError("command must not be empty")
    if tail_lines < 1:
        raise ValueError("tail_lines must be >= 1")

    argv_literal = json.dumps(argv)
    log_literal = json.dumps(log_path)
    quiet_literal = json.dumps(list(quiet_substrings))
    banner_literal = json.dumps(banner)

    return f'''"""Auto-generated IPython-safe streaming entry script (0-VRAM parent)."""
import subprocess
import sys
from pathlib import Path

CMD = {argv_literal}
LOG_PATH = Path({log_literal})
QUIET = {quiet_literal}
TAIL_LINES = {int(tail_lines)}
BANNER = {banner_literal}

print(f"{{BANNER}}_LAUNCH cmd={{CMD}}", flush=True)
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
proc = subprocess.Popen(
    CMD,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
tail = []
assert proc.stdout is not None
with LOG_PATH.open("a", encoding="utf-8") as fp:
    for raw in proc.stdout:
        fp.write(raw)
        fp.flush()
        line = raw.strip()
        if not line:
            continue
        tail.append(line)
        if len(tail) > max(TAIL_LINES, 60):
            tail.pop(0)
        if not any(tok in line for tok in QUIET):
            print(line, flush=True)

rc = proc.wait()
if rc != 0:
    print(f"=== {{BANNER}}_FAILURE_TAIL (rc={{rc}}) ===", flush=True)
    for line in tail[-TAIL_LINES:]:
        print(line, flush=True)
print(f"{{BANNER}}_EXIT_RC={{rc}}", flush=True)
if rc != 0:
    raise SystemExit(rc)
'''
