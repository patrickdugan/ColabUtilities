"""Structured parsing and safety-floor checks for `colab usage`."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.IGNORECASE)
_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", re.IGNORECASE)
_ACTIVE_RE = re.compile(r"Active assignments:\s*(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class ColabUsage:
    balance_cu: float
    usage_rate_per_hr: float
    active_assignments: int
    raw_output: str = ""

    def below_floor(self, min_cu_floor: float) -> bool:
        return self.balance_cu < min_cu_floor

    def estimated_hours_remaining(self) -> float | None:
        if self.usage_rate_per_hr <= 0:
            return None
        return self.balance_cu / self.usage_rate_per_hr


def resolve_colab_bin(explicit: str | Path | None = None) -> str:
    if explicit:
        return str(explicit)
    found = shutil.which("colab")
    if found:
        return found
    for cand in (
        Path.home() / ".local" / "bin" / "colab.exe",
        Path.home() / ".local" / "bin" / "colab",
    ):
        if cand.is_file():
            return str(cand)
    return "colab"


def parse_usage(text: str) -> ColabUsage:
    m_bal = _BALANCE_RE.search(text)
    m_rate = _RATE_RE.search(text)
    m_act = _ACTIVE_RE.search(text)
    if not (m_bal and m_rate and m_act):
        raise ValueError(f"Could not parse `colab usage` output: {text.strip()[:300]!r}")
    return ColabUsage(
        balance_cu=float(m_bal.group(1)),
        usage_rate_per_hr=float(m_rate.group(1)),
        active_assignments=int(m_act.group(1)),
        raw_output=text,
    )


def query_usage(
    *,
    config_path: str | Path | None = None,
    colab_bin: str | Path | None = None,
    timeout_s: float = 60.0,
) -> ColabUsage:
    cmd = [resolve_colab_bin(colab_bin)]
    if config_path:
        cmd.extend(["--config", str(config_path)])
    cmd.append("usage")
    env = dict(os.environ)
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", str(int(timeout_s)))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 15, env=env)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(f"`colab usage` exited {proc.returncode}: {combined.strip()[:400]}")
    return parse_usage(combined)
