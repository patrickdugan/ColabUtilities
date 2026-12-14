"""Multi-tier Colab accelerator slot hunter with fast fail-over and CU safety floor."""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from colabutils.connectivity import wait_online
from colabutils.usage import query_usage, resolve_colab_bin


@dataclass(frozen=True)
class AcceleratorSpec:
    """Single Colab allocation candidate."""

    kind: str  # "gpu", "tpu", or "cpu"
    accelerator: str = ""  # e.g. "H100", "G4", "A100", "L4", "V6E1", "V5E1"
    high_mem: bool = False
    label: str = ""

    def cli_args(self) -> list[str]:
        args: list[str] = []
        if self.kind == "gpu":
            args.extend(["--gpu", self.accelerator])
        elif self.kind == "tpu":
            args.extend(["--tpu", self.accelerator])
        elif self.kind != "cpu":
            raise ValueError(f"Unsupported accelerator kind: {self.kind!r}")
        if self.high_mem:
            args.append("--high-mem")
        return args

    def slug(self) -> str:
        if self.label:
            return self.label
        if self.kind == "cpu":
            return "cpu-hm" if self.high_mem else "cpu"
        base = self.accelerator.lower()
        return f"{base}hm" if self.high_mem else base


# Pareto-optimal GPU priority order (speed & CU/shard efficiency):
#   H100 > G4 (RTX PRO 6000 Blackwell 96GB) > A100-80GB (--high-mem) > A100-40GB
DEFAULT_GPU_TIER: tuple[AcceleratorSpec, ...] = (
    AcceleratorSpec("gpu", "H100"),
    AcceleratorSpec("gpu", "G4"),
    AcceleratorSpec("gpu", "A100", high_mem=True),
    AcceleratorSpec("gpu", "A100"),
)

DEFAULT_TPU_TIER: tuple[AcceleratorSpec, ...] = (
    AcceleratorSpec("tpu", "V6E1"),
    AcceleratorSpec("tpu", "V5E1"),
)

SPEC_ALIASES: dict[str, AcceleratorSpec] = {
    "h100": AcceleratorSpec("gpu", "H100"),
    "g4": AcceleratorSpec("gpu", "G4"),
    "a100-hm": AcceleratorSpec("gpu", "A100", high_mem=True),
    "a100-80gb": AcceleratorSpec("gpu", "A100", high_mem=True),
    "a100hm": AcceleratorSpec("gpu", "A100", high_mem=True),
    "a100": AcceleratorSpec("gpu", "A100"),
    "l4": AcceleratorSpec("gpu", "L4"),
    "t4": AcceleratorSpec("gpu", "T4"),
    "t4-hm": AcceleratorSpec("gpu", "T4", high_mem=True),
    "v6e1": AcceleratorSpec("tpu", "V6E1"),
    "v5e1": AcceleratorSpec("tpu", "V5E1"),
    "cpu": AcceleratorSpec("cpu"),
    "cpu-hm": AcceleratorSpec("cpu", high_mem=True),
}


def parse_tier(spec_str: str) -> list[AcceleratorSpec]:
    """Parse a comma-separated tier string like ``H100,G4,A100-HM,A100``."""
    out: list[AcceleratorSpec] = []
    for raw in spec_str.split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok not in SPEC_ALIASES:
            valid = ", ".join(sorted(SPEC_ALIASES))
            raise ValueError(f"Unknown accelerator alias {raw!r}; expected one of: {valid}")
        out.append(SPEC_ALIASES[tok])
    if not out:
        raise ValueError("Accelerator tier list must not be empty")
    return out


@dataclass(frozen=True)
class AllocationResult:
    session_name: str
    spec: AcceleratorSpec
    config_path: Path
    raw_output: str


def fish_once(
    specs: Sequence[AcceleratorSpec],
    *,
    config_path: str | Path,
    session_prefix: str = "job",
    min_cu_floor: float = 12.0,
    request_timeout_s: float = 45.0,
    assign_retries: int = 0,
    colab_bin: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> AllocationResult | None:
    """Try each accelerator in ``specs`` once in priority order; return the first READY session."""
    cfg = Path(config_path)
    usage = query_usage(config_path=cfg, colab_bin=colab_bin, timeout_s=max(30.0, request_timeout_s))
    if usage.below_floor(min_cu_floor):
        raise RuntimeError(
            f"CU balance {usage.balance_cu:.2f} below safety floor {min_cu_floor:.2f}; refusing allocation."
        )

    env = dict(os.environ)
    env["COLAB_CLI_REQUEST_TIMEOUT"] = str(int(request_timeout_s))
    env["COLAB_CLI_ASSIGN_RETRIES"] = str(max(0, int(assign_retries)))
    env["COLAB_CLI_RETRY_BACKOFF"] = "0" if int(assign_retries) <= 0 else "1"
    exe = resolve_colab_bin(colab_bin)

    for spec in specs:
        sess_name = f"{session_prefix}-{spec.slug()}"
        ts = datetime.now().strftime("%H:%M:%S")
        log(f"[{ts}] [fish] Probing {sess_name} ({' '.join(spec.cli_args()) or 'CPU'})...")
        cmd = [exe, "--config", str(cfg), "new", "-s", sess_name, *spec.cli_args()]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=request_timeout_s + 45.0,
                env=env,
            )
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        except subprocess.TimeoutExpired as exc:
            log(f"  -> timed out after {request_timeout_s + 45.0:.0f}s ({exc})")
            continue

        if proc.returncode == 0 and "Session READY" in combined:
            log(f"  -> ALLOCATED {sess_name}!")
            return AllocationResult(
                session_name=sess_name,
                spec=spec,
                config_path=cfg,
                raw_output=combined,
            )

        reason = next(
            (
                ln.strip()
                for ln in reversed(combined.splitlines())
                if any(k in ln for k in ("Service Unavailable", "ColabRequestError", "Timeout", "Error"))
            ),
            f"exit {proc.returncode}",
        )
        log(f"  -> unavailable ({reason})")

    return None


def fish_until_allocated(
    specs: Sequence[AcceleratorSpec],
    *,
    config_path: str | Path,
    session_prefix: str = "job",
    interval_s: float = 900.0,
    max_attempts: int = 48,
    min_cu_floor: float = 12.0,
    request_timeout_s: float = 45.0,
    assign_retries: int = 0,
    colab_bin: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> AllocationResult | None:
    """Poll ``specs`` every ``interval_s`` (with connectivity checks) until a session allocates."""
    for attempt in range(1, max_attempts + 1):
        wait_online(log=log)
        log(f"[fish] Wave {attempt}/{max_attempts} ({', '.join(s.slug() for s in specs)})")
        res = fish_once(
            specs,
            config_path=config_path,
            session_prefix=session_prefix,
            min_cu_floor=min_cu_floor,
            request_timeout_s=request_timeout_s,
            assign_retries=assign_retries,
            colab_bin=colab_bin,
            log=log,
        )
        if res is not None:
            return res
        if attempt < max_attempts:
            log(f"[fish] All candidates unavailable; sleeping {interval_s:.0f}s before wave {attempt + 1}...")
            time.sleep(interval_s)
    return None
