# ColabUtilities (`colabutils`)

Resilient orchestration primitives for unattended multi-day GPU, TPU, and CPU workloads on top of [`google-colab-cli`](https://pypi.org/project/google-colab-cli/).

Built from hard-won production failure modes encountered during multi-billion-token pretraining and data packing on Colab (`G4` Blackwell, `A100`, `H100`, `TPU v5e-1`).

---

## Why This Exists (Key Root Causes Solved)

1. **Mid-session container wipes (~2–14h into 24h Colab Pro+ sessions):**
   - `colab exec --timeout 0` fetches the runtime proxy JWT once at launch and never refreshes it mid-run.
   - Around **60–75 minutes** later, the proxy JWT expires and closes the Jupyter WebSocket (`RuntimeError: Connection was lost.`).
   - Read-only HTTP `/api/contents` polling (`colab download`) does **not** reset Colab's disconnected-client timeout: **~20–25 minutes after the WebSocket drops**, Colab resets the container and terminates the VM even at 100% GPU utilization.
   - **Fix (`colabutils keepalive` / `ws_keepalive.py`):** Mirrors a live Colab browser tab by calling `list_assignments()` to refresh `runtime_proxy_info.token`, holding a read-only Jupyter `iopub` WebSocket (`_own_kernel = False`, zero code execution) on the active `kernel_id`, and proactively rotating the JWT + WebSocket every **40 minutes**.

2. **Slow 503 slot hunting across accelerator tiers:**
   - Stock `colab new` defaults to `COLAB_CLI_ASSIGN_RETRIES=3`, burning ~2.5 minutes per unavailable tier.
   - **Fix (`colabutils fish` / `fisher.py`):** Sets `COLAB_CLI_ASSIGN_RETRIES=0` for fast fail-over across Pareto-ranked tiers (`H100 → G4 → A100-HM → A100` or `V6E1 → V5E1`), enforcing a CU balance safety floor and network connectivity settle checks before every wave.

3. **Overnight OAuth logout on Wi-Fi blips or sleep/wake:**
   - Stock `colab_cli/auth.py` treats any transient `RefreshError`/`TransportError` during token refresh as fatal and drops to interactive login.
   - **Fix (`colabutils patch-auth` / `auth_patch.py`):** Idempotently patches `colab_cli/auth.py` with a 5-attempt exponential backoff (`2, 5, 10, 20, 30s`) while preserving the keyring refresh token (re-runnable after any `colab update`).

4. **Silent recovery after local crashes or WebSocket drops:**
   - Never run a second `colab exec` on a busy training kernel (it queues behind or disrupts the running job).
   - **Fix (`colabutils watch` / `supervisor.py`):** Monitors remote progress files via read-only `colab download` SHA-256 deltas and only performs a 30s `KERNEL_IDLE_OK` probe after repeated stale intervals. When `colabutils run` detects a proxy JWT WebSocket drop from `colab exec`, it keeps `ws_keepalive` running and hands off seamlessly to `watch_until_done` instead of killing the live VM.

5. **Fail-closed Hugging Face checkpoint completeness & sparse milestone retention:**
   - Prevents truncated checkpoint commits (e.g. hitting private HF storage quota mid-upload) from poisoning resume discovery, and enforces sparse milestone retention (e.g. every ~500M tokens + latest complete checkpoint) with optional `super_squash_history()`.

6. **Never surrendering scarce accelerators on script bugs or IPython-swallowed `SystemExit`:**
   - `colab exec -f entry.py` runs inside IPython, where `sys.exit(1)` or an uncaught traceback still causes `colab exec` to exit with return code `0`. A naive supervisor that stops on `rc == 0` will silently terminate a hard-won `A100`/`H100`/`G4`/`TPU` slot over a one-line preflight error.
   - **Fix (`supervisor.py` / `cli.py`):** `detect_ipython_failure()` catches IPython-swallowed `SystemExit` and tracebacks, `stop_on_failure=False` (default) **always holds the live accelerator** on any non-zero or IPython-detected failure (and aborts multi-session loops rather than burning another allocation), and `colabutils run --session <existing>` defaults to **hold** unless `--stop-on-success` is explicitly passed.

7. **Eliminating `subprocess.run` log blackouts & parent-process VRAM leaks inside `colab exec`:**
   - Bare `subprocess.run(...)` inside `colab exec -f` writes child stdout/stderr directly to container OS file descriptors 1/2 (invisible to Jupyter `iopub`), hiding failure tracebacks. Likewise, initializing CUDA directly in a parent orchestrator process pins ~1–4 GiB VRAM and can trip strict child free-VRAM preflights.
   - **Fix (`colabutils make-entry` / `remote_entry.py`):** Generates a 0-VRAM streaming entry wrapper (`subprocess.Popen` → tee to disk + `print(..., flush=True)` to `iopub` + 40-line failure tail + `raise SystemExit(rc)`).

---

## Measured Colab Accelerator Efficiency (1B-class PyTorch Pretraining)

| Accelerator | VRAM / Memory | Burn Rate | Measured Throughput | Wall / 100M-tok Shard | **CU / Shard** |
|---|---|---:|---:|---:|---:|
| **`TPU v5e-1`** *(bucketed Muon)* | 16 GiB HBM | 3.43 CU/hr | ~5,775 pos/s | ~4h 50m | **~16.6 CU** |
| **`G4` (RTX PRO 6000 Blackwell)** | 95 GiB | 12.35 CU/hr | ~17,450 pos/s | ~1h 36m | **~19.8 CU** |
| **`A100` (40 GB)** | 40 GiB | 9.59 CU/hr | ~10,660 pos/s | ~2h 48m | **~26.8 CU** |
| **`A100 --high-mem` (80 GB)** | 80 GiB | 13.18 CU/hr | ~12,400 pos/s | ~2h 15m | **~29.7 CU** |
| **`CPU --high-mem`** (data packing) | 51–83 GiB RAM | 0.26 CU/hr | — | — | Best for cloud ETL |

Default GPU fishing order (`H100,G4,A100-HM,A100`) prioritizes fastest wall time & lowest CU/shard.

---

## Installation

```bash
pip install -e .
# With optional Hugging Face checkpoint retention helpers:
pip install -e ".[hf]"
# Development (pytest + ruff):
pip install -e ".[dev]"
```

Requires Python `>=3.10` and [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) installed (`colab` on `PATH` or installed via `uv tool install google-colab-cli`). Zero mandatory third-party dependencies for the core CLI.

---

## CLI Quickstart

```bash
# 1. Check CU balance, burn rate, and active assignments (with optional safety floor)
colabutils usage --config ./colab_config.json --min-cu-floor 25

# 2. Apply (or verify) the idempotent OAuth retry patch after installing/updating colab-cli
colabutils patch-auth --check
colabutils patch-auth

# 3. Fish for an available GPU in priority order (single wave or polling every 15m)
colabutils fish --config ./colab_config.json --tier H100,G4,A100-HM,A100 --prefix train --once
colabutils fish --config ./colab_config.json --tier H100,G4,A100-HM,A100 --prefix train --interval 900

# 4. Run a 40m-rotating read-only Jupyter WebSocket keepalive alongside an active session
colabutils keepalive --config ./colab_config.json --session train-g4 --rotate-minutes 40

# 5. Generate an IPython-safe 0-VRAM streaming entry wrapper (prevents log blackouts & parent VRAM leaks)
colabutils make-entry \
  --cmd "python -u /content/train_worker.py" \
  --log-path /content/train_worker.log \
  --out ./launch_entry.py

# 6. End-to-end supervised run: fish -> upload -> exec --timeout 0 + ws_keepalive + drop recovery
#    (Holds live accelerator automatically on any script failure or IPython SystemExit;
#     attaching to an existing --session also holds on exit unless --stop-on-success is passed.)
colabutils run \
  --config ./colab_config.json \
  --tier H100,G4,A100-HM,A100 \
  --prefix train \
  --upload ./train_worker.py::/content/train_worker.py \
  --entry ./launch_entry.py \
  --remote-progress /content/PROGRESS.json \
  --local-progress ./logs/PROGRESS.json \
  --max-wall-hours 22

# 6. Passively watch a live remote session after a local restart (never disturbs active kernel)
colabutils watch \
  --config ./colab_config.json \
  --session train-g4 \
  --remote-progress /content/PROGRESS.json \
  --local-progress ./logs/PROGRESS.json

# 7. Audit (dry-run) or execute sparse milestone pruning on a private HF checkpoint repo
#    (keeps dense rolling frontier of last 5 shards + historical milestones)
colabutils prune-hf \
  --repo myorg/my-private-checkpoints \
  --prefix runs/my_experiment \
  --token-file ~/.hf_token \
  --milestones 23,28,31,36,42,47,52 \
  --keep-latest 5
# Add --execute --squash to apply deletion and reclaim storage
```

---

## Module Overview

| Module | Purpose |
|---|---|
| `colabutils.connectivity` | DNS + TCP:443 health check (`check_online`) and post-reconnect settle wait (`wait_online`). |
| `colabutils.usage` | Structured parser & CU floor guard around `colab usage`. |
| `colabutils.fisher` | Multi-tier priority slot hunter (`DEFAULT_GPU_TIER`, `DEFAULT_TPU_TIER`, `fish_once`, `fish_until_allocated`). |
| `colabutils.ws_keepalive` | Proxy-JWT refresh (`list_assignments`) + 40m-rotating read-only `iopub` WebSocket keepalive (`run_ws_keepalive`). |
| `colabutils.passive_watcher` | Non-destructive `colab download` SHA-256 progress watcher + gated `KERNEL_IDLE_OK` probe. |
| `colabutils.remote_entry` | 0-VRAM IPython-safe streaming entry generator (`render_streaming_entry`) preserving child stderr & failure tails in `iopub`. |
| `colabutils.supervisor` | Unified foreground runner with IPython failure detection, fail-safe hold-on-error, child `ws_keepalive`, drop recovery, and multi-session recycling. |
| `colabutils.auth_patch` | Idempotent 5-retry OAuth refresh-token patcher for `colab_cli/auth.py`. |
| `colabutils.hf_retention` | Fail-closed checkpoint completeness verifier and sparse milestone pruner for private Hugging Face repos. |

## Development

```bash
ruff check .
pytest -v
```

## License

See [LICENSE](LICENSE).
