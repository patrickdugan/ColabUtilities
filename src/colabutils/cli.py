"""Unified command-line interface for ColabUtilities (`colabutils`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from colabutils.auth_patch import is_auth_patched, locate_colab_auth_py, patch_auth_file
from colabutils.fisher import DEFAULT_GPU_TIER, fish_once, fish_until_allocated, parse_tier
from colabutils.hf_retention import prune_hf_checkpoints
from colabutils.passive_watcher import watch_until_done
from colabutils.remote_entry import render_streaming_entry
from colabutils.supervisor import UploadSpec, run_multi_session_loop, run_resilient_session
from colabutils.usage import query_usage
from colabutils.ws_keepalive import run_ws_keepalive


def _cmd_usage(args: argparse.Namespace) -> int:
    u = query_usage(config_path=args.config, colab_bin=args.colab_bin)
    payload = {
        "balance_cu": u.balance_cu,
        "usage_rate_per_hr": u.usage_rate_per_hr,
        "active_assignments": u.active_assignments,
        "estimated_hours_remaining": u.estimated_hours_remaining(),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        hrs = payload["estimated_hours_remaining"]
        hrs_str = f"{hrs:.1f}h" if hrs is not None else "idle"
        print(
            f"Balance: {u.balance_cu:.2f} CU | Rate: {u.usage_rate_per_hr:.2f} CU/hr | "
            f"Active: {u.active_assignments} | Runway: {hrs_str}"
        )
    if args.min_cu_floor is not None and u.below_floor(args.min_cu_floor):
        print(
            f"ERROR: balance {u.balance_cu:.2f} CU is below floor {args.min_cu_floor:.2f} CU",
            file=sys.stderr,
        )
        return 2
    return 0


def _cmd_fish(args: argparse.Namespace) -> int:
    specs = parse_tier(args.tier) if args.tier else list(DEFAULT_GPU_TIER)
    if args.once:
        res = fish_once(
            specs,
            config_path=args.config,
            session_prefix=args.prefix,
            min_cu_floor=args.min_cu_floor,
            request_timeout_s=args.timeout,
            assign_retries=args.assign_retries,
            colab_bin=args.colab_bin,
        )
    else:
        res = fish_until_allocated(
            specs,
            config_path=args.config,
            session_prefix=args.prefix,
            interval_s=args.interval,
            max_attempts=args.max_attempts,
            min_cu_floor=args.min_cu_floor,
            request_timeout_s=args.timeout,
            assign_retries=args.assign_retries,
            colab_bin=args.colab_bin,
        )
    if res is None:
        print("ALLOCATED_SESSION=NONE")
        return 1
    print(f"ALLOCATED_SESSION={res.session_name}")
    print(f"ALLOCATED_SPEC={res.spec.slug()}")
    return 0


def _cmd_keepalive(args: argparse.Namespace) -> int:
    return run_ws_keepalive(
        args.config,
        args.session,
        rotate_minutes=args.rotate_minutes,
        expiry_margin_s=args.expiry_margin,
        wait_kernel_s=args.wait_kernel,
    )


def _cmd_watch(args: argparse.Namespace) -> int:
    reason = watch_until_done(
        args.config,
        args.session,
        args.remote_progress,
        args.local_progress,
        poll_interval_s=args.poll_interval,
        stale_polls_before_probe=args.stale_polls,
        colab_bin=args.colab_bin,
    )
    print(f"WATCH_DONE={reason}")
    return 0


def _cmd_patch_auth(args: argparse.Namespace) -> int:
    target = Path(args.path) if args.path else locate_colab_auth_py()
    if target is None or not target.is_file():
        print("ERROR: colab_cli/auth.py not found; pass --path explicitly.", file=sys.stderr)
        return 1
    if args.check:
        patched = is_auth_patched(target)
        print(f"{target}: {'patched' if patched else 'unpatched'}")
        return 0 if patched else 3
    status = patch_auth_file(target, dry_run=args.dry_run)
    print(f"{target}: {status}")
    return 0


def _cmd_prune_hf(args: argparse.Namespace) -> int:
    if args.token_file:
        token = Path(args.token_file).read_text(encoding="utf-8").strip()
    else:
        import os

        token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print("ERROR: provide --token-file or set HF_TOKEN in environment.", file=sys.stderr)
        return 1
    milestones = [int(x.strip()) for x in args.milestones.split(",") if x.strip()]
    res = prune_hf_checkpoints(
        args.repo,
        token=token,
        run_prefix=args.prefix,
        milestone_shards=milestones,
        keep_latest_count=args.keep_latest,
        squash_history=args.squash,
        dry_run=not args.execute,
    )
    print(json.dumps(res, indent=2))
    return 0


def _cmd_make_entry(args: argparse.Namespace) -> int:
    code = render_streaming_entry(
        args.cmd,
        log_path=args.log_path,
        tail_lines=args.tail_lines,
        banner=args.banner,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(code, encoding="utf-8")
        print(f"Wrote streaming entry script: {out_p}")
    else:
        print(code, end="")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    uploads = [UploadSpec.parse(u) for u in (args.upload or [])]
    if args.session:
        # Attached existing sessions default to HOLD unless --stop-on-success is requested.
        stop_on_exit = bool(args.stop_on_success) and not bool(args.keep_session)
        outcome = run_resilient_session(
            args.config,
            args.session,
            args.entry,
            uploads=uploads,
            enable_ws_keepalive=not args.no_ws_keepalive,
            ws_rotate_minutes=args.ws_rotate_minutes,
            remote_progress_path=args.remote_progress,
            local_progress_path=args.local_progress,
            max_wall_s=args.max_wall_hours * 3600.0 if args.max_wall_hours > 0 else None,
            stop_on_exit=stop_on_exit,
            stop_on_failure=bool(args.stop_on_failure),
            colab_bin=args.colab_bin,
        )
        return 0 if outcome.succeeded else (outcome.exec_returncode or 1)

    specs = parse_tier(args.tier) if args.tier else list(DEFAULT_GPU_TIER)
    outcomes = run_multi_session_loop(
        specs,
        config_path=args.config,
        entry_script=args.entry,
        session_prefix=args.prefix,
        uploads=uploads,
        max_sessions=args.max_sessions,
        fish_interval_s=args.fish_interval,
        fish_max_attempts=args.fish_max_attempts,
        min_cu_floor=args.min_cu_floor,
        enable_ws_keepalive=not args.no_ws_keepalive,
        ws_rotate_minutes=args.ws_rotate_minutes,
        remote_progress_path=args.remote_progress,
        local_progress_path=args.local_progress,
        max_wall_s=args.max_wall_hours * 3600.0 if args.max_wall_hours > 0 else None,
        stop_on_exit=not args.keep_session,
        stop_on_failure=bool(args.stop_on_failure),
        colab_bin=args.colab_bin,
    )
    return 0 if (outcomes and all(o.succeeded for o in outcomes)) else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="colabutils",
        description="Resilient Google Colab CLI orchestration toolkit for long-running jobs.",
    )
    ap.add_argument("--colab-bin", default=None, help="Explicit path to the `colab` executable")
    sub = ap.add_subparsers(dest="command", required=True)

    p_usage = sub.add_parser("usage", help="Query Colab CU balance, burn rate, and active assignments")
    p_usage.add_argument("--config", default=None, help="Path to colab-cli session config JSON")
    p_usage.add_argument("--json", action="store_true", help="Emit structured JSON")
    p_usage.add_argument("--min-cu-floor", type=float, default=None, help="Exit 2 if balance < floor")
    p_usage.set_defaults(func=_cmd_usage)

    p_fish = sub.add_parser("fish", help="Hunt for an available Colab accelerator in priority order")
    p_fish.add_argument("--config", required=True, help="Path to colab-cli session config JSON")
    p_fish.add_argument(
        "--tier",
        default="H100,G4,A100-HM,A100",
        help="Comma-separated priority list (e.g. H100,G4,A100-HM,A100 or V6E1,V5E1)",
    )
    p_fish.add_argument("--prefix", default="job", help="Session name prefix")
    p_fish.add_argument("--interval", type=float, default=900.0, help="Seconds between waves")
    p_fish.add_argument("--max-attempts", type=int, default=48, help="Max polling waves")
    p_fish.add_argument("--once", action="store_true", help="Run a single wave and exit")
    p_fish.add_argument("--min-cu-floor", type=float, default=12.0, help="Refuse allocation below CU floor")
    p_fish.add_argument("--timeout", type=float, default=45.0, help="Per-request HTTP timeout (s)")
    p_fish.add_argument(
        "--assign-retries",
        type=int,
        default=0,
        help="COLAB_CLI_ASSIGN_RETRIES (0 = fast fail)",
    )
    p_fish.set_defaults(func=_cmd_fish)

    p_ka = sub.add_parser(
        "keepalive",
        help="Hold a 40m-rotating read-only Jupyter iopub WebSocket to prevent mid-run container wipes",
    )
    p_ka.add_argument("--config", required=True)
    p_ka.add_argument("--session", required=True)
    p_ka.add_argument("--rotate-minutes", type=float, default=40.0)
    p_ka.add_argument("--expiry-margin", type=float, default=360.0)
    p_ka.add_argument("--wait-kernel", type=float, default=120.0)
    p_ka.set_defaults(func=_cmd_keepalive)

    p_watch = sub.add_parser("watch", help="Passively monitor remote progress without disturbing the kernel")
    p_watch.add_argument("--config", required=True)
    p_watch.add_argument("--session", required=True)
    p_watch.add_argument("--remote-progress", required=True)
    p_watch.add_argument("--local-progress", required=True)
    p_watch.add_argument("--poll-interval", type=float, default=300.0)
    p_watch.add_argument("--stale-polls", type=int, default=4)
    p_watch.set_defaults(func=_cmd_watch)

    p_auth = sub.add_parser(
        "patch-auth",
        help="Idempotently patch colab_cli/auth.py with OAuth retry backoff",
    )
    p_auth.add_argument("--path", default=None, help="Explicit path to colab_cli/auth.py")
    p_auth.add_argument("--dry-run", action="store_true", help="Check whether patch applies without writing")
    p_auth.add_argument("--check", action="store_true", help="Exit 0 if already patched, 3 if unpatched")
    p_auth.set_defaults(func=_cmd_patch_auth)

    p_hf = sub.add_parser("prune-hf", help="Audit or prune non-milestone checkpoints on a private HF repo")
    p_hf.add_argument("--repo", required=True, help="Private HF model repo id (org/name)")
    p_hf.add_argument(
        "--token-file",
        default=None,
        help="File containing HF write token (or use HF_TOKEN env)",
    )
    p_hf.add_argument("--prefix", required=True, help="Run directory prefix inside the HF repo")
    p_hf.add_argument(
        "--milestones",
        required=True,
        help="Comma-separated milestone shard numbers to preserve",
    )
    p_hf.add_argument(
        "--keep-latest",
        type=int,
        default=5,
        help="Keep dense rolling frontier of latest N complete shards (default 5)",
    )
    p_hf.add_argument("--execute", action="store_true", help="Actually delete (default is safe dry-run)")
    p_hf.add_argument("--squash", action="store_true", help="Call super_squash_history after deleting")
    p_hf.set_defaults(func=_cmd_prune_hf)

    p_run = sub.add_parser(
        "run",
        help="Allocate (or attach) and execute a script with WS keepalive + recovery",
    )
    p_run.add_argument("--config", required=True)
    p_run.add_argument(
        "--entry",
        required=True,
        help="Local Python entrypoint script to run via `colab exec -f`",
    )
    p_run.add_argument("--session", default=None, help="Attach to an existing session instead of fishing")
    p_run.add_argument("--tier", default="H100,G4,A100-HM,A100", help="Accelerator tier if fishing")
    p_run.add_argument("--prefix", default="job", help="Session name prefix if fishing")
    p_run.add_argument(
        "--upload",
        action="append",
        default=[],
        help="Repeatable LOCAL::REMOTE (or LOCAL:/remote/path) file upload before exec",
    )
    p_run.add_argument("--remote-progress", default=None, help="Remote progress file for drop-recovery watch")
    p_run.add_argument("--local-progress", default=None, help="Local path to sync remote progress")
    p_run.add_argument("--ws-rotate-minutes", type=float, default=40.0)
    p_run.add_argument("--no-ws-keepalive", action="store_true")
    p_run.add_argument("--max-sessions", type=int, default=1)
    p_run.add_argument("--fish-interval", type=float, default=900.0)
    p_run.add_argument("--fish-max-attempts", type=int, default=48)
    p_run.add_argument("--min-cu-floor", type=float, default=12.0)
    p_run.add_argument(
        "--max-wall-hours",
        type=float,
        default=22.0,
        help="Recycle wall limit (0 = unlimited)",
    )
    p_run.add_argument("--keep-session", action="store_true", help="Do not call `colab stop` on exit")
    p_run.add_argument(
        "--stop-on-success",
        action="store_true",
        help="When attaching to an existing --session, stop it after clean exit (default: hold)",
    )
    p_run.add_argument(
        "--stop-on-failure",
        action="store_true",
        help="Also call `colab stop` when the remote script fails (default: hold live VM for inspection)",
    )
    p_run.set_defaults(func=_cmd_run)

    p_entry = sub.add_parser(
        "make-entry",
        help="Generate an IPython-safe 0-VRAM streaming entry wrapper for `colab exec -f`",
    )
    p_entry.add_argument(
        "--cmd",
        required=True,
        help="Remote command to run (e.g. 'python -u /content/worker.py')",
    )
    p_entry.add_argument(
        "--out",
        default=None,
        help="Output path for generated entry script (default: stdout)",
    )
    p_entry.add_argument(
        "--log-path",
        default="/content/job_stream.log",
        help="Remote log file to tee output into",
    )
    p_entry.add_argument(
        "--tail-lines",
        type=int,
        default=40,
        help="Lines printed to iopub on failure (default 40)",
    )
    p_entry.add_argument(
        "--banner",
        default="COLABUTILS_ENTRY",
        help="Marker prefix for launch/exit lines",
    )
    p_entry.set_defaults(func=_cmd_make_entry)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(line_buffering=True)
            except Exception:
                pass
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
