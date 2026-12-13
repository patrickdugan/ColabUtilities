"""Fail-closed Hugging Face checkpoint completeness verifier & sparse milestone pruner.

Prevents two failure modes seen in multi-day Colab -> HF training runs:
1. Partial/truncated uploads when HF hits private storage quota mid-commit (only some parameter
   shards uploaded while `manifest.json` already landed).
2. Unbounded HF storage growth from keeping every intermediate ~8-12 GB checkpoint instead of
   sparse milestones (e.g. every ~500M tokens / every N shards) + latest resume point.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

DEFAULT_V2_REQUIRED_FILES: tuple[str, ...] = (
    "manifest.json",
    "state.pt",
    *(f"p{i:04d}.pt" for i in range(128)),
)


@dataclass(frozen=True)
class DiscoveredShard:
    shard_num: int
    step: int
    rel_dir: str


def find_complete_shards(
    repo_files: Iterable[str],
    *,
    run_prefix: str = "runs",
    required_files: Sequence[str] = DEFAULT_V2_REQUIRED_FILES,
) -> list[DiscoveredShard]:
    """Return sorted complete checkpoints under ``run_prefix`` containing ALL ``required_files``."""
    file_set = set(repo_files)
    prefix = run_prefix.rstrip("/")
    pat = re.compile(
        rf"^{re.escape(prefix)}/shard_(\d+)/((?:v2_step|group)_(\d+)_[0-9a-f]+)/manifest\.json$"
    )
    found: list[DiscoveredShard] = []
    for f in file_set:
        m = pat.match(f)
        if not m:
            continue
        shard_num = int(m.group(1))
        ckpt_name = m.group(2)
        step = int(m.group(3))
        rel_dir = f"{prefix}/shard_{shard_num:02d}/{ckpt_name}"
        if f"{rel_dir}/manifest.json" not in file_set:
            rel_dir = f.rsplit("/", 1)[0]
        if all(f"{rel_dir}/{req}" in file_set for req in required_files):
            found.append(DiscoveredShard(shard_num=shard_num, step=step, rel_dir=rel_dir))
    found.sort(key=lambda d: (d.shard_num, d.step, d.rel_dir))
    return found


def select_prune_candidates(
    repo_files: Iterable[str],
    *,
    run_prefix: str = "runs",
    milestone_shards: Iterable[int],
    keep_latest_count: int = 5,
    required_files: Sequence[str] = DEFAULT_V2_REQUIRED_FILES,
) -> tuple[list[str], list[str]]:
    """Compute ``(keep_dirs, prune_dirs)`` under ``run_prefix``.

    - Always preserves every complete shard in ``milestone_shards``.
    - Always preserves the ``keep_latest_count`` highest complete shards (default 5 = dense
      ~500M-token rolling safety frontier behind the curve).
    - Marks both non-milestone historical shards beyond the rolling window AND
      incomplete/truncated shard dirs for pruning.
    """
    file_set = set(repo_files)
    prefix = run_prefix.rstrip("/")
    milestones = set(milestone_shards)
    complete = find_complete_shards(file_set, run_prefix=prefix, required_files=required_files)
    keep_set = {d.rel_dir for d in complete if d.shard_num in milestones}
    if keep_latest_count > 0:
        for d in complete[-keep_latest_count:]:
            keep_set.add(d.rel_dir)

    # Identify all checkpoint directories (complete OR truncated) under run_prefix
    dir_pat = re.compile(rf"^({re.escape(prefix)}/shard_\d+/(?:v2_step|group)_\d+_[0-9a-f]+)/")
    all_dirs = sorted({m.group(1) for f in file_set if (m := dir_pat.match(f))})

    keep_dirs = sorted(d for d in all_dirs if d in keep_set)
    prune_dirs = sorted(d for d in all_dirs if d not in keep_set)
    return keep_dirs, prune_dirs


def prune_hf_checkpoints(
    repo_id: str,
    *,
    token: str,
    run_prefix: str = "runs",
    milestone_shards: Iterable[int],
    keep_latest_count: int = 5,
    squash_history: bool = False,
    dry_run: bool = True,
) -> dict[str, object]:
    """Delete non-milestone checkpoints from a private HF model repo (dry-run by default)."""
    from huggingface_hub import CommitOperationDelete, HfApi

    api = HfApi(token=token)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    if not info.private:
        raise ValueError(f"Refusing to mutate non-private HF repo: {repo_id}")

    repo_files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    keep_dirs, prune_dirs = select_prune_candidates(
        repo_files,
        run_prefix=run_prefix,
        milestone_shards=milestone_shards,
        keep_latest_count=keep_latest_count,
    )
    result: dict[str, object] = {
        "repo_id": repo_id,
        "dry_run": dry_run,
        "keep_dirs": keep_dirs,
        "prune_dirs": prune_dirs,
        "squashed": False,
    }
    if dry_run or not prune_dirs:
        return result

    ops = [CommitOperationDelete(path_in_repo=d + "/") for d in prune_dirs]
    commit = api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message=f"Sparse milestone retention: prune {len(prune_dirs)} non-milestone checkpoint dir(s)",
    )
    result["commit_oid"] = getattr(commit, "oid", "")

    if squash_history:
        api.super_squash_history(
            repo_id=repo_id,
            repo_type="model",
            commit_message="Reclaim HF storage after sparse milestone checkpoint prune",
        )
        result["squashed"] = True

    return result
