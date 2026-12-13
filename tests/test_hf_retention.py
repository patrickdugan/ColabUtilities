"""Tests for fail-closed HF checkpoint completeness & sparse milestone pruning."""

from __future__ import annotations

from colabutils.hf_retention import (
    DEFAULT_V2_REQUIRED_FILES,
    find_complete_shards,
    select_prune_candidates,
)

PREFIX = "runs/demo_run"


def _make_complete_files(shard_num: int, step: int, tag: str = "abcd1234") -> list[str]:
    base = f"{PREFIX}/shard_{shard_num:02d}/v2_step_{step}_{tag}"
    return [f"{base}/{name}" for name in DEFAULT_V2_REQUIRED_FILES]


def test_find_complete_shards_rejects_truncated_uploads() -> None:
    files = []
    files.extend(_make_complete_files(42, 19336))
    files.extend(_make_complete_files(45, 20488))
    # Truncated shard_46 missing p0099..p0127 (mimics HF storage quota mid-upload failure)
    trunc_base = f"{PREFIX}/shard_46/v2_step_20872_deadbeef"
    files.append(f"{trunc_base}/manifest.json")
    files.append(f"{trunc_base}/state.pt")
    files.extend(f"{trunc_base}/p{i:04d}.pt" for i in range(99))

    complete = find_complete_shards(files, run_prefix=PREFIX)
    assert [(d.shard_num, d.step) for d in complete] == [(42, 19336), (45, 20488)]


def test_select_prune_candidates_keeps_milestones_and_latest_prunes_truncated() -> None:
    files = []
    for sh, st in [(41, 18952), (42, 19336), (43, 19720), (44, 20104), (45, 20488)]:
        files.extend(_make_complete_files(sh, st))
    # Add truncated shard_46
    files.append(f"{PREFIX}/shard_46/v2_step_20872_deadbeef/manifest.json")
    files.append(f"{PREFIX}/shard_46/v2_step_20872_deadbeef/state.pt")
    # Add unrelated files outside run_prefix that must be untouched
    files.append("runs/other_stage/group_10159_47197f52e40d/manifest.json")

    keep, prune = select_prune_candidates(
        files,
        run_prefix=PREFIX,
        milestone_shards=[42, 47],
        keep_latest_count=1,
    )
    assert keep == [
        f"{PREFIX}/shard_42/v2_step_19336_abcd1234",
        f"{PREFIX}/shard_45/v2_step_20488_abcd1234",
    ]
    assert prune == [
        f"{PREFIX}/shard_41/v2_step_18952_abcd1234",
        f"{PREFIX}/shard_43/v2_step_19720_abcd1234",
        f"{PREFIX}/shard_44/v2_step_20104_abcd1234",
        f"{PREFIX}/shard_46/v2_step_20872_deadbeef",
    ]
