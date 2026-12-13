"""Tests for multi-tier accelerator slot fishing."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from colabutils.fisher import (
    DEFAULT_GPU_TIER,
    AcceleratorSpec,
    fish_once,
    fish_until_allocated,
    parse_tier,
)
from colabutils.usage import ColabUsage


def test_parse_tier_aliases_and_cli_args() -> None:
    specs = parse_tier("H100, G4, A100-HM, A100, V5E1, cpu-hm")
    assert [s.cli_args() for s in specs] == [
        ["--gpu", "H100"],
        ["--gpu", "G4"],
        ["--gpu", "A100", "--high-mem"],
        ["--gpu", "A100"],
        ["--tpu", "V5E1"],
        ["--high-mem"],
    ]
    assert [s.slug() for s in specs] == ["h100", "g4", "a100hm", "a100", "v5e1", "cpu-hm"]


def test_parse_tier_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown accelerator alias"):
        parse_tier("H100,QUANTUM9000")


def test_fish_once_respects_priority_and_fast_fail_env(tmp_path: Path) -> None:
    cfg = tmp_path / "colab.json"
    cfg.write_text("{}", encoding="utf-8")
    usage = ColabUsage(balance_cu=1500.0, usage_rate_per_hr=0.0, active_assignments=0)

    responses = [
        mock.Mock(returncode=1, stdout="", stderr="ColabRequestError: Service Unavailable"),
        mock.Mock(returncode=0, stdout="Creating session...\nSession READY\n", stderr=""),
    ]
    with (
        mock.patch("colabutils.fisher.query_usage", return_value=usage),
        mock.patch("colabutils.fisher.subprocess.run", side_effect=responses) as m_run,
    ):
        res = fish_once(
            DEFAULT_GPU_TIER,
            config_path=cfg,
            session_prefix="train",
            assign_retries=0,
            colab_bin="colab",
            log=lambda _: None,
        )

    assert res is not None
    assert res.session_name == "train-g4"
    assert res.spec == AcceleratorSpec("gpu", "G4")
    assert m_run.call_count == 2
    assert m_run.call_args.kwargs["env"]["COLAB_CLI_ASSIGN_RETRIES"] == "0"


def test_fish_once_blocks_below_cu_floor(tmp_path: Path) -> None:
    cfg = tmp_path / "colab.json"
    cfg.write_text("{}", encoding="utf-8")
    low_usage = ColabUsage(balance_cu=5.0, usage_rate_per_hr=0.0, active_assignments=0)
    with mock.patch("colabutils.fisher.query_usage", return_value=low_usage):
        with pytest.raises(RuntimeError, match="below safety floor"):
            fish_once(DEFAULT_GPU_TIER, config_path=cfg, min_cu_floor=20.0, log=lambda _: None)


def test_fish_until_allocated_polls_across_waves(tmp_path: Path) -> None:
    cfg = tmp_path / "colab.json"
    cfg.write_text("{}", encoding="utf-8")
    fake_alloc = mock.Mock(session_name="job-a100")
    sleeps: list[float] = []

    with (
        mock.patch("colabutils.fisher.wait_online", return_value=True),
        mock.patch("colabutils.fisher.fish_once", side_effect=[None, fake_alloc]),
        mock.patch("colabutils.fisher.time.sleep", side_effect=sleeps.append),
    ):
        res = fish_until_allocated(
            DEFAULT_GPU_TIER,
            config_path=cfg,
            interval_s=300.0,
            max_attempts=3,
            log=lambda _: None,
        )
    assert res is fake_alloc
    assert sleeps == [300.0]
