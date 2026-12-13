"""Tests for connectivity checks and `colab usage` parsing."""

from __future__ import annotations

from unittest import mock

import pytest

from colabutils.connectivity import check_online, wait_online
from colabutils.usage import ColabUsage, parse_usage, query_usage

SAMPLE_USAGE_OUTPUT = """
[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)
Current balance: 1950.94 compute units
Usage rate: 12.35/hr
Active assignments: 1
"""


def test_parse_usage_valid() -> None:
    u = parse_usage(SAMPLE_USAGE_OUTPUT)
    assert u.balance_cu == pytest.approx(1950.94)
    assert u.usage_rate_per_hr == pytest.approx(12.35)
    assert u.active_assignments == 1
    assert not u.below_floor(100.0)
    assert u.below_floor(2000.0)
    assert u.estimated_hours_remaining() == pytest.approx(1950.94 / 12.35)


def test_parse_usage_idle_runway_is_none() -> None:
    u = ColabUsage(balance_cu=500.0, usage_rate_per_hr=0.0, active_assignments=0)
    assert u.estimated_hours_remaining() is None


def test_parse_usage_malformed_raises() -> None:
    with pytest.raises(ValueError, match="Could not parse"):
        parse_usage("unexpected error output")


def test_query_usage_invokes_subprocess() -> None:
    fake_proc = mock.Mock(returncode=0, stdout=SAMPLE_USAGE_OUTPUT, stderr="")
    with mock.patch("colabutils.usage.subprocess.run", return_value=fake_proc) as m_run:
        u = query_usage(config_path="cfg.json", colab_bin="/usr/bin/colab")
    assert u.balance_cu == pytest.approx(1950.94)
    called_cmd = m_run.call_args.args[0]
    assert called_cmd == ["/usr/bin/colab", "--config", "cfg.json", "usage"]


def test_check_online_success_and_failure() -> None:
    cm = mock.MagicMock()
    cm.__enter__.return_value = None
    cm.__exit__.return_value = False
    fake_addr = [(1, 2, 3, "", ("1.2.3.4", 443))]
    with (
        mock.patch("colabutils.connectivity.socket.getaddrinfo", return_value=fake_addr),
        mock.patch("colabutils.connectivity.socket.create_connection", return_value=cm),
    ):
        assert check_online(("example.com",)) is True

    with mock.patch("colabutils.connectivity.socket.getaddrinfo", side_effect=OSError("offline")):
        assert check_online(("example.com",)) is False


def test_wait_online_settles_after_offline_recovery() -> None:
    states = iter([False, True])
    sleeps: list[float] = []
    with (
        mock.patch("colabutils.connectivity.check_online", side_effect=lambda *a, **kw: next(states)),
        mock.patch("colabutils.connectivity.time.sleep", side_effect=sleeps.append),
    ):
        ok = wait_online(poll_interval_s=7.0, reconnect_settle_s=15.0, log=lambda _: None)
    assert ok is True
    assert sleeps == [7.0, 15.0]
