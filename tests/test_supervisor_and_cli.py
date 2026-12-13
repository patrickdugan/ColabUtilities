"""Tests for supervisor drop recovery, UploadSpec parsing, passive watcher, and CLI."""

from __future__ import annotations

import io
from pathlib import Path
from unittest import mock

import pytest

from colabutils.cli import main
from colabutils.passive_watcher import watch_until_done
from colabutils.supervisor import UploadSpec, looks_like_ws_disconnect, run_resilient_session
from colabutils.usage import ColabUsage


def test_upload_spec_parses_windows_and_double_colon_paths() -> None:
    u1 = UploadSpec.parse(r"C:\tmp\script.py:/content/script.py")
    assert u1.local_path == Path(r"C:\tmp\script.py")
    assert u1.remote_path == "/content/script.py"

    u2 = UploadSpec.parse("worker.py::/content/worker.py")
    assert u2.local_path == Path("worker.py")
    assert u2.remote_path == "/content/worker.py"

    with pytest.raises(ValueError, match="Invalid upload spec"):
        UploadSpec.parse("missing_separator")


def test_looks_like_ws_disconnect() -> None:
    assert looks_like_ws_disconnect("RuntimeError: Connection was lost.")
    assert looks_like_ws_disconnect("websockets.exceptions.ConnectionClosedError: 1006")
    assert not looks_like_ws_disconnect("ValueError: NaN loss encountered")


def test_run_resilient_session_recovers_to_passive_watch_on_ws_drop(tmp_path: Path) -> None:
    entry = tmp_path / "entry.py"
    entry.write_text("print('hi')\n", encoding="utf-8")
    local_prog = tmp_path / "prog.json"

    fake_ws = mock.Mock(pid=9999)
    fake_exec = mock.Mock()
    fake_exec.stdout = io.StringIO("Starting training...\nRuntimeError: Connection was lost.\n")
    fake_exec.wait.return_value = 1

    with (
        mock.patch("colabutils.supervisor.wait_online", return_value=True),
        mock.patch("colabutils.supervisor.spawn_ws_keepalive_process", return_value=(fake_ws, None)),
        mock.patch("colabutils.supervisor.subprocess.Popen", return_value=fake_exec),
        mock.patch("colabutils.supervisor.watch_until_done", return_value="kernel_idle") as m_watch,
        mock.patch("colabutils.supervisor.stop_session", return_value=True) as m_stop,
    ):
        outcome = run_resilient_session(
            tmp_path / "cfg.json",
            "job-g4",
            entry,
            remote_progress_path="/content/PROGRESS.json",
            local_progress_path=local_prog,
            log=lambda _: None,
        )

    assert outcome.exec_returncode == 1
    assert outcome.fell_back_to_watch is True
    assert outcome.watch_reason == "kernel_idle"
    m_watch.assert_called_once()
    fake_ws.terminate.assert_called_once()
    m_stop.assert_called_once()


def test_watch_until_done_detects_kernel_idle_after_stale_polls(tmp_path: Path) -> None:
    local_p = tmp_path / "PROGRESS.json"
    local_p.write_text('{"step": 100}', encoding="utf-8")
    active_usage = ColabUsage(balance_cu=1000.0, usage_rate_per_hr=12.35, active_assignments=1)

    with (
        mock.patch("colabutils.passive_watcher.query_usage", return_value=active_usage),
        mock.patch("colabutils.passive_watcher.download_file_readonly", return_value=(True, "")),
        mock.patch("colabutils.passive_watcher.probe_kernel_idle", return_value=True) as m_probe,
        mock.patch("colabutils.passive_watcher.time.sleep", return_value=None),
    ):
        reason = watch_until_done(
            tmp_path / "cfg.json",
            "job-g4",
            "/content/PROGRESS.json",
            local_p,
            poll_interval_s=1.0,
            stale_polls_before_probe=2,
            log=lambda _: None,
        )
    assert reason == "kernel_idle"
    m_probe.assert_called_once()


def test_cli_usage_floor_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    low = ColabUsage(balance_cu=8.0, usage_rate_per_hr=0.0, active_assignments=0)
    with mock.patch("colabutils.cli.query_usage", return_value=low):
        rc = main(["usage", "--min-cu-floor", "20"])
    assert rc == 2
    out = capsys.readouterr()
    assert "8.00 CU" in out.out
    assert "below floor" in out.err


def test_cli_patch_auth_check_and_apply(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    auth_p = tmp_path / "auth.py"
    auth_p.write_text(
        "import os\nfrom google.auth.exceptions import RefreshError\n"
        "        if creds and creds.expired and creds.refresh_token:\n"
        "            try:\n"
        "                creds.refresh(Request())\n"
        "            except RefreshError:\n"
        "                creds = None\n",
        encoding="utf-8",
    )
    assert main(["patch-auth", "--path", str(auth_p), "--check"]) == 3
    assert main(["patch-auth", "--path", str(auth_p)]) == 0
    assert main(["patch-auth", "--path", str(auth_p), "--check"]) == 0
    captured = capsys.readouterr().out
    assert "patched" in captured
