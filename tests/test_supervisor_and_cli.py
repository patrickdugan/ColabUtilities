"""Tests for supervisor drop recovery, UploadSpec parsing, passive watcher, and CLI."""

from __future__ import annotations

import io
from pathlib import Path
from unittest import mock

import pytest

from colabutils.cli import main
from colabutils.fisher import AcceleratorSpec, AllocationResult
from colabutils.passive_watcher import watch_until_done
from colabutils.remote_entry import render_streaming_entry
from colabutils.supervisor import (
    UploadSpec,
    detect_ipython_failure,
    looks_like_ws_disconnect,
    run_multi_session_loop,
    run_resilient_session,
)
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


def test_detect_ipython_failure_cases() -> None:
    assert (
        detect_ipython_failure(
            "DILOCO_EXIT_RC=1\nAn exception has occurred, use %tb to see the full traceback.\nSystemExit: 1\n"
        )
        == "SystemExit: 1"
    )
    assert (
        detect_ipython_failure(
            "An exception has occurred, use %tb to see the full traceback.\nSystemExit: 0\n"
        )
        is None
    )
    assert detect_ipython_failure("Traceback (most recent call last):\n  File 'a.py', line 1\n") is not None
    assert (
        detect_ipython_failure("-----\nRuntimeError: BF16 or free VRAM preflight failed\n")
        == "IPython RuntimeError"
    )
    assert detect_ipython_failure("step=384 loss=2.169065 dev_nll=2.169065\nALL_DONE\n") is None


def test_run_resilient_session_holds_session_on_ipython_swallowed_failure(tmp_path: Path) -> None:
    entry = tmp_path / "entry.py"
    entry.write_text("raise SystemExit(1)\n", encoding="utf-8")

    fake_ws = mock.Mock(pid=4321)
    fake_exec = mock.Mock()
    fake_exec.stdout = io.StringIO(
        "JOB_LAUNCH\nAn exception has occurred, use %tb to see the full traceback.\nSystemExit: 1\n"
    )
    # colab exec exits 0 even though IPython caught SystemExit: 1!
    fake_exec.wait.return_value = 0

    logs: list[str] = []
    with (
        mock.patch("colabutils.supervisor.wait_online", return_value=True),
        mock.patch("colabutils.supervisor.spawn_ws_keepalive_process", return_value=(fake_ws, None)),
        mock.patch("colabutils.supervisor.subprocess.Popen", return_value=fake_exec),
        mock.patch("colabutils.supervisor.stop_session", return_value=True) as m_stop,
    ):
        outcome = run_resilient_session(
            tmp_path / "cfg.json",
            "aleph-a100",
            entry,
            stop_on_exit=True,
            stop_on_failure=False,
            log=logs.append,
        )

    assert outcome.exec_returncode == 1
    assert outcome.failure_reason == "SystemExit: 1"
    assert outcome.succeeded is False
    assert outcome.stopped_session is False
    m_stop.assert_not_called()
    assert any("HOLDING live session 'aleph-a100'" in line for line in logs)


def test_run_resilient_session_stops_on_failure_only_when_explicitly_requested(tmp_path: Path) -> None:
    entry = tmp_path / "entry.py"
    entry.write_text("raise SystemExit(1)\n", encoding="utf-8")

    fake_ws = mock.Mock(pid=4321)
    fake_exec = mock.Mock()
    fake_exec.stdout = io.StringIO("Traceback (most recent call last):\nRuntimeError: boom\n")
    fake_exec.wait.return_value = 1

    with (
        mock.patch("colabutils.supervisor.wait_online", return_value=True),
        mock.patch("colabutils.supervisor.spawn_ws_keepalive_process", return_value=(fake_ws, None)),
        mock.patch("colabutils.supervisor.subprocess.Popen", return_value=fake_exec),
        mock.patch("colabutils.supervisor.stop_session", return_value=True) as m_stop,
    ):
        outcome = run_resilient_session(
            tmp_path / "cfg.json",
            "aleph-a100",
            entry,
            stop_on_exit=True,
            stop_on_failure=True,
            log=lambda _: None,
        )

    assert outcome.succeeded is False
    assert outcome.stopped_session is True
    m_stop.assert_called_once()


def test_cli_run_attached_session_holds_by_default_and_stops_only_with_flag(tmp_path: Path) -> None:
    entry = tmp_path / "entry.py"
    entry.write_text("print('ok')\n", encoding="utf-8")
    cfg = tmp_path / "cfg.json"

    fake_outcome = mock.Mock(succeeded=True, exec_returncode=0)
    with mock.patch("colabutils.cli.run_resilient_session", return_value=fake_outcome) as m_run:
        assert main(["run", "--config", str(cfg), "--session", "live-a100", "--entry", str(entry)]) == 0
        assert m_run.call_args.kwargs["stop_on_exit"] is False
        assert m_run.call_args.kwargs["stop_on_failure"] is False

    with mock.patch("colabutils.cli.run_resilient_session", return_value=fake_outcome) as m_run:
        assert (
            main(
                [
                    "run",
                    "--config",
                    str(cfg),
                    "--session",
                    "live-a100",
                    "--entry",
                    str(entry),
                    "--stop-on-success",
                ]
            )
            == 0
        )
        assert m_run.call_args.kwargs["stop_on_exit"] is True
        assert m_run.call_args.kwargs["stop_on_failure"] is False


def test_multi_session_loop_aborts_after_failed_session(tmp_path: Path) -> None:
    entry = tmp_path / "entry.py"
    entry.write_text("raise SystemExit(1)\n", encoding="utf-8")
    usage = ColabUsage(balance_cu=500.0, usage_rate_per_hr=0.0, active_assignments=0)
    spec = AcceleratorSpec("gpu", "A100")
    alloc = AllocationResult("job-s1-a100", spec, tmp_path / "cfg.json", "Session READY")
    failed = mock.Mock(succeeded=False, exec_returncode=1, failure_reason="SystemExit: 1")

    with (
        mock.patch("colabutils.supervisor.wait_online", return_value=True),
        mock.patch("colabutils.supervisor.query_usage", return_value=usage),
        mock.patch("colabutils.supervisor.fish_until_allocated", return_value=alloc) as m_fish,
        mock.patch("colabutils.supervisor.run_resilient_session", return_value=failed),
    ):
        outcomes = run_multi_session_loop(
            [spec],
            config_path=tmp_path / "cfg.json",
            entry_script=entry,
            max_sessions=3,
            log=lambda _: None,
        )

    assert len(outcomes) == 1
    assert m_fish.call_count == 1


def test_render_streaming_entry_captures_stderr_and_failure_tail(tmp_path: Path) -> None:
    import subprocess
    import sys

    worker = tmp_path / "fail_worker.py"
    worker.write_text(
        "import sys\n"
        "print('line_ok')\n"
        "print('RuntimeError: free VRAM preflight failed', file=sys.stderr)\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    log_p = tmp_path / "stream.log"
    entry_p = tmp_path / "entry.py"
    code = render_streaming_entry([sys.executable, "-u", str(worker)], log_path=str(log_p))
    compile(code, str(entry_p), "exec")
    entry_p.write_text(code, encoding="utf-8")

    proc = subprocess.run([sys.executable, str(entry_p)], capture_output=True, text=True)
    assert proc.returncode == 2
    assert "RuntimeError: free VRAM preflight failed" in proc.stdout
    assert "COLABUTILS_ENTRY_FAILURE_TAIL (rc=2)" in proc.stdout
    assert "COLABUTILS_ENTRY_EXIT_RC=2" in proc.stdout
    assert "RuntimeError: free VRAM preflight failed" in log_p.read_text(encoding="utf-8")

    cli_out = tmp_path / "cli_entry.py"
    assert main(["make-entry", "--cmd", "python -u /content/worker.py", "--out", str(cli_out)]) == 0
    assert cli_out.is_file()
    assert "subprocess.Popen" in cli_out.read_text(encoding="utf-8")
