"""Tests for Jupyter WebSocket JWT rotation logic."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from colabutils.ws_keepalive import should_rotate_connection


def test_should_rotate_by_connection_age() -> None:
    now = datetime(2026, 12, 13, 4, 0, tzinfo=timezone.utc)
    far_exp = now + timedelta(hours=2)
    assert not should_rotate_connection(1200.0, rotate_after_s=2400.0, token_expires_at=far_exp, now_utc=now)
    assert should_rotate_connection(2400.0, rotate_after_s=2400.0, token_expires_at=far_exp, now_utc=now)


def test_should_rotate_near_jwt_expiry() -> None:
    now = datetime(2026, 12, 13, 4, 0, tzinfo=timezone.utc)
    near_exp = now + timedelta(seconds=300)
    assert should_rotate_connection(
        60.0,
        rotate_after_s=2400.0,
        token_expires_at=near_exp,
        expiry_margin_s=360.0,
        now_utc=now,
    )


def test_should_rotate_handles_naive_datetime_and_none() -> None:
    now = datetime(2026, 12, 13, 4, 0, tzinfo=timezone.utc)
    naive_near = datetime(2026, 12, 13, 4, 2)
    assert should_rotate_connection(
        10.0,
        rotate_after_s=2400.0,
        token_expires_at=naive_near,
        expiry_margin_s=360.0,
        now_utc=now,
    )
    assert not should_rotate_connection(10.0, rotate_after_s=2400.0, token_expires_at=None, now_utc=now)
