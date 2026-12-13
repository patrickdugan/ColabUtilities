"""Tests for the idempotent colab_cli/auth.py OAuth retry patcher."""

from __future__ import annotations

from pathlib import Path

import pytest

from colabutils.auth_patch import PATCH_MARKER, is_auth_patched, patch_auth_file

STOCK_AUTH_PY = """import os
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request


class Auth:
    def refresh(self, creds):
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except RefreshError:
                creds = None
        return creds
"""


def test_patch_auth_file_is_idempotent_and_creates_backup(tmp_path: Path) -> None:
    auth_file = tmp_path / "auth.py"
    auth_file.write_text(STOCK_AUTH_PY, encoding="utf-8")

    assert not is_auth_patched(auth_file)
    assert patch_auth_file(auth_file, dry_run=True) == "would_patch"
    assert not is_auth_patched(auth_file)

    assert patch_auth_file(auth_file) == "patched"
    assert is_auth_patched(auth_file)
    patched_text = auth_file.read_text(encoding="utf-8")
    assert PATCH_MARKER in patched_text
    assert "import time\n" in patched_text
    assert "RefreshError, TransportError" in patched_text
    assert (tmp_path / "auth.py.bak").read_text(encoding="utf-8") == STOCK_AUTH_PY

    # Second run is a clean no-op
    assert patch_auth_file(auth_file) == "already_patched"


def test_patch_auth_file_raises_on_unrecognized_upstream(tmp_path: Path) -> None:
    auth_file = tmp_path / "auth.py"
    auth_file.write_text("# completely different upstream implementation\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Expected stock refresh block not found"):
        patch_auth_file(auth_file)
