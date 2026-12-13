"""Idempotent OAuth refresh-token retry patcher for `google-colab-cli`.

Stock `colab_cli/auth.py` treats any transient TransportError/5xx during `creds.refresh(Request())`
as a fatal auth failure and drops to interactive OAuth login (wiping unattended overnight jobs
during brief Wi-Fi blips or sleep/wake). This module patches `colab_cli/auth.py` cleanly with a
5-attempt exponential backoff (2, 5, 10, 20, 30s) while preserving the keyring refresh token,
and can be re-applied cleanly after any `colab update`.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from colabutils.ws_keepalive import find_colab_cli_python

PATCH_MARKER = "refresh token preserved in keyring"

_TARGET_SNIPPET = """        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except RefreshError:
                creds = None"""

_REPLACEMENT_SNIPPET = """        if creds and creds.expired and creds.refresh_token:
            refresh_backoffs = (2, 5, 10, 20, 30)
            for attempt in range(len(refresh_backoffs) + 1):
                try:
                    creds.refresh(Request())
                    break
                except RefreshError as e:
                    msg = str(e).lower()
                    if any(k in msg for k in ("invalid_grant", "invalid_client", "unauthorized_client")):
                        logger.warning(f"OAuth refresh token rejected ({e}); re-authorization required.")
                        creds = None
                        break
                    if attempt < len(refresh_backoffs):
                        wait = refresh_backoffs[attempt]
                        logger.warning(f"Transient OAuth refresh error ({e}); retrying in {wait}s...")
                        time.sleep(wait)
                    else:
                        raise RuntimeError(
                            "Transient OAuth token refresh failure after retries "
                            f"(refresh token preserved in keyring): {e}"
                        ) from e
                except (TransportError, OSError, TimeoutError, Exception) as e:
                    if attempt < len(refresh_backoffs):
                        wait = refresh_backoffs[attempt]
                        logger.warning(f"Network error refreshing OAuth token ({e}); retrying in {wait}s...")
                        time.sleep(wait)
                    else:
                        raise RuntimeError(
                            "Network failure refreshing OAuth token after retries "
                            f"(refresh token preserved in keyring): {e}"
                        ) from e"""


def locate_colab_auth_py() -> Path | None:
    """Locate installed `colab_cli/auth.py` across current or uv/pipx environments."""
    try:
        import colab_cli.auth as _auth

        return Path(_auth.__file__).resolve()
    except ImportError:
        pass

    py = find_colab_cli_python()
    if py is None:
        return None
    base = py.parent.parent
    for cand in (
        base / "Lib" / "site-packages" / "colab_cli" / "auth.py",
        *base.glob("lib/python*/site-packages/colab_cli/auth.py"),
    ):
        if cand.is_file():
            return cand.resolve()
    return None


def is_auth_patched(auth_path: Path) -> bool:
    text = auth_path.read_text(encoding="utf-8")
    return PATCH_MARKER in text


def patch_auth_file(auth_path: Path, *, dry_run: bool = False) -> str:
    """Apply the OAuth refresh-token retry patch idempotently to ``auth_path``.

    Returns one of ``"already_patched"``, ``"patched"``, ``"would_patch"``, or raises ``RuntimeError``.
    """
    text = auth_path.read_text(encoding="utf-8")
    if PATCH_MARKER in text:
        return "already_patched"

    if _TARGET_SNIPPET not in text:
        raise RuntimeError(
            f"Expected stock refresh block not found in {auth_path}; upstream colab_cli may have changed."
        )

    new_text = text
    # Ensure `import time` and `TransportError` are imported
    if "\nimport time\n" not in new_text:
        new_text = new_text.replace("import os\n", "import os\nimport time\n", 1)
    if "TransportError" not in new_text:
        new_text = new_text.replace(
            "from google.auth.exceptions import RefreshError",
            "from google.auth.exceptions import RefreshError, TransportError",
            1,
        )
    new_text = new_text.replace(_TARGET_SNIPPET, _REPLACEMENT_SNIPPET, 1)

    if dry_run:
        return "would_patch"

    backup = auth_path.with_suffix(".py.bak")
    if not backup.exists():
        shutil.copy2(auth_path, backup)
    auth_path.write_text(new_text, encoding="utf-8")
    return "patched"


if __name__ == "__main__":
    p = locate_colab_auth_py()
    if p is None:
        print("colab_cli/auth.py not found", file=sys.stderr)
        raise SystemExit(1)
    print(f"{p}: {patch_auth_file(p)}")
