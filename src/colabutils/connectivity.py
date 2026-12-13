"""Network connectivity checks with post-reconnect stabilization before invoking colab-cli."""

from __future__ import annotations

import socket
import time
from typing import Callable, Sequence

DEFAULT_HOSTS: tuple[str, ...] = ("oauth2.googleapis.com", "colab.research.google.com")


def check_online(
    hosts: Sequence[str] = DEFAULT_HOSTS,
    *,
    port: int = 443,
    timeout_s: float = 5.0,
) -> bool:
    """Return True iff DNS resolves and TCP:443 connects to every host in ``hosts``."""
    for host in hosts:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            if not infos:
                return False
            with socket.create_connection((host, port), timeout=timeout_s):
                pass
        except OSError:
            return False
    return True


def wait_online(
    hosts: Sequence[str] = DEFAULT_HOSTS,
    *,
    port: int = 443,
    timeout_s: float = 5.0,
    poll_interval_s: float = 30.0,
    reconnect_settle_s: float = 15.0,
    max_wait_s: float | None = None,
    log: Callable[[str], None] = print,
) -> bool:
    """Block until DNS + TCP:443 connectivity is healthy; settle after an offline spell."""
    was_offline = False
    t0 = time.monotonic()
    while True:
        if check_online(hosts, port=port, timeout_s=timeout_s):
            if was_offline and reconnect_settle_s > 0:
                log(f"[net] Connectivity restored; settling {reconnect_settle_s:.0f}s before colab-cli...")
                time.sleep(reconnect_settle_s)
            return True
        was_offline = True
        if max_wait_s is not None and (time.monotonic() - t0) >= max_wait_s:
            return False
        log(f"[net] Offline/TCP unavailable; retrying in {poll_interval_s:.0f}s...")
        time.sleep(poll_interval_s)
