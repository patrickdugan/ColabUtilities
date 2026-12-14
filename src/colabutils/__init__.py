"""ColabUtilities — resilient orchestration toolkit for long-running Google Colab sessions."""

from colabutils.auth_patch import is_auth_patched, locate_colab_auth_py, patch_auth_file
from colabutils.connectivity import check_online, wait_online
from colabutils.fisher import (
    DEFAULT_GPU_TIER,
    DEFAULT_TPU_TIER,
    AcceleratorSpec,
    AllocationResult,
    fish_once,
    fish_until_allocated,
    parse_tier,
)
from colabutils.hf_retention import (
    DEFAULT_V2_REQUIRED_FILES,
    DiscoveredShard,
    find_complete_shards,
    prune_hf_checkpoints,
    select_prune_candidates,
)
from colabutils.passive_watcher import download_file_readonly, probe_kernel_idle, watch_until_done
from colabutils.remote_entry import render_streaming_entry
from colabutils.supervisor import (
    SessionOutcome,
    UploadSpec,
    detect_ipython_failure,
    looks_like_ws_disconnect,
    run_multi_session_loop,
    run_resilient_session,
    stop_session,
    upload_file,
)
from colabutils.usage import ColabUsage, parse_usage, query_usage, resolve_colab_bin
from colabutils.ws_keepalive import (
    find_colab_cli_python,
    refresh_session_proxy_token,
    run_ws_keepalive,
    should_rotate_connection,
)

__all__ = [
    "AcceleratorSpec",
    "AllocationResult",
    "ColabUsage",
    "DEFAULT_GPU_TIER",
    "DEFAULT_TPU_TIER",
    "DEFAULT_V2_REQUIRED_FILES",
    "DiscoveredShard",
    "SessionOutcome",
    "UploadSpec",
    "check_online",
    "detect_ipython_failure",
    "download_file_readonly",
    "find_colab_cli_python",
    "find_complete_shards",
    "fish_once",
    "fish_until_allocated",
    "is_auth_patched",
    "locate_colab_auth_py",
    "looks_like_ws_disconnect",
    "parse_tier",
    "parse_usage",
    "patch_auth_file",
    "probe_kernel_idle",
    "prune_hf_checkpoints",
    "query_usage",
    "refresh_session_proxy_token",
    "render_streaming_entry",
    "resolve_colab_bin",
    "run_multi_session_loop",
    "run_resilient_session",
    "run_ws_keepalive",
    "select_prune_candidates",
    "should_rotate_connection",
    "stop_session",
    "upload_file",
    "wait_online",
    "watch_until_done",
]
__version__ = "0.1.0"
