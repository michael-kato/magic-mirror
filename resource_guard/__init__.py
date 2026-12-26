"""
System Resource Guard & Hang-Protection Watchdog for Magic Mirror.

Reads Linux kernel sysfs (/sys/class/drm/card*/device/*) and /proc/meminfo directly:
  - < 0.5 ms per poll
  - ZERO ROCm / HIP / CUDA context initialization (cannot trigger GPU ring hangs!)
  - Sees system-wide GPU VRAM, GTT spillover, GPU busy %, temperature, and System RAM
    across ALL processes on the machine.

Provides:
  1) Pre-flight admission checks before model load, image gen, video gen, 3D scan, or snippet batches.
  2) Constant background polling (~750 ms) for live UI health meters.
  3) Emergency Watchdog auto-abort when VRAM/RAM/GTT crosses critical thresholds mid-run.
"""
from __future__ import annotations

from .eviction import (
    _PROTECTED_VRAM_PROCESS_NAMES as _PROTECTED_VRAM_PROCESS_NAMES,
    _ancestor_pids as _ancestor_pids,
    _parse_drm_size_bytes as _parse_drm_size_bytes,
    _pid_is_alive as _pid_is_alive,
    _read_proc_identity as _read_proc_identity,
    _read_proc_status_fields as _read_proc_status_fields,
    _scan_drm_fdinfo_vram_bytes as _scan_drm_fdinfo_vram_bytes,
    _scan_kfd_vram_bytes as _scan_kfd_vram_bytes,
    _scan_nvidia_smi_vram_bytes as _scan_nvidia_smi_vram_bytes,
    evict_vram_process,
    evict_vram_processes,
    list_vram_processes,
)
from .models import (
    UNSET as UNSET,
    EvictResult,
    GuardPolicy,
    MemorySafetyError,
    PreflightDecision,
    PreflightParams,
    ResourceSnapshot,
    UnsetType as UnsetType,
    VramProcess,
)

_UNSET = UNSET
_UnsetType = UnsetType
from .policy import (
    ResourceGuard,
    apply_safe_vram_ceiling,
    compute_video_token_count,
    get_safe_video_token_limit,
)
from .telemetry import (
    _discover_drm_gpu_device as _discover_drm_gpu_device,
    _read_int_file as _read_int_file,
    _read_proc_meminfo as _read_proc_meminfo,
    _read_torch_vram_gb as _read_torch_vram_gb,
    _read_windows_meminfo as _read_windows_meminfo,
)
from .watchdog import (
    _OOM_ADJ_SET as _OOM_ADJ_SET,
    _SHARED_GUARD as _SHARED_GUARD,
    MemoryWatchdogContext,
    _get_shared_guard as _get_shared_guard,
    assert_memory_safe,
    assert_ram_for_file,
    emergency_release_memory,
    get_shared_guard,
    protect_host_from_oom,
    set_shared_guard,
)

__all__ = [
    "EvictResult",
    "GuardPolicy",
    "MemorySafetyError",
    "MemoryWatchdogContext",
    "PreflightDecision",
    "PreflightParams",
    "ResourceGuard",
    "ResourceSnapshot",
    "VramProcess",
    "apply_safe_vram_ceiling",
    "assert_memory_safe",
    "assert_ram_for_file",
    "compute_video_token_count",
    "emergency_release_memory",
    "evict_vram_process",
    "evict_vram_processes",
    "get_safe_video_token_limit",
    "get_shared_guard",
    "list_vram_processes",
    "protect_host_from_oom",
    "set_shared_guard",
]
