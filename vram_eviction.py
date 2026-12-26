"""Compatibility re-export facade for per-process GPU VRAM discovery and safe eviction.

The canonical implementation lives in ``resource_guard.eviction`` and
``resource_guard.models`` so there is a single source of truth across both the
``resource_guard`` package and legacy ``vram_eviction`` imports.
"""
from __future__ import annotations

from resource_guard.eviction import (
    _PROTECTED_VRAM_PROCESS_NAMES,
    _ancestor_pids,
    _parse_drm_size_bytes,
    _pid_is_alive,
    _read_proc_identity,
    _read_proc_status_fields,
    _scan_drm_fdinfo_vram_bytes,
    _scan_kfd_vram_bytes,
    _scan_nvidia_smi_vram_bytes,
    evict_vram_process,
    evict_vram_processes,
    list_vram_processes,
)
from resource_guard.models import EvictResult, VramProcess
from resource_guard.telemetry import _read_int_file

__all__ = [
    "EvictResult",
    "VramProcess",
    "_PROTECTED_VRAM_PROCESS_NAMES",
    "_ancestor_pids",
    "_parse_drm_size_bytes",
    "_pid_is_alive",
    "_read_int_file",
    "_read_proc_identity",
    "_read_proc_status_fields",
    "_scan_drm_fdinfo_vram_bytes",
    "_scan_kfd_vram_bytes",
    "_scan_nvidia_smi_vram_bytes",
    "evict_vram_process",
    "evict_vram_processes",
    "list_vram_processes",
]
