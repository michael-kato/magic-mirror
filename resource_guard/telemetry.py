"""Cross-platform hardware telemetry probes and snapshot health classification."""
from __future__ import annotations

import ctypes
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .models import GuardPolicy, ResourceSnapshot


def _resolve_package_hook(name: str, default: Any) -> Any:
    """Resolve a hook attribute dynamically through the `resource_guard` package facade."""
    pkg = sys.modules.get("resource_guard")
    return getattr(pkg, name, default) if pkg is not None else default


def _read_int_file(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="ascii").strip())
    except Exception:
        return None


def _discover_drm_gpu_device() -> tuple[Path | None, Path | None]:
    """
    Find the discrete GPU sysfs directory under /sys/class/drm/card*/device
    by picking the card with the largest mem_info_vram_total.
    Returns (device_dir, temp_file).
    """
    drm = Path("/sys/class/drm")
    if not drm.is_dir():
        return None, None
    best_dev: Path | None = None
    best_vram = -1
    for card in sorted(drm.glob("card[0-9]*")):
        dev = card / "device"
        vt_file = dev / "mem_info_vram_total"
        if not vt_file.is_file():
            continue
        vt = _read_int_file(vt_file)
        if vt is not None and vt > best_vram:
            best_vram = vt
            best_dev = dev
    if best_dev is None:
        return None, None

    temp_file: Path | None = None
    hwmon_dir = best_dev / "hwmon"
    if hwmon_dir.is_dir():
        for tf in sorted(hwmon_dir.glob("hwmon*/temp1_input")):
            if tf.is_file():
                temp_file = tf
                break
    return best_dev, temp_file


def _read_windows_meminfo() -> dict[str, float]:
    """Read system RAM and pagefile metrics on Windows via GlobalMemoryStatusEx."""
    out: dict[str, float] = {}
    if sys.platform != "win32":
        return out

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return out
        gib = float(1024**3)
        total_ram = status.ullTotalPhys / gib
        avail_ram = status.ullAvailPhys / gib
        out["MemTotal"] = total_ram
        out["MemAvailable"] = avail_ram
        out["MemFree"] = avail_ram
        page_total = max(0.0, (status.ullTotalPageFile / gib) - total_ram)
        page_avail = max(0.0, (status.ullAvailPageFile / gib) - avail_ram)
        out["SwapTotal"] = page_total
        out["SwapFree"] = min(page_total, page_avail)
    except Exception:
        pass
    return out


def _read_torch_vram_gb() -> tuple[float | None, float | None, float | None]:
    """Query GPU VRAM via PyTorch only if torch is already imported and CUDA/ROCm is initialized."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None, None, None
    try:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is None or not cuda_mod.is_available():
            return None, None, None
        if hasattr(cuda_mod, "is_initialized") and not cuda_mod.is_initialized():
            return None, None, None
        free_bytes, total_bytes = cuda_mod.mem_get_info()
        gib = float(1024**3)
        total_gb = total_bytes / gib
        free_gb = free_bytes / gib
        used_gb = max(0.0, total_gb - free_gb)
        return total_gb, used_gb, free_gb
    except Exception:
        return None, None, None


def _read_proc_meminfo() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    key = parts[0][:-1]
                    if key in ("MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree"):
                        # /proc/meminfo reports KiB -> convert to GiB
                        out[key] = int(parts[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    if not out and sys.platform == "win32":
        return _read_windows_meminfo()
    return out


def _read_drm_gpu_metrics(
    gpu_dev: Path,
    temp_file: Path | None,
) -> tuple[float | None, float | None, float | None, float | None, float | None, int | None, float | None]:
    """Read VRAM, GTT, busy percent, and temperature from Linux DRM sysfs."""
    gib = 1024.0**3
    vt_b = _read_int_file(gpu_dev / "mem_info_vram_total")
    vu_b = _read_int_file(gpu_dev / "mem_info_vram_used")
    gt_b = _read_int_file(gpu_dev / "mem_info_gtt_total")
    gu_b = _read_int_file(gpu_dev / "mem_info_gtt_used")
    gpu_busy = _read_int_file(gpu_dev / "gpu_busy_percent")

    vram_total = vt_b / gib if vt_b is not None and vt_b > 0 else None
    vram_used = vu_b / gib if vu_b is not None else None
    vram_free = max(0.0, vram_total - vram_used) if vram_total is not None and vram_used is not None else None
    gtt_total = gt_b / gib if gt_b is not None and gt_b > 0 else None
    gtt_used = gu_b / gib if gu_b is not None else None

    gpu_temp: float | None = None
    if temp_file is not None:
        t_mc = _read_int_file(temp_file)
        if t_mc is not None:
            gpu_temp = t_mc / 1000.0

    return vram_total, vram_used, vram_free, gtt_total, gtt_used, gpu_busy, gpu_temp


def _probe_gpu_metrics(
    cpu_mode: bool,
    gpu_dev: Path | None,
    temp_file: Path | None,
) -> tuple[float | None, float | None, float | None, float | None, float | None, int | None, float | None, str]:
    """Collect GPU metrics from DRM sysfs or fallback to already-initialized PyTorch CUDA/ROCm."""
    if not cpu_mode and gpu_dev is not None:
        vt, vu, vf, gt, gu, busy, temp = _read_drm_gpu_metrics(gpu_dev, temp_file)
        return vt, vu, vf, gt, gu, busy, temp, "sysfs"

    source = "win32" if sys.platform == "win32" else "proc"
    if not cpu_mode:
        t_total, t_used, t_free = _read_torch_vram_gb()
        if t_total is not None:
            return t_total, t_used, t_free, None, None, None, None, f"{source}+torch"
    return None, None, None, None, None, None, None, source


def _classify_gpu_health(
    vram_free: float | None,
    gtt_used: float | None,
    policy: GuardPolicy,
) -> tuple[str, list[str]]:
    """Classify VRAM and GTT spillover pressure against policy thresholds."""
    health = "ok"
    warnings: list[str] = []

    if vram_free is not None:
        if vram_free < policy.emergency_vram_free_gb:
            health = "critical"
            warnings.append(f"Critical VRAM: only {vram_free:.2f} GB free")
        elif vram_free < policy.min_vram_free_gb:
            health = "warn"
            warnings.append(f"Low VRAM headroom: {vram_free:.2f} GB free")

    if gtt_used is not None and vram_free is not None:
        if gtt_used >= policy.emergency_gtt_spill_gb and vram_free < (policy.min_vram_free_gb + 0.5):
            health = "critical"
            warnings.append(f"Heavy GPU→RAM GTT spillover ({gtt_used:.1f} GB)")
        elif gtt_used >= 2.5 and vram_free < policy.min_vram_free_gb:
            if health == "ok":
                health = "warn"
            warnings.append(f"GTT spillover rising ({gtt_used:.1f} GB)")

    return health, warnings


def classify_snapshot_health(
    *,
    cpu_mode: bool,
    vram_free: float | None,
    gtt_used: float | None,
    ram_total: float,
    ram_avail: float,
    policy: GuardPolicy,
) -> tuple[str, list[str]]:
    """Classify overall snapshot health ('ok' | 'warn' | 'critical') and warning messages."""
    if cpu_mode:
        health = "ok"
        warnings: list[str] = []
    else:
        health, warnings = _classify_gpu_health(vram_free, gtt_used, policy)

    if ram_total > 0:
        if ram_avail < policy.emergency_ram_avail_gb:
            health = "critical"
            warnings.append(f"Critical System RAM: only {ram_avail:.1f} GB available")
        elif ram_avail < policy.min_ram_avail_gb:
            if health == "ok":
                health = "warn"
            warnings.append(f"Low System RAM: {ram_avail:.1f} GB available")

    return health, warnings


def collect_resource_snapshot(
    policy: GuardPolicy,
    execution_device: str,
    gpu_dev: Path | None,
    temp_file: Path | None,
    *,
    read_proc_meminfo: Callable[[], dict[str, float]] | None = None,
) -> ResourceSnapshot:
    """Read current VRAM, GTT, GPU busy %, temp, and System RAM with zero GPU context overhead."""
    now = time.time()
    cpu_mode = execution_device == "cpu"
    mem_reader = read_proc_meminfo or _resolve_package_hook("_read_proc_meminfo", _read_proc_meminfo)
    mem = mem_reader()
    ram_total = mem.get("MemTotal", 0.0)
    ram_avail = mem.get("MemAvailable", mem.get("MemFree", 0.0))
    ram_used = max(0.0, ram_total - ram_avail)
    swap_total = mem.get("SwapTotal", 0.0)
    swap_used = max(0.0, swap_total - mem.get("SwapFree", swap_total))

    vram_total, vram_used, vram_free, gtt_total, gtt_used, gpu_busy, gpu_temp, source = _probe_gpu_metrics(
        cpu_mode, gpu_dev, temp_file
    )
    health, warnings = classify_snapshot_health(
        cpu_mode=cpu_mode,
        vram_free=vram_free,
        gtt_used=gtt_used,
        ram_total=ram_total,
        ram_avail=ram_avail,
        policy=policy,
    )

    return ResourceSnapshot(
        timestamp=now,
        vram_total_gb=vram_total,
        vram_used_gb=vram_used,
        vram_free_gb=vram_free,
        gtt_total_gb=gtt_total,
        gtt_used_gb=gtt_used,
        gpu_busy_pct=gpu_busy,
        gpu_temp_c=gpu_temp,
        ram_total_gb=ram_total,
        ram_avail_gb=ram_avail,
        ram_used_gb=ram_used,
        swap_total_gb=swap_total,
        swap_used_gb=swap_used,
        health=health,
        warnings=warnings,
        source=source,
        execution_device=execution_device,
    )
