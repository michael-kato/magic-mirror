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

import ctypes
import gc
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from domain_types import PreflightAction

_logger = logging.getLogger(__name__)
_VALID_PREFLIGHT_ACTIONS: frozenset[str] = frozenset(PreflightAction)


class MemorySafetyError(RuntimeError):
    """Raised when live System RAM, GPU VRAM, or AMD GTT spillover crosses safety limits."""


@dataclass
class GuardPolicy:
    """Configurable safety reserves (in GiB) to protect desktop compositor & Linux kernel."""

    enabled: bool = True
    # Pre-flight minimum free headroom required AFTER estimated job cost (or before starting)
    min_vram_free_gb: float = 2.5
    min_ram_avail_gb: float = 6.0
    # Strict background auto-resolve gate (defers if another workstream is active)
    bg_min_vram_free_gb: float = 3.5
    bg_max_gpu_busy_pct: int = 60
    # Contention warning/block when another process is hammering the GPU before a new heavy job
    max_other_gpu_busy_pct: int = 88
    # Emergency mid-run abort thresholds (sustained for `emergency_strikes` consecutive polls)
    emergency_vram_free_gb: float = 1.25
    emergency_ram_avail_gb: float = 4.0
    emergency_gtt_spill_gb: float = 3.0
    emergency_strikes: int = 2
    # PyTorch per-process VRAM ceiling fraction (raises clean Python OOM before starving compositor)
    process_vram_fraction: float = 0.75
    # Hard 3D video self-attention token cap on <=18 GB GPUs (prevents AMD ROCm GPU ring hangs)
    max_safe_video_tokens_16g: int = 9000


@dataclass
class ResourceSnapshot:
    timestamp: float
    vram_total_gb: float | None = None
    vram_used_gb: float | None = None
    vram_free_gb: float | None = None
    gtt_total_gb: float | None = None
    gtt_used_gb: float | None = None
    gpu_busy_pct: int | None = None
    gpu_temp_c: float | None = None
    ram_total_gb: float = 0.0
    ram_avail_gb: float = 0.0
    ram_used_gb: float = 0.0
    swap_total_gb: float = 0.0
    swap_used_gb: float = 0.0
    health: str = "ok"  # "ok" | "warn" | "critical"
    warnings: list[str] = field(default_factory=list)
    source: str = "sysfs"
    execution_device: str = "auto"

    def compact_label(self) -> str:
        if self.execution_device == "cpu":
            if self.ram_total_gb > 0:
                return f"CPU Mode  ·  RAM {self.ram_avail_gb:.1f}/{self.ram_total_gb:.0f}G free"
            return f"CPU Mode  ·  RAM {self.ram_avail_gb:.0f}G free"
        parts: list[str] = []
        if self.vram_used_gb is not None and self.vram_total_gb is not None:
            parts.append(f"VRAM {self.vram_used_gb:.1f}/{self.vram_total_gb:.0f}G")
        if self.gtt_used_gb is not None and self.gtt_used_gb >= 1.0:
            parts.append(f"GTT {self.gtt_used_gb:.1f}G")
        parts.append(f"RAM {self.ram_avail_gb:.0f}G free")
        if self.gpu_busy_pct is not None:
            parts.append(f"GPU {self.gpu_busy_pct}%")
        if self.gpu_temp_c is not None:
            parts.append(f"{int(round(self.gpu_temp_c))}°C")
        return "  ·  ".join(parts)


class _UnsetType:
    def __repr__(self) -> str:
        return "<UNSET>"


_UNSET: Any = _UnsetType()


@dataclass(frozen=True)
class PreflightParams:
    """Immutable parameter object for `ResourceGuard.check_preflight`."""

    model_path: str | None = None
    model_loaded: bool = False
    width: int = 512
    height: int = 512
    grid: int = 1
    num_frames: int = 1
    is_video: bool = False
    is_background: bool = False
    snippet_count: int = 1
    use_liteca: bool = False
    spatial_stride: int = 16
    execution_device: str | None = None


@dataclass
class PreflightDecision:
    allowed: bool
    severity: str  # "ok" | "warn" | "block"
    reason: str
    suggestion: str = ""
    estimated_vram_gb: float = 0.0
    estimated_ram_gb: float = 0.0
    snapshot: ResourceSnapshot | None = None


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


class ResourceGuard:
    """
    Centralized resource monitor, pre-flight admission gate, and mid-run emergency watchdog.
    """

    def __init__(self, policy: GuardPolicy | None = None, execution_device: str = "auto") -> None:
        self.policy = policy or GuardPolicy()
        self._gpu_dev, self._temp_file = _discover_drm_gpu_device()
        self._lock = threading.Lock()
        self._execution_device: str = self._normalize_execution_device(execution_device)
        self._latest: ResourceSnapshot = self.sample_now()
        self._strike_count: int = 0
        self._emergency_reason: str = ""
        self._job_active: bool = False
        self._abort_callbacks: list[Callable[[str, ResourceSnapshot], None]] = []
        self._snapshot_callbacks: list[Callable[[ResourceSnapshot], None]] = []
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def _normalize_execution_device(device: str | None) -> str:
        norm = str(device or "auto").strip().lower()
        return norm or "auto"

    @property
    def execution_device(self) -> str:
        with self._lock:
            return self._execution_device

    def is_cpu_mode(self, execution_device: str | None = None) -> bool:
        if execution_device is not None:
            return self._normalize_execution_device(execution_device) == "cpu"
        with self._lock:
            return self._execution_device == "cpu"

    def set_execution_device(self, device: str) -> None:
        with self._lock:
            self._execution_device = self._normalize_execution_device(device)
            self._strike_count = 0
            self._emergency_reason = ""
        self.sample_now()

    def set_job_active(self, active: bool) -> None:
        with self._lock:
            self._job_active = active
            if not active:
                self._strike_count = 0
                self._emergency_reason = ""

    def register_abort_callback(self, fn: Callable[[str, ResourceSnapshot], None]) -> None:
        self._abort_callbacks.append(fn)

    def register_snapshot_callback(self, fn: Callable[[ResourceSnapshot], None]) -> None:
        self._snapshot_callbacks.append(fn)

    def start_polling(self, interval_s: float = 0.75) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_ev.clear()

        def _loop() -> None:
            while not self._stop_ev.is_set():
                snap = self.sample_now()
                self._evaluate_watchdog(snap)
                for cb in list(self._snapshot_callbacks):
                    try:
                        cb(snap)
                    except Exception:
                        pass
                self._stop_ev.wait(interval_s)

        self._thread = threading.Thread(target=_loop, name="ResourceGuardPoll", daemon=True)
        self._thread.start()

    def stop_polling(self) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def latest(self) -> ResourceSnapshot:
        with self._lock:
            return self._latest

    def is_emergency(self) -> bool:
        with self._lock:
            return bool(self._emergency_reason)

    def emergency_reason(self) -> str:
        with self._lock:
            return self._emergency_reason

    def sample_now(self, execution_device: str | None = None) -> ResourceSnapshot:
        """Read current VRAM, GTT, GPU busy %, temp, and System RAM with zero GPU context overhead."""
        now = time.time()
        eff_device = (
            self._normalize_execution_device(execution_device)
            if execution_device is not None
            else self.execution_device
        )
        cpu_mode = eff_device == "cpu"
        mem = _read_proc_meminfo()
        ram_total = mem.get("MemTotal", 0.0)
        ram_avail = mem.get("MemAvailable", mem.get("MemFree", 0.0))
        ram_used = max(0.0, ram_total - ram_avail)
        swap_total = mem.get("SwapTotal", 0.0)
        swap_used = max(0.0, swap_total - mem.get("SwapFree", swap_total))

        vram_total: float | None = None
        vram_used: float | None = None
        vram_free: float | None = None
        gtt_total: float | None = None
        gtt_used: float | None = None
        gpu_busy: int | None = None
        gpu_temp: float | None = None
        source = "sysfs"

        if not cpu_mode and self._gpu_dev is not None:
            vt_b = _read_int_file(self._gpu_dev / "mem_info_vram_total")
            vu_b = _read_int_file(self._gpu_dev / "mem_info_vram_used")
            gt_b = _read_int_file(self._gpu_dev / "mem_info_gtt_total")
            gu_b = _read_int_file(self._gpu_dev / "mem_info_gtt_used")
            gb = _read_int_file(self._gpu_dev / "gpu_busy_percent")
            if vt_b is not None and vt_b > 0:
                vram_total = vt_b / (1024.0**3)
            if vu_b is not None:
                vram_used = vu_b / (1024.0**3)
            if vram_total is not None and vram_used is not None:
                vram_free = max(0.0, vram_total - vram_used)
            if gt_b is not None and gt_b > 0:
                gtt_total = gt_b / (1024.0**3)
            if gu_b is not None:
                gtt_used = gu_b / (1024.0**3)
            gpu_busy = gb
            if self._temp_file is not None:
                t_mc = _read_int_file(self._temp_file)
                if t_mc is not None:
                    gpu_temp = t_mc / 1000.0
        else:
            source = "win32" if sys.platform == "win32" else "proc"
            if not cpu_mode:
                t_total, t_used, t_free = _read_torch_vram_gb()
                if t_total is not None:
                    vram_total = t_total
                    vram_used = t_used
                    vram_free = t_free
                    source = f"{source}+torch"

        # Classify health state
        p = self.policy
        warnings: list[str] = []
        health = "ok"

        if not cpu_mode:
            if vram_free is not None:
                if vram_free < p.emergency_vram_free_gb:
                    health = "critical"
                    warnings.append(f"Critical VRAM: only {vram_free:.2f} GB free")
                elif vram_free < p.min_vram_free_gb:
                    health = "warn"
                    warnings.append(f"Low VRAM headroom: {vram_free:.2f} GB free")

            if gtt_used is not None and vram_free is not None:
                if gtt_used >= p.emergency_gtt_spill_gb and vram_free < (p.min_vram_free_gb + 0.5):
                    health = "critical"
                    warnings.append(f"Heavy GPU→RAM GTT spillover ({gtt_used:.1f} GB)")
                elif gtt_used >= 2.5 and vram_free < p.min_vram_free_gb:
                    if health == "ok":
                        health = "warn"
                    warnings.append(f"GTT spillover rising ({gtt_used:.1f} GB)")

        if ram_total > 0:
            if ram_avail < p.emergency_ram_avail_gb:
                health = "critical"
                warnings.append(f"Critical System RAM: only {ram_avail:.1f} GB available")
            elif ram_avail < p.min_ram_avail_gb:
                if health == "ok":
                    health = "warn"
                warnings.append(f"Low System RAM: {ram_avail:.1f} GB available")

        snap = ResourceSnapshot(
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
            execution_device=eff_device,
        )
        if execution_device is None:
            with self._lock:
                self._latest = snap
        return snap

    def _evaluate_watchdog(self, snap: ResourceSnapshot) -> None:
        if not self.policy.enabled:
            return
        should_abort = False
        reason = ""
        with self._lock:
            if not self._job_active:
                self._strike_count = 0
                return
            cpu_mode = self._execution_device == "cpu"
            if cpu_mode:
                ram_critical = (
                    snap.ram_total_gb > 0 and snap.ram_avail_gb < self.policy.emergency_ram_avail_gb
                )
                is_critical = ram_critical
                default_reason = (
                    f"Critical System RAM: only {snap.ram_avail_gb:.1f} GB available"
                    if ram_critical
                    else "Critical System RAM pressure"
                )
            else:
                is_critical = snap.health == "critical"
                default_reason = "; ".join(snap.warnings) or "Critical VRAM/RAM pressure"

            if is_critical:
                self._strike_count += 1
                if self._strike_count >= self.policy.emergency_strikes and not self._emergency_reason:
                    reason = default_reason
                    self._emergency_reason = reason
                    should_abort = True
            else:
                self._strike_count = max(0, self._strike_count - 1)

        if should_abort:
            for cb in list(self._abort_callbacks):
                try:
                    cb(reason, snap)
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Pre-Flight Admission Checks (call BEFORE launching any GPU job!)
    # ------------------------------------------------------------------

    def check_preflight(
        self,
        action: str,
        *,
        params: PreflightParams | None = None,
        model_path: str | None = _UNSET,
        model_loaded: bool = _UNSET,
        width: int = _UNSET,
        height: int = _UNSET,
        grid: int = _UNSET,
        num_frames: int = _UNSET,
        is_video: bool = _UNSET,
        is_background: bool = _UNSET,
        snippet_count: int = _UNSET,
        use_liteca: bool = _UNSET,
        spatial_stride: int = _UNSET,
        execution_device: str | None = _UNSET,
    ) -> PreflightDecision:
        """
        Estimate VRAM & System RAM needed for `action` and compare against live system headroom.
        Valid actions are defined by ``domain_types.PreflightAction``.
        """
        if action not in _VALID_PREFLIGHT_ACTIONS:
            _logger.warning(
                "Unrecognized preflight action %r; falling back to permissive PreflightDecision (valid: %s)",
                action,
                ", ".join(a.value for a in PreflightAction),
            )
        legacy_args = {
            "model_path": model_path,
            "model_loaded": model_loaded,
            "width": width,
            "height": height,
            "grid": grid,
            "num_frames": num_frames,
            "is_video": is_video,
            "is_background": is_background,
            "snippet_count": snippet_count,
            "use_liteca": use_liteca,
            "spatial_stride": spatial_stride,
            "execution_device": execution_device,
        }
        provided = {k: v for k, v in legacy_args.items() if v is not _UNSET}
        if params is not None:
            if not isinstance(params, PreflightParams):
                raise TypeError(f"params must be a PreflightParams instance, got {type(params).__name__}")
            if provided:
                raise TypeError(
                    f"Cannot specify both 'params' and legacy preflight argument(s): {', '.join(provided)}"
                )
            resolved = params
        else:
            resolved = PreflightParams(**provided)

        model_path = resolved.model_path
        model_loaded = resolved.model_loaded
        width = resolved.width
        height = resolved.height
        grid = resolved.grid
        num_frames = resolved.num_frames
        is_video = resolved.is_video
        is_background = resolved.is_background
        snippet_count = resolved.snippet_count
        use_liteca = resolved.use_liteca
        spatial_stride = resolved.spatial_stride
        execution_device = resolved.execution_device
        cpu_mode = self.is_cpu_mode(execution_device)
        if cpu_mode or execution_device is not None:
            snap = self.sample_now(execution_device="cpu" if cpu_mode else execution_device)
        else:
            snap = self.sample_now()
        p = self.policy
        if not p.enabled:
            return PreflightDecision(True, "ok", "Safety Guard disabled", snapshot=snap)

        # 1) Universal System RAM floor
        if snap.ram_total_gb > 0 and snap.ram_avail_gb < p.min_ram_avail_gb:
            return PreflightDecision(
                False,
                "block",
                f"Blocked: System RAM is too low ({snap.ram_avail_gb:.1f} GB available, safety floor {p.min_ram_avail_gb:.1f} GB).",
                suggestion="Close other memory-heavy apps or free RAM before running.",
                snapshot=snap,
            )

        # CPU mode enforces System RAM limits only and bypasses DRM sysfs VRAM, GTT, and GPU-busy gates
        if cpu_mode:
            if action == PreflightAction.LOAD_MODEL:
                file_gb = 4.0
                if model_path:
                    mp = Path(model_path)
                    if mp.is_file():
                        file_gb = mp.stat().st_size / (1024.0**3)
                est_ram = max(2.5, file_gb * 1.35 + 2.0)
                if snap.ram_total_gb > 0 and (snap.ram_avail_gb - est_ram) < p.min_ram_avail_gb:
                    return PreflightDecision(
                        False,
                        "block",
                        f"Blocked model load: needs ~{est_ram:.1f} GB RAM, only {snap.ram_avail_gb:.1f} GB available.",
                        suggestion="Free system RAM before loading this checkpoint.",
                        estimated_vram_gb=0.0,
                        estimated_ram_gb=est_ram,
                        snapshot=snap,
                    )
                return PreflightDecision(
                    True,
                    "ok",
                    "Preflight OK (CPU mode)",
                    estimated_vram_gb=0.0,
                    estimated_ram_gb=est_ram,
                    snapshot=snap,
                )
            return PreflightDecision(
                True,
                "ok",
                "Preflight OK (CPU mode)",
                estimated_vram_gb=0.0,
                estimated_ram_gb=0.0,
                snapshot=snap,
            )

        # 2) Strict background gate (auto-resolve 3D snippets never fight another GPU workload!)
        if is_background:
            if snap.gpu_busy_pct is not None and snap.gpu_busy_pct >= p.bg_max_gpu_busy_pct:
                return PreflightDecision(
                    False,
                    "block",
                    f"Paused background 3D previews: GPU is busy ({snap.gpu_busy_pct}%).",
                    suggestion="Background previews will resume once GPU usage drops.",
                    snapshot=snap,
                )
            if snap.vram_free_gb is not None and snap.vram_free_gb < p.bg_min_vram_free_gb:
                return PreflightDecision(
                    False,
                    "block",
                    f"Paused background 3D previews: only {snap.vram_free_gb:.1f} GB VRAM free (need {p.bg_min_vram_free_gb:.1f} GB).",
                    snapshot=snap,
                )

        # 3) External GPU contention guard (another workstream is already hammering the GPU!)
        if (
            not self._job_active
            and snap.gpu_busy_pct is not None
            and snap.gpu_busy_pct >= p.max_other_gpu_busy_pct
            and snap.vram_free_gb is not None
            and snap.vram_free_gb < (p.min_vram_free_gb + 2.0)
        ):
            return PreflightDecision(
                False,
                "block",
                f"Blocked: Another process is heavily using the GPU ({snap.gpu_busy_pct}% busy, {snap.vram_free_gb:.1f} GB VRAM free).",
                suggestion="Wait for the other GPU workload to finish to prevent an AMD ROCm ring hang.",
                snapshot=snap,
            )

        # 4) Action-specific VRAM & RAM cost estimates
        est_vram = 0.0
        est_ram = 0.0

        if action == PreflightAction.LOAD_MODEL:
            file_gb = 4.0
            if model_path:
                mp = Path(model_path)
                if mp.is_file():
                    file_gb = mp.stat().st_size / (1024.0**3)
            # Native backend keeps weights on CPU RAM first and stages DiT/TE/VAE to GPU cleanly
            est_ram = max(2.5, file_gb * 1.35 + 2.0)
            # Active GPU working set: DiT checkpoint + activations (or offload chunk)
            est_vram = min(file_gb * 1.12 + 0.8, 11.0)
            if snap.ram_total_gb > 0 and (snap.ram_avail_gb - est_ram) < p.min_ram_avail_gb:
                return PreflightDecision(
                    False,
                    "block",
                    f"Blocked model load: needs ~{est_ram:.1f} GB RAM, only {snap.ram_avail_gb:.1f} GB available.",
                    suggestion="Free system RAM before loading this checkpoint.",
                    estimated_vram_gb=est_vram,
                    estimated_ram_gb=est_ram,
                    snapshot=snap,
                )
            # If another process is already occupying a huge chunk of VRAM, block before load
            if snap.vram_free_gb is not None and snap.vram_total_gb is not None:
                needed_vram = min(est_vram, max(4.5, snap.vram_total_gb * 0.45))
                if not model_loaded and (snap.vram_free_gb - needed_vram) < p.min_vram_free_gb:
                    return PreflightDecision(
                        False,
                        "block",
                        f"Blocked model load: only {snap.vram_free_gb:.1f} GB VRAM free (needs ~{needed_vram:.1f} GB + {p.min_vram_free_gb:.1f} GB desktop reserve).",
                        suggestion="Stop other GPU processes first to avoid an AMD driver freeze.",
                        estimated_vram_gb=est_vram,
                        estimated_ram_gb=est_ram,
                        snapshot=snap,
                    )
            return PreflightDecision(True, "ok", "Preflight OK", estimated_vram_gb=est_vram, estimated_ram_gb=est_ram, snapshot=snap)

        if action == PreflightAction.IMAGE_GEN:
            batch = max(1, int(grid) * int(grid))
            mpix = (max(64, int(width)) * max(64, int(height))) / (1024.0 * 1024.0)
            # Activation + attention + VAE decode footprint for batch at (width, height)
            est_vram = 0.55 + batch * (0.42 + 1.15 * mpix)
            if not model_loaded:
                est_vram += 4.5
            if snap.vram_free_gb is not None and (snap.vram_free_gb - est_vram) < p.min_vram_free_gb:
                return PreflightDecision(
                    False,
                    "block",
                    f"Blocked image run ({grid}×{grid} @ {width}×{height}): needs ~{est_vram:.1f} GB additional VRAM, only {snap.vram_free_gb:.1f} GB free (reserve {p.min_vram_free_gb:.1f} GB).",
                    suggestion="Reduce Grid size (e.g. 1×1 or 2×2) or Resolution (512–768px) so it fits safely.",
                    estimated_vram_gb=est_vram,
                    snapshot=snap,
                )
            return PreflightDecision(True, "ok", "Preflight OK", estimated_vram_gb=est_vram, snapshot=snap)

        if action == PreflightAction.VIDEO_GEN:
            frames = max(1, int(num_frames))
            tokens = compute_video_token_count(width, height, frames, spatial_stride=spatial_stride)
            max_toks = get_safe_video_token_limit(snap.vram_total_gb, default_16g=p.max_safe_video_tokens_16g)
            if tokens > max_toks:
                return PreflightDecision(
                    False,
                    "block",
                    f"Blocked video run ({frames}f @ {width}×{height} = {tokens:,} 3D tokens > safe limit {max_toks:,}).",
                    suggestion="Use 832×480 (up to 49f for Wan 2.2), 1024×576, or lower frames to stay safely within 16 GB ROCm limits.",
                    estimated_vram_gb=est_vram,
                    snapshot=snap,
                )
            mpix = (max(64, int(width)) * max(64, int(height))) / (1024.0 * 1024.0)
            # 5D DiT temporal attention (scales super-linearly with 3D tokens) + 3D Causal VAE decode
            tok_scale = (tokens / 6720.0) ** 1.35
            est_vram = 1.2 + 2.8 * tok_scale + 1.5 * mpix
            if use_liteca:
                # LiteCa K=2 compact cache (~0.18 GB total across pos/neg at 640x384x25f)
                est_vram += 0.18 * max(1.0, tokens / 6720.0)
            if not model_loaded:
                est_vram += 4.5
            if snap.vram_free_gb is not None and (snap.vram_free_gb - est_vram) < p.min_vram_free_gb:
                return PreflightDecision(
                    False,
                    "block",
                    f"Blocked video run ({frames}f @ {width}×{height}): needs ~{est_vram:.1f} GB VRAM, only {snap.vram_free_gb:.1f} GB free (reserve {p.min_vram_free_gb:.1f} GB).",
                    suggestion="Lower Frame count (e.g. 17 or 25) or Resolution (640×384) to stay safely inside VRAM.",
                    estimated_vram_gb=est_vram,
                    snapshot=snap,
                )
            return PreflightDecision(True, "ok", "Preflight OK", estimated_vram_gb=est_vram, snapshot=snap)

        if action in (PreflightAction.SCAN_3D, PreflightAction.RESOLVE_SNIPPETS, PreflightAction.REBUILD_LORA):
            est_vram = 0.8 if action != PreflightAction.RESOLVE_SNIPPETS else (0.7 + 0.35 * min(2, max(1, snippet_count)))
            if snap.vram_free_gb is not None and (snap.vram_free_gb - est_vram) < p.min_vram_free_gb:
                return PreflightDecision(
                    False,
                    "block",
                    f"Blocked {action.replace('_', ' ')}: only {snap.vram_free_gb:.1f} GB VRAM free (reserve {p.min_vram_free_gb:.1f} GB).",
                    suggestion="Wait for GPU memory to clear before running.",
                    estimated_vram_gb=est_vram,
                    snapshot=snap,
                )
            return PreflightDecision(True, "ok", "Preflight OK", estimated_vram_gb=est_vram, snapshot=snap)

        return PreflightDecision(True, "ok", "Preflight OK", snapshot=snap)


def compute_video_token_count(width: int, height: int, num_frames: int, spatial_stride: int = 16) -> int:
    """Compute 3D video DiT patch token count S = t_lat * (H // stride) * (W // stride)."""
    stride = max(8, int(spatial_stride))
    min_dim = max(stride, (64 // stride) * stride)
    w = max(min_dim, (int(width) // stride) * stride)
    h = max(min_dim, (int(height) // stride) * stride)
    t_lat = max(1, 1 + (max(1, int(num_frames)) - 1) // 4)
    return t_lat * (h // stride) * (w // stride)


def get_safe_video_token_limit(vram_total_gb: float | None = None, default_16g: int = 9000) -> int:
    """
    Return the maximum safe 3D video token count to avoid AMD ROCm GPU ring hangs.
    Can be explicitly overridden via MAGIC_MIRROR_MAX_VIDEO_TOKENS.
    """
    env_override = os.environ.get("MAGIC_MIRROR_MAX_VIDEO_TOKENS", "").strip()
    if env_override.isdigit() and int(env_override) >= 1024:
        return int(env_override)
    if vram_total_gb is None:
        try:
            import torch

            if torch.cuda.is_available():
                _, total_b = torch.cuda.mem_get_info()
                vram_total_gb = total_b / (1024.0**3)
        except Exception:
            vram_total_gb = None
    if vram_total_gb is None or vram_total_gb <= 18.0:
        return int(default_16g)
    if vram_total_gb <= 26.0:
        return 14000
    return 24000


def apply_safe_vram_ceiling(fraction: float = 0.75, reserve_gb: float = 2.5) -> bool:
    """
    Ask PyTorch to cap per-process VRAM allocation well below physical VRAM so Python
    raises a clean OOM instead of starving the Linux desktop compositor or triggering
    AMD GTT spillover into System RAM.
    Dynamically accounts for VRAM already used by other desktop processes via sysfs.
    Safe no-op if CUDA/ROCm is unavailable.
    """
    try:
        import torch

        if torch.cuda.is_available() and hasattr(torch.cuda, "set_per_process_memory_fraction"):
            frac = max(0.35, min(0.85, float(fraction)))
            # Dynamically subtract desktop compositor VRAM from allowed fraction
            gpu_dev, _ = _discover_drm_gpu_device()
            if gpu_dev is not None:
                vt_b = _read_int_file(gpu_dev / "mem_info_vram_total")
                vu_b = _read_int_file(gpu_dev / "mem_info_vram_used")
                if vt_b is not None and vt_b > 0 and vu_b is not None:
                    total_gb = vt_b / (1024.0**3)
                    used_sys_gb = vu_b / (1024.0**3)
                    self_res_gb = torch.cuda.memory_reserved(0) / (1024.0**3)
                    other_gb = max(0.0, used_sys_gb - self_res_gb)
                    max_allowed_gb = max(2.0, total_gb - other_gb - max(1.0, float(reserve_gb)))
                    dyn_frac = max(0.35, min(frac, max_allowed_gb / total_gb))
                    frac = dyn_frac
            torch.cuda.set_per_process_memory_fraction(frac, 0)
            return True
    except Exception:
        pass
    return False


_OOM_ADJ_SET = False
_SHARED_GUARD: ResourceGuard | None = None


def get_shared_guard() -> ResourceGuard:
    global _SHARED_GUARD
    if _SHARED_GUARD is None:
        _SHARED_GUARD = ResourceGuard()
    return _SHARED_GUARD


def set_shared_guard(guard: ResourceGuard | None) -> ResourceGuard | None:
    global _SHARED_GUARD
    _SHARED_GUARD = guard
    return _SHARED_GUARD


def _get_shared_guard() -> ResourceGuard:
    return get_shared_guard()


def protect_host_from_oom(oom_score_adj: int = 500) -> bool:
    """
    Raise this Python process's Linux OOM score (+500) so if the system ever runs
    low on memory (especially on 0-swap machines), the kernel terminates only this
    process rather than freezing or killing the desktop compositor.
    """
    global _OOM_ADJ_SET
    if _OOM_ADJ_SET:
        return True
    try:
        p = Path("/proc/self/oom_score_adj")
        if p.is_file():
            val = max(0, min(1000, int(oom_score_adj)))
            cur = int(p.read_text(encoding="ascii").strip())
            if cur < val:
                p.write_text(str(val), encoding="ascii")
            _OOM_ADJ_SET = True
            return True
    except Exception:
        pass
    return False


def emergency_release_memory(
    cpu_mode: bool | None = None,
    *,
    execution_device: str | None = None,
) -> None:
    """Best-effort immediate release of Python & GPU caching allocator memory."""
    try:
        gc.collect()
    except Exception:
        pass
    if cpu_mode is not None:
        is_cpu = bool(cpu_mode)
    elif execution_device is not None:
        is_cpu = ResourceGuard._normalize_execution_device(execution_device) == "cpu"
    else:
        shared = _SHARED_GUARD
        is_cpu = shared.is_cpu_mode() if shared is not None else False
    if is_cpu:
        return
    try:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is None:
            return
        is_init = getattr(cuda_mod, "is_initialized", None)
        if callable(is_init) and not is_init():
            return
        if cuda_mod.is_available():
            cuda_mod.empty_cache()
    except Exception:
        pass


def assert_memory_safe(
    context: str = "",
    *,
    min_ram_avail_gb: float | None = None,
    min_vram_free_gb: float | None = None,
    max_gtt_used_gb: float | None = None,
    check_gpu: bool = True,
    guard: ResourceGuard | None = None,
) -> ResourceSnapshot:
    """
    Fast (<0.3 ms) synchronous RAM / VRAM / GTT safety check via /proc/meminfo & sysfs.
    Never initializes ROCm/CUDA. Raises MemorySafetyError immediately before OOM/freeze.
    """
    g = guard if guard is not None else get_shared_guard()
    if not g.policy.enabled:
        return g.sample_now()

    snap = g.sample_now()
    p = g.policy
    ctx = f" [{context}]" if context else ""

    # On 0-swap Linux machines, require a stricter System RAM floor so the kernel never locks up
    no_swap = snap.swap_total_gb < 0.5
    ram_floor = float(min_ram_avail_gb if min_ram_avail_gb is not None else p.emergency_ram_avail_gb)
    if no_swap:
        ram_floor = max(ram_floor, 4.0)

    if snap.ram_total_gb > 0 and snap.ram_avail_gb < ram_floor:
        emergency_release_memory(execution_device=g.execution_device)
        raise MemorySafetyError(
            f"OOM safeguard aborted{ctx}: System RAM critically low "
            f"({snap.ram_avail_gb:.2f} GB available < {ram_floor:.1f} GB floor; swap={snap.swap_total_gb:.1f} GB)."
        )

    if check_gpu:
        vram_floor = float(min_vram_free_gb if min_vram_free_gb is not None else p.emergency_vram_free_gb)
        gtt_cap = float(max_gtt_used_gb if max_gtt_used_gb is not None else p.emergency_gtt_spill_gb)
        if snap.vram_free_gb is not None and snap.vram_free_gb < vram_floor:
            emergency_release_memory(execution_device=g.execution_device)
            raise MemorySafetyError(
                f"OOM safeguard aborted{ctx}: GPU VRAM critically low "
                f"({snap.vram_free_gb:.2f} GB free < {vram_floor:.2f} GB reserve; used={snap.vram_used_gb:.2f} GB)."
            )
        if snap.gtt_used_gb is not None and snap.gtt_used_gb >= gtt_cap:
            # GTT spillover >= cap means AMD ROCm is spilling VRAM into System RAM
            if snap.vram_free_gb is None or snap.vram_free_gb < (p.min_vram_free_gb + 0.5):
                emergency_release_memory(execution_device=g.execution_device)
                raise MemorySafetyError(
                    f"OOM safeguard aborted{ctx}: Heavy AMD GTT GPU→RAM spillover "
                    f"({snap.gtt_used_gb:.2f} GB >= {gtt_cap:.1f} GB cap, VRAM free={snap.vram_free_gb or 0.0:.2f} GB)."
                )
    return snap


def assert_ram_for_file(
    path: str | Path,
    context: str = PreflightAction.LOAD_MODEL,
    *,
    multiplier: float = 1.6,
    min_ram_avail_gb: float = 6.0,
) -> ResourceSnapshot:
    """Verify enough free System RAM exists BEFORE reading a multi-GB checkpoint file."""
    protect_host_from_oom()
    snap = assert_memory_safe(context, min_ram_avail_gb=min_ram_avail_gb, check_gpu=False)
    try:
        p = Path(path)
        if p.is_file() and snap.ram_total_gb > 0:
            file_gb = p.stat().st_size / (1024.0**3)
            needed_gb = file_gb * max(1.0, float(multiplier))
            if (snap.ram_avail_gb - needed_gb) < min_ram_avail_gb:
                raise MemorySafetyError(
                    f"OOM safeguard blocked [{context}] ({p.name}, {file_gb:.1f} GB): "
                    f"needs ~{needed_gb:.1f} GB RAM + {min_ram_avail_gb:.1f} GB reserve, "
                    f"but only {snap.ram_avail_gb:.1f} GB RAM is available."
                )
    except MemorySafetyError:
        raise
    except Exception:
        pass
    return snap


class MemoryWatchdogContext:
    """
    Lightweight per-job RAM/VRAM/GTT watchdog context manager for both GUI and CLI/script runs.
    Polls /proc/meminfo & sysfs every `interval_s` and triggers `cancel_event` immediately
    if memory crosses critical thresholds mid-run.
    """

    def __init__(
        self,
        cancel_event: Any | None = None,
        *,
        context: str = "gpu_job",
        interval_s: float = 0.5,
        check_gpu: bool = True,
        vram_fraction: float | None = None,
        vram_reserve_gb: float | None = None,
        guard: ResourceGuard | None = None,
    ) -> None:
        self.cancel_event = cancel_event
        self.context = context
        self.interval_s = max(0.2, float(interval_s))
        self.check_gpu = bool(check_gpu)
        self._vram_fraction_override = float(vram_fraction) if vram_fraction is not None else None
        self._vram_reserve_gb_override = float(vram_reserve_gb) if vram_reserve_gb is not None else None
        self._guard = guard
        self.abort_reason: str = ""
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None

    def _resolve_guard(self) -> ResourceGuard:
        return self._guard if self._guard is not None else get_shared_guard()

    @property
    def guard(self) -> ResourceGuard:
        return self._resolve_guard()

    @property
    def vram_fraction(self) -> float:
        if self._vram_fraction_override is not None:
            return self._vram_fraction_override
        return float(self._resolve_guard().policy.process_vram_fraction)

    @property
    def vram_reserve_gb(self) -> float:
        if self._vram_reserve_gb_override is not None:
            return self._vram_reserve_gb_override
        return float(self._resolve_guard().policy.min_vram_free_gb)

    def check_or_raise(self, step_tag: str = "") -> ResourceSnapshot:
        g = self._resolve_guard()
        if not g.policy.enabled:
            return g.sample_now()
        if self.abort_reason:
            raise MemorySafetyError(self.abort_reason)
        lbl = f"{self.context}:{step_tag}" if step_tag else self.context
        return assert_memory_safe(lbl, check_gpu=self.check_gpu, guard=g)

    def __enter__(self) -> MemoryWatchdogContext:
        protect_host_from_oom()
        g = self._resolve_guard()
        if not g.policy.enabled:
            return self
        if self.check_gpu:
            apply_safe_vram_ceiling(self.vram_fraction, reserve_gb=self.vram_reserve_gb)
        assert_memory_safe(f"{self.context}:start", check_gpu=self.check_gpu, guard=g)
        self._stop_ev.clear()

        def _watch() -> None:
            strikes = 0
            while not self._stop_ev.is_set():
                g_now = self._resolve_guard()
                if not g_now.policy.enabled:
                    strikes = 0
                    self._stop_ev.wait(self.interval_s)
                    continue
                try:
                    assert_memory_safe(self.context, check_gpu=self.check_gpu, guard=g_now)
                    strikes = 0
                except MemorySafetyError as exc:
                    strikes += 1
                    needed_strikes = max(1, int(g_now.policy.emergency_strikes))
                    if strikes >= needed_strikes:
                        self.abort_reason = str(exc)
                        if self.cancel_event is not None and hasattr(self.cancel_event, "set"):
                            try:
                                self.cancel_event.set()
                            except Exception:
                                pass
                        return
                except Exception:
                    pass
                self._stop_ev.wait(self.interval_s)

        self._thread = threading.Thread(target=_watch, name=f"OOMWatch-{self.context}", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if exc_type is not None:
            emergency_release_memory(execution_device=self._resolve_guard().execution_device)
        return False


# ---------------------------------------------------------------------------
# Per-Process GPU VRAM Discovery & Safe Eviction (AMD KFD + DRM fdinfo + NVIDIA)
# ---------------------------------------------------------------------------

_PROTECTED_VRAM_PROCESS_NAMES: frozenset[str] = frozenset(
    {
        "xorg",
        "x",
        "xwayland",
        "kwin_wayland",
        "kwin_x11",
        "gnome-shell",
        "mutter",
        "sway",
        "hyprland",
        "weston",
        "wayfire",
        "river",
        "labwc",
        "niri",
        "i3",
        "bspwm",
        "openbox",
        "xfwm4",
        "marco",
        "cinnamon",
        "plasmashell",
        "ksmserver",
        "kded5",
        "kded6",
        "sddm",
        "sddm-greeter",
        "gdm",
        "gdm3",
        "lightdm",
        "systemd",
        "dbus-daemon",
        "dbus-broker",
        "pipewire",
        "wireplumber",
        "pulseaudio",
        "xdg-desktop-portal",
        "xdg-desktop-portal-kde",
        "xdg-desktop-portal-gtk",
        "xdg-desktop-portal-hyprland",
        "xdg-desktop-portal-wlr",
        "dwm.exe",
        "explorer.exe",
        "csrss.exe",
        "winlogon.exe",
        "wininit.exe",
        "smss.exe",
        "svchost.exe",
        "system",
    }
)


@dataclass
class VramProcess:
    """A process currently occupying discrete GPU VRAM."""

    pid: int
    name: str
    cmdline: str
    vram_bytes: int
    source: str
    uid: int | None = None
    is_self: bool = False
    is_protected: bool = False
    can_signal: bool = False
    reason: str = ""

    @property
    def vram_mb(self) -> float:
        return self.vram_bytes / (1024.0 * 1024.0)

    @property
    def vram_gb(self) -> float:
        return self.vram_bytes / float(1024**3)


@dataclass
class EvictResult:
    """Outcome of attempting to evict a single process from VRAM."""

    pid: int
    name: str
    vram_bytes: int
    status: str  # "exited" | "killed" | "still_running" | "skipped_self" | "skipped_protected" | "permission_denied" | "not_found" | "error"
    message: str


def _parse_drm_size_bytes(raw_val: str) -> int:
    """Parse fdinfo memory value like '123456 KiB', '512 MiB', '2 GiB', or '4096' into bytes."""
    parts = raw_val.strip().split()
    if not parts:
        return 0
    try:
        num = float(parts[0])
    except ValueError:
        return 0
    unit = parts[1].lower() if len(parts) >= 2 else "b"
    mult = {
        "b": 1,
        "kib": 1024,
        "kb": 1024,
        "k": 1024,
        "mib": 1024**2,
        "mb": 1024**2,
        "m": 1024**2,
        "gib": 1024**3,
        "gb": 1024**3,
        "g": 1024**3,
    }.get(unit, 1)
    return max(0, int(round(num * mult)))


def _read_proc_status_fields(pid_dir: Path) -> tuple[int | None, int | None]:
    """Read (real_uid, ppid) from /proc/<pid>/status."""
    uid: int | None = None
    ppid: int | None = None
    try:
        for line in (pid_dir / "status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("Uid:"):
                parts = line.split()
                if len(parts) >= 2:
                    uid = int(parts[1])
            elif line.startswith("PPid:"):
                parts = line.split()
                if len(parts) >= 2:
                    ppid = int(parts[1])
            if uid is not None and ppid is not None:
                break
    except Exception:
        pass
    return uid, ppid


def _ancestor_pids(start_pid: int | None = None, *, proc_root: Path = Path("/proc")) -> set[int]:
    """Collect ancestor PIDs of start_pid so we never mark our own parent shell/launcher as evictable."""
    cur = os.getpid() if start_pid is None else int(start_pid)
    ancestors: set[int] = set()
    seen: set[int] = {cur}
    for _ in range(64):
        _, ppid = _read_proc_status_fields(proc_root / str(cur))
        if ppid is None or ppid <= 0 or ppid in seen:
            break
        ancestors.add(ppid)
        seen.add(ppid)
        cur = ppid
    return ancestors


def _read_proc_identity(pid: int, *, proc_root: Path = Path("/proc")) -> tuple[str, str, int | None]:
    """Return (comm, cmdline, uid) for a Linux PID."""
    pid_dir = proc_root / str(pid)
    name = ""
    cmdline = ""
    try:
        name = (pid_dir / "comm").read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        pass
    try:
        raw_cmd = (pid_dir / "cmdline").read_bytes()
        if raw_cmd:
            cmdline = " ".join(
                part.decode("utf-8", errors="ignore") for part in raw_cmd.split(b"\x00") if part
            ).strip()
    except Exception:
        pass
    uid, _ = _read_proc_status_fields(pid_dir)
    if not name and cmdline:
        name = Path(cmdline.split()[0]).name
    if not name:
        name = f"pid-{pid}"
    return name, cmdline or name, uid


def _scan_kfd_vram_bytes(kfd_root: Path = Path("/sys/class/kfd/kfd/proc")) -> dict[int, int]:
    """Read per-process AMD ROCm KFD compute VRAM allocations directly from kernel sysfs."""
    out: dict[int, int] = {}
    if not kfd_root.is_dir():
        return out
    try:
        entries = list(kfd_root.iterdir())
    except OSError:
        return out
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        total = 0
        try:
            for vf in entry.glob("vram_*"):
                val = _read_int_file(vf)
                if val is not None and val > 0:
                    total += val
        except OSError:
            continue
        if total > 0:
            out[pid] = total
    return out


def _scan_drm_fdinfo_vram_bytes(proc_root: Path = Path("/proc")) -> dict[int, int]:
    """Read per-process DRM VRAM allocations from /proc/<pid>/fdinfo/* (deduped by drm-client-id)."""
    out: dict[int, int] = {}
    if not proc_root.is_dir():
        return out
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return out
    for pid_dir in entries:
        if not pid_dir.name.isdigit():
            continue
        fdinfo_dir = pid_dir / "fdinfo"
        try:
            fd_files = list(fdinfo_dir.iterdir())
        except OSError:
            continue
        client_vram: dict[str, int] = {}
        anon_idx = 0
        for fd_file in fd_files:
            try:
                text = fd_file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if "drm-memory-vram:" not in text:
                continue
            client_id = ""
            vram_b = 0
            for line in text.splitlines():
                if line.startswith("drm-client-id:"):
                    client_id = line.split(":", 1)[1].strip()
                elif line.startswith("drm-memory-vram:"):
                    vram_b = max(vram_b, _parse_drm_size_bytes(line.split(":", 1)[1]))
            if vram_b > 0:
                if not client_id:
                    anon_idx += 1
                    client_id = f"anon-{anon_idx}"
                client_vram[client_id] = max(client_vram.get(client_id, 0), vram_b)
        if client_vram:
            out[int(pid_dir.name)] = sum(client_vram.values())
    return out


def _scan_nvidia_smi_vram_bytes() -> dict[int, int]:
    """Optional NVIDIA fallback via nvidia-smi when present on PATH."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    out: dict[int, int] = {}
    try:
        proc = subprocess.run(
            [exe, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if proc.returncode != 0:
            return out
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                try:
                    mib = float(parts[1])
                except ValueError:
                    continue
                if mib > 0:
                    pid = int(parts[0])
                    out[pid] = out.get(pid, 0) + int(round(mib * 1024 * 1024))
    except Exception:
        pass
    return out


def list_vram_processes(
    min_mb: float = 1.0,
    *,
    proc_root: Path = Path("/proc"),
    kfd_root: Path = Path("/sys/class/kfd/kfd/proc"),
    include_nvidia: bool = True,
) -> list[VramProcess]:
    """
    List processes currently holding GPU VRAM, sorted largest-first.
    Combines AMD ROCm KFD sysfs, Linux DRM fdinfo, and optional nvidia-smi
    without initializing any GPU compute context.
    """
    kfd_map = _scan_kfd_vram_bytes(kfd_root=kfd_root)
    drm_map = _scan_drm_fdinfo_vram_bytes(proc_root=proc_root)
    nv_map = _scan_nvidia_smi_vram_bytes() if include_nvidia else {}

    all_pids = set(kfd_map) | set(drm_map) | set(nv_map)
    if not all_pids:
        return []

    my_pid = os.getpid()
    my_uid = os.getuid() if hasattr(os, "getuid") else None
    ancestors = _ancestor_pids(my_pid, proc_root=proc_root)
    min_bytes = max(0, int(float(min_mb) * 1024 * 1024))

    rows: list[VramProcess] = []
    for pid in all_pids:
        kfd_b = kfd_map.get(pid, 0)
        drm_b = drm_map.get(pid, 0)
        nv_b = nv_map.get(pid, 0)
        # Take max across KFD & DRM for the same PID to avoid double-counting ROCm processes
        vram_b = max(kfd_b, drm_b, nv_b)
        is_self = pid == my_pid
        if not is_self and vram_b < min_bytes:
            continue

        sources: list[str] = []
        if kfd_b > 0:
            sources.append("kfd")
        if drm_b > 0:
            sources.append("drm")
        if nv_b > 0:
            sources.append("nvidia")

        name, cmdline, uid = _read_proc_identity(pid, proc_root=proc_root)
        name_l = name.lower()
        is_ancestor = pid in ancestors
        is_protected = (
            pid <= 2
            or is_ancestor
            or name_l in _PROTECTED_VRAM_PROCESS_NAMES
            or name_l.startswith("kwin")
            or name_l.startswith("xdg-desktop-portal")
        )
        same_user = (my_uid is None) or (uid is None) or (uid == my_uid) or (my_uid == 0)

        if is_self:
            reason = "Magic Mirror (unload model instead)"
            can_signal = False
        elif is_ancestor:
            reason = "Protected (parent session)"
            can_signal = False
        elif is_protected:
            reason = "Protected (desktop/system)"
            can_signal = False
        elif not same_user:
            reason = f"Other user (uid {uid})"
            can_signal = False
        else:
            reason = "User GPU app"
            can_signal = True

        rows.append(
            VramProcess(
                pid=pid,
                name=name,
                cmdline=cmdline[:240],
                vram_bytes=vram_b,
                source="+".join(sources) or "gpu",
                uid=uid,
                is_self=is_self,
                is_protected=is_protected,
                can_signal=can_signal,
                reason=reason,
            )
        )

    rows.sort(key=lambda r: r.vram_bytes, reverse=True)
    return rows


def _pid_is_alive(pid: int) -> bool:
    if sys.platform == "win32":
        process_query_limited = 0x1000
        still_active = 259
        handle = ctypes.windll.kernel32.OpenProcess(process_query_limited, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong(0)
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            if not ok:
                return False
            return exit_code.value == still_active
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        # On Linux a zombie still responds to kill(0); check /proc/<pid>/stat state 'Z'
        stat_p = Path(f"/proc/{pid}/stat")
        if stat_p.is_file():
            txt = stat_p.read_text(encoding="utf-8", errors="ignore")
            rparen = txt.rfind(")")
            if rparen >= 0:
                rest = txt[rparen + 1 :].lstrip()
                if rest.startswith("Z"):
                    return False
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def evict_vram_processes(
    pids: Sequence[int],
    *,
    force: bool = False,
    wait_s: float = 2.0,
    allow_protected: bool = False,
    proc_root: Path = Path("/proc"),
) -> list[EvictResult]:
    """
    Safely terminate selected GPU processes to free VRAM:
      - Always refuses Magic Mirror itself (`os.getpid()`), PID <= 1, and ancestor PIDs.
      - Refuses protected desktop/compositor processes unless `allow_protected=True`.
      - Sends graceful `SIGTERM` to all eligible PIDs, waits collectively up to `wait_s`,
        and escalates to `SIGKILL` only when `force=True` and the process is still alive.
    """
    my_pid = os.getpid()
    ancestors = _ancestor_pids(my_pid, proc_root=proc_root)
    known = {p.pid: p for p in list_vram_processes(min_mb=0.0, proc_root=proc_root, include_nvidia=False)}

    results: dict[int, EvictResult] = {}
    signaled: list[tuple[int, str, int]] = []

    unique_pids = list(dict.fromkeys(int(p) for p in pids))
    for pid in unique_pids:
        info = known.get(pid)
        if info is not None:
            name, vram_b, is_prot = info.name, info.vram_bytes, info.is_protected
        else:
            name, _, _ = _read_proc_identity(pid, proc_root=proc_root)
            vram_b = 0
            name_l = name.lower()
            is_prot = (
                pid <= 2
                or pid in ancestors
                or name_l in _PROTECTED_VRAM_PROCESS_NAMES
                or name_l.startswith("kwin")
                or name_l.startswith("xdg-desktop-portal")
            )

        if pid == my_pid:
            results[pid] = EvictResult(pid, name, vram_b, "skipped_self", "Cannot evict Magic Mirror itself; use Unload Model.")
            continue
        if pid <= 1 or pid in ancestors:
            results[pid] = EvictResult(pid, name, vram_b, "skipped_protected", "Refused to terminate init or parent session process.")
            continue
        if is_prot and not allow_protected:
            results[pid] = EvictResult(pid, name, vram_b, "skipped_protected", f"Protected desktop/system process ({name}).")
            continue

        try:
            os.kill(pid, signal.SIGTERM)
            signaled.append((pid, name, vram_b))
        except ProcessLookupError:
            results[pid] = EvictResult(pid, name, vram_b, "not_found", "Process already exited.")
        except PermissionError:
            results[pid] = EvictResult(pid, name, vram_b, "permission_denied", "Permission denied (owned by another user).")
        except OSError as exc:
            results[pid] = EvictResult(pid, name, vram_b, "error", str(exc))

    # Wait collectively for graceful exit after SIGTERM
    deadline = time.monotonic() + max(0.0, float(wait_s))
    pending = list(signaled)
    while pending and time.monotonic() < deadline:
        still: list[tuple[int, str, int]] = []
        for pid, name, vram_b in pending:
            if not _pid_is_alive(pid):
                results[pid] = EvictResult(pid, name, vram_b, "exited", "Terminated cleanly (SIGTERM).")
            else:
                still.append((pid, name, vram_b))
        pending = still
        if pending:
            time.sleep(0.05)

    # Final check + optional SIGKILL escalation for stubborn GPU processes
    if pending:
        kill_pending: list[tuple[int, str, int]] = []
        for pid, name, vram_b in pending:
            if not _pid_is_alive(pid):
                results[pid] = EvictResult(pid, name, vram_b, "exited", "Terminated cleanly (SIGTERM).")
            elif force:
                try:
                    kill_sig = getattr(signal, "SIGKILL", signal.SIGTERM)
                    os.kill(pid, kill_sig)
                    kill_pending.append((pid, name, vram_b))
                except ProcessLookupError:
                    results[pid] = EvictResult(pid, name, vram_b, "exited", "Exited before SIGKILL.")
                except PermissionError:
                    results[pid] = EvictResult(pid, name, vram_b, "permission_denied", "Permission denied on SIGKILL.")
                except OSError as exc:
                    results[pid] = EvictResult(pid, name, vram_b, "error", str(exc))
            else:
                results[pid] = EvictResult(
                    pid,
                    name,
                    vram_b,
                    "still_running",
                    "Still running after SIGTERM — enable Force Kill (SIGKILL) to evict.",
                )

        if kill_pending:
            kill_deadline = time.monotonic() + 1.0
            while kill_pending and time.monotonic() < kill_deadline:
                still = []
                for pid, name, vram_b in kill_pending:
                    if not _pid_is_alive(pid):
                        results[pid] = EvictResult(pid, name, vram_b, "killed", "Force-evicted (SIGKILL).")
                    else:
                        still.append((pid, name, vram_b))
                kill_pending = still
                if kill_pending:
                    time.sleep(0.05)
            for pid, name, vram_b in kill_pending:
                if not _pid_is_alive(pid):
                    results[pid] = EvictResult(pid, name, vram_b, "killed", "Force-evicted (SIGKILL).")
                else:
                    results[pid] = EvictResult(pid, name, vram_b, "still_running", "Process stuck in uninterruptible sleep (D-state).")

    return [results[pid] for pid in unique_pids if pid in results]


def evict_vram_process(
    pid: int,
    *,
    force: bool = False,
    wait_s: float = 2.0,
    allow_protected: bool = False,
    proc_root: Path = Path("/proc"),
) -> EvictResult:
    """Safely evict a single process from VRAM by PID."""
    res = evict_vram_processes(
        [pid],
        force=force,
        wait_s=wait_s,
        allow_protected=allow_protected,
        proc_root=proc_root,
    )
    return res[0]
