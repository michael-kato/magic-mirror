"""Shared data models, policy configuration, and exceptions for `resource_guard`."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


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
