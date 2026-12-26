"""ResourceGuard admission policy, pre-flight estimators, and VRAM ceiling controls."""
from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from domain_types import PreflightAction

from .models import (
    _UNSET,
    GuardPolicy,
    PreflightDecision,
    PreflightParams,
    ResourceSnapshot,
)
from .telemetry import (
    _discover_drm_gpu_device,
    _read_int_file,
    _resolve_package_hook,
    collect_resource_snapshot,
)

_logger = logging.getLogger("resource_guard")
_VALID_PREFLIGHT_ACTIONS: frozenset[str] = frozenset(PreflightAction)


def _resolve_preflight_params(
    params: PreflightParams | None,
    legacy_args: dict[str, Any],
) -> PreflightParams:
    """Validate and resolve `PreflightParams` vs. legacy keyword arguments."""
    provided = {k: v for k, v in legacy_args.items() if v is not _UNSET}
    if params is not None:
        if not isinstance(params, PreflightParams):
            raise TypeError(f"params must be a PreflightParams instance, got {type(params).__name__}")
        if provided:
            raise TypeError(
                f"Cannot specify both 'params' and legacy preflight argument(s): {', '.join(provided)}"
            )
        return params
    return PreflightParams(**provided)


def _estimate_model_file_gb(model_path: str | None) -> float:
    file_gb = 4.0
    if model_path:
        mp = Path(model_path)
        if mp.is_file():
            file_gb = mp.stat().st_size / (1024.0**3)
    return file_gb


def _check_cpu_preflight(
    action: str,
    resolved: PreflightParams,
    snap: ResourceSnapshot,
    policy: GuardPolicy,
) -> PreflightDecision:
    """Enforce System RAM limits only in CPU mode, bypassing GPU VRAM/GTT/busy gates."""
    if action == PreflightAction.LOAD_MODEL:
        file_gb = _estimate_model_file_gb(resolved.model_path)
        est_ram = max(2.5, file_gb * 1.35 + 2.0)
        if snap.ram_total_gb > 0 and (snap.ram_avail_gb - est_ram) < policy.min_ram_avail_gb:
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


def _estimate_load_model_preflight(
    resolved: PreflightParams,
    snap: ResourceSnapshot,
    policy: GuardPolicy,
) -> PreflightDecision:
    file_gb = _estimate_model_file_gb(resolved.model_path)
    # Native backend keeps weights on CPU RAM first and stages DiT/TE/VAE to GPU cleanly
    est_ram = max(2.5, file_gb * 1.35 + 2.0)
    # Active GPU working set: DiT checkpoint + activations (or offload chunk)
    est_vram = min(file_gb * 1.12 + 0.8, 11.0)
    if snap.ram_total_gb > 0 and (snap.ram_avail_gb - est_ram) < policy.min_ram_avail_gb:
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
        if not resolved.model_loaded and (snap.vram_free_gb - needed_vram) < policy.min_vram_free_gb:
            return PreflightDecision(
                False,
                "block",
                f"Blocked model load: only {snap.vram_free_gb:.1f} GB VRAM free (needs ~{needed_vram:.1f} GB + {policy.min_vram_free_gb:.1f} GB desktop reserve).",
                suggestion="Stop other GPU processes first to avoid an AMD driver freeze.",
                estimated_vram_gb=est_vram,
                estimated_ram_gb=est_ram,
                snapshot=snap,
            )
    return PreflightDecision(
        True, "ok", "Preflight OK", estimated_vram_gb=est_vram, estimated_ram_gb=est_ram, snapshot=snap
    )


def _estimate_image_gen_preflight(
    resolved: PreflightParams,
    snap: ResourceSnapshot,
    policy: GuardPolicy,
) -> PreflightDecision:
    batch = max(1, int(resolved.grid) * int(resolved.grid))
    mpix = (max(64, int(resolved.width)) * max(64, int(resolved.height))) / (1024.0 * 1024.0)
    # Activation + attention + VAE decode footprint for batch at (width, height)
    est_vram = 0.55 + batch * (0.42 + 1.15 * mpix)
    if not resolved.model_loaded:
        est_vram += 4.5
    if snap.vram_free_gb is not None and (snap.vram_free_gb - est_vram) < policy.min_vram_free_gb:
        return PreflightDecision(
            False,
            "block",
            f"Blocked image run ({resolved.grid}×{resolved.grid} @ {resolved.width}×{resolved.height}): needs ~{est_vram:.1f} GB additional VRAM, only {snap.vram_free_gb:.1f} GB free (reserve {policy.min_vram_free_gb:.1f} GB).",
            suggestion="Reduce Grid size (e.g. 1×1 or 2×2) or Resolution (512–768px) so it fits safely.",
            estimated_vram_gb=est_vram,
            snapshot=snap,
        )
    return PreflightDecision(True, "ok", "Preflight OK", estimated_vram_gb=est_vram, snapshot=snap)


def _estimate_video_gen_preflight(
    resolved: PreflightParams,
    snap: ResourceSnapshot,
    policy: GuardPolicy,
) -> PreflightDecision:
    frames = max(1, int(resolved.num_frames))
    tokens = compute_video_token_count(
        resolved.width, resolved.height, frames, spatial_stride=resolved.spatial_stride
    )
    max_toks = get_safe_video_token_limit(snap.vram_total_gb, default_16g=policy.max_safe_video_tokens_16g)
    if tokens > max_toks:
        return PreflightDecision(
            False,
            "block",
            f"Blocked video run ({frames}f @ {resolved.width}×{resolved.height} = {tokens:,} 3D tokens > safe limit {max_toks:,}).",
            suggestion="Use 832×480 (up to 49f for Wan 2.2), 1024×576, or lower frames to stay safely within 16 GB ROCm limits.",
            estimated_vram_gb=0.0,
            snapshot=snap,
        )
    mpix = (max(64, int(resolved.width)) * max(64, int(resolved.height))) / (1024.0 * 1024.0)
    # 5D DiT temporal attention (scales super-linearly with 3D tokens) + 3D Causal VAE decode
    tok_scale = (tokens / 6720.0) ** 1.35
    est_vram = 1.2 + 2.8 * tok_scale + 1.5 * mpix
    if resolved.use_liteca:
        # LiteCa K=2 compact cache (~0.18 GB total across pos/neg at 640x384x25f)
        est_vram += 0.18 * max(1.0, tokens / 6720.0)
    if not resolved.model_loaded:
        est_vram += 4.5
    if snap.vram_free_gb is not None and (snap.vram_free_gb - est_vram) < policy.min_vram_free_gb:
        return PreflightDecision(
            False,
            "block",
            f"Blocked video run ({frames}f @ {resolved.width}×{resolved.height}): needs ~{est_vram:.1f} GB VRAM, only {snap.vram_free_gb:.1f} GB free (reserve {policy.min_vram_free_gb:.1f} GB).",
            suggestion="Lower Frame count (e.g. 17 or 25) or Resolution (640×384) to stay safely inside VRAM.",
            estimated_vram_gb=est_vram,
            snapshot=snap,
        )
    return PreflightDecision(True, "ok", "Preflight OK", estimated_vram_gb=est_vram, snapshot=snap)


def _estimate_auxiliary_preflight(
    action: str,
    resolved: PreflightParams,
    snap: ResourceSnapshot,
    policy: GuardPolicy,
) -> PreflightDecision:
    est_vram = 0.8 if action != PreflightAction.RESOLVE_SNIPPETS else (0.7 + 0.35 * min(2, max(1, resolved.snippet_count)))
    if snap.vram_free_gb is not None and (snap.vram_free_gb - est_vram) < policy.min_vram_free_gb:
        return PreflightDecision(
            False,
            "block",
            f"Blocked {action.replace('_', ' ')}: only {snap.vram_free_gb:.1f} GB VRAM free (reserve {policy.min_vram_free_gb:.1f} GB).",
            suggestion="Wait for GPU memory to clear before running.",
            estimated_vram_gb=est_vram,
            snapshot=snap,
        )
    return PreflightDecision(True, "ok", "Preflight OK", estimated_vram_gb=est_vram, snapshot=snap)


class ResourceGuard:
    """
    Centralized resource monitor, pre-flight admission gate, and mid-run emergency watchdog.
    """

    def __init__(self, policy: GuardPolicy | None = None, execution_device: str = "auto") -> None:
        self.policy = policy or GuardPolicy()
        discover = _resolve_package_hook("_discover_drm_gpu_device", _discover_drm_gpu_device)
        self._gpu_dev, self._temp_file = discover()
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
        eff_device = (
            self._normalize_execution_device(execution_device)
            if execution_device is not None
            else self.execution_device
        )
        snap = collect_resource_snapshot(
            self.policy,
            eff_device,
            self._gpu_dev,
            self._temp_file,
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

    def _check_gpu_contention_gates(
        self,
        is_background: bool,
        snap: ResourceSnapshot,
    ) -> PreflightDecision | None:
        p = self.policy
        # Strict background gate (auto-resolve 3D snippets never fight another GPU workload!)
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

        # External GPU contention guard (another workstream is already hammering the GPU!)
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
        return None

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
        resolved = _resolve_preflight_params(
            params,
            {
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
            },
        )
        cpu_mode = self.is_cpu_mode(resolved.execution_device)
        if cpu_mode or resolved.execution_device is not None:
            snap = self.sample_now(execution_device="cpu" if cpu_mode else resolved.execution_device)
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

        if cpu_mode:
            return _check_cpu_preflight(action, resolved, snap, p)

        # 2-3) Background and external GPU contention gates
        contention_block = self._check_gpu_contention_gates(resolved.is_background, snap)
        if contention_block is not None:
            return contention_block

        # 4) Action-specific VRAM & RAM cost estimates
        estimators = {
            PreflightAction.LOAD_MODEL: _estimate_load_model_preflight,
            PreflightAction.IMAGE_GEN: _estimate_image_gen_preflight,
            PreflightAction.VIDEO_GEN: _estimate_video_gen_preflight,
        }
        estimator = estimators.get(action)
        if estimator is not None:
            return estimator(resolved, snap, p)
        if action in (PreflightAction.SCAN_3D, PreflightAction.RESOLVE_SNIPPETS, PreflightAction.REBUILD_LORA):
            return _estimate_auxiliary_preflight(action, resolved, snap, p)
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
            discover = _resolve_package_hook("_discover_drm_gpu_device", _discover_drm_gpu_device)
            gpu_dev, _ = discover()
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
