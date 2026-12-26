"""Shared guard singleton, OOM protection helpers, and per-job memory watchdog."""
from __future__ import annotations

import gc
import sys
import threading
from pathlib import Path
from typing import Any, Literal

from .models import MemorySafetyError, ResourceSnapshot
from .policy import ResourceGuard, apply_safe_vram_ceiling
from .telemetry import _resolve_package_hook

_OOM_ADJ_SET = False
_SHARED_GUARD: ResourceGuard | None = None


def _sync_shared_guard(guard: ResourceGuard | None) -> None:
    global _SHARED_GUARD
    _SHARED_GUARD = guard
    pkg = sys.modules.get("resource_guard")
    if pkg is not None:
        pkg._SHARED_GUARD = guard  # type: ignore[attr-defined]


def get_shared_guard() -> ResourceGuard:
    pkg = sys.modules.get("resource_guard")
    current = getattr(pkg, "_SHARED_GUARD", _SHARED_GUARD) if pkg is not None else _SHARED_GUARD
    if current is None:
        current = ResourceGuard()
        _sync_shared_guard(current)
    return current


def set_shared_guard(guard: ResourceGuard | None) -> ResourceGuard | None:
    _sync_shared_guard(guard)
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


def _is_cpu_release_mode(cpu_mode: bool | None, execution_device: str | None) -> bool:
    if cpu_mode is not None:
        return bool(cpu_mode)
    if execution_device is not None:
        return ResourceGuard._normalize_execution_device(execution_device) == "cpu"
    pkg = sys.modules.get("resource_guard")
    shared = getattr(pkg, "_SHARED_GUARD", _SHARED_GUARD) if pkg is not None else _SHARED_GUARD
    return shared.is_cpu_mode() if shared is not None else False


def _release_torch_cuda_cache() -> None:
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
    if _is_cpu_release_mode(cpu_mode, execution_device):
        return
    try:
        _release_torch_cuda_cache()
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
    context: str = "load_model",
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

    def _trigger_cancel(self, reason: str) -> None:
        self.abort_reason = reason
        if self.cancel_event is not None and hasattr(self.cancel_event, "set"):
            try:
                self.cancel_event.set()
            except Exception:
                pass

    def _poll_once(self, strikes: int) -> tuple[int, bool]:
        g_now = self._resolve_guard()
        if not g_now.policy.enabled:
            return 0, False
        try:
            assert_memory_safe(self.context, check_gpu=self.check_gpu, guard=g_now)
            return 0, False
        except MemorySafetyError as exc:
            strikes += 1
            needed_strikes = max(1, int(g_now.policy.emergency_strikes))
            if strikes >= needed_strikes:
                self._trigger_cancel(str(exc))
                return strikes, True
            return strikes, False
        except Exception:
            return strikes, False

    def _watch_loop(self) -> None:
        strikes = 0
        while not self._stop_ev.is_set():
            strikes, should_stop = self._poll_once(strikes)
            if should_stop:
                return
            self._stop_ev.wait(self.interval_s)

    def __enter__(self) -> MemoryWatchdogContext:
        protect_host_from_oom()
        g = self._resolve_guard()
        if not g.policy.enabled:
            return self
        if self.check_gpu:
            apply_ceiling = _resolve_package_hook("apply_safe_vram_ceiling", apply_safe_vram_ceiling)
            apply_ceiling(self.vram_fraction, reserve_gb=self.vram_reserve_gb)
        assert_memory_safe(f"{self.context}:start", check_gpu=self.check_gpu, guard=g)
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._watch_loop, name=f"OOMWatch-{self.context}", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Literal[False]:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if exc_type is not None:
            emergency_release_memory(execution_device=self._resolve_guard().execution_device)
        return False
