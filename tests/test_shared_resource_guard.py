"""Tests for shared ResourceGuard propagation across UI dialog and native runtime."""
from __future__ import annotations

import os
import threading
import time
import types
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import resource_guard
from native_runtime import backend as backend_mod
from native_runtime import sampler as sampler_mod
from native_runtime import wan22_dit as wan22_mod
from resource_guard import (
    GuardPolicy,
    MemorySafetyError,
    MemoryWatchdogContext,
    ResourceGuard,
    ResourceSnapshot,
    assert_memory_safe,
    get_shared_guard,
    set_shared_guard,
)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


@pytest.fixture(autouse=True)
def _restore_shared_guard():
    prev = resource_guard._SHARED_GUARD
    try:
        yield
    finally:
        set_shared_guard(prev)


def _snap(
    *,
    vram_free_gb: float = 8.0,
    vram_total_gb: float = 16.0,
    ram_avail_gb: float = 24.0,
    ram_total_gb: float = 32.0,
    swap_total_gb: float = 8.0,
    gtt_used_gb: float = 0.0,
) -> ResourceSnapshot:
    return ResourceSnapshot(
        timestamp=time.time(),
        vram_total_gb=vram_total_gb,
        vram_used_gb=max(0.0, vram_total_gb - vram_free_gb),
        vram_free_gb=vram_free_gb,
        gtt_total_gb=16.0,
        gtt_used_gb=gtt_used_gb,
        gpu_busy_pct=10,
        ram_total_gb=ram_total_gb,
        ram_avail_gb=ram_avail_gb,
        ram_used_gb=max(0.0, ram_total_gb - ram_avail_gb),
        swap_total_gb=swap_total_gb,
        swap_used_gb=0.0,
    )


class _FakeCudaDevice:
    type = "cuda"


def test_shared_guard_registration_and_dialog_live_updates(qapp: QApplication) -> None:
    import magic_mirror
    from tabs.guard_dialog import SystemGuardDialog

    eng = MagicMock()
    eng.pipe = None
    eng.capabilities = {}
    eng.lora_dir = ""
    eng.get_status.return_value = {"loaded": False, "model_id": None, "capabilities": {}}
    eng.sculptor = MagicMock()
    eng.sculptor.rules = []
    eng.sculptor.head_scales = {}
    eng.sculptor.global_lora_scale = 1.0
    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            assert get_shared_guard() is win.guard

            dlg = SystemGuardDialog(eng, win.guard, parent=win)
            try:
                dlg.spin_min_vram.setValue(4.2)
                dlg.spin_emerg_vram.setValue(2.0)
                dlg.chk_guard_enabled.setChecked(False)
                qapp.processEvents()

                shared = get_shared_guard()
                assert shared is win.guard
                assert shared.policy.min_vram_free_gb == pytest.approx(4.2)
                assert shared.policy.emergency_vram_free_gb == pytest.approx(2.0)
                assert shared.policy.enabled is False
            finally:
                dlg.close()
        finally:
            win.close()


def test_memory_watchdog_context_uses_guard_policy_and_skips_when_disabled() -> None:
    guard = ResourceGuard(
        GuardPolicy(
            enabled=True,
            min_vram_free_gb=3.75,
            emergency_vram_free_gb=2.0,
            process_vram_fraction=0.68,
        )
    )
    guard.sample_now = lambda: _snap(vram_free_gb=6.0)  # type: ignore[method-assign]
    set_shared_guard(guard)

    # Enabled: derives vram_fraction and vram_reserve_gb from shared guard policy
    with patch.object(resource_guard, "apply_safe_vram_ceiling") as mock_ceiling:
        with MemoryWatchdogContext(cancel_event=threading.Event(), context="test_enabled", check_gpu=True) as wd:
            assert wd.guard is guard
            assert wd.vram_fraction == pytest.approx(0.68)
            assert wd.vram_reserve_gb == pytest.approx(3.75)
        mock_ceiling.assert_called_once_with(0.68, reserve_gb=3.75)

    # Tighter emergency_vram_free_gb triggers MemorySafetyError
    guard.sample_now = lambda: _snap(vram_free_gb=1.8)  # type: ignore[method-assign]
    with pytest.raises(MemorySafetyError):
        assert_memory_safe("tight_threshold", check_gpu=True)

    # Disabled: skips apply_safe_vram_ceiling, does not raise even under low VRAM, and does not spawn abort thread
    guard.policy.enabled = False
    cancel_ev = threading.Event()
    with patch.object(resource_guard, "apply_safe_vram_ceiling") as mock_ceiling:
        with MemoryWatchdogContext(cancel_event=cancel_ev, context="test_disabled", check_gpu=True) as wd:
            wd.check_or_raise("step_0")
            assert wd._thread is None
            assert not cancel_ev.is_set()
        mock_ceiling.assert_not_called()


def test_run_wan22_video_stream_respects_shared_guard_policy() -> None:
    guard = ResourceGuard(GuardPolicy(enabled=True, min_vram_free_gb=4.0, process_vram_fraction=0.65))
    # 5.0 GB free is not enough when video_gen est_vram > 1.0 and min_vram_free_gb=4.0
    guard.sample_now = lambda: _snap(vram_free_gb=5.0)  # type: ignore[method-assign]
    set_shared_guard(guard)

    class _DummyDit(wan22_mod.Wan22TI2VDiT):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)

    class _DummyFacade:
        def __init__(self) -> None:
            self.device = _FakeCudaDevice()
            self.dtype = torch.float32
            self.dit = _DummyDit()
            self.vae = SimpleNamespace(
                decode=lambda x: torch.zeros((1, 3, 5, 32, 32)),
                to=lambda *a, **kw: None,
            )
            self.latent_fmt = SimpleNamespace(process_out=lambda x: x)

        def encode_prompt_cached(self, _p: str) -> torch.Tensor:
            return torch.zeros((1, 4, 8))

        def _move_only(self, _which: str) -> None:
            pass

    req = SimpleNamespace(
        run_id="r1",
        steps=1,
        num_frames=5,
        guidance_scale=1.0,
        negative_prompt="",
        half_step_cfg=False,
        scheduler="euler",
        preview_mode="cpu_tiny",
    )

    # 1) Enabled guard blocks preflight based on updated min_vram_free_gb and applies policy ceiling
    with (
        patch.object(backend_mod, "protect_host_from_oom", return_value=True),
        patch.object(backend_mod, "apply_safe_vram_ceiling") as mock_ceiling,
    ):
        with pytest.raises(RuntimeError, match="Blocked video run"):
            backend_mod._run_wan22_video_stream(
                facade=_DummyFacade(),  # type: ignore[arg-type]
                caps={},
                req=req,
                prompts=["prompt"],
                labels=["p"],
                seeds=[1],
                width=256,
                height=256,
                input_pil=None,
                cancel_event=threading.Event(),
                emit=lambda _ev: None,
            )
        mock_ceiling.assert_called_once_with(0.65, reserve_gb=4.0)

    # 2) Disabling shared guard bypasses preflight block and skips apply_safe_vram_ceiling
    guard.policy.enabled = False
    captured_guard: list[Any] = []

    def _fake_sampler(**kwargs: Any) -> torch.Tensor:
        captured_guard.append(kwargs.get("guard"))
        return torch.zeros((1, 48, 2, 16, 16))

    facade = _DummyFacade()
    facade.device = torch.device("cpu")  # avoid CUDA tensor .to() in mock while testing CUDA preflight separately

    class _CudaFacade(_DummyFacade):
        def encode_prompt_cached(self, _p: str) -> Any:
            t = torch.zeros((1, 4, 8))
            return SimpleNamespace(repeat=lambda *a: SimpleNamespace(to=lambda **kw: t))

    with (
        patch.object(backend_mod, "protect_host_from_oom", return_value=True),
        patch.object(backend_mod, "apply_safe_vram_ceiling") as mock_ceiling,
        patch.object(backend_mod, "sample_wan22_video_streaming", side_effect=_fake_sampler),
        patch.object(backend_mod.torch.cuda, "empty_cache"),
        patch.object(backend_mod, "_vae_video_to_pils", return_value=[[None]]),
    ):
        cf = _CudaFacade()
        cf.dit.to = lambda *a, **kw: cf.dit  # type: ignore[assignment]
        cf.vae = SimpleNamespace(
            decode=lambda x: torch.zeros((1, 3, 5, 32, 32)),
            to=lambda *a, **kw: None,
        )
        # Keep tensor .to() safe on fake cuda device by returning CPU tensor
        cf.latent_fmt = SimpleNamespace(
            process_out=lambda x: SimpleNamespace(
                detach=lambda: SimpleNamespace(cpu=lambda: SimpleNamespace(to=lambda **kw: x))
            )
        )
        vids, done = backend_mod._run_wan22_video_stream(
            facade=cf,  # type: ignore[arg-type]
            caps={},
            req=req,
            prompts=["prompt"],
            labels=["p"],
            seeds=[1],
            width=256,
            height=256,
            input_pil=None,
            cancel_event=threading.Event(),
            emit=lambda _ev: None,
        )
        assert done == 1
        assert len(vids) == 1
        assert captured_guard == [guard]
        mock_ceiling.assert_not_called()


def test_sample_flow_streaming_honors_shared_guard_disable_and_threshold() -> None:
    guard = ResourceGuard(GuardPolicy(enabled=True, emergency_ram_avail_gb=30.0))
    guard.sample_now = lambda: _snap(ram_avail_gb=12.0)  # type: ignore[method-assign]
    set_shared_guard(guard)

    def _dummy_dit(x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
        return torch.zeros_like(x)

    # Enabled with high RAM floor -> aborts in MemoryWatchdogContext / assert_memory_safe
    with pytest.raises(MemorySafetyError):
        sampler_mod.sample_flow_streaming(
            dit=_dummy_dit,
            cond_pos=torch.zeros((1, 4, 8)),
            cond_neg=torch.zeros((1, 4, 8)),
            seeds=[42],
            width=64,
            height=64,
            steps=1,
            cfg=1.0,
            sampler_name="euler",
            half_step_cfg=False,
            preview_stage="all",
            step_delay_ms=0,
            device=torch.device("cpu"),
            dtype=torch.float32,
            cancel_event=threading.Event(),
            emit_preview=lambda *_a: None,
        )

    # Disabled -> completes without raising
    guard.policy.enabled = False
    out = sampler_mod.sample_flow_streaming(
        dit=_dummy_dit,
        cond_pos=torch.zeros((1, 4, 8)),
        cond_neg=torch.zeros((1, 4, 8)),
        seeds=[42],
        width=64,
        height=64,
        steps=1,
        cfg=1.0,
        sampler_name="euler",
        half_step_cfg=False,
        preview_stage="all",
        step_delay_ms=0,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=threading.Event(),
        emit_preview=lambda *_a: None,
    )
    assert out.shape == (1, 16, 1, 8, 8)


def test_sample_wan22_video_streaming_passes_cancel_event_and_aborts_on_watchdog() -> None:
    guard = ResourceGuard(GuardPolicy(enabled=True, emergency_ram_avail_gb=30.0, emergency_strikes=1))
    set_shared_guard(guard)

    call_count = 0

    def _sample_now_transition() -> ResourceSnapshot:
        nonlocal call_count
        call_count += 1
        # Allow __enter__ start check, then trigger critical RAM on background watchdog poll
        if call_count <= 1:
            return _snap(ram_avail_gb=32.0)
        return _snap(ram_avail_gb=1.0)

    guard.sample_now = _sample_now_transition  # type: ignore[method-assign]

    cancel_event = threading.Event()
    observed_ctx: dict[str, Any] = {}
    orig_wd = wan22_mod.MemoryWatchdogContext

    def _capturing_wd(*args: Any, **kwargs: Any) -> MemoryWatchdogContext:
        observed_ctx["args"] = args
        observed_ctx["kwargs"] = kwargs
        # Speed up watchdog poll interval for deterministic test timing
        kwargs["interval_s"] = 0.2
        return orig_wd(*args, **kwargs)

    def _slow_dit(x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # Wait until background watchdog sets cancel_event
        cancel_event.wait(timeout=2.0)
        return torch.zeros_like(x)

    with patch.object(wan22_mod, "MemoryWatchdogContext", side_effect=_capturing_wd):
        with pytest.raises(RuntimeError, match="OOM safeguard aborted"):
            wan22_mod.sample_wan22_video_streaming(
                dit=_slow_dit,  # type: ignore[arg-type]
                cond_pos=torch.zeros((1, 4, 8)),
                cond_neg=torch.zeros((1, 4, 8)),
                seeds=[7],
                width=256,
                height=256,
                num_frames=5,
                steps=3,
                cfg=1.0,
                half_step_cfg=False,
                device=torch.device("cpu"),
                dtype=torch.float32,
                cancel_event=cancel_event,
                emit_video_preview=lambda *_a: None,
                guard=guard,
            )

    assert observed_ctx["args"] == ()
    assert observed_ctx["kwargs"]["cancel_event"] is cancel_event
    assert observed_ctx["kwargs"]["context"] == "wan22_video_sampling"
    assert observed_ctx["kwargs"]["guard"] is guard
    assert cancel_event.is_set()


def test_sample_wan22_video_streaming_skips_watchdog_when_guard_disabled() -> None:
    guard = ResourceGuard(GuardPolicy(enabled=False, emergency_ram_avail_gb=999.0))
    guard.sample_now = lambda: _snap(ram_avail_gb=1.0, vram_free_gb=0.1)  # type: ignore[method-assign]
    set_shared_guard(guard)

    def _dummy_dit(x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)

    out = wan22_mod.sample_wan22_video_streaming(
        dit=_dummy_dit,  # type: ignore[arg-type]
        cond_pos=torch.zeros((1, 4, 8)),
        cond_neg=torch.zeros((1, 4, 8)),
        seeds=[7],
        width=256,
        height=256,
        num_frames=5,
        steps=1,
        cfg=1.0,
        half_step_cfg=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=threading.Event(),
        emit_video_preview=lambda *_a: None,
    )
    assert out.shape == (1, 48, 2, 16, 16)


def test_package_facade_monkeypatch_routing_and_isolation(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ast
    import subprocess
    import sys
    from pathlib import Path

    # 1) Monkeypatching resource_guard._discover_drm_gpu_device and _read_proc_meminfo routes into ResourceGuard
    fake_dev = tmp_path / "card0" / "device"
    fake_dev.mkdir(parents=True)
    gib = 1024**3
    (fake_dev / "mem_info_vram_total").write_text(str(16 * gib), encoding="ascii")
    (fake_dev / "mem_info_vram_used").write_text(str(4 * gib), encoding="ascii")
    (fake_dev / "mem_info_gtt_total").write_text(str(16 * gib), encoding="ascii")
    (fake_dev / "mem_info_gtt_used").write_text(str(0), encoding="ascii")
    (fake_dev / "gpu_busy_percent").write_text("15", encoding="ascii")

    discover_calls = 0
    meminfo_calls = 0

    def _fake_discover() -> tuple[Path, None]:
        nonlocal discover_calls
        discover_calls += 1
        return fake_dev, None

    def _fake_meminfo() -> dict[str, float]:
        nonlocal meminfo_calls
        meminfo_calls += 1
        return {"MemTotal": 64.0, "MemAvailable": 48.0, "SwapTotal": 8.0, "SwapFree": 8.0}

    monkeypatch.setattr(resource_guard, "_discover_drm_gpu_device", _fake_discover)
    monkeypatch.setattr(resource_guard, "_read_proc_meminfo", _fake_meminfo)

    guard = ResourceGuard(GuardPolicy(enabled=True, min_vram_free_gb=2.5, process_vram_fraction=0.72))
    snap = guard.sample_now()
    assert discover_calls == 1
    assert meminfo_calls >= 2
    assert snap.vram_total_gb == pytest.approx(16.0)
    assert snap.vram_free_gb == pytest.approx(12.0)
    assert snap.ram_avail_gb == pytest.approx(48.0)

    # 2) Monkeypatching resource_guard.apply_safe_vram_ceiling routes into MemoryWatchdogContext
    ceiling_calls: list[tuple[float, float]] = []

    def _fake_ceiling(fraction: float = 0.75, reserve_gb: float = 2.5) -> bool:
        ceiling_calls.append((fraction, reserve_gb))
        return True

    monkeypatch.setattr(resource_guard, "apply_safe_vram_ceiling", _fake_ceiling)
    set_shared_guard(guard)
    assert resource_guard._SHARED_GUARD is guard
    with MemoryWatchdogContext(cancel_event=threading.Event(), context="hook_test", check_gpu=True):
        pass
    assert ceiling_calls == [(0.72, 2.5)]

    # 3) resource_guard/eviction.py has no runtime import dependency from policy or watchdog
    eviction_path = Path(resource_guard.__file__).resolve().parent / "eviction.py"
    tree = ast.parse(eviction_path.read_text(encoding="utf-8"))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
    assert "policy" not in imported_modules
    assert "watchdog" not in imported_modules
    assert "resource_guard.policy" not in imported_modules
    assert "resource_guard.watchdog" not in imported_modules

    # 4) Importing resource_guard in a fresh interpreter never imports torch
    repo_root = Path(resource_guard.__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, resource_guard; assert 'torch' not in sys.modules"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

