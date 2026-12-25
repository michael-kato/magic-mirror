"""Unit and regression tests for decoupling UI status reads from synchronous CUDA queries."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
import torch
from PySide6.QtWidgets import QApplication

import engine
from engine import DiffusionEngine
import magic_mirror
from resource_guard import GuardPolicy, ResourceGuard, ResourceSnapshot
from tabs.guard_dialog import SystemGuardDialog


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_cuda_engine(monkeypatch: pytest.MonkeyPatch) -> DiffusionEngine:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cuda", torch.float16, True, "Mock GPU"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return DiffusionEngine()


def _make_snapshot(
    *,
    vram_used_gb: float | None = None,
    vram_total_gb: float | None = None,
    source: str = "sysfs",
) -> ResourceSnapshot:
    vram_free = (
        max(0.0, vram_total_gb - vram_used_gb)
        if vram_used_gb is not None and vram_total_gb is not None
        else None
    )
    return ResourceSnapshot(
        timestamp=time.time(),
        vram_total_gb=vram_total_gb,
        vram_used_gb=vram_used_gb,
        vram_free_gb=vram_free,
        ram_total_gb=32.0,
        ram_avail_gb=20.0,
        ram_used_gb=12.0,
        source=source,
    )


# ---------------------------------------------------------------------------
# 1. DiffusionEngine.get_status() default non-blocking & atomic VRAM cache
# ---------------------------------------------------------------------------


def test_engine_get_status_non_blocking_by_default_and_caches_cuda_vram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = _make_cuda_engine(monkeypatch)

    def _forbid_cuda(*_args: Any, **_kwargs: Any) -> tuple[int, int]:
        raise AssertionError("torch.cuda.mem_get_info must not be called by default get_status()")

    monkeypatch.setattr(torch.cuda, "mem_get_info", _forbid_cuda)

    st_default = eng.get_status()
    assert st_default["device"] == "cuda"
    assert st_default["vram_used_gb"] is None
    assert st_default["vram_total_gb"] is None
    expected_keys = {
        "device",
        "device_name",
        "rocm",
        "bf16_supported",
        "torch_version",
        "model_id",
        "family",
        "active_offload",
        "taesd_loaded",
        "cpu_decode_default",
        "loading",
        "generating",
        "status_message",
        "vram_used_gb",
        "vram_total_gb",
        "capabilities",
    }
    assert set(st_default.keys()) == expected_keys
    assert st_default["cpu_decode_default"] is False

    # Explicit worker-thread CUDA query updates atomic cached VRAM tuple
    calls: list[int] = []

    def _fake_mem_get_info(idx: int = 0) -> tuple[int, int]:
        calls.append(idx)
        return (10 * 1024**3, 16 * 1024**3)

    monkeypatch.setattr(torch.cuda, "mem_get_info", _fake_mem_get_info)
    st_live = eng.get_status(query_cuda=True)
    assert calls == [0]
    assert st_live["vram_used_gb"] == 6.0
    assert st_live["vram_total_gb"] == 16.0
    assert eng._cached_vram_gb == (6.0, 16.0)

    # Subsequent default get_status() returns cached VRAM without touching CUDA
    monkeypatch.setattr(torch.cuda, "mem_get_info", _forbid_cuda)
    st_cached = eng.get_status()
    assert st_cached["vram_used_gb"] == 6.0
    assert st_cached["vram_total_gb"] == 16.0


def test_engine_load_model_populates_cached_vram_on_worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    eng = _make_cuda_engine(monkeypatch)
    fake_ckpt = tmp_path / "demo_model.safetensors"
    fake_ckpt.write_bytes(b"stub")

    fake_facade = MagicMock()
    caps = {"family": "sdxl", "arch": "SDXL Native"}
    monkeypatch.setattr(engine, "is_native_supported", lambda _p: True)
    monkeypatch.setattr(engine, "load_native_local_model", lambda *_a, **_kw: (fake_facade, caps))
    monkeypatch.setattr(eng.sculptor, "attach", lambda _p: None)

    mem_calls = 0

    def _fake_mem_get_info(idx: int = 0) -> tuple[int, int]:
        nonlocal mem_calls
        mem_calls += 1
        return (12 * 1024**3, 24 * 1024**3)

    monkeypatch.setattr(torch.cuda, "mem_get_info", _fake_mem_get_info)

    status = eng.load_model(str(fake_ckpt))
    assert mem_calls == 1
    assert status["vram_used_gb"] == 12.0
    assert status["vram_total_gb"] == 24.0
    assert eng._cached_vram_gb == (12.0, 24.0)

    # Default UI-thread read returns cached VRAM with zero CUDA queries
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("CUDA must not be queried")),
    )
    cached = eng.get_status()
    assert cached["vram_used_gb"] == 12.0
    assert cached["vram_total_gb"] == 24.0
    assert cached["model_id"] == str(fake_ckpt)


# ---------------------------------------------------------------------------
# 2. _refresh_hw_pill() & SystemGuardDialog prefer ResourceGuard with fallback
# ---------------------------------------------------------------------------


def test_refresh_hw_pill_and_guard_dialog_prefer_resource_guard_with_cached_fallback(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = _make_cuda_engine(monkeypatch)
    eng.model_id = "/models/flux-dev.safetensors"
    eng.family = "flux"
    eng.capabilities = {"arch": "Flux DiT"}
    eng._cached_vram_gb = (4.5, 16.0)

    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("CUDA must not be queried on UI thread")),
    )

    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
        patch.object(eng, "list_local_assets", return_value={"models": [], "text_encoders": [], "vaes": []}),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            # Case A: ResourceGuard has live sysfs VRAM -> preferred over cached engine VRAM
            sysfs_snap = _make_snapshot(vram_used_gb=7.34, vram_total_gb=24.0, source="sysfs")
            win.guard.latest = lambda: sysfs_snap  # type: ignore[method-assign]

            assert win._refresh_hw_pill() is True
            assert "7.3/24 GB" in win.pill_status.text()

            dlg = SystemGuardDialog(eng, win.guard, parent=win)
            try:
                parsed = json.loads(dlg.txt_diag.toPlainText())
                assert parsed["vram_used_gb"] == 7.34
                assert parsed["vram_total_gb"] == 24.0

                dlg._on_copy_json()
                copied = json.loads(QApplication.clipboard().text())
                assert copied["vram_used_gb"] == 7.34
                assert copied["vram_total_gb"] == 24.0
            finally:
                dlg.close()

            # Case B: ResourceGuard sysfs VRAM is None (proc fallback) -> falls back to cached engine VRAM
            proc_snap = _make_snapshot(vram_used_gb=None, vram_total_gb=None, source="proc")
            win.guard.latest = lambda: proc_snap  # type: ignore[method-assign]

            assert win._refresh_hw_pill() is True
            assert "4.5/16 GB" in win.pill_status.text()

            dlg_fallback = SystemGuardDialog(eng, win.guard, parent=win)
            try:
                parsed_fb = json.loads(dlg_fallback.txt_diag.toPlainText())
                assert parsed_fb["vram_used_gb"] == 4.5
                assert parsed_fb["vram_total_gb"] == 16.0

                dlg_fallback._on_copy_json()
                copied_fb = json.loads(QApplication.clipboard().text())
                assert copied_fb["vram_used_gb"] == 4.5
                assert copied_fb["vram_total_gb"] == 16.0
            finally:
                dlg_fallback.close()
        finally:
            win.close()


# ---------------------------------------------------------------------------
# 3. Full UI-thread regression test: zero torch.cuda.mem_get_info calls
# ---------------------------------------------------------------------------


def test_ui_thread_never_calls_cuda_mem_get_info_across_lifecycle(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eng = _make_cuda_engine(monkeypatch)
    eng._cached_vram_gb = (3.25, 16.0)

    def _forbid_cuda(*_args: Any, **_kwargs: Any) -> tuple[int, int]:
        raise AssertionError("torch.cuda.mem_get_info must never run on the Qt UI thread")

    monkeypatch.setattr(torch.cuda, "mem_get_info", _forbid_cuda)

    status_calls = 0
    orig_get_status = eng.get_status

    def _counting_get_status(query_cuda: bool = False) -> dict[str, Any]:
        nonlocal status_calls
        status_calls += 1
        assert query_cuda is False, "UI thread must never pass query_cuda=True"
        return orig_get_status(query_cuda=query_cuda)

    monkeypatch.setattr(eng, "get_status", _counting_get_status)

    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
        patch.object(eng, "list_local_assets", return_value={"models": [], "text_encoders": [], "vaes": []}),
    ):
        # 1) MagicMirrorWindow initialization
        win = magic_mirror.MagicMirrorWindow()
        try:
            win.guard.latest = lambda: _make_snapshot(vram_used_gb=None, vram_total_gb=None, source="proc")  # type: ignore[method-assign]
            qapp.processEvents()

            # 2) _on_local_assets_ready() — should call get_status() at most once (no duplicate call)
            before_assets = status_calls
            win._on_local_assets_ready(
                {
                    "models": [{"id": "/models/a.safetensors", "name": "a.safetensors", "kind": "image"}],
                    "text_encoders": [],
                    "vaes": [],
                }
            )
            assert status_calls - before_assets == 1

            # 3) _on_model_loaded(status) + _on_busy_done() — payload-driven single refresh, zero extra get_status() calls
            loaded_status = {
                "device": "cuda",
                "device_name": "Mock GPU",
                "rocm": False,
                "bf16_supported": True,
                "torch_version": torch.__version__,
                "model_id": "/models/sdxl-turbo.safetensors",
                "family": "sdxl",
                "active_offload": "native_auto",
                "taesd_loaded": False,
                "loading": False,
                "generating": False,
                "status_message": "Ready — sdxl-turbo.safetensors (SDXL)",
                "vram_used_gb": 6.4,
                "vram_total_gb": 16.0,
                "capabilities": {"arch": "SDXL"},
            }
            refresh_calls = 0
            orig_refresh = win._refresh_hw_pill

            def _counting_refresh(status: dict[str, Any] | None = None) -> bool:
                nonlocal refresh_calls
                refresh_calls += 1
                return orig_refresh(status)

            monkeypatch.setattr(win, "_refresh_hw_pill", _counting_refresh)
            before_load = status_calls
            win._on_model_loaded(loaded_status)
            win._on_busy_done()
            assert refresh_calls == 1
            assert status_calls == before_load
            assert "sdxl-turbo" in win.pill_status.text()
            assert "6.4/16 GB" in win.pill_status.text()

            # 4) _on_recovery_dismissed()
            win._on_recovery_dismissed()

            # 5) SystemGuardDialog open, expand, refresh, and copy actions
            dlg = SystemGuardDialog(eng, win.guard, parent=win)
            try:
                dlg.show()
                dlg.btn_toggle_json.setChecked(True)
                qapp.processEvents()
                assert dlg.txt_diag.isVisible()
                dlg.btn_refresh_stats.click()
                dlg.btn_copy_json.click()
                copied = json.loads(QApplication.clipboard().text())
                assert copied["vram_used_gb"] == 3.25
                assert copied["vram_total_gb"] == 16.0
            finally:
                dlg.close()
        finally:
            win.close()
