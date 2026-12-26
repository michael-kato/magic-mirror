"""Headless Qt regression tests for shared QThreadPool UI I/O runner and non-blocking UI handlers."""
from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtCore import QEventLoop, QSettings, Qt, QThread
from PySide6.QtWidgets import QApplication, QFileDialog
from shiboken6 import delete as shiboken_delete

import tabs.comic_tab as comic_tab_mod
import tabs.export_service as export_service_mod
import tabs.guard_dialog as guard_dialog_mod
import tabs.image_tab as image_tab_mod
import tabs.model_insights as model_insights_mod
import tabs.model_viewer_tab as model_viewer_mod
import tabs.video_tab as video_tab_mod
from error_recovery import RecoveryInfo
from model_forensics import CheckpointForensics
from resource_guard import EvictResult, GuardPolicy, ResourceGuard, VramProcess
from tabs.comic_tab import ComicTab
from tabs.common import MAGIC_MIRROR_STYLE, get_shared_ui_task_runner, safe_open_image, safe_save_image
from tabs.guard_dialog import SystemGuardDialog
from tabs.image_tab import ImageGenTab
from tabs.model_insights import ModelInsightsDrawer
from tabs.model_viewer_tab import ModelViewerTab
from tabs.video_tab import VideoGenTab


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def _wait_until(app: QApplication, predicate: Callable[[], bool], timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for async Qt callback")
        app.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents, 10)


def _sample_vram_proc(pid: int = 7001, name: str = "python", gb: int = 8) -> VramProcess:
    return VramProcess(
        pid=pid,
        name=name,
        cmdline=f"{name} worker.py",
        vram_bytes=gb * 1024**3,
        source="kfd",
        uid=getattr(os, "getuid", lambda: 1000)(),
        is_self=False,
        is_protected=False,
        can_signal=True,
        reason="User GPU app",
    )


def _sample_forensics(name: str = "demo.safetensors", cfg: str = "5.0–7.0") -> CheckpointForensics:
    return CheckpointForensics(
        path=f"/models/{name}",
        filename=name,
        size_gb=4.2,
        arch="SDXL",
        family="sdxl",
        sub_variant="base",
        prediction_type="eps",
        num_blocks=28,
        hidden_dim=2048,
        dtype_summary={"fp16": 100},
        param_count_m=2600.0,
        embedded_resolutions=["1024x1024"],
        recommended_resolutions=[("Square", "1024x1024")],
        recommended_cfg=cfg,
        clip_skip_advice="CLIP Skip -2",
        top_trained_tags=[("cinematic lighting", 42), ("sharp focus", 30)],
        positive_template="masterpiece, best quality",
        negative_template="lowres, blurry",
    )


def test_guard_dialog_async_open_refresh_toggle_and_evict_non_blocking(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scan_started = threading.Event()
    scan_release = threading.Event()
    cache_started = threading.Event()
    cache_release = threading.Event()
    evict_started = threading.Event()
    evict_release = threading.Event()

    scan_calls = 0
    cache_calls = 0
    worker_threads: list[QThread | None] = []
    gui_thread = qapp.thread()

    def _slow_scanner() -> list[VramProcess]:
        nonlocal scan_calls
        scan_calls += 1
        worker_threads.append(QThread.currentThread())
        scan_started.set()
        assert scan_release.wait(timeout=5.0)
        return [_sample_vram_proc(7001, "comfy", 6)]

    def _slow_cache_stats() -> dict[str, Any]:
        nonlocal cache_calls
        cache_calls += 1
        worker_threads.append(QThread.currentThread())
        cache_started.set()
        assert cache_release.wait(timeout=5.0)
        return {"atlas_count": 3, "snippet_count": 120, "total_mb": 42.5}

    def _slow_evictor(pids: list[int], *, force: bool = False, wait_s: float = 2.0) -> list[EvictResult]:
        worker_threads.append(QThread.currentThread())
        evict_started.set()
        assert evict_release.wait(timeout=5.0)
        return [EvictResult(pid, "comfy", 6 * 1024**3, "exited", "Terminated") for pid in pids]

    monkeypatch.setattr(guard_dialog_mod, "get_cache_stats", _slow_cache_stats)

    fake_engine = SimpleNamespace(
        pipe=object(),
        model_id="Cosmos.safetensors",
        get_status=lambda: {"device": "cuda", "model_id": "Cosmos.safetensors"},
    )
    guard = ResourceGuard(GuardPolicy())

    t0 = time.perf_counter()
    dlg = SystemGuardDialog(
        fake_engine,
        guard,
        vram_scanner=_slow_scanner,
        vram_evictor=_slow_evictor,
        confirm_evict=False,
    )
    open_ms = (time.perf_counter() - t0) * 1000.0
    try:
        # Opening must return immediately while slow scan & cache walk block in background
        assert open_ms < 250.0  # widget construction + async submit; never blocks on 5s Event
        assert scan_started.wait(timeout=2.0)
        assert cache_started.wait(timeout=2.0)
        assert dlg.lbl_vram_summary.text() == "Scanning GPU processes…"
        assert dlg.lbl_cache_stats.text() == "Checking cache…"
        assert not dlg.btn_refresh_vram.isEnabled()
        assert not dlg.btn_refresh_stats.isEnabled()

        # Release initial background tasks and verify GUI population
        scan_release.set()
        cache_release.set()
        _wait_until(qapp, lambda: dlg.btn_refresh_vram.isEnabled() and dlg.btn_refresh_stats.isEnabled())
        assert dlg.tbl_vram_procs.rowCount() == 1
        assert "120" in dlg.lbl_cache_stats.text()
        assert "42.50 MB" in dlg.lbl_cache_stats.text()
        assert all(t is not gui_thread for t in worker_threads)

        # Toggling Raw Engine Status JSON must NOT trigger a redundant VRAM scan or cache walk
        scans_before = scan_calls
        caches_before = cache_calls
        t_json = time.perf_counter()
        dlg.btn_toggle_json.setChecked(True)
        toggle_ms = (time.perf_counter() - t_json) * 1000.0
        assert toggle_ms < 16.7
        assert scan_calls == scans_before
        assert cache_calls == caches_before
        assert "Cosmos.safetensors" in dlg.txt_diag.toPlainText()

        # Refresh VRAM click returns in < 16.7 ms while blocked
        scan_started.clear()
        scan_release.clear()
        t_ref = time.perf_counter()
        dlg.btn_refresh_vram.click()
        ref_ms = (time.perf_counter() - t_ref) * 1000.0
        assert ref_ms < 16.7
        assert not dlg.btn_refresh_vram.isEnabled()
        assert scan_started.wait(timeout=2.0)
        scan_release.set()
        _wait_until(qapp, lambda: dlg.btn_refresh_vram.isEnabled())

        # Refresh Stats click returns in < 16.7 ms while blocked
        cache_started.clear()
        cache_release.clear()
        t_stats = time.perf_counter()
        dlg.btn_refresh_stats.click()
        stats_ms = (time.perf_counter() - t_stats) * 1000.0
        assert stats_ms < 16.7
        assert not dlg.btn_refresh_stats.isEnabled()
        assert cache_started.wait(timeout=2.0)
        cache_release.set()
        _wait_until(qapp, lambda: dlg.btn_refresh_stats.isEnabled() and dlg.btn_refresh_vram.isEnabled())

        # Evict Selected returns in < 16.7 ms while evictor blocks, disables eviction controls,
        # emits vram_changed, and refreshes asynchronously
        vram_signals: list[str] = []
        dlg.vram_changed.connect(vram_signals.append)
        dlg.tbl_vram_procs.item(0, 0).setCheckState(Qt.CheckState.Checked)

        t_ev = time.perf_counter()
        dlg.btn_evict_selected.click()
        ev_ms = (time.perf_counter() - t_ev) * 1000.0
        assert ev_ms < 16.7
        assert not dlg.btn_evict_selected.isEnabled()
        assert not dlg.btn_evict_all.isEnabled()
        assert evict_started.wait(timeout=2.0)

        evict_release.set()
        _wait_until(
            qapp,
            lambda: bool(vram_signals)
            and dlg.btn_evict_selected.isEnabled()
            and dlg.btn_evict_all.isEnabled()
            and dlg.btn_refresh_vram.isEnabled()
            and dlg.btn_refresh_stats.isEnabled(),
        )
        assert "Evicted 1 program(s)" in vram_signals[0]
        assert "Evicted 1 program(s)" in dlg.lbl_evict_result.text()
    finally:
        scan_release.set()
        cache_release.set()
        evict_release.set()
        dlg.close()


def test_guard_dialog_restores_buttons_on_worker_error(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _failing_scanner() -> list[VramProcess]:
        raise RuntimeError("procfs unreadable")

    def _failing_cache() -> dict[str, Any]:
        raise OSError("cache permission denied")

    def _failing_evictor(pids: list[int], *, force: bool = False, wait_s: float = 2.0) -> list[EvictResult]:
        raise RuntimeError("evict boom")

    monkeypatch.setattr(guard_dialog_mod, "get_cache_stats", _failing_cache)

    fake_engine = SimpleNamespace(pipe=None, model_id=None, get_status=lambda: {"device": "cpu"})
    guard = ResourceGuard(GuardPolicy())

    dlg = SystemGuardDialog(
        fake_engine,
        guard,
        vram_scanner=_failing_scanner,
        vram_evictor=_failing_evictor,
        confirm_evict=False,
    )
    try:
        _wait_until(qapp, lambda: dlg.btn_refresh_vram.isEnabled() and dlg.btn_refresh_stats.isEnabled())
        assert "VRAM scan failed" in dlg.lbl_vram_summary.text()
        assert "Cache check failed" in dlg.lbl_cache_stats.text()

        # Seed one evictable proc and verify evictor error restores evict buttons
        dlg._apply_vram_processes([_sample_vram_proc(7002, "app", 2)])
        dlg.btn_evict_all.click()
        assert not dlg.btn_evict_all.isEnabled()
        assert not dlg.btn_evict_selected.isEnabled()
        _wait_until(qapp, lambda: dlg.btn_evict_all.isEnabled() and dlg.btn_evict_selected.isEnabled())
        assert "Eviction failed" in dlg.lbl_evict_result.text()
    finally:
        dlg.close()


def test_model_viewer_clear_snippets_async_and_error_recovery(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    release = threading.Event()
    worker_thread: list[QThread | None] = []

    def _slow_clear(model_id: str | None = None) -> int:
        worker_thread.append(QThread.currentThread())
        started.set()
        assert release.wait(timeout=5.0)
        return 37

    monkeypatch.setattr(model_viewer_mod, "clear_snippet_cache", _slow_clear)

    fake_engine = SimpleNamespace(
        pipe=None,
        model_id="demo.safetensors",
        sculptor=SimpleNamespace(dampen_mode="neighbors", dampen_enabled=True, shrunk_heads={}),
    )
    tab = ModelViewerTab(fake_engine)
    toasts: list[str] = []
    tab.toast_requested.connect(toasts.append)

    try:
        tab.canvas.snippets["cat"] = object()  # type: ignore[assignment]
        t0 = time.perf_counter()
        tab.btn_clear_snips.click()
        click_ms = (time.perf_counter() - t0) * 1000.0
        assert click_ms < 16.7
        assert not tab.btn_clear_snips.isEnabled()
        assert tab.canvas.snippets == {}
        assert started.wait(timeout=2.0)

        release.set()
        _wait_until(qapp, lambda: tab.btn_clear_snips.isEnabled() and len(toasts) == 1)
        assert "37" in toasts[0]
        assert worker_thread[0] is not qapp.thread()

        # Error path still re-enables btn_clear_snips and emits toast
        def _failing_clear(model_id: str | None = None) -> int:
            raise OSError("disk busy")

        monkeypatch.setattr(model_viewer_mod, "clear_snippet_cache", _failing_clear)
        tab.btn_clear_snips.click()
        assert not tab.btn_clear_snips.isEnabled()
        _wait_until(qapp, lambda: tab.btn_clear_snips.isEnabled() and len(toasts) == 2)
        assert "Failed" in toasts[1]
    finally:
        release.set()
        tab.close()


def test_model_insights_inspect_safetensors_async_and_error_recovery(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    release = threading.Event()
    worker_thread: list[QThread | None] = []
    expected = _sample_forensics("big_model.safetensors", cfg="6.5")

    def _slow_inspect(path: str, *, profile_weights: bool = False) -> CheckpointForensics:
        assert profile_weights is False
        worker_thread.append(QThread.currentThread())
        started.set()
        assert release.wait(timeout=5.0)
        return expected

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *_a, **_kw: ("/models/big_model.safetensors", "Safetensors Models (*.safetensors)")),
    )
    monkeypatch.setattr(model_insights_mod, "inspect_checkpoint", _slow_inspect)

    drawer = ModelInsightsDrawer()
    try:
        t0 = time.perf_counter()
        drawer.btn_inspect_file.click()
        click_ms = (time.perf_counter() - t0) * 1000.0
        assert click_ms < 16.7
        assert not drawer.btn_inspect_file.isEnabled()
        assert "Inspecting big_model.safetensors" in drawer.txt_report.toPlainText()
        assert started.wait(timeout=2.0)

        release.set()
        _wait_until(qapp, lambda: drawer.btn_inspect_file.isEnabled())
        assert drawer.lbl_meta_res.text() == "1024x1024"
        assert drawer.lbl_meta_cfg.text() == "6.5"
        assert drawer.lbl_meta_clip.text() == "-2"
        assert drawer.btn_apply_neg.isEnabled()
        assert drawer.btn_apply_combo.isEnabled()
        assert "big_model.safetensors" in drawer.txt_report.toPlainText()
        assert worker_thread[0] is not qapp.thread()

        # Error path re-enables btn_inspect_file and writes error to txt_report
        def _failing_inspect(path: str, *, profile_weights: bool = False) -> CheckpointForensics:
            raise ValueError("corrupt header")

        monkeypatch.setattr(model_insights_mod, "inspect_checkpoint", _failing_inspect)
        drawer.btn_inspect_file.click()
        assert not drawer.btn_inspect_file.isEnabled()
        _wait_until(qapp, lambda: drawer.btn_inspect_file.isEnabled())
        assert "Failed to inspect" in drawer.txt_report.toPlainText()
        assert "corrupt header" in drawer.txt_report.toPlainText()
    finally:
        release.set()
        drawer.close()


def test_overlapping_requests_drop_stale_results(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Overlapping VRAM scans in SystemGuardDialog: req 1 finishes AFTER req 2
    req1_started = threading.Event()
    req1_release = threading.Event()
    req2_started = threading.Event()
    req2_release = threading.Event()
    call_idx = 0

    def _ordered_scanner() -> list[VramProcess]:
        nonlocal call_idx
        call_idx += 1
        idx = call_idx
        if idx == 1:
            return []
        if idx == 2:
            req1_started.set()
            assert req1_release.wait(timeout=5.0)
            return [_sample_vram_proc(1111, "stale_app", 1)]
        req2_started.set()
        assert req2_release.wait(timeout=5.0)
        return [_sample_vram_proc(2222, "fresh_app", 5)]

    monkeypatch.setattr(guard_dialog_mod, "get_cache_stats", lambda: {"atlas_count": 0, "snippet_count": 0, "total_mb": 0.0})
    fake_engine = SimpleNamespace(pipe=None, model_id=None, get_status=lambda: {"device": "cpu"})
    guard = ResourceGuard(GuardPolicy())
    dlg = SystemGuardDialog(fake_engine, guard, vram_scanner=_ordered_scanner, confirm_evict=False)
    try:
        _wait_until(qapp, lambda: dlg.btn_refresh_vram.isEnabled() and dlg.btn_refresh_stats.isEnabled())

        # Start request 1 (stale), then request 2 (fresh)
        dlg.refresh_vram_processes()
        assert req1_started.wait(timeout=2.0)
        dlg.refresh_vram_processes()
        assert req2_started.wait(timeout=2.0)

        # Complete request 2 first
        req2_release.set()
        _wait_until(qapp, lambda: dlg.btn_refresh_vram.isEnabled())
        assert dlg.tbl_vram_procs.rowCount() == 1
        assert dlg.tbl_vram_procs.item(0, 1).text() == "2222"

        # Now release stale request 1 and verify it does NOT overwrite row 0
        req1_release.set()
        _wait_until(qapp, lambda: get_shared_ui_task_runner().active_count() == 0)
        assert dlg.tbl_vram_procs.rowCount() == 1
        assert dlg.tbl_vram_procs.item(0, 1).text() == "2222"
    finally:
        req1_release.set()
        req2_release.set()
        dlg.close()

    # 2) Overlapping safetensors inspections in ModelInsightsDrawer: req 1 finishes AFTER req 2
    ins1_started = threading.Event()
    ins1_release = threading.Event()
    ins2_started = threading.Event()
    ins2_release = threading.Event()
    paths = iter(["/models/old.safetensors", "/models/new.safetensors"])

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *_a, **_kw: (next(paths), "Safetensors Models (*.safetensors)")),
    )

    def _ordered_inspect(path: str, *, profile_weights: bool = False) -> CheckpointForensics:
        if "old" in path:
            ins1_started.set()
            assert ins1_release.wait(timeout=5.0)
            return _sample_forensics("old.safetensors", cfg="3.0")
        ins2_started.set()
        assert ins2_release.wait(timeout=5.0)
        return _sample_forensics("new.safetensors", cfg="8.5")

    monkeypatch.setattr(model_insights_mod, "inspect_checkpoint", _ordered_inspect)

    drawer = ModelInsightsDrawer()
    try:
        drawer._on_inspect_safetensors()
        assert ins1_started.wait(timeout=2.0)
        drawer._on_inspect_safetensors()
        assert ins2_started.wait(timeout=2.0)

        ins2_release.set()
        _wait_until(qapp, lambda: drawer.btn_inspect_file.isEnabled())
        assert drawer.lbl_meta_cfg.text() == "8.5"
        assert "new.safetensors" in drawer.txt_report.toPlainText()

        ins1_release.set()
        _wait_until(qapp, lambda: get_shared_ui_task_runner().active_count() == 0)
        assert drawer.lbl_meta_cfg.text() == "8.5"
        assert "new.safetensors" in drawer.txt_report.toPlainText()
    finally:
        ins1_release.set()
        ins2_release.set()
        drawer.close()


def test_closing_or_deleting_widgets_mid_flight_does_not_crash(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scan_started = threading.Event()
    scan_release = threading.Event()
    inspect_started = threading.Event()
    inspect_release = threading.Event()

    def _blocked_scanner() -> list[VramProcess]:
        scan_started.set()
        assert scan_release.wait(timeout=5.0)
        return [_sample_vram_proc(9001, "late_proc", 3)]

    def _blocked_inspect(path: str, *, profile_weights: bool = False) -> CheckpointForensics:
        inspect_started.set()
        assert inspect_release.wait(timeout=5.0)
        return _sample_forensics("late.safetensors", cfg="7.0")

    monkeypatch.setattr(guard_dialog_mod, "get_cache_stats", lambda: {"atlas_count": 0, "snippet_count": 0, "total_mb": 0.0})
    monkeypatch.setattr(model_insights_mod, "inspect_checkpoint", _blocked_inspect)
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *_a, **_kw: ("/models/late.safetensors", "Safetensors Models (*.safetensors)")),
    )

    fake_engine = SimpleNamespace(pipe=None, model_id=None, get_status=lambda: {"device": "cpu"})
    guard = ResourceGuard(GuardPolicy())

    # 1) Close and destroy SystemGuardDialog while scan is in flight
    dlg = SystemGuardDialog(fake_engine, guard, vram_scanner=_blocked_scanner, confirm_evict=False)
    assert scan_started.wait(timeout=2.0)
    dlg.close()
    shiboken_delete(dlg)

    # 2) Destroy ModelInsightsDrawer while inspection is in flight
    drawer = ModelInsightsDrawer()
    drawer._on_inspect_safetensors()
    assert inspect_started.wait(timeout=2.0)
    shiboken_delete(drawer)

    # Release both workers and drain all queued Qt events — must raise zero errors
    scan_release.set()
    inspect_release.set()
    _wait_until(qapp, lambda: get_shared_ui_task_runner().active_count() == 0)
    qapp.processEvents()


@pytest.mark.parametrize("dismiss_mode", ["accept", "reject", "done", "close"])
def test_guard_dialog_dismissal_invalidates_inflight_callbacks(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    dismiss_mode: str,
) -> None:
    scan_started = threading.Event()
    scan_release = threading.Event()
    cache_started = threading.Event()
    cache_release = threading.Event()
    evict_started = threading.Event()
    evict_release = threading.Event()

    block_workers = {"active": False}

    def _scanner() -> list[VramProcess]:
        if block_workers["active"]:
            scan_started.set()
            assert scan_release.wait(timeout=5.0)
            return [_sample_vram_proc(8001, "stale_scan", 4)]
        return [_sample_vram_proc(7001, "initial_app", 6)]

    def _cache_stats() -> dict[str, Any]:
        if block_workers["active"]:
            cache_started.set()
            assert cache_release.wait(timeout=5.0)
            return {"atlas_count": 99, "snippet_count": 999, "total_mb": 99.9}
        return {"atlas_count": 1, "snippet_count": 2, "total_mb": 1.0}

    def _evictor(pids: list[int], *, force: bool = False, wait_s: float = 2.0) -> list[EvictResult]:
        evict_started.set()
        assert evict_release.wait(timeout=5.0)
        return [EvictResult(pid, "initial_app", 6 * 1024**3, "exited", "Terminated") for pid in pids]

    monkeypatch.setattr(guard_dialog_mod, "get_cache_stats", _cache_stats)

    fake_engine = SimpleNamespace(
        pipe=None,
        model_id=None,
        get_status=lambda: {"device": "cpu", "model_id": None},
    )
    guard = ResourceGuard(GuardPolicy())
    dlg = SystemGuardDialog(
        fake_engine,
        guard,
        vram_scanner=_scanner,
        vram_evictor=_evictor,
        confirm_evict=False,
    )

    vram_signals: list[str] = []
    dlg.vram_changed.connect(vram_signals.append)

    try:
        _wait_until(qapp, lambda: dlg.btn_refresh_vram.isEnabled() and dlg.btn_refresh_stats.isEnabled())
        assert dlg.tbl_vram_procs.rowCount() == 1

        # Spy on invalidate_owner calls
        invalidated_owners: list[Any] = []
        orig_invalidate_owner = dlg._task_runner.invalidate_owner

        def _spy_invalidate(owner: Any) -> None:
            invalidated_owners.append(owner)
            orig_invalidate_owner(owner)

        monkeypatch.setattr(dlg._task_runner, "invalidate_owner", _spy_invalidate)

        # Launch all three async jobs in parallel and block them mid-flight
        block_workers["active"] = True
        dlg.refresh_vram_processes()
        dlg.refresh_cache_stats()
        dlg.btn_evict_all.click()

        assert scan_started.wait(timeout=2.0)
        assert cache_started.wait(timeout=2.0)
        assert evict_started.wait(timeout=2.0)

        # Dismiss the dialog via the parametrized path
        if dismiss_mode == "accept":
            dlg.accept()
        elif dismiss_mode == "reject":
            dlg.reject()
        elif dismiss_mode == "done":
            dlg.done(0)
        else:
            dlg.close()

        assert dlg in invalidated_owners

        # Let all background workers finish and drain the Qt event loop
        scan_release.set()
        cache_release.set()
        evict_release.set()
        _wait_until(qapp, lambda: get_shared_ui_task_runner().active_count() == 0)
        qapp.processEvents()

        # Stale callbacks must NOT have executed after dismissal
        assert dlg.lbl_vram_summary.text() == "Scanning GPU processes…"
        assert dlg.lbl_cache_stats.text() == "Checking cache…"
        assert dlg.lbl_evict_result.text() == "Evicting 1 program(s)…"
        assert vram_signals == []
    finally:
        scan_release.set()
        cache_release.set()
        evict_release.set()
        dlg.close()


def test_guard_dialog_unload_button_gated_solely_on_loaded_model(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scan_started = threading.Event()
    scan_release = threading.Event()

    def _blocked_scanner() -> list[VramProcess]:
        scan_started.set()
        assert scan_release.wait(timeout=5.0)
        return []

    monkeypatch.setattr(
        guard_dialog_mod,
        "get_cache_stats",
        lambda: {"atlas_count": 0, "snippet_count": 0, "total_mb": 0.0},
    )

    fake_engine = SimpleNamespace(
        pipe=None,
        model_id=None,
        get_status=lambda: {"device": "cpu", "model_id": None},
    )

    def _unload_cb() -> dict[str, Any]:
        fake_engine.pipe = None
        fake_engine.model_id = None
        return {"model_id": None}

    guard = ResourceGuard(GuardPolicy())
    dlg = SystemGuardDialog(
        fake_engine,
        guard,
        unload_model_cb=_unload_cb,
        vram_scanner=_blocked_scanner,
        confirm_evict=False,
    )
    try:
        # Disabled immediately in _build_ui before first VRAM scan finishes, even with unload_model_cb set
        assert not dlg.btn_unload_mirror.isEnabled()
        assert scan_started.wait(timeout=2.0)

        # Still disabled after VRAM scan completes when no model is loaded
        scan_release.set()
        _wait_until(qapp, lambda: dlg.btn_refresh_vram.isEnabled() and dlg.btn_refresh_stats.isEnabled())
        assert not dlg.btn_unload_mirror.isEnabled()

        # Loading a model enables btn_unload_mirror on refresh
        fake_engine.pipe = object()
        fake_engine.model_id = "demo.safetensors"
        dlg.refresh_vram_processes()
        _wait_until(qapp, lambda: dlg.btn_refresh_vram.isEnabled())
        assert dlg.btn_unload_mirror.isEnabled()

        # Clicking Unload Mirror Model clears model and disables the button again
        dlg.btn_unload_mirror.click()
        assert not dlg.btn_unload_mirror.isEnabled()
        _wait_until(
            qapp,
            lambda: (
                not dlg._unload_busy
                and fake_engine.model_id is None
                and dlg.btn_refresh_vram.isEnabled()
                and dlg.btn_refresh_stats.isEnabled()
            ),
        )
        assert not dlg.btn_unload_mirror.isEnabled()

        # Also enables when only model_id is truthy
        fake_engine.pipe = None
        fake_engine.model_id = "hosted:pollinations:flux"
        dlg.refresh_vram_processes()
        _wait_until(qapp, lambda: not dlg._vram_scan_busy and dlg.btn_refresh_vram.isEnabled())
        assert dlg.btn_unload_mirror.isEnabled()
    finally:
        scan_release.set()
        dlg.close()


def test_model_insights_report_actions_gated_on_valid_report(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    release = threading.Event()
    expected = _sample_forensics("valid_ckpt.safetensors", cfg="6.0")

    def _slow_inspect(path: str, *, profile_weights: bool = False) -> CheckpointForensics:
        started.set()
        assert release.wait(timeout=5.0)
        return expected

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *_a, **_kw: ("/models/valid_ckpt.safetensors", "Safetensors Models (*.safetensors)")),
    )
    monkeypatch.setattr(model_insights_mod, "inspect_checkpoint", _slow_inspect)

    drawer = ModelInsightsDrawer()
    try:
        # Initially disabled
        assert not drawer._has_valid_report
        assert not drawer.btn_copy_report.isEnabled()
        assert not drawer.btn_export_report.isEnabled()

        # Starting inspection shows loading text but keeps Copy & Export disabled
        drawer._on_inspect_safetensors()
        assert started.wait(timeout=2.0)
        assert "Inspecting valid_ckpt.safetensors" in drawer.txt_report.toPlainText()
        assert not drawer._has_valid_report
        assert not drawer.btn_copy_report.isEnabled()
        assert not drawer.btn_export_report.isEnabled()

        # Valid forensics report unlocks Copy & Export
        release.set()
        _wait_until(qapp, lambda: drawer.btn_inspect_file.isEnabled())
        assert drawer._has_valid_report
        assert drawer.btn_copy_report.isEnabled()
        assert drawer.btn_export_report.isEnabled()

        # Subsequent failing inspection disables Copy & Export both while loading and on error
        def _failing_inspect(path: str, *, profile_weights: bool = False) -> CheckpointForensics:
            raise RuntimeError("corrupt checkpoint")

        monkeypatch.setattr(model_insights_mod, "inspect_checkpoint", _failing_inspect)
        drawer._on_inspect_safetensors()
        assert not drawer.btn_copy_report.isEnabled()
        assert not drawer.btn_export_report.isEnabled()
        _wait_until(qapp, lambda: drawer.btn_inspect_file.isEnabled())
        assert "Failed to inspect" in drawer.txt_report.toPlainText()
        assert not drawer._has_valid_report
        assert not drawer.btn_copy_report.isEnabled()
        assert not drawer.btn_export_report.isEnabled()

        # Empty probe report keeps Copy & Export disabled; non-empty enables them
        empty_probe = SimpleNamespace(
            model_id="empty.safetensors",
            forensics=None,
            top_positive=[],
            summary_text="   ",
            recommended_negative="",
            recommended_combo=[],
        )
        drawer.set_probe_report(empty_probe)
        assert not drawer._has_valid_report
        assert not drawer.btn_copy_report.isEnabled()
        assert not drawer.btn_export_report.isEnabled()

        valid_probe = SimpleNamespace(
            model_id="good.safetensors",
            forensics=None,
            top_positive=[],
            summary_text="Probe Summary: healthy alignment.",
            recommended_negative="",
            recommended_combo=[],
        )
        drawer.set_probe_report(valid_probe)
        assert drawer._has_valid_report
        assert drawer.btn_copy_report.isEnabled()
        assert drawer.btn_export_report.isEnabled()
    finally:
        release.set()
        drawer.close()


def test_model_insights_inspect_picker_directory_fallback_order(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    models_dir = fake_home / "models"
    comfy_dir = fake_home / ".comfy" / "ComfyUI" / "models"

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(model_insights_mod.model_hub, "default_models_dir", lambda: models_dir)

    captured_dirs: list[str] = []

    def _capture_picker(_parent: Any, _caption: str, start_dir: str, _filt: str) -> tuple[str, str]:
        captured_dirs.append(start_dir)
        return ("", "")

    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(_capture_picker))

    drawer = ModelInsightsDrawer()
    try:
        # 1) Neither ~/models nor ComfyUI models exists -> Path.home()
        drawer._on_inspect_safetensors()
        assert captured_dirs[-1] == str(fake_home)

        # 2) Only ~/.comfy/ComfyUI/models exists -> ComfyUI models folder
        comfy_dir.mkdir(parents=True)
        drawer._on_inspect_safetensors()
        assert captured_dirs[-1] == str(comfy_dir)

        # 3) ~/models also exists -> model_hub.default_models_dir() takes priority
        models_dir.mkdir(parents=True)
        drawer._on_inspect_safetensors()
        assert captured_dirs[-1] == str(models_dir)
    finally:
        drawer.close()


def _make_mock_engine() -> MagicMock:
    eng = MagicMock()
    eng.pipe = None
    eng.model_id = "demo-model.safetensors"
    eng.device = "cpu"
    eng.list_local_assets.return_value = {"models": [], "text_encoders": [], "vaes": []}
    eng.get_status.return_value = {
        "model_id": eng.model_id,
        "family": "sdxl",
        "capabilities": {"arch": "sdxl"},
        "vram_used_gb": 2.0,
        "vram_total_gb": 16.0,
    }
    return eng


def _isolate_export_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> QSettings:
    qs = QSettings(str(tmp_path / "async_export_settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(export_service_mod, "_get_settings", lambda settings=None: settings or qs)
    return qs


def test_image_tab_async_io_handlers_non_blocking_and_worker_thread(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_export_settings(tmp_path, monkeypatch)
    gui_thread = qapp.thread()
    tab = ImageGenTab(_make_mock_engine(), {"models": [], "text_encoders": [], "vaes": []}, {}, lambda: None)
    toasts: list[str] = []
    recoveries: list[tuple[RecoveryInfo, Any]] = []
    tab.toast_requested.connect(toasts.append)
    tab.recovery_requested.connect(lambda info, cb: recoveries.append((info, cb)))

    try:
        # 1) save_png runs off GUI thread and returns in < 16.7 ms
        tab.edit_prompt.setText("Async sunset")
        tab._active_seeds = [1234]
        tab._history = [{"pil_images": [Image.new("RGB", (24, 24), (10, 20, 30))]}]
        tab._step_idx = 0
        tab._selected_tile = 0

        save_started = threading.Event()
        save_release = threading.Event()
        save_threads: list[QThread | None] = []
        out_png = tmp_path / "single.png"

        def _slow_save(im: Image.Image, path: str | Path, metadata: dict[str, Any] | None = None) -> RecoveryInfo | None:
            save_threads.append(QThread.currentThread())
            save_started.set()
            assert save_release.wait(timeout=5.0)
            return safe_save_image(im, path, metadata=metadata)

        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *_a, **_kw: (str(out_png), "PNG Image (*.png)")))
        monkeypatch.setattr(image_tab_mod, "safe_save_image", _slow_save)

        t0 = time.perf_counter()
        tab.save_png()
        assert (time.perf_counter() - t0) * 1000.0 < 16.7
        assert not tab.btn_save_img.isEnabled()
        assert save_started.wait(timeout=2.0)

        save_release.set()
        _wait_until(qapp, lambda: tab.btn_save_img.isEnabled() and len(toasts) == 1)
        assert out_png.is_file()
        assert save_threads[0] is not gui_thread
        assert export_service_mod.get_export_dir(export_service_mod.CATEGORY_IMAGES) == tmp_path

        # 2) save_all_pngs with 64-tile (8x8) grid runs off GUI thread and writes all 64 files
        tiles_64 = [Image.new("RGB", (8, 8), (i % 255, (i * 3) % 255, 40)) for i in range(64)]
        tab._active_seeds = [1000 + i for i in range(64)]
        tab._history = [{"pil_images": tiles_64}]
        tab._step_idx = 0

        batch_started = threading.Event()
        batch_release = threading.Event()
        batch_threads: list[QThread | None] = []
        batch_dir = tmp_path / "grid64"
        batch_dir.mkdir()

        def _slow_batch_save(im: Image.Image, path: str | Path, metadata: dict[str, Any] | None = None) -> RecoveryInfo | None:
            if not batch_started.is_set():
                batch_threads.append(QThread.currentThread())
                batch_started.set()
                assert batch_release.wait(timeout=5.0)
            return safe_save_image(im, path, metadata=metadata)

        monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *_a, **_kw: str(batch_dir)))
        monkeypatch.setattr(image_tab_mod, "safe_save_image", _slow_batch_save)

        t1 = time.perf_counter()
        tab.save_all_pngs()
        assert (time.perf_counter() - t1) * 1000.0 < 16.7
        assert not tab.btn_save_all.isEnabled()
        assert batch_started.wait(timeout=2.0)

        batch_release.set()
        _wait_until(qapp, lambda: tab.btn_save_all.isEnabled() and len(toasts) == 2)
        saved_64 = sorted(batch_dir.glob("*.png"))
        assert len(saved_64) == 64
        assert batch_threads[0] is not gui_thread
        assert "Saved 64 tiles" in toasts[-1]
        with Image.open(saved_64[0]) as loaded:
            parsed = json.loads(loaded.info["magic_mirror_metadata"])
            assert parsed["prompt"] == "Async sunset"

        # 3) _on_browse_model runs classify_local_model off GUI thread
        browse_started = threading.Event()
        browse_release = threading.Event()
        browse_threads: list[QThread | None] = []
        fake_ckpt = tmp_path / "custom_sdxl.safetensors"

        def _slow_classify(path: Path, **kwargs: Any) -> dict[str, Any]:
            browse_threads.append(QThread.currentThread())
            browse_started.set()
            assert browse_release.wait(timeout=5.0)
            return {"id": str(path), "name": "Custom SDXL", "family": "sdxl", "arch": "sdxl"}

        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *_a, **_kw: (str(fake_ckpt), "Models (*.safetensors)")))
        monkeypatch.setattr(image_tab_mod, "classify_local_model", _slow_classify)

        t2 = time.perf_counter()
        tab._on_browse_model()
        assert (time.perf_counter() - t2) * 1000.0 < 16.7
        assert not tab.btn_browse.isEnabled()
        assert browse_started.wait(timeout=2.0)

        browse_release.set()
        _wait_until(qapp, lambda: tab.btn_browse.isEnabled() and tab.selected_model_id() == str(fake_ckpt))
        assert browse_threads[0] is not gui_thread

        # Error path for _on_browse_model emits recovery and re-enables btn_browse
        def _failing_classify(path: Path, **kwargs: Any) -> dict[str, Any]:
            raise OSError("header unreadable")

        monkeypatch.setattr(image_tab_mod, "classify_local_model", _failing_classify)
        tab._on_browse_model()
        _wait_until(qapp, lambda: tab.btn_browse.isEnabled() and len(recoveries) == 1)

        # 4) _on_pick_input_image runs safe_open_image off GUI thread
        src_img = tmp_path / "ref_in.png"
        Image.new("RGB", (20, 20), (12, 34, 56)).save(src_img)
        open_started = threading.Event()
        open_release = threading.Event()
        open_threads: list[QThread | None] = []

        def _slow_open(path: str | Path, *, convert_rgb: bool = True) -> tuple[Image.Image | None, RecoveryInfo | None]:
            open_threads.append(QThread.currentThread())
            open_started.set()
            assert open_release.wait(timeout=5.0)
            return safe_open_image(path, convert_rgb=convert_rgb)

        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *_a, **_kw: (str(src_img), "Images (*.png)")))
        monkeypatch.setattr(image_tab_mod, "safe_open_image", _slow_open)

        t3 = time.perf_counter()
        tab._on_pick_input_image()
        assert (time.perf_counter() - t3) * 1000.0 < 16.7
        assert not tab.btn_pick_img.isEnabled()
        assert open_started.wait(timeout=2.0)

        open_release.set()
        _wait_until(qapp, lambda: tab.btn_pick_img.isEnabled() and tab._input_pil is not None)
        assert open_threads[0] is not gui_thread
        assert tab.lbl_input_img.text() == "ref_in.png"
    finally:
        tab.close()


def test_comic_tab_async_io_handlers_non_blocking_and_worker_thread(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_export_settings(tmp_path, monkeypatch)
    gui_thread = qapp.thread()
    tab = ComicTab(_make_mock_engine(), {"models": []}, {}, lambda: None)
    toasts: list[str] = []
    recoveries: list[tuple[RecoveryInfo, Any]] = []
    tab.toast_requested.connect(toasts.append)
    tab.recovery_requested.connect(lambda info, cb: recoveries.append((info, cb)))

    try:
        tab.edit_char.setText("Neon detective")
        tab._last_seeds = [41, 42]
        tab._final_pils = [Image.new("RGB", (32, 32), (10, 20, 30)), Image.new("RGB", (32, 32), (40, 50, 60))]
        tab.btn_save_page.setEnabled(True)

        # 1) _save_panel runs off GUI thread
        panel_started = threading.Event()
        panel_release = threading.Event()
        panel_threads: list[QThread | None] = []
        panel_out = tmp_path / "panel1.png"

        def _slow_panel_save(im: Image.Image, path: str | Path, metadata: dict[str, Any] | None = None) -> RecoveryInfo | None:
            panel_threads.append(QThread.currentThread())
            panel_started.set()
            assert panel_release.wait(timeout=5.0)
            return safe_save_image(im, path, metadata=metadata)

        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *_a, **_kw: (str(panel_out), "PNG (*.png)")))
        monkeypatch.setattr(comic_tab_mod, "safe_save_image", _slow_panel_save)

        t0 = time.perf_counter()
        tab._save_panel(0)
        assert (time.perf_counter() - t0) * 1000.0 < 16.7
        assert panel_started.wait(timeout=2.0)

        panel_release.set()
        _wait_until(qapp, lambda: len(toasts) == 1)
        assert panel_out.is_file()
        assert panel_threads[0] is not gui_thread

        # 2) _on_save_page runs compose_comic_page and safe_save_image on worker thread with copied panels
        page_started = threading.Event()
        page_release = threading.Event()
        page_threads: list[QThread | None] = []
        page_out = tmp_path / "comic_page.png"
        real_compose = comic_tab_mod.compose_comic_page

        def _slow_compose(panels: list[Image.Image], **kwargs: Any) -> Image.Image:
            page_threads.append(QThread.currentThread())
            page_started.set()
            assert page_release.wait(timeout=5.0)
            return real_compose(panels, **kwargs)

        def _tracked_page_save(im: Image.Image, path: str | Path, metadata: dict[str, Any] | None = None) -> RecoveryInfo | None:
            page_threads.append(QThread.currentThread())
            return safe_save_image(im, path, metadata=metadata)

        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *_a, **_kw: (str(page_out), "PNG (*.png)")))
        monkeypatch.setattr(comic_tab_mod, "compose_comic_page", _slow_compose)
        monkeypatch.setattr(comic_tab_mod, "safe_save_image", _tracked_page_save)

        t1 = time.perf_counter()
        tab._on_save_page()
        assert (time.perf_counter() - t1) * 1000.0 < 16.7
        assert not tab.btn_save_page.isEnabled()
        assert page_started.wait(timeout=2.0)

        page_release.set()
        _wait_until(qapp, lambda: tab.btn_save_page.isEnabled() and len(toasts) == 2)
        assert page_out.is_file()
        assert len(page_threads) == 2 and all(t is not gui_thread for t in page_threads)
        with Image.open(page_out) as loaded:
            parsed = json.loads(loaded.info["magic_mirror_metadata"])
            assert parsed["width"] == loaded.size[0] and parsed["width"] > 32
            assert parsed["height"] == loaded.size[1] and parsed["height"] > 32

        # 3) _on_pick_ref runs safe_open_image off GUI thread
        ref_path = tmp_path / "char_ref.png"
        Image.new("RGB", (24, 24), (80, 90, 100)).save(ref_path)
        ref_started = threading.Event()
        ref_release = threading.Event()
        ref_threads: list[QThread | None] = []

        def _slow_ref_open(path: str | Path, *, convert_rgb: bool = True) -> tuple[Image.Image | None, RecoveryInfo | None]:
            ref_threads.append(QThread.currentThread())
            ref_started.set()
            assert ref_release.wait(timeout=5.0)
            return safe_open_image(path, convert_rgb=convert_rgb)

        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *_a, **_kw: (str(ref_path), "Images (*.png)")))
        monkeypatch.setattr(comic_tab_mod, "safe_open_image", _slow_ref_open)

        t2 = time.perf_counter()
        tab._on_pick_ref()
        assert (time.perf_counter() - t2) * 1000.0 < 16.7
        assert not tab.btn_pick_ref.isEnabled()
        assert ref_started.wait(timeout=2.0)

        ref_release.set()
        _wait_until(qapp, lambda: tab.btn_pick_ref.isEnabled() and tab._ref_pil is not None)
        assert ref_threads[0] is not gui_thread
        assert "char_ref.png" in tab.lbl_ref_info.text()
    finally:
        tab.close()


def test_video_tab_async_io_handlers_non_blocking_and_worker_thread(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gui_thread = qapp.thread()
    tab = VideoGenTab(_make_mock_engine(), {"models": [], "text_encoders": [], "vaes": []}, {}, lambda: None)
    toasts: list[str] = []
    recoveries: list[tuple[RecoveryInfo, Any]] = []
    tab.toast_requested.connect(toasts.append)
    tab.recovery_requested.connect(lambda info, cb: recoveries.append((info, cb)))

    try:
        # 1) save_frame_png runs off GUI thread
        tab._history = [{"pil_videos": [[Image.new("RGB", (24, 24), (5, 10, 15))]]}]
        tab._step_idx = 0
        tab._vid_frame_idx = 0

        frame_started = threading.Event()
        frame_release = threading.Event()
        frame_threads: list[QThread | None] = []
        frame_out = tmp_path / "frame1.png"

        def _slow_frame_save(im: Image.Image, path: str | Path, metadata: dict[str, Any] | None = None) -> RecoveryInfo | None:
            frame_threads.append(QThread.currentThread())
            frame_started.set()
            assert frame_release.wait(timeout=5.0)
            return safe_save_image(im, path, metadata=metadata)

        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *_a, **_kw: (str(frame_out), "PNG Image (*.png)")))
        monkeypatch.setattr(video_tab_mod, "safe_save_image", _slow_frame_save)

        t0 = time.perf_counter()
        tab.save_frame_png()
        assert (time.perf_counter() - t0) * 1000.0 < 16.7
        assert frame_started.wait(timeout=2.0)

        frame_release.set()
        _wait_until(qapp, lambda: len(toasts) == 1)
        assert frame_out.is_file()
        assert frame_threads[0] is not gui_thread

        # 2) _on_browse_model runs classify_local_model off GUI thread
        browse_started = threading.Event()
        browse_release = threading.Event()
        browse_threads: list[QThread | None] = []
        fake_vid_ckpt = tmp_path / "wan22.gguf"

        def _slow_vid_classify(path: Path, **kwargs: Any) -> dict[str, Any]:
            browse_threads.append(QThread.currentThread())
            browse_started.set()
            assert browse_release.wait(timeout=5.0)
            return {"id": str(path), "name": "Wan 2.2 GGUF", "family": "wan", "arch": "wan"}

        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *_a, **_kw: (str(fake_vid_ckpt), "Models (*.gguf)")))
        monkeypatch.setattr(video_tab_mod, "classify_local_model", _slow_vid_classify)

        t1 = time.perf_counter()
        tab._on_browse_model()
        assert (time.perf_counter() - t1) * 1000.0 < 16.7
        assert not tab.btn_browse.isEnabled()
        assert browse_started.wait(timeout=2.0)

        browse_release.set()
        _wait_until(qapp, lambda: tab.btn_browse.isEnabled() and tab.selected_model_id() == str(fake_vid_ckpt))
        assert browse_threads[0] is not gui_thread

        # 3) _on_pick_start_frame runs safe_open_image off GUI thread
        start_img = tmp_path / "start_frame.png"
        Image.new("RGB", (24, 24), (20, 40, 60)).save(start_img)
        pick_started = threading.Event()
        pick_release = threading.Event()
        pick_threads: list[QThread | None] = []

        def _slow_pick_open(path: str | Path, *, convert_rgb: bool = True) -> tuple[Image.Image | None, RecoveryInfo | None]:
            pick_threads.append(QThread.currentThread())
            pick_started.set()
            assert pick_release.wait(timeout=5.0)
            return safe_open_image(path, convert_rgb=convert_rgb)

        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *_a, **_kw: (str(start_img), "Images (*.png)")))
        monkeypatch.setattr(video_tab_mod, "safe_open_image", _slow_pick_open)

        t2 = time.perf_counter()
        tab._on_pick_start_frame()
        assert (time.perf_counter() - t2) * 1000.0 < 16.7
        assert not tab.btn_pick_i2v.isEnabled()
        assert pick_started.wait(timeout=2.0)

        pick_release.set()
        _wait_until(qapp, lambda: tab.btn_pick_i2v.isEnabled() and tab._input_pil is not None)
        assert pick_threads[0] is not gui_thread
        assert "start_frame.png" in tab.lbl_i2v_info.text()
    finally:
        tab.close()


def test_model_insights_export_report_async_and_error_recovery(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _isolate_export_settings(tmp_path, monkeypatch)
    gui_thread = qapp.thread()
    drawer = ModelInsightsDrawer()
    toasts: list[str] = []
    recoveries: list[tuple[RecoveryInfo, Any]] = []
    drawer.toast_requested.connect(toasts.append)
    drawer.recovery_requested.connect(lambda info, cb: recoveries.append((info, cb)))

    try:
        drawer.set_forensics_report(_sample_forensics("report_model.safetensors"))
        report_out = tmp_path / "insights_report.txt"
        write_started = threading.Event()
        write_release = threading.Event()
        write_threads: list[QThread | None] = []
        orig_write_text = Path.write_text

        def _slow_write_text(self: Path, data: str, encoding: str | None = None, *args: Any, **kwargs: Any) -> int:
            if self == report_out:
                write_threads.append(QThread.currentThread())
                write_started.set()
                assert write_release.wait(timeout=5.0)
            return orig_write_text(self, data, encoding, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", _slow_write_text)
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *_a, **_kw: (str(report_out), "Text Report (*.txt)")),
        )

        t0 = time.perf_counter()
        drawer._on_export_report()
        assert (time.perf_counter() - t0) * 1000.0 < 16.7
        assert not drawer.btn_export_report.isEnabled()
        assert write_started.wait(timeout=2.0)

        write_release.set()
        _wait_until(qapp, lambda: drawer.btn_export_report.isEnabled() and len(toasts) == 1)
        assert report_out.is_file()
        assert "report_model.safetensors" in report_out.read_text(encoding="utf-8")
        assert write_threads[0] is not gui_thread
        assert export_service_mod.get_export_dir(export_service_mod.CATEGORY_REPORTS) == tmp_path

        # Error path emits recovery_requested and re-enables btn_export_report
        bad_path = tmp_path / "missing_dir" / "report.txt"
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *_a, **_kw: (str(bad_path), "Text Report (*.txt)")),
        )
        drawer._on_export_report()
        _wait_until(qapp, lambda: drawer.btn_export_report.isEnabled() and len(recoveries) == 1)
        assert recoveries[0][0].operation == "save_report"
        assert recoveries[0][1] == drawer._on_export_report
    finally:
        drawer.close()


def test_clearing_images_mid_flight_drops_stale_loads(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_png = tmp_path / "sample.png"
    Image.new("RGB", (16, 16), (90, 80, 70)).save(sample_png)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *_a, **_kw: (str(sample_png), "Images (*.png)")))

    # 1) ImageGenTab clear mid-flight
    img_started = threading.Event()
    img_release = threading.Event()

    def _blocked_open(path: str | Path, *, convert_rgb: bool = True) -> tuple[Image.Image | None, RecoveryInfo | None]:
        img_started.set()
        assert img_release.wait(timeout=5.0)
        return safe_open_image(path, convert_rgb=convert_rgb)

    monkeypatch.setattr(image_tab_mod, "safe_open_image", _blocked_open)
    img_tab = ImageGenTab(_make_mock_engine(), {"models": [], "text_encoders": [], "vaes": []}, {}, lambda: None)
    try:
        img_tab._on_pick_input_image()
        assert img_started.wait(timeout=2.0)
        img_tab._on_clear_input_image()
        assert img_tab.btn_pick_img.isEnabled()
        img_release.set()
        _wait_until(qapp, lambda: get_shared_ui_task_runner().active_count() == 0)
        assert img_tab._input_pil is None
        assert img_tab.lbl_input_img.text() == "None"
        assert img_tab.btn_pick_img.isEnabled()
    finally:
        img_release.set()
        img_tab.close()

    # 2) ComicTab clear ref mid-flight
    ref_started = threading.Event()
    ref_release = threading.Event()

    def _blocked_ref_open(path: str | Path, *, convert_rgb: bool = True) -> tuple[Image.Image | None, RecoveryInfo | None]:
        ref_started.set()
        assert ref_release.wait(timeout=5.0)
        return safe_open_image(path, convert_rgb=convert_rgb)

    monkeypatch.setattr(comic_tab_mod, "safe_open_image", _blocked_ref_open)
    comic_tab = ComicTab(_make_mock_engine(), {"models": []}, {}, lambda: None)
    try:
        comic_tab._on_pick_ref()
        assert ref_started.wait(timeout=2.0)
        comic_tab._on_clear_ref()
        assert comic_tab.btn_pick_ref.isEnabled()
        ref_release.set()
        _wait_until(qapp, lambda: get_shared_ui_task_runner().active_count() == 0)
        assert comic_tab._ref_pil is None
        assert comic_tab.lbl_ref_thumb.text() == "AUTO"
        assert comic_tab.btn_pick_ref.isEnabled()
    finally:
        ref_release.set()
        comic_tab.close()

    # 3) VideoGenTab clear start frame mid-flight
    vid_started = threading.Event()
    vid_release = threading.Event()

    def _blocked_vid_open(path: str | Path, *, convert_rgb: bool = True) -> tuple[Image.Image | None, RecoveryInfo | None]:
        vid_started.set()
        assert vid_release.wait(timeout=5.0)
        return safe_open_image(path, convert_rgb=convert_rgb)

    monkeypatch.setattr(video_tab_mod, "safe_open_image", _blocked_vid_open)
    vid_tab = VideoGenTab(_make_mock_engine(), {"models": [], "text_encoders": [], "vaes": []}, {}, lambda: None)
    try:
        vid_tab._on_pick_start_frame()
        assert vid_started.wait(timeout=2.0)
        vid_tab._on_clear_start_frame()
        assert vid_tab.btn_pick_i2v.isEnabled()
        vid_release.set()
        _wait_until(qapp, lambda: get_shared_ui_task_runner().active_count() == 0)
        assert vid_tab._input_pil is None
        assert vid_tab.lbl_i2v_thumb.text() == "T2V"
        assert vid_tab.btn_pick_i2v.isEnabled()
    finally:
        vid_release.set()
        vid_tab.close()


def test_closing_or_destroying_migrated_tabs_mid_flight_does_not_crash(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started_events = [threading.Event() for _ in range(4)]
    release_all = threading.Event()

    def _make_blocked_save(idx: int) -> Callable[..., RecoveryInfo | None]:
        def _fn(im: Image.Image, path: str | Path, metadata: dict[str, Any] | None = None) -> RecoveryInfo | None:
            started_events[idx].set()
            assert release_all.wait(timeout=5.0)
            return None
        return _fn

    monkeypatch.setattr(image_tab_mod, "safe_save_image", _make_blocked_save(0))
    monkeypatch.setattr(comic_tab_mod, "safe_save_image", _make_blocked_save(1))
    monkeypatch.setattr(video_tab_mod, "safe_save_image", _make_blocked_save(2))

    report_out = tmp_path / "closed_report.txt"
    orig_write_text = Path.write_text

    def _blocked_write(self: Path, data: str, encoding: str | None = None, *args: Any, **kwargs: Any) -> int:
        if self == report_out:
            started_events[3].set()
            assert release_all.wait(timeout=5.0)
            return len(data)
        return orig_write_text(self, data, encoding, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", _blocked_write)

    img_tab = ImageGenTab(_make_mock_engine(), {"models": [], "text_encoders": [], "vaes": []}, {}, lambda: None)
    img_tab._history = [{"pil_images": [Image.new("RGB", (16, 16), (0, 0, 0))]}]
    img_tab._step_idx = 0
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *_a, **_kw: (str(tmp_path / "a.png"), "")))
    img_tab.save_png()

    comic_tab = ComicTab(_make_mock_engine(), {"models": []}, {}, lambda: None)
    comic_tab._final_pils = [Image.new("RGB", (16, 16), (0, 0, 0))]
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *_a, **_kw: (str(tmp_path / "b.png"), "")))
    comic_tab._on_save_page()

    vid_tab = VideoGenTab(_make_mock_engine(), {"models": [], "text_encoders": [], "vaes": []}, {}, lambda: None)
    vid_tab._history = [{"pil_videos": [[Image.new("RGB", (16, 16), (0, 0, 0))]]}]
    vid_tab._step_idx = 0
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *_a, **_kw: (str(tmp_path / "c.png"), "")))
    vid_tab.save_frame_png()

    drawer = ModelInsightsDrawer()
    drawer.set_forensics_report(_sample_forensics("midflight.safetensors"))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *_a, **_kw: (str(report_out), "")))
    drawer._on_export_report()

    for ev in started_events:
        assert ev.wait(timeout=2.0)

    for widget in (img_tab, comic_tab, vid_tab, drawer):
        widget.close()
        shiboken_delete(widget)

    release_all.set()
    _wait_until(qapp, lambda: get_shared_ui_task_runner().active_count() == 0)
    qapp.processEvents()
