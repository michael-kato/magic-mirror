"""Regression tests for NegativeLoRASculptor locking, off-thread lifecycle ops, and signal-driven sculptor mutations."""
from __future__ import annotations

import ast
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import torch
from PySide6.QtCore import QEventLoop, Qt, QThread
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import magic_mirror
from native_runtime.cosmos_dit import CosmosImageDiT
from resource_guard import EvictResult, GuardPolicy, ResourceGuard, ResourceSnapshot, VramProcess
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.guard_dialog import SystemGuardDialog
from xray import ConceptXRayResult, NegativeLoRASculptor, SuppressionRule, discover_cross_attn_layers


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
            raise AssertionError("Timed out waiting for async Qt condition")
        app.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents, 10)


def _make_cosmos_pipe(num_blocks: int = 3) -> SimpleNamespace:
    dit = CosmosImageDiT(
        in_channels=16,
        out_channels=16,
        model_channels=32,
        num_blocks=num_blocks,
        num_heads=2,
        crossattn_emb_channels=16,
        adaln_lora_dim=16,
        concat_padding_mask=True,
    )
    return SimpleNamespace(transformer=dit)


def _make_xray_result(num_layers: int = 3, num_heads: int = 2) -> ConceptXRayResult:
    scores = np.linspace(0.1, 1.0, num_layers * num_heads, dtype=np.float32).reshape(num_layers, num_heads)
    return ConceptXRayResult(
        search_word="watermark",
        baseline_word="",
        layer_names=[f"block_{i}" for i in range(num_layers)],
        layer_heads=[num_heads] * num_layers,
        scores_raw=scores.copy(),
        scores_norm=scores,
        layer_scores=scores.mean(axis=1),
        top_regions=[
            {"layer_idx": num_layers - 1, "layer_name": f"block_{num_layers - 1}", "head_idx": num_heads - 1, "score": 1.0}
        ],
    )


# ---------------------------------------------------------------------------
# 1. NegativeLoRASculptor concurrent read/write/attach stress test
# ---------------------------------------------------------------------------


def test_sculptor_concurrent_read_write_attach_and_forward_stress() -> None:
    pipe = _make_cosmos_pipe(num_blocks=3)
    layers = discover_cross_attn_layers(pipe)
    layer0 = layers[0]
    d_out, d_in = layer0.to_v.weight.shape

    sc = NegativeLoRASculptor()
    sc.lora_weights[layer0.to_v_path] = (
        torch.ones((2, d_in), dtype=torch.float32) * 0.01,
        torch.ones((d_out, 2), dtype=torch.float32) * 0.01,
    )

    errors: list[BaseException] = []
    stop_event = threading.Event()

    def _mutator_rules() -> None:
        try:
            for i in range(80):
                sc.add_rule(SuppressionRule(erase=f"word_{i}", strength=0.8, rank=4, label=f"word_{i}"))
                if i % 3 == 0:
                    sc.pop_last_rule()
                if i % 10 == 0:
                    sc.remove_rule(0)
                if i % 25 == 0:
                    sc.clear_rules()
        except BaseException as exc:
            errors.append(exc)

    def _mutator_heads_and_flags() -> None:
        try:
            for i in range(80):
                sc.set_head_scale(i % len(layers), i % 2, 0.25 if i % 2 == 0 else 1.0)
                sc.set_dampen_settings(mode="zero" if i % 2 == 0 else "neighbors", enabled=(i % 3 != 0))
                sc.set_global_lora_scale(0.5 + (i % 5) * 0.1)
                if i % 15 == 0:
                    sc.reset_head_scales(reattach=False)
        except BaseException as exc:
            errors.append(exc)

    def _attacher() -> None:
        try:
            for i in range(50):
                if i % 4 == 0:
                    sc.clear_hooks()
                else:
                    sc.attach(pipe)
        except BaseException as exc:
            errors.append(exc)

    def _reader_and_forward() -> None:
        x = torch.randn((1, 4, d_in), dtype=torch.float32)
        try:
            while not stop_event.is_set():
                snap = sc.get_snapshot()
                assert isinstance(snap["rules"], list)
                assert isinstance(snap["head_scales"], dict)
                _ = sc.has_attached_hooks()
                with torch.inference_mode():
                    _ = layer0.to_v(x)
        except BaseException as exc:
            errors.append(exc)

    reader_t = threading.Thread(target=_reader_and_forward)
    workers = [
        threading.Thread(target=_mutator_rules),
        threading.Thread(target=_mutator_heads_and_flags),
        threading.Thread(target=_attacher),
    ]
    reader_t.start()
    for t in workers:
        t.start()
    for t in workers:
        t.join(timeout=10.0)
    stop_event.set()
    reader_t.join(timeout=5.0)

    assert errors == []
    sc.clear_hooks()
    assert sc.has_attached_hooks() is False
    # Verify no leaked PyTorch hooks remain on any cross-attn projection
    for layer in layers:
        assert len(layer.to_k._forward_hooks) == 0
        assert len(layer.to_v._forward_hooks) == 0


# ---------------------------------------------------------------------------
# 2. Static AST checks for separation of concerns & public API usage
# ---------------------------------------------------------------------------


def test_static_ast_no_direct_sculptor_writes_or_private_helpers_in_tabs() -> None:
    viewer_src = (ROOT / "tabs" / "model_viewer_tab.py").read_text(encoding="utf-8")
    sculpt_src = (ROOT / "tabs" / "sculpt_tab.py").read_text(encoding="utf-8")

    # No private brain3d / canvas references in ModelViewerTab
    assert "_sync_anim_timer" not in viewer_src
    assert "_friendly_layer_label" not in viewer_src

    # No private sculptor _handles inspection in tabs
    assert "._handles" not in viewer_src
    assert "._handles" not in sculpt_src

    mutating_methods = {
        "append",
        "pop",
        "clear",
        "set_head_scale",
        "reset_head_scales",
        "auto_shrink_hot_regions",
        "attach",
        "add_rule",
        "remove_rule",
        "pop_last_rule",
        "clear_rules",
        "set_global_lora_scale",
        "set_dampen_settings",
    }

    for rel_path, src in (("tabs/model_viewer_tab.py", viewer_src), ("tabs/sculpt_tab.py", sculpt_src)):
        tree = ast.parse(src)
        for node in ast.walk(tree):
            # Disallow direct attribute assignment on sculptor (e.g. sc.dampen_mode = ... or self.engine.sculptor.global_lora_scale = ...)
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Attribute) and target.attr in {
                        "dampen_mode",
                        "dampen_enabled",
                        "global_lora_scale",
                        "lora_enabled",
                        "rules",
                        "head_scales",
                        "lora_weights",
                    }:
                        target_obj = ast.unparse(target.value)
                        if "sculptor" in target_obj or target_obj == "sc":
                            raise AssertionError(f"Direct sculptor attribute write in {rel_path}: {ast.unparse(node)}")
            # Disallow mutating method calls on engine.sculptor
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in mutating_methods and "sculptor" in ast.unparse(node.func.value):
                    raise AssertionError(f"Direct sculptor mutation call in {rel_path}: {ast.unparse(node)}")


def test_static_ast_no_sync_lifecycle_or_probe_on_gui_thread() -> None:
    mm_tree = ast.parse((ROOT / "magic_mirror.py").read_text(encoding="utf-8"))
    window_cls = next(
        n for n in mm_tree.body if isinstance(n, ast.ClassDef) and n.name == "MagicMirrorWindow"
    )
    for fn in window_cls.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        if fn.name == "_unload_model_for_guard_dialog":
            # Explicitly executed inside UiTaskRunner on QThreadPool
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("unload_model", "set_device", "sample_now"):
                    raise AssertionError(
                        f"Synchronous {node.func.attr}() call on Qt thread in MagicMirrorWindow.{fn.name}: {ast.unparse(node)}"
                    )

    guard_tree = ast.parse((ROOT / "tabs" / "guard_dialog.py").read_text(encoding="utf-8"))
    dlg_cls = next(
        n for n in guard_tree.body if isinstance(n, ast.ClassDef) and n.name == "SystemGuardDialog"
    )
    for fn in dlg_cls.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        # Walk direct statements excluding nested worker closures submitted to UiTaskRunner
        for stmt in fn.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name.startswith("_run_"):
                continue
            for node in ast.walk(stmt):
                if isinstance(node, ast.FunctionDef) and node.name.startswith("_run_"):
                    continue
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr in ("unload_model", "sample_now"):
                        raise AssertionError(
                            f"Synchronous {node.func.attr}() call on Qt thread in SystemGuardDialog.{fn.name}: {ast.unparse(node)}"
                        )


# ---------------------------------------------------------------------------
# 3. Off-thread MagicMirrorWindow unload & device switching
# ---------------------------------------------------------------------------


def test_window_unload_model_runs_off_gui_thread_and_guards_busy(qapp: QApplication) -> None:
    win = magic_mirror.MagicMirrorWindow(device="cpu")
    try:
        gui_thread = qapp.thread()
        started = threading.Event()
        release = threading.Event()
        worker_threads: list[QThread | None] = []

        def _slow_unload(emit: Any = None) -> dict[str, Any]:
            worker_threads.append(QThread.currentThread())
            started.set()
            assert release.wait(timeout=5.0)
            win.engine.pipe = None
            win.engine.model_id = None
            return {"device": "cpu", "model_id": None, "capabilities": {}}

        win.engine.pipe = object()
        win.engine.model_id = "/tmp/demo.safetensors"
        win.engine.unload_model = _slow_unload

        t0 = time.perf_counter()
        win._unload_current_model()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert elapsed_ms < 50.0
        assert win._busy is True
        assert "Unloading" in win.lbl_active_model.text()
        assert started.wait(timeout=2.0)

        # Calling unload again while busy must be rejected without calling engine.unload_model
        win._show_toast = MagicMock()
        win._unload_current_model()
        win._show_toast.assert_called_once()

        release.set()
        _wait_until(qapp, lambda: not win._busy and win.engine.pipe is None)
        assert len(worker_threads) == 1
        assert worker_threads[0] is not gui_thread
        assert "No model loaded" in win.lbl_active_model.text()
    finally:
        release.set()
        win.close()
        qapp.processEvents()


def test_window_set_device_runs_off_gui_thread_and_recovers_on_error(qapp: QApplication) -> None:
    win = magic_mirror.MagicMirrorWindow(device="cpu")
    try:
        gui_thread = qapp.thread()
        started = threading.Event()
        release = threading.Event()
        worker_threads: list[QThread | None] = []
        sample_threads: list[QThread | None] = []

        orig_sample = win.guard.sample_now

        def _tracked_sample() -> ResourceSnapshot:
            sample_threads.append(QThread.currentThread())
            return orig_sample()

        def _slow_set_device(requested: str) -> dict[str, Any]:
            worker_threads.append(QThread.currentThread())
            started.set()
            assert release.wait(timeout=5.0)
            if requested == "auto":
                raise RuntimeError("GPU busy")
            return {"device": "cpu", "device_name": "CPU", "model_id": None, "capabilities": {}}

        win.guard.sample_now = _tracked_sample
        win.engine.set_device = _slow_set_device
        win._show_toast = MagicMock()

        idx_gpu = win.combo_device.findData("auto")
        assert idx_gpu >= 0

        t0 = time.perf_counter()
        win.combo_device.setCurrentIndex(idx_gpu)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert elapsed_ms < 50.0
        assert win._busy is True
        assert win.combo_device.isEnabled() is False
        assert started.wait(timeout=2.0)

        release.set()
        _wait_until(qapp, lambda: not win._busy)

        assert len(worker_threads) == 1
        assert worker_threads[0] is not gui_thread
        # Error recovery restores selector back to CPU and shows toast
        assert win.combo_device.currentData() == "cpu"
        assert win.combo_device.isEnabled() is True
        win._show_toast.assert_called()
        assert "Cannot switch device right now: GPU busy" in win._show_toast.call_args[0][0]
        assert all(t is not gui_thread for t in sample_threads)
    finally:
        release.set()
        win.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 4. SystemGuardDialog async unload, off-thread sample_now, and early close
# ---------------------------------------------------------------------------


def test_guard_dialog_unload_and_evict_sample_now_off_gui_thread(qapp: QApplication) -> None:
    gui_thread = qapp.thread()
    unload_started = threading.Event()
    unload_release = threading.Event()
    sample_threads: list[QThread | None] = []
    unload_threads: list[QThread | None] = []
    sample_values = iter([4.0, 10.5, 10.5, 14.0])

    guard = ResourceGuard(GuardPolicy())

    def _tracked_sample() -> ResourceSnapshot:
        sample_threads.append(QThread.currentThread())
        free = next(sample_values, 14.0)
        return ResourceSnapshot(
            timestamp=time.time(),
            vram_total_gb=16.0,
            vram_used_gb=16.0 - free,
            vram_free_gb=free,
            ram_total_gb=64.0,
            ram_avail_gb=32.0,
            health="ok",
        )

    guard.sample_now = _tracked_sample

    fake_engine = SimpleNamespace(
        pipe=object(),
        model_id="Cosmos.safetensors",
        get_status=lambda: {"device": "cuda", "model_id": "Cosmos.safetensors"},
    )

    def _slow_unload() -> dict[str, Any]:
        unload_threads.append(QThread.currentThread())
        unload_started.set()
        assert unload_release.wait(timeout=5.0)
        fake_engine.pipe = None
        fake_engine.model_id = None
        return {"model_id": None}

    sample_proc = VramProcess(
        pid=8123,
        name="python",
        cmdline="python other.py",
        vram_bytes=4 * 1024**3,
        source="kfd",
        uid=1000,
        is_self=False,
        is_protected=False,
        can_signal=True,
        reason="User GPU app",
    )

    dlg = SystemGuardDialog(
        fake_engine,
        guard,
        unload_model_cb=_slow_unload,
        vram_scanner=lambda: [sample_proc],
        vram_evictor=lambda pids, force=False, wait_s=2.0: [
            EvictResult(pid, "python", 4 * 1024**3, "exited", "Terminated") for pid in pids
        ],
        confirm_evict=False,
    )
    try:
        _wait_until(qapp, lambda: dlg.tbl_vram_procs.rowCount() == 1 and dlg.btn_refresh_vram.isEnabled())
        vram_events: list[str] = []
        dlg.vram_changed.connect(vram_events.append)

        t0 = time.perf_counter()
        dlg.btn_unload_mirror.click()
        click_ms = (time.perf_counter() - t0) * 1000.0
        assert click_ms < 50.0
        assert dlg.btn_unload_mirror.isEnabled() is False
        assert dlg.btn_evict_selected.isEnabled() is False
        assert unload_started.wait(timeout=2.0)

        unload_release.set()
        _wait_until(qapp, lambda: bool(vram_events) and not dlg._unload_busy)
        assert dlg.btn_unload_mirror.isEnabled() is False
        assert "+6.50 GB" in dlg.lbl_evict_result.text()
        assert len(unload_threads) == 1 and unload_threads[0] is not gui_thread

        # Also verify _evict_targets runs before/after sample_now off GUI thread
        dlg.tbl_vram_procs.item(0, 0).setCheckState(Qt.CheckState.Checked)
        dlg.btn_evict_selected.click()
        _wait_until(qapp, lambda: len(vram_events) == 2 and dlg.btn_evict_selected.isEnabled())
        assert "+3.50 GB" in dlg.lbl_evict_result.text()
        assert len(sample_threads) >= 4
        assert all(t is not gui_thread for t in sample_threads)
    finally:
        unload_release.set()
        dlg.close()


def test_guard_dialog_close_mid_unload_skips_callback(qapp: QApplication) -> None:
    started = threading.Event()
    release = threading.Event()
    vram_events: list[str] = []

    guard = ResourceGuard(GuardPolicy())
    fake_engine = SimpleNamespace(
        pipe=object(),
        model_id="Cosmos.safetensors",
        get_status=lambda: {"device": "cpu", "model_id": "Cosmos.safetensors"},
    )

    def _blocking_unload() -> dict[str, Any]:
        started.set()
        release.wait(timeout=5.0)
        return {"model_id": None}

    dlg = SystemGuardDialog(
        fake_engine,
        guard,
        unload_model_cb=_blocking_unload,
        vram_scanner=lambda: [],
        confirm_evict=False,
    )
    dlg.vram_changed.connect(vram_events.append)
    dlg.btn_unload_mirror.click()
    assert started.wait(timeout=2.0)

    # Close dialog before unload completes; callback must be skipped cleanly
    dlg.close()
    release.set()
    time.sleep(0.1)
    qapp.processEvents()
    assert vram_events == []


# ---------------------------------------------------------------------------
# 5. Signal-driven sculptor mutations via MagicMirrorWindow
# ---------------------------------------------------------------------------


def test_sculpt_and_viewer_signals_route_through_window_and_attach_on_worker(qapp: QApplication) -> None:
    win = magic_mirror.MagicMirrorWindow(device="cpu")
    try:
        gui_thread = qapp.thread()
        pipe = _make_cosmos_pipe(num_blocks=3)
        win.engine.pipe = pipe
        win.engine.model_id = "cosmos-test"

        attach_threads: list[QThread | None] = []
        orig_attach = win.engine.sculptor.attach

        def _tracked_attach(p: Any) -> None:
            attach_threads.append(QThread.currentThread())
            orig_attach(p)

        win.engine.sculptor.attach = _tracked_attach

        # 1) ModelViewerTab auto-shrink emits signal -> Window mutates sculptor & attaches on MirrorWorker
        xray = _make_xray_result(num_layers=3, num_heads=2)
        win.viewer_tab.set_xray_2d_result(xray)
        win.viewer_tab.spin_auto_pct.setValue(35)
        win.viewer_tab.slider_brush_scale.setValue(25)
        win.viewer_tab._on_auto_shrink_clicked()
        _wait_until(qapp, lambda: not win._busy and len(attach_threads) >= 1)
        assert win.engine.sculptor.get_head_scales()
        assert win.engine.sculptor.has_attached_hooks() is True
        assert all(t is not gui_thread for t in attach_threads)

        # 2) ModelViewerTab dampen settings change routes via signal
        win.viewer_tab.combo_dampen_mode.setCurrentIndex(win.viewer_tab.combo_dampen_mode.findData("zero"))
        _wait_until(qapp, lambda: not win._busy)
        assert win.engine.sculptor.get_snapshot()["dampen_mode"] == "zero"

        # 3) SculptTab global scale change routes via signal
        win.sculpt_tab.slider_scale.setValue(75)
        qapp.processEvents()
        assert win.engine.sculptor.get_snapshot()["global_lora_scale"] == pytest.approx(0.75)

        # 4) SculptTab reset heads routes via signal & reattaches on MirrorWorker
        prev_attaches = len(attach_threads)
        win.sculpt_tab._on_reset_heads()
        _wait_until(qapp, lambda: not win._busy and len(attach_threads) > prev_attaches)
        assert win.engine.sculptor.get_head_scales() == {}
        assert win.engine.sculptor.has_attached_hooks() is False
        assert all(t is not gui_thread for t in attach_threads)

        # 5) SculptTab add / remove / clear rules route via signals & enforce busy guard
        win._start_rebuild_lora = MagicMock()
        win.sculpt_tab.edit_erase.setText("watermark")
        win.sculpt_tab._on_add_rule()
        assert len(win.engine.sculptor.get_rules()) == 1
        assert win.engine.sculptor.get_rules()[0].erase == "watermark"
        assert win._start_rebuild_lora.call_count == 1

        # Busy blocks further mutations
        win._set_busy(True)
        win.sculpt_tab.edit_erase.setText("blocked")
        win.sculpt_tab._on_add_rule()
        assert len(win.engine.sculptor.get_rules()) == 1
        win._set_busy(False)

        win.sculpt_tab._on_clear_rules()
        assert win.engine.sculptor.get_rules() == []
        assert win._start_rebuild_lora.call_count == 2
    finally:
        win.close()
        qapp.processEvents()
