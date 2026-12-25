"""
Headless PySide6 unit & regression tests for Embedding3DCanvas timer gating,
tab deactivation lifecycle, and per-frame rendering optimizations.

Run with:
    QT_QPA_PLATFORM=offscreen pytest -v tests/test_brain3d_timer_and_perf.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from brain3d import CAT_COLORS, Embedding3DCanvas
from magic_mirror import MagicMirrorWindow
from model_atlas import EmbeddingAtlas
from tabs.model_viewer_tab import ModelViewerTab


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_synthetic_atlas(n: int = 120) -> EmbeddingAtlas:
    rng = np.random.default_rng(42)
    cats = list(CAT_COLORS.keys())
    words = [f"concept_{i:03d}" for i in range(n)]
    categories = [cats[i % len(cats)] for i in range(n)]
    coords = rng.uniform(-1.25, 1.25, (n, 3)).astype(np.float32)
    energy = rng.uniform(0.1, 1.0, n).astype(np.float32)
    return EmbeddingAtlas(
        model_key="synthetic_test",
        words=words,
        categories=categories,
        embeddings=torch.zeros((n, 4), dtype=torch.float32),
        raw_mean=torch.zeros((1, 4), dtype=torch.float32),
        weight_energy=energy,
        global_coords=coords,
        pca_basis=torch.zeros((4, 3), dtype=torch.float32),
        pca_scales=np.ones((3,), dtype=np.float32),
    )


def _spin_event_loop(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def test_hidden_canvas_timer_is_stopped_and_zero_ticks(qapp: QApplication) -> None:
    canvas = Embedding3DCanvas()
    assert not canvas._anim_timer.isActive()

    tick_count = 0
    paint_count = 0
    orig_tick = canvas._on_tick
    orig_paint = canvas.paintEvent

    def counted_tick() -> None:
        nonlocal tick_count
        tick_count += 1
        orig_tick()

    def counted_paint(ev) -> None:
        nonlocal paint_count
        paint_count += 1
        orig_paint(ev)

    canvas._anim_timer.timeout.disconnect()
    canvas._on_tick = counted_tick  # type: ignore[method-assign]
    canvas._anim_timer.timeout.connect(canvas._on_tick)
    canvas.paintEvent = counted_paint  # type: ignore[method-assign]

    _spin_event_loop(500)
    assert not canvas._anim_timer.isActive()
    assert tick_count == 0
    assert paint_count == 0

    # Showing starts the animation timer; hiding stops both anim & settle timers
    canvas.show()
    qapp.processEvents()
    assert canvas._anim_timer.isActive()

    canvas._settle_timer.start()
    assert canvas._settle_timer.isActive()

    canvas.hide()
    qapp.processEvents()
    assert not canvas._anim_timer.isActive()
    assert not canvas._settle_timer.isActive()


def test_orbit_toggle_stops_and_restarts_timer_on_idle_visible_canvas(qapp: QApplication) -> None:
    class _DummyEngine:
        pipe = None
        model_id = ""

    tab = ModelViewerTab(_DummyEngine())
    tab.show()
    qapp.processEvents()

    try:
        # Initially visible with Orbit checked -> timer active
        assert tab.chk_autorot.isChecked()
        assert tab.canvas._anim_timer.isActive()

        # Toggling Orbit off on an idle visible canvas stops _anim_timer
        tab.chk_autorot.setChecked(False)
        qapp.processEvents()
        assert not tab.canvas.auto_rotate
        assert not tab.canvas._anim_timer.isActive()

        # Toggling Orbit back on restarts _anim_timer
        tab.chk_autorot.setChecked(True)
        qapp.processEvents()
        assert tab.canvas.auto_rotate
        assert tab.canvas._anim_timer.isActive()
    finally:
        tab.hide()
        tab.close()


def test_hidden_state_mutations_keep_timers_stopped_until_show(qapp: QApplication) -> None:
    canvas = Embedding3DCanvas()
    atlas = _make_synthetic_atlas(40)
    canvas.set_atlas(atlas)

    # Triggering animation-relevant state changes while hidden must not start timers
    canvas.set_auto_rotate(True)
    canvas.set_generating(True)
    canvas.set_search_text("concept_001")
    canvas.set_heatmap_query_result({"query": "concept_001", "heat": atlas.weight_energy})
    canvas.reset_camera()

    assert not canvas.isVisible()
    assert not canvas._anim_timer.isActive()
    assert not canvas._settle_timer.isActive()

    # Once shown, animation timer starts automatically
    canvas.show()
    qapp.processEvents()
    assert canvas._anim_timer.isActive()

    canvas.hide()
    qapp.processEvents()
    assert not canvas._anim_timer.isActive()


def test_magic_mirror_window_tab_switch_gates_viewer_timer(qapp: QApplication) -> None:
    win = MagicMirrorWindow()
    try:
        # Startup tab is Image Generation (index 0); Model Viewer canvas must stay paused
        assert win.tabs.currentWidget() is win.image_tab
        assert not win.viewer_tab.canvas._anim_timer.isActive()

        win.show()
        qapp.processEvents()
        assert not win.viewer_tab.canvas._anim_timer.isActive()

        # Track on_deactivated calls on viewer_tab
        deactivated_calls = 0
        orig_deactivated = win.viewer_tab.on_deactivated

        def counted_deactivated() -> None:
            nonlocal deactivated_calls
            deactivated_calls += 1
            orig_deactivated()

        win.viewer_tab.on_deactivated = counted_deactivated  # type: ignore[method-assign]

        # Switch to Model Viewer 3D -> timer starts
        win.switch_to_tab("model_viewer")
        qapp.processEvents()
        assert win.tabs.currentWidget() is win.viewer_tab
        assert win.viewer_tab.canvas._anim_timer.isActive()

        # Start settle timer as if user just dragged/zoomed, then switch away
        win.viewer_tab.canvas._settle_timer.start()
        assert win.viewer_tab.canvas._settle_timer.isActive()

        win.switch_to_tab("image_gen")
        qapp.processEvents()
        assert win.tabs.currentWidget() is win.image_tab
        assert deactivated_calls == 1
        assert not win.viewer_tab.canvas._anim_timer.isActive()
        assert not win.viewer_tab.canvas._settle_timer.isActive()
    finally:
        win.guard.stop_polling()
        win._thread.quit()
        win._thread.wait(2000)
        win.close()


def test_project_batch_matches_scalar_and_caches_background(qapp: QApplication) -> None:
    canvas = Embedding3DCanvas()
    canvas.resize(800, 600)
    canvas.yaw = 0.73
    canvas.pitch = -0.31
    canvas.distance = 2.9
    canvas.pan_x = 14.5
    canvas.pan_y = -9.25

    rng = np.random.default_rng(99)
    coords = rng.uniform(-1.5, 1.5, (50, 3))
    trig = canvas._camera_trig()
    sx_b, sy_b, sz_b, sc_b = canvas._project_batch(coords, 800.0, 600.0, trig)

    for i in range(len(coords)):
        sx, sy, sz, sc = canvas._project(
            float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2]), 800.0, 600.0, trig
        )
        assert sx_b[i] == pytest.approx(sx, rel=1e-9, abs=1e-9)
        assert sy_b[i] == pytest.approx(sy, rel=1e-9, abs=1e-9)
        assert sz_b[i] == pytest.approx(sz, rel=1e-9, abs=1e-9)
        assert sc_b[i] == pytest.approx(sc, rel=1e-9, abs=1e-9)

    # Background pixmap cache reuses same QPixmap for identical size and rebuilds on resize
    bg1 = canvas._get_bg_pixmap(800, 600)
    bg2 = canvas._get_bg_pixmap(800, 600)
    assert bg1 is bg2
    bg3 = canvas._get_bg_pixmap(900, 640)
    assert bg3 is not bg1
    assert (bg3.width(), bg3.height()) == (900, 640)

    # Verify painting in all 3 view modes succeeds cleanly on synthetic atlas
    atlas = _make_synthetic_atlas(120)
    canvas.set_atlas(atlas)
    canvas.set_heatmap_query_result(
        {
            "query": "concept_005",
            "heat": atlas.weight_energy,
            "nbr_indices": list(range(20)),
            "nbr_coords": atlas.global_coords[:20],
        }
    )
    canvas.show()
    try:
        for mode in ("embedding", "neighborhood", "layers"):
            canvas.set_view_mode(mode)
            canvas.repaint()
    finally:
        canvas.hide()
