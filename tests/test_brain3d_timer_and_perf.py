"""
Headless PySide6 unit & regression tests for Embedding3DCanvas timer gating,
tab deactivation lifecycle, and per-frame rendering optimizations.

Run with:
    QT_QPA_PLATFORM=offscreen pytest -v tests/test_brain3d_timer_and_perf.py
"""
from __future__ import annotations

import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import torch
from PIL import Image
from PySide6.QtCore import QEvent, QEventLoop, QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QMouseEvent
from PySide6.QtWidgets import QApplication

import brain3d
from brain3d import CAT_COLORS, Embedding3DCanvas
from magic_mirror import MagicMirrorWindow
from model_atlas import EmbeddingAtlas
from reverse_lens import AxisDecoding, HeadDictionaryEntry, ModelDictionaryResult
from tabs.model_viewer_tab import ModelViewerTab
from xray import ConceptXRayResult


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


class _CountingWordList(list):
    """List subclass that increments a counter each time it is iterated."""

    def __init__(self, items, counter: list[int]) -> None:
        super().__init__(items)
        self._counter = counter

    def __iter__(self):
        self._counter[0] += 1
        return super().__iter__()


def _make_synthetic_dict(
    n_layers: int = 6,
    n_heads: int = 8,
    scan_counter: list[int] | None = None,
    keyword: str = "neon",
) -> ModelDictionaryResult:
    layer_names = [f"blocks.{li}.attn2" for li in range(n_layers)]
    layer_heads = [n_heads] * n_layers
    entries: list[HeadDictionaryEntry] = []
    entry_map: dict[tuple[int, int], HeadDictionaryEntry] = {}
    vec = np.zeros(4, dtype=np.float32)

    for li in range(n_layers):
        for hi in range(n_heads):
            pos_raw = [(keyword if (li == 1 and hi == 2) else f"pos_{li}_{hi}", 0.2), ("aurora", 0.12)]
            neg_raw = [("forest" if (li == 2 and hi == 3) else f"neg_{li}_{hi}", -0.15)]
            pos_words = _CountingWordList(pos_raw, scan_counter) if scan_counter is not None else pos_raw
            neg_words = _CountingWordList(neg_raw, scan_counter) if scan_counter is not None else neg_raw
            ax = AxisDecoding(
                axis_idx=0,
                singular_value=1.0,
                energy_fraction=1.0,
                pos_words=pos_words,
                neg_words=neg_words,
                vector=vec,
            )
            entry = HeadDictionaryEntry(
                layer_idx=li,
                layer_name=layer_names[li],
                head_idx=hi,
                total_energy=0.5 + 0.1 * (li + hi),
                axes=[ax],
            )
            entries.append(entry)
            entry_map[(li, hi)] = entry

    return ModelDictionaryResult(
        mode="concept_atlas",
        vocab_size=32,
        text_dim=4,
        layer_names=layer_names,
        layer_heads=layer_heads,
        entries=entries,
        entry_map=entry_map,
    )


def test_orb_sprite_cache_reuses_pixmaps_and_allocates_zero_radial_gradients_steady_state(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    canvas = Embedding3DCanvas()
    canvas.resize(640, 480)

    # Quantized RGB buckets reuse identical QPixmap instances
    p1 = canvas._get_orb_pixmap(QColor(120, 114, 250))
    p2 = canvas._get_orb_pixmap(QColor(125, 118, 244))
    p3 = canvas._get_orb_pixmap(QColor(144, 114, 250))
    assert p1 is p2
    assert p3 is not p1

    # Cache memory is bounded (capped at 256 quantized entries)
    for r in range(0, 256, 16):
        for g in range(0, 256, 16):
            for b in (0, 16):
                canvas._get_orb_pixmap(QColor(r, g, b))
    assert len(canvas._orb_cache) <= 256

    # Steady-state Layers mode repaints allocate zero QRadialGradient instances after warm-up
    dict_res = _make_synthetic_dict(n_layers=6, n_heads=8)
    canvas.set_scene_data(dict_res, None, None, {(0, 0): 0.4}, set())
    canvas.set_search_text("neon")
    canvas.set_view_mode("layers")
    canvas.show()
    try:
        # Warm up background, halo, and orb caches
        canvas.repaint()
        assert len(canvas._orb_cache) > 0

        grad_calls = 0
        orig_grad = brain3d.QRadialGradient

        def counting_grad(*args, **kwargs):
            nonlocal grad_calls
            grad_calls += 1
            return orig_grad(*args, **kwargs)

        monkeypatch.setattr(brain3d, "QRadialGradient", counting_grad)

        for _ in range(3):
            canvas.yaw += 0.05
            canvas.repaint()
        assert grad_calls == 0
    finally:
        canvas.hide()


def test_layers_scene_uses_project_batch_and_matches_scalar_projection(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    canvas = Embedding3DCanvas()
    canvas.resize(800, 600)
    canvas.yaw = 0.61
    canvas.pitch = -0.28
    canvas.distance = 3.4
    canvas.pan_x = 11.0
    canvas.pan_y = -7.5

    dict_res = _make_synthetic_dict(n_layers=6, n_heads=8)
    canvas.set_scene_data(dict_res, None, None, {}, set())
    canvas.set_view_mode("layers")

    batch_calls = 0
    scalar_calls = 0
    orig_batch = canvas._project_batch
    orig_scalar = canvas._project

    def wrapped_batch(*args, **kwargs):
        nonlocal batch_calls
        batch_calls += 1
        return orig_batch(*args, **kwargs)

    def wrapped_scalar(*args, **kwargs):
        nonlocal scalar_calls
        scalar_calls += 1
        return orig_scalar(*args, **kwargs)

    monkeypatch.setattr(canvas, "_project_batch", wrapped_batch)
    monkeypatch.setattr(canvas, "_project", wrapped_scalar)

    trig = canvas._camera_trig()
    items, _hits = canvas._build_layers_scene(800.0, 600.0, trig)
    assert batch_calls == 1
    assert scalar_calls == 0

    # Verify screen coordinates match scalar _project within floating-point tolerance
    n_layers = len(dict_res.layer_names)
    y_span = 1.95
    segs = 44
    ring_items = [it for it in items if it["kind"] == "ring"]
    orb_items = [it for it in items if it["kind"] == "orb"]
    assert len(ring_items) == n_layers
    assert len(orb_items) == n_layers * 8

    orb_idx = 0
    for li in range(n_layers):
        frac = li / max(1, n_layers - 1)
        y = -y_span * 0.5 + frac * y_span
        radius = 0.88 + 0.16 * math.cos(frac * math.pi * 2.0)

        ring_pts = ring_items[li]["pts"]
        assert len(ring_pts) == segs + 1
        for si in range(segs + 1):
            ang = (si / segs) * math.pi * 2.0
            sx, sy, _sz, _sc = orig_scalar(math.cos(ang) * radius, y, math.sin(ang) * radius, 800.0, 600.0, trig)
            assert ring_pts[si].x() == pytest.approx(sx, rel=1e-9, abs=1e-9)
            assert ring_pts[si].y() == pytest.approx(sy, rel=1e-9, abs=1e-9)

        for hi in range(dict_res.layer_heads[li]):
            ang = (hi / max(1, dict_res.layer_heads[li])) * math.pi * 2.0 + li * 0.18
            sx, sy, sz, _sc = orig_scalar(math.cos(ang) * radius, y, math.sin(ang) * radius, 800.0, 600.0, trig)
            orb = orb_items[orb_idx]
            assert orb["pos"].x() == pytest.approx(sx, rel=1e-9, abs=1e-9)
            assert orb["pos"].y() == pytest.approx(sy, rel=1e-9, abs=1e-9)
            assert orb["z"] == pytest.approx(sz, rel=1e-9, abs=1e-9)
            orb_idx += 1


def test_head_heat_caches_scans_and_invalidates_on_state_updates(qapp: QApplication) -> None:
    scan_counter = [0]
    dict_res = _make_synthetic_dict(n_layers=4, n_heads=6, scan_counter=scan_counter, keyword="neon")
    canvas = Embedding3DCanvas()
    canvas.set_scene_data(dict_res, None, None, {}, set())
    canvas.set_view_mode("layers")
    canvas.set_search_text("neon")

    # First frame scans head keywords once
    canvas._build_layers_scene(800.0, 600.0)
    scans_after_first = scan_counter[0]
    assert scans_after_first > 0
    assert canvas._head_heat(1, 2, dict_res.entry_map[(1, 2)]) == pytest.approx(1.0)
    assert canvas._head_heat(0, 0, dict_res.entry_map[(0, 0)]) == pytest.approx(0.0)

    # Subsequent frames with unchanged query/dict perform zero keyword scans
    canvas._build_layers_scene(800.0, 600.0)
    canvas._build_layers_scene(800.0, 600.0)
    assert scan_counter[0] == scans_after_first

    # Updating search text invalidates cache and recomputes heat
    canvas.set_search_text("forest")
    assert canvas._head_heat(2, 3, dict_res.entry_map[(2, 3)]) == pytest.approx(0.4)
    assert canvas._head_heat(1, 2, dict_res.entry_map[(1, 2)]) == pytest.approx(0.0)
    assert scan_counter[0] > scans_after_first

    # Updating heatmap query result invalidates cache
    scans_before_query = scan_counter[0]
    canvas.set_heatmap_query_result({"query": "neon", "heat": None})
    assert canvas._head_heat(1, 2, dict_res.entry_map[(1, 2)]) == pytest.approx(1.0)
    assert scan_counter[0] > scans_before_query

    # Updating scene data invalidates cache and refreshes precomputed metadata
    dict_res2 = _make_synthetic_dict(n_layers=4, n_heads=6, keyword="crimson")
    canvas.set_scene_data(dict_res2, None, None, {}, set())
    assert canvas._head_heat(1, 2, dict_res2.entry_map[(1, 2)]) == pytest.approx(0.0)
    assert "crimson" in canvas._head_short_words[(1, 2)]


def test_embedding_scene_reuses_cached_float64_coords_and_updates_on_switch(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    canvas = Embedding3DCanvas()
    canvas.resize(800, 600)
    atlas1 = _make_synthetic_atlas(120)
    canvas.set_atlas(atlas1)

    assert canvas._atlas_coords_f64 is not None
    assert canvas._atlas_coords_f64.dtype == np.float64
    assert canvas._atlas_coords_f64.flags["C_CONTIGUOUS"]

    nbr_indices = list(range(20))
    nbr_coords = atlas1.global_coords[:20].copy()
    canvas.set_heatmap_query_result(
        {
            "query": "concept_005",
            "heat": atlas1.weight_energy,
            "nbr_indices": nbr_indices,
            "nbr_coords": nbr_coords,
        }
    )
    assert canvas._nbr_coords_f64 is not None
    assert canvas._nbr_coords_f64.dtype == np.float64
    assert canvas._nbr_coords_f64.flags["C_CONTIGUOUS"]

    # Track arrays passed to _project_batch and ensure np.asarray is not called on global_coords
    passed_arrays: list[np.ndarray] = []
    orig_batch = canvas._project_batch

    def capturing_batch(coords, w, h, trig=None):
        passed_arrays.append(coords)
        return orig_batch(coords, w, h, trig)

    orig_asarray = np.asarray
    global_coords_asarray_calls = 0

    def guarded_asarray(a, *args, **kwargs):
        nonlocal global_coords_asarray_calls
        if a is atlas1.global_coords or (isinstance(a, np.ndarray) and a.base is atlas1.global_coords):
            global_coords_asarray_calls += 1
        return orig_asarray(a, *args, **kwargs)

    monkeypatch.setattr(canvas, "_project_batch", capturing_batch)
    monkeypatch.setattr(brain3d.np, "asarray", guarded_asarray)

    canvas.set_view_mode("embedding")
    canvas._build_embedding_scene(800.0, 600.0)
    canvas._build_embedding_scene(800.0, 600.0)
    assert global_coords_asarray_calls == 0
    assert passed_arrays[-1] is canvas._atlas_coords_f64

    canvas.set_view_mode("neighborhood")
    canvas._build_embedding_scene(800.0, 600.0)
    assert passed_arrays[-1] is canvas._nbr_coords_f64

    # Switching atlases updates cached coordinates immediately
    atlas2 = _make_synthetic_atlas(60)
    canvas.set_atlas(atlas2)
    assert canvas._atlas_coords_f64 is not None
    assert len(canvas._atlas_coords_f64) == 60
    canvas.set_view_mode("embedding")
    canvas._build_embedding_scene(800.0, 600.0)
    assert passed_arrays[-1] is canvas._atlas_coords_f64


def _make_synthetic_xray(
    n_layers: int = 4,
    n_heads: int = 6,
    *,
    peak_score: float = 0.85,
    search_word: str = "neon",
) -> ConceptXRayResult:
    scores_norm = np.full((n_layers, n_heads), min(0.2, peak_score), dtype=np.float32)
    scores_norm[1, 2] = peak_score
    return ConceptXRayResult(
        search_word=search_word,
        baseline_word="",
        layer_names=[f"blocks.{li}.attn2" for li in range(n_layers)],
        layer_heads=[n_heads] * n_layers,
        scores_norm=scores_norm,
        scores_raw=scores_norm.copy(),
        layer_scores=scores_norm.max(axis=1),
        top_regions=[],
    )


def test_static_embedding_and_neighborhood_scenes_stay_idle_after_search_query_and_xray(
    qapp: QApplication,
) -> None:
    canvas = Embedding3DCanvas()
    canvas.resize(640, 480)
    atlas = _make_synthetic_atlas(80)
    canvas.set_atlas(atlas)
    canvas.set_auto_rotate(False)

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

    hot_xray = _make_synthetic_xray(peak_score=0.9)
    nbr_indices = list(range(16))
    nbr_coords = atlas.global_coords[:16].copy()

    canvas.show()
    qapp.processEvents()
    try:
        for mode in ("embedding", "neighborhood"):
            canvas.set_view_mode(mode)
            qapp.processEvents()
            assert not canvas._anim_timer.isActive()

            # 1) Search text update paints once and leaves timer stopped
            paints_before = paint_count
            canvas.set_search_text("concept_005")
            qapp.processEvents()
            assert paint_count >= paints_before + 1
            assert not canvas._anim_timer.isActive()

            # 2) Heatmap query update paints once and leaves timer stopped
            paints_before = paint_count
            canvas.set_heatmap_query_result(
                {
                    "query": "concept_005",
                    "heat": atlas.weight_energy,
                    "nbr_indices": nbr_indices,
                    "nbr_coords": nbr_coords,
                }
            )
            qapp.processEvents()
            assert paint_count >= paints_before + 1
            assert not canvas._anim_timer.isActive()

            # 3) Loading X-Ray data via set_scene_data paints once and leaves timer stopped
            paints_before = paint_count
            canvas.set_scene_data(None, hot_xray, None, {}, set(), atlas=atlas)
            qapp.processEvents()
            assert paint_count >= paints_before + 1
            assert not canvas._anim_timer.isActive()

            # Spinning the event loop for 300 ms must produce 0 ticks and 0 extra repaints
            tick_count = 0
            paints_idle_start = paint_count
            _spin_event_loop(300)
            assert not canvas._anim_timer.isActive()
            assert tick_count == 0
            assert paint_count == paints_idle_start
    finally:
        canvas.hide()


def test_layers_mode_timer_gates_on_hot_heads_generating_and_view_mode_switches(
    qapp: QApplication,
) -> None:
    canvas = Embedding3DCanvas()
    canvas.resize(640, 480)
    atlas = _make_synthetic_atlas(40)
    canvas.set_atlas(atlas)
    canvas.set_auto_rotate(False)
    canvas.set_view_mode("layers")

    cold_xray = _make_synthetic_xray(peak_score=0.45)
    hot_xray = _make_synthetic_xray(peak_score=0.75)

    canvas.show()
    qapp.processEvents()
    try:
        # Demo layers scene with auto_rotate=False and is_generating=False stays idle
        assert not canvas._anim_timer.isActive()

        # Demo layers scene with auto_rotate=True preserves orbit animation
        canvas.set_auto_rotate(True)
        assert canvas._anim_timer.isActive()
        canvas.set_auto_rotate(False)
        assert not canvas._anim_timer.isActive()

        # Cold X-Ray scene (all head heats <= 0.45) keeps timer stopped
        canvas.set_scene_data(None, cold_xray, None, {}, set(), atlas=atlas)
        qapp.processEvents()
        assert not canvas._anim_timer.isActive()

        # Generation pulse activates timer in layers mode, stops when switching away, restarts on return
        canvas.set_generating(True)
        assert canvas._anim_timer.isActive()
        canvas.set_view_mode("embedding")
        assert not canvas._anim_timer.isActive()
        canvas.set_view_mode("layers")
        assert canvas._anim_timer.isActive()
        canvas.set_generating(False)
        assert not canvas._anim_timer.isActive()

        # Hot X-Ray head (> 0.45) activates timer in layers mode
        canvas.set_scene_data(None, hot_xray, None, {}, set(), atlas=atlas)
        qapp.processEvents()
        assert canvas._anim_timer.isActive()

        # Switching to embedding or neighborhood immediately stops timer; returning to layers restarts it
        canvas.set_view_mode("embedding")
        assert not canvas._anim_timer.isActive()
        canvas.set_view_mode("neighborhood")
        assert not canvas._anim_timer.isActive()
        canvas.set_view_mode("layers")
        assert canvas._anim_timer.isActive()
    finally:
        canvas.hide()


def test_pulsing_layer_heads_predicate_caches_and_invalidates_without_rescanning(
    qapp: QApplication,
) -> None:
    scan_counter = [0]
    dict_res = _make_synthetic_dict(n_layers=4, n_heads=6, scan_counter=scan_counter, keyword="neon")
    canvas = Embedding3DCanvas()
    canvas.set_auto_rotate(False)
    canvas.set_scene_data(dict_res, None, None, {}, set())
    canvas.set_view_mode("layers")
    canvas.show()
    qapp.processEvents()
    try:
        # No query and no X-Ray -> cold without scanning dictionary entries
        assert not canvas._anim_timer.isActive()
        assert scan_counter[0] == 0

        # Positive keyword match (heat > 0.45) activates timer and caches predicate
        canvas.set_search_text("neon")
        assert canvas._anim_timer.isActive()
        scans_after_neon = scan_counter[0]
        assert scans_after_neon > 0

        # Repeated timer/predicate checks perform zero additional dictionary scans
        for _ in range(5):
            assert canvas._has_pulsing_layer_heads()
            assert canvas._needs_animation()
            canvas._sync_anim_timer()
        assert scan_counter[0] == scans_after_neon

        # Negative keyword match (heat == 0.4 <= 0.45) invalidates cache and stops timer
        canvas.set_search_text("forest")
        assert not canvas._anim_timer.isActive()
        scans_after_forest = scan_counter[0]
        assert scans_after_forest > scans_after_neon
        assert not canvas._has_pulsing_layer_heads()
        assert scan_counter[0] == scans_after_forest

        # Heatmap query result invalidates cache and reactivates timer for hot match
        canvas.set_heatmap_query_result({"query": "neon", "heat": None})
        assert canvas._anim_timer.isActive()
        assert scan_counter[0] > scans_after_forest

        # Replacing scene data invalidates cache and stops timer when new dict has no match
        cold_dict = _make_synthetic_dict(n_layers=4, n_heads=6, keyword="crimson")
        canvas.set_scene_data(cold_dict, None, None, {}, set())
        assert not canvas._anim_timer.isActive()
    finally:
        canvas.hide()


def test_resolving_keys_and_space_probe_activate_and_stop_timer(qapp: QApplication) -> None:
    canvas = Embedding3DCanvas()
    canvas.resize(640, 480)
    atlas = _make_synthetic_atlas(40)
    canvas.set_atlas(atlas)
    canvas.set_auto_rotate(False)
    canvas.set_view_mode("embedding")
    canvas.show()
    qapp.processEvents()

    dummy_img = Image.new("RGB", (8, 8), (64, 128, 255))

    try:
        assert not canvas._anim_timer.isActive()

        # mark_resolving activates timer and advances pulse_phase; set_snippet stops it once idle
        canvas.mark_resolving("concept_001")
        assert canvas._anim_timer.isActive()
        phase_before = canvas.pulse_phase
        canvas._on_tick()
        assert canvas.pulse_phase > phase_before

        canvas.set_snippet("concept_001", "glimpse", dummy_img)
        assert not canvas._anim_timer.isActive()

        # Multiple resolving keys cleared via clear_resolving_keys stops timer
        canvas.mark_resolving(["concept_002", "concept_003"])
        assert canvas._anim_timer.isActive()
        canvas.clear_resolving_keys()
        assert not canvas._anim_timer.isActive()

        # Dropping an unresolved 3D Space Probe via mouseReleaseEvent activates timer
        canvas.probe_mode = True
        canvas._hit_targets = []
        canvas._dragging = False
        canvas._drag_moved = False
        click_pos = QPointF(320.0, 240.0)
        ev = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            click_pos,
            click_pos,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        canvas.mouseReleaseEvent(ev)
        assert canvas.probe_info is not None
        assert canvas._anim_timer.isActive()

        # Switching to cold layers mode stops timer; switching back restarts it for unresolved probe
        canvas.set_view_mode("layers")
        assert not canvas._anim_timer.isActive()
        canvas.set_view_mode("embedding")
        assert canvas._anim_timer.isActive()

        # Resolving the probe snippet stops timer
        pkey = str(canvas.probe_info["key"])
        canvas.set_snippet(pkey, "glimpse", dummy_img)
        assert not canvas._anim_timer.isActive()

        # Dropping another unresolved probe and clearing via set_atlas stops timer
        canvas._hit_targets = []
        canvas.clear_snippets()
        assert canvas._anim_timer.isActive()
        canvas.set_atlas(_make_synthetic_atlas(30))
        assert canvas.probe_info is None
        assert not canvas._anim_timer.isActive()
    finally:
        canvas.hide()

