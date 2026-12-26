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
from PySide6.QtCore import QEventLoop, QPointF, QTimer
from PySide6.QtGui import QColor, QPolygonF
from PySide6.QtWidgets import QApplication

import brain3d
from brain3d import CAT_COLORS, Embedding3DCanvas
from magic_mirror import MagicMirrorWindow
from model_atlas import EmbeddingAtlas
from reverse_lens import AxisDecoding, HeadDictionaryEntry, ModelDictionaryResult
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


def _make_test_pil(rgb: tuple[int, int, int] = (80, 160, 220)) -> Image.Image:
    return Image.new("RGB", (256, 256), rgb)


def test_viewport_culling_culls_offscreen_keeps_partial_and_focus_word_fallback(
    qapp: QApplication,
) -> None:
    canvas = Embedding3DCanvas()
    canvas.resize(1000, 700)
    atlas = _make_synthetic_atlas(600)
    canvas.set_atlas(atlas)
    canvas.set_view_mode("embedding")
    canvas.distance = 1.15
    canvas.yaw = 0.42
    canvas.pitch = 0.26

    # Resolve several billboards
    for i in range(12):
        canvas.set_snippet(atlas.words[i], "crisp", _make_test_pil((40 + i * 10, 120, 200)))

    items, hits = canvas._build_embedding_scene(1000.0, 700.0)
    star_or_bb = [it for it in items if it["kind"] in ("star", "billboard")]
    assert 0 < len(star_or_bb) < 600
    assert len(hits) == len(star_or_bb)
    # _visible_word_nodes must still track all 600 words for get_visible_unresolved_nodes
    assert len(canvas._visible_word_nodes) == 600

    # Find an off-screen word and confirm focus_word falls back to cached base info
    on_screen_keys = {t["info"]["key"] for t in hits}
    off_screen_word = next(w for w in atlas.words if ("word", w.lower()) not in on_screen_keys)
    canvas._hit_targets = hits
    emitted: list[object] = []
    canvas.selection_changed.connect(emitted.append)
    canvas.focus_word(off_screen_word)
    assert len(emitted) == 1
    assert isinstance(emitted[0], dict)
    assert emitted[0]["word"] == off_screen_word
    assert emitted[0]["key"] == ("word", off_screen_word.lower())

    # Partially visible billboard (center just outside left edge, within glow/card margin) must NOT be culled
    single_atlas = _make_synthetic_atlas(2)
    single_atlas.global_coords[0] = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    single_atlas.global_coords[1] = np.array([10.0, 10.0, 0.0], dtype=np.float32)
    canvas2 = Embedding3DCanvas()
    canvas2.resize(600, 400)
    canvas2.set_atlas(single_atlas)
    canvas2.set_snippet("concept_000", "crisp", _make_test_pil())
    canvas2.yaw = 0.0
    canvas2.pitch = 0.0
    canvas2.distance = 2.0
    # Shift pan_x so origin projects to sx = -10.0 (card half-size > 10 px, so partially visible)
    canvas2.pan_x = -310.0
    canvas2.pan_y = 0.0
    items2, _hits2 = canvas2._build_embedding_scene(600.0, 400.0)
    bb_words = [it["info"]["word"] for it in items2 if it["kind"] == "billboard"]
    star_words = [it["info"]["word"] for it in items2 if it["kind"] == "star"]
    assert "concept_000" in bb_words
    assert "concept_001" not in star_words

    # Layers mode zoomed & panned off-screen culls off-screen rings, labels, edges, and orbs
    dict_res = _make_synthetic_dict(n_layers=12, n_heads=8)
    canvas2.set_scene_data(dict_res, None, None, {}, set())
    canvas2.set_view_mode("layers")
    canvas2.distance = 1.15
    canvas2.pan_y = 700.0
    l_items, l_hits = canvas2._build_layers_scene(600.0, 400.0)
    l_rings = [it for it in l_items if it["kind"] == "ring"]
    l_orbs = [it for it in l_items if it["kind"] == "orb"]
    assert len(l_rings) < 12
    assert len(l_orbs) < 12 * 8
    assert len(l_hits) == len(l_orbs)


def test_billboard_cache_reuses_bounds_invalidates_and_zero_clip_paths(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    canvas = Embedding3DCanvas()
    canvas.resize(800, 600)
    atlas = _make_synthetic_atlas(40)
    canvas.set_atlas(atlas)
    canvas.set_view_mode("embedding")
    canvas.set_auto_rotate(False)

    canvas.set_snippet("concept_000", "glimpse", _make_test_pil((100, 140, 220)))
    canvas.set_snippet("concept_001", "crisp", _make_test_pil((220, 120, 90)))
    pix0 = canvas.snippets["concept_000"][1]

    # Quantized size buckets reuse identical QPixmap instances
    b1 = canvas._get_billboard_pixmap("concept_000", "glimpse", pix0, 48.0)
    b2 = canvas._get_billboard_pixmap("concept_000", "glimpse", pix0, 50.0)
    b3 = canvas._get_billboard_pixmap("concept_000", "glimpse", pix0, 64.0)
    b4 = canvas._get_billboard_pixmap("concept_000", "crisp", pix0, 48.0)
    assert b1 is b2
    assert b3 is not b1
    assert b4 is not b1

    # set_snippet invalidates only that key's cached entries
    pix1 = canvas.snippets["concept_001"][1]
    other_cached = canvas._get_billboard_pixmap("concept_001", "crisp", pix1, 48.0)
    canvas.set_snippet("concept_000", "crisp", _make_test_pil((40, 220, 160)))
    assert not any(k[0] == "concept_000" for k in canvas._billboard_cache)
    assert ("concept_001", "crisp", 48) in canvas._billboard_cache
    assert canvas._billboard_cache[("concept_001", "crisp", 48)] is other_cached

    # Cache stays strictly bounded at <= 256 entries
    for idx in range(300):
        canvas._get_billboard_pixmap(f"k_{idx}", "crisp", pix0, 48.0)
    assert len(canvas._billboard_cache) <= 256

    # clear_snippets clears _billboard_cache
    canvas.clear_snippets()
    assert len(canvas._billboard_cache) == 0

    # Steady-state billboard repaints perform zero QPainterPath clipping allocations after warm-up
    for i in range(8):
        canvas.set_snippet(atlas.words[i], "crisp", _make_test_pil((50 + i * 20, 130, 210)))

    canvas.show()
    qapp.processEvents()
    try:
        # Warm up billboard cache
        canvas.repaint()
        assert len(canvas._billboard_cache) > 0

        path_calls = 0
        orig_path = brain3d.QPainterPath

        def counting_path(*args, **kwargs):
            nonlocal path_calls
            path_calls += 1
            return orig_path(*args, **kwargs)

        monkeypatch.setattr(brain3d, "QPainterPath", counting_path)

        # Repaint with identical camera / bucket sizes -> zero QPainterPath allocations
        for _ in range(3):
            canvas.repaint()
        assert path_calls == 0
    finally:
        canvas.hide()


def test_lazy_hit_target_sorting_skips_sorts_on_orbit_and_ticks(
    qapp: QApplication,
) -> None:
    canvas = Embedding3DCanvas()
    canvas.resize(800, 600)
    atlas = _make_synthetic_atlas(80)
    canvas.set_atlas(atlas)
    canvas.set_view_mode("embedding")
    canvas.set_auto_rotate(True)

    canvas.show()
    qapp.processEvents()
    try:
        # Orbiting, zooming, and _on_tick repaints leave _hit_targets unsorted (dirty=True)
        canvas.repaint()
        assert canvas._hit_targets_dirty is True
        assert len(canvas._hit_targets) > 0

        canvas.yaw += 0.12
        canvas.repaint()
        assert canvas._hit_targets_dirty is True

        canvas.distance = 2.0
        canvas.repaint()
        assert canvas._hit_targets_dirty is True

        canvas._on_tick()
        canvas.repaint()
        assert canvas._hit_targets_dirty is True

        # Inject two overlapping targets with out-of-order z values to verify on-demand sort in _find_hit
        far_info = {"kind": "word", "key": ("word", "far"), "word": "far"}
        near_info = {"kind": "word", "key": ("word", "near"), "word": "near"}
        canvas._hit_targets = [
            {"pos": QPointF(200.0, 200.0), "r": 20.0, "z": 5.0, "info": far_info},
            {"pos": QPointF(200.0, 200.0), "r": 20.0, "z": 1.5, "info": near_info},
        ]
        canvas._hit_targets_dirty = True

        hit = canvas._find_hit(QPointF(200.0, 200.0))
        assert hit is near_info
        assert canvas._hit_targets_dirty is False
        assert canvas._hit_targets[0]["z"] <= canvas._hit_targets[1]["z"]

        # Subsequent _find_hit calls do not re-sort when clean
        hit2 = canvas._find_hit(QPointF(200.0, 200.0))
        assert hit2 is near_info
        assert canvas._hit_targets_dirty is False
    finally:
        canvas.hide()


def test_layers_reuses_head_infos_and_ring_polygons_with_zero_painter_paths(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    canvas = Embedding3DCanvas()
    canvas.resize(800, 600)
    dict_res = _make_synthetic_dict(n_layers=6, n_heads=8)
    canvas.set_scene_data(dict_res, None, None, {(0, 0): 0.8}, set())
    canvas.set_view_mode("layers")

    items1, _ = canvas._build_layers_scene(800.0, 600.0)
    rings1 = [it["pts"] for it in items1 if it["kind"] == "ring"]
    orbs1 = {it["info"]["key"]: it["info"] for it in items1 if it["kind"] == "orb"}
    assert len(rings1) == 6
    assert all(isinstance(poly, QPolygonF) for poly in rings1)
    assert orbs1[("head", 0, 0)]["scale"] == pytest.approx(0.8)

    # Rotate camera and update head_scales -> exact same QPolygonF and head info dicts reused in place
    canvas.yaw += 0.25
    canvas.head_scales = {(0, 0): 0.35}
    items2, _ = canvas._build_layers_scene(800.0, 600.0)
    rings2 = [it["pts"] for it in items2 if it["kind"] == "ring"]
    orbs2 = {it["info"]["key"]: it["info"] for it in items2 if it["kind"] == "orb"}
    for p1, p2 in zip(rings1, rings2, strict=True):
        assert p1 is p2
    for key, info1 in orbs1.items():
        assert orbs2[key] is info1
    assert orbs2[("head", 0, 0)]["scale"] == pytest.approx(0.35)

    # Painting layers mode draws rings via drawPolyline with zero QPainterPath allocations
    canvas.show()
    qapp.processEvents()
    try:
        canvas.repaint()
        path_calls = 0
        orig_path = brain3d.QPainterPath

        def counting_path(*args, **kwargs):
            nonlocal path_calls
            path_calls += 1
            return orig_path(*args, **kwargs)

        monkeypatch.setattr(brain3d, "QPainterPath", counting_path)
        canvas.yaw += 0.1
        canvas.repaint()
        assert path_calls == 0
    finally:
        canvas.hide()


