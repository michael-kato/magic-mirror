"""Regression tests for PictureTile scaling cache, coalesced updates, shared morph clock,
ImageGenTab and VideoGenTab pixmap caching, and tab-switch pause/resume behavior.
"""
from __future__ import annotations

import gc
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from PIL import Image
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QPaintEvent, QPixmap, QResizeEvent
from PySide6.QtWidgets import QApplication, QTabWidget, QVBoxLayout

import magic_mirror as mm
import tabs.common as tc
from tabs.common import BaseWorkspaceTab, PictureTile, get_shared_morph_clock, pil_to_qpixmap
import tabs.image_tab as it
import tabs.video_tab as vt
import tabs.widgets as tw
from tabs.widgets import MaskCanvasWidget


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_img(size: tuple[int, int] = (256, 256), color: tuple[int, int, int] = (40, 120, 200)) -> Image.Image:
    return Image.new("RGB", size, color)


def _force_paint(widget: PictureTile) -> None:
    widget.paintEvent(QPaintEvent(widget.rect()))


# ---------------------------------------------------------------------------
# Requirement 1: Scaled pixmap cache inside PictureTile
# ---------------------------------------------------------------------------

def test_picture_tile_caches_scaled_pixmap_and_invalidates_correctly(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    scale_calls = 0
    orig_scaled = QPixmap.scaled

    def counting_scaled(self: QPixmap, *args, **kwargs):
        nonlocal scale_calls
        scale_calls += 1
        return orig_scaled(self, *args, **kwargs)

    monkeypatch.setattr(QPixmap, "scaled", counting_scaled)

    tile = PictureTile(0)
    tile.resize(200, 200)
    tile.set_content(_make_img((512, 512), (20, 80, 160)), "Step 1", fast_scale=True, morph=False)

    # First paint scales once; repeated paints reuse cached scaled pixmap
    _force_paint(tile)
    assert scale_calls == 1
    _force_paint(tile)
    _force_paint(tile)
    assert scale_calls == 1

    # Resize invalidates the cache -> scales once for the new size, then reuses
    tile.resize(260, 220)
    _force_paint(tile)
    assert scale_calls == 2
    _force_paint(tile)
    assert scale_calls == 2

    # Toggling fast_scale (transformation mode) misses cache and rescales once
    same_pix = tile._pix
    tile.set_pixmap(same_pix, "Step 1 final", fast_scale=False, morph=False)
    _force_paint(tile)
    assert scale_calls == 3
    _force_paint(tile)
    assert scale_calls == 3

    # New content with morph=True reuses cached _prev_pix (same size & mode) and scales new _pix once
    tile.set_content(_make_img((512, 512), (200, 60, 40)), "Step 2", fast_scale=False, morph=True)
    _force_paint(tile)
    # _prev_pix already had a valid cache entry for (260x220, SmoothTransformation), so only _pix scaled
    assert scale_calls == 4
    # Subsequent morph ticks paint both _prev_pix and _pix with ZERO additional .scaled() calls
    tile._on_morph_tick()
    _force_paint(tile)
    tile._on_morph_tick()
    _force_paint(tile)
    assert scale_calls == 4

    # Cleanup
    tile.set_content(None)
    tile.deleteLater()
    qapp.processEvents()


# ---------------------------------------------------------------------------
# Requirement 2: Coalesced update() instead of synchronous repaint()
# ---------------------------------------------------------------------------

def test_picture_tile_never_calls_synchronous_repaint(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    tile = PictureTile(0)
    tile.resize(180, 180)

    repaint_calls = 0
    update_calls = 0
    orig_update = PictureTile.update

    def fail_repaint(self, *args, **kwargs):
        nonlocal repaint_calls
        repaint_calls += 1

    def count_update(self, *args, **kwargs):
        nonlocal update_calls
        update_calls += 1
        return orig_update(self, *args, **kwargs)

    monkeypatch.setattr(PictureTile, "repaint", fail_repaint)
    monkeypatch.setattr(PictureTile, "update", count_update)

    tile.set_content(_make_img((128, 128), (10, 20, 30)), "A", fast_scale=True, morph=False)
    tile.set_content(_make_img((128, 128), (40, 50, 60)), "B", fast_scale=True, morph=True)
    for _ in range(4):
        tile._on_morph_tick()
    tile.set_content(None)

    assert repaint_calls == 0
    assert update_calls >= 6

    tile.deleteLater()
    qapp.processEvents()


# ---------------------------------------------------------------------------
# Requirement 3: Shared morph clock across 64 tiles with safe cleanup
# ---------------------------------------------------------------------------

def test_shared_morph_clock_single_timer_and_cleanup(qapp: QApplication) -> None:
    clock = get_shared_morph_clock()
    tiles = [PictureTile(i) for i in range(64)]

    # No per-tile QTimer should exist on PictureTile instances
    for t in tiles:
        assert not hasattr(t, "_morph_timer")
        assert len(t.findChildren(QTimer)) == 0

    img1 = _make_img((64, 64), (10, 10, 10))
    img2 = _make_img((64, 64), (200, 100, 50))
    pix1 = pil_to_qpixmap(img1)
    pix2 = pil_to_qpixmap(img2)

    for t in tiles:
        t.set_pixmap(pix1, fast_scale=True, morph=False)
    assert not clock.is_active()
    assert clock.active_count() == 0

    for t in tiles:
        t.set_pixmap(pix2, fast_scale=True, morph=True)
    assert clock.is_active()
    assert clock.active_count() == 64

    # Destroy half the tiles mid-morph and verify clean removal without errors
    for t in tiles[:32]:
        t.deleteLater()
    tiles = tiles[32:]
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()
    gc.collect()
    assert clock.active_count() == 32
    assert clock.is_active()

    # Drive remaining morph ticks to completion; clock must stop automatically
    for _ in range(4):
        clock._on_tick()
    assert clock.active_count() == 0
    assert not clock.is_active()

    for t in tiles:
        t.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


# ---------------------------------------------------------------------------
# Requirement 4: PictureTile accepts QPixmap without pil_to_qpixmap
# ---------------------------------------------------------------------------

def test_picture_tile_accepts_qpixmap_without_pil_conversion(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    pix = pil_to_qpixmap(_make_img((128, 128), (90, 180, 240)))

    pil_calls = 0
    orig_conv = tc.pil_to_qpixmap

    def counting_conv(img: Image.Image) -> QPixmap:
        nonlocal pil_calls
        pil_calls += 1
        return orig_conv(img)

    monkeypatch.setattr(tc, "pil_to_qpixmap", counting_conv)

    tile = PictureTile(0)
    tile.set_pixmap(pix, "Direct pixmap")
    assert pil_calls == 0
    assert tile._pix is pix

    tile.set_content(pix, "Via set_content")
    assert pil_calls == 0
    assert tile._pix is pix

    # Backwards-compatible PIL Image path still works
    tile.set_content(_make_img((128, 128), (12, 34, 56)), "Via PIL")
    assert pil_calls == 1
    assert tile._pix is not None and not tile._pix.isNull()

    # Backwards-compatible None path still works
    tile.set_content(None)
    assert tile._pix is None

    tile.deleteLater()
    qapp.processEvents()


# ---------------------------------------------------------------------------
# Requirement 5: VideoGenTab caches converted QPixmap frames per (step, frame)
# ---------------------------------------------------------------------------

class _DummyEngine:
    pass


def test_video_tab_caches_frame_pixmaps_and_clears_on_run_start(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    pil_calls = 0
    orig_vt_conv = vt.pil_to_qpixmap
    orig_tc_conv = tc.pil_to_qpixmap

    def counting_vt_conv(img: Image.Image) -> QPixmap:
        nonlocal pil_calls
        pil_calls += 1
        return orig_vt_conv(img)

    def counting_tc_conv(img: Image.Image) -> QPixmap:
        nonlocal pil_calls
        pil_calls += 1
        return orig_tc_conv(img)

    monkeypatch.setattr(vt, "pil_to_qpixmap", counting_vt_conv)
    monkeypatch.setattr(tc, "pil_to_qpixmap", counting_tc_conv)

    tab = vt.VideoGenTab(_DummyEngine(), {"models": []}, {}, lambda: None)
    frames = [_make_img((128, 96), ((i * 10) % 256, 30, 70)) for i in range(25)]

    tab.handle_stream_event({"type": "run_start", "run_id": "run1", "seeds": [1]})
    tab.handle_stream_event({"type": "step", "step": 1, "total_steps": 1, "stage": "final", "pil_videos": [frames]})

    # Drive 3 full playback loops (75 ticks) + manual scrubbing across all frames
    for _ in range(25 * 3):
        tab._on_vid_tick()
    for fi in (0, 12, 24, 5, 0):
        tab._on_vid_scrub(fi)

    # Every unique frame in the 25-frame clip is converted at most once
    assert pil_calls == 25
    assert len(tab._frame_pixmap_cache) == 25

    # Starting a new run must clear the cache immediately
    tab.handle_stream_event({"type": "run_start", "run_id": "run2", "seeds": [2]})
    assert len(tab._frame_pixmap_cache) == 0

    tab.stop_timers()
    tab.deleteLater()
    qapp.processEvents()


# ---------------------------------------------------------------------------
# Requirements 6 & 7: Tab lifecycle hooks, VideoGenTab pause/resume, hidden morph pause
# ---------------------------------------------------------------------------

def test_video_tab_pauses_and_resumes_on_tab_switch(qapp: QApplication) -> None:
    tab = vt.VideoGenTab(_DummyEngine(), {"models": []}, {}, lambda: None)
    frames = [_make_img((64, 64), (i * 20, 40, 80)) for i in range(5)]

    tab.handle_stream_event({"type": "run_start", "run_id": "run_pause", "seeds": [7]})
    tab.handle_stream_event({"type": "step", "step": 1, "total_steps": 1, "stage": "final", "pil_videos": [frames]})
    assert tab._vid_playing is True
    assert tab._vid_timer.isActive() is True

    # Switching away stops _vid_timer immediately
    tab.on_deactivated()
    assert tab._vid_timer.isActive() is False

    # Switching back resumes _vid_timer automatically
    tab.on_activated()
    assert tab._vid_timer.isActive() is True

    # If user explicitly pauses before switching away, returning must NOT restart playback
    tab._stop_vid()
    assert tab._vid_timer.isActive() is False
    tab.on_deactivated()
    tab.on_activated()
    assert tab._vid_timer.isActive() is False

    tab.stop_timers()
    tab.deleteLater()
    qapp.processEvents()


def test_hidden_tab_pauses_and_resumes_active_morphs(qapp: QApplication) -> None:
    clock = get_shared_morph_clock()

    class _TileTab(BaseWorkspaceTab):
        def __init__(self) -> None:
            super().__init__()
            lay = QVBoxLayout(self)
            self.tile = PictureTile(0, parent=self)
            lay.addWidget(self.tile)

    tab_a = _TileTab()
    tab_b = _TileTab()
    tabs_widget = QTabWidget()
    tabs_widget.addTab(tab_a, "A")
    tabs_widget.addTab(tab_b, "B")

    # Wire the exact same _on_tab_changed logic as MagicMirrorWindow
    specs = [mm.TabSpec("a", "A", tab_a), mm.TabSpec("b", "B", tab_b)]
    win_stub = type("_WinStub", (), {"_tab_specs": specs, "_active_tab_idx": 0})()
    on_tab_changed = mm.MagicMirrorWindow._on_tab_changed.__get__(win_stub, type(win_stub))
    tabs_widget.currentChanged.connect(on_tab_changed)

    pix1 = pil_to_qpixmap(_make_img((64, 64), (10, 10, 10)))
    pix2 = pil_to_qpixmap(_make_img((64, 64), (200, 200, 200)))
    tab_a.tile.set_pixmap(pix1, morph=False)
    tab_a.tile.set_pixmap(pix2, morph=True)
    assert clock.is_active()
    assert clock.active_count() == 1

    # Switch to tab B -> tab A's on_deactivated() pauses active morphs
    tabs_widget.setCurrentIndex(1)
    assert not clock.is_active()
    assert clock.active_count() == 0

    # Switch back to tab A -> tab A's on_activated() resumes paused morphs
    tabs_widget.setCurrentIndex(0)
    assert clock.is_active()
    assert clock.active_count() == 1

    # Finish morph cleanly
    for _ in range(4):
        clock._on_tick()
    assert not clock.is_active()

    tabs_widget.deleteLater()
    qapp.processEvents()


# ---------------------------------------------------------------------------
# Requirement 8: 81-frame video loop LRU caching & lightweight playback ticks
# ---------------------------------------------------------------------------

def test_video_tab_81_frame_loop_reuses_caches_and_skips_redundant_updates(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    pil_calls = 0
    scale_calls = 0
    orig_vt_conv = vt.pil_to_qpixmap
    orig_tc_conv = tc.pil_to_qpixmap
    orig_scaled = QPixmap.scaled

    def counting_vt_conv(img: Image.Image) -> QPixmap:
        nonlocal pil_calls
        pil_calls += 1
        return orig_vt_conv(img)

    def counting_tc_conv(img: Image.Image) -> QPixmap:
        nonlocal pil_calls
        pil_calls += 1
        return orig_tc_conv(img)

    def counting_scaled(self: QPixmap, *args, **kwargs):
        nonlocal scale_calls
        scale_calls += 1
        return orig_scaled(self, *args, **kwargs)

    monkeypatch.setattr(vt, "pil_to_qpixmap", counting_vt_conv)
    monkeypatch.setattr(tc, "pil_to_qpixmap", counting_tc_conv)
    monkeypatch.setattr(QPixmap, "scaled", counting_scaled)

    tab = vt.VideoGenTab(_DummyEngine(), {"models": []}, {}, lambda: None)
    tab.tile.resize(320, 180)
    frames = [_make_img((256, 144), ((i * 3) % 256, (i * 7) % 256, 90)) for i in range(81)]

    tab.handle_stream_event({"type": "run_start", "run_id": "run81", "seeds": [42]})
    tab.handle_stream_event({"type": "step", "step": 1, "total_steps": 1, "stage": "final", "pil_videos": [frames]})
    _force_paint(tab.tile)
    assert pil_calls == 1
    assert scale_calls == 1

    # Spy on metadata/progress calls that should be skipped during playback ticks & scrubs
    lbl_step_calls = 0
    slider_range_calls = 0
    progress_calls = 0
    orig_lbl_step_set_text = tab.lbl_step.setText
    orig_slider_set_range = tab.slider_vid.setRange
    orig_tile_set_progress = tab.tile.set_progress

    def spy_lbl_step_set_text(text: str) -> None:
        nonlocal lbl_step_calls
        lbl_step_calls += 1
        orig_lbl_step_set_text(text)

    def spy_slider_set_range(lo: int, hi: int) -> None:
        nonlocal slider_range_calls
        slider_range_calls += 1
        orig_slider_set_range(lo, hi)

    def spy_tile_set_progress(frac: float) -> None:
        nonlocal progress_calls
        progress_calls += 1
        orig_tile_set_progress(frac)

    monkeypatch.setattr(tab.lbl_step, "setText", spy_lbl_step_set_text)
    monkeypatch.setattr(tab.slider_vid, "setRange", spy_slider_set_range)
    monkeypatch.setattr(tab.tile, "set_progress", spy_tile_set_progress)

    # Complete first pass (frames 1..80) + full second pass (frames 0..80)
    for _ in range(80):
        tab._on_vid_tick()
        _force_paint(tab.tile)
    assert pil_calls == 81
    assert scale_calls == 81

    for _ in range(81):
        tab._on_vid_tick()
        _force_paint(tab.tile)
    assert pil_calls == 81
    assert scale_calls == 81

    # Manual scrubbing also hits both caches and skips metadata rewrites
    for fi in (0, 40, 80, 17, 0):
        tab._on_vid_scrub(fi)
        _force_paint(tab.tile)
    assert pil_calls == 81
    assert scale_calls == 81
    assert lbl_step_calls == 0
    assert slider_range_calls == 0
    assert progress_calls == 0

    # Resizing the tile invalidates the scale cache so frames rescale to the new size
    old_size = tab.tile.size()
    tab.tile.resize(400, 225)
    QCoreApplication.sendEvent(tab.tile, QResizeEvent(QSize(400, 225), old_size))
    assert len(tab.tile._scale_cache) == 0
    _force_paint(tab.tile)
    assert scale_calls == 82
    _force_paint(tab.tile)
    assert scale_calls == 82

    # Starting a new run clears both frame and scale caches
    tab.handle_stream_event({"type": "run_start", "run_id": "run82", "seeds": [43]})
    assert len(tab._frame_pixmap_cache) == 0
    assert len(tab.tile._scale_cache) == 0

    tab.stop_timers()
    tab.deleteLater()
    qapp.processEvents()


def test_picture_tile_progress_guard_and_long_clip_cache_expansion(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    tile = PictureTile(0)
    tile.resize(200, 200)

    update_calls = 0
    orig_update = PictureTile.update

    def count_update(self, *args, **kwargs):
        nonlocal update_calls
        update_calls += 1
        return orig_update(self, *args, **kwargs)

    monkeypatch.setattr(PictureTile, "update", count_update)

    # Initial _progress is 0.0: setting 0.0 or negative clamps to 0.0 -> no update()
    tile.set_progress(0.0)
    tile.set_progress(-0.25)
    assert update_calls == 0

    # Changing progress calls update() once; repeating the same value skips update()
    tile.set_progress(0.5)
    assert update_calls == 1
    tile.set_progress(0.5)
    assert update_calls == 1
    tile.set_progress(1.5)
    assert update_calls == 2
    tile.set_progress(1.0)
    assert update_calls == 2

    # set_pixmap(None) clears scale cache
    tile.set_content(_make_img((128, 128), (50, 100, 150)), fast_scale=False, morph=False)
    _force_paint(tile)
    assert len(tile._scale_cache) == 1
    tile.set_pixmap(None)
    assert len(tile._scale_cache) == 0

    tile.deleteLater()
    qapp.processEvents()

    # Clips longer than 96 frames (e.g. 100 frames) expand both caches without thrashing
    pil_calls = 0
    scale_calls = 0
    orig_vt_conv = vt.pil_to_qpixmap
    orig_scaled = QPixmap.scaled

    def counting_vt_conv(img: Image.Image) -> QPixmap:
        nonlocal pil_calls
        pil_calls += 1
        return orig_vt_conv(img)

    def counting_scaled(self: QPixmap, *args, **kwargs):
        nonlocal scale_calls
        scale_calls += 1
        return orig_scaled(self, *args, **kwargs)

    monkeypatch.setattr(vt, "pil_to_qpixmap", counting_vt_conv)
    monkeypatch.setattr(QPixmap, "scaled", counting_scaled)

    tab = vt.VideoGenTab(_DummyEngine(), {"models": []}, {}, lambda: None)
    tab.tile.resize(240, 160)
    long_frames = [_make_img((128, 96), (i % 256, 60, 120)) for i in range(100)]
    tab.handle_stream_event({"type": "run_start", "run_id": "run100", "seeds": [9]})
    tab.handle_stream_event({"type": "step", "step": 1, "total_steps": 1, "stage": "final", "pil_videos": [long_frames]})
    _force_paint(tab.tile)

    for _ in range(199):
        tab._on_vid_tick()
        _force_paint(tab.tile)

    assert pil_calls == 100
    assert scale_calls == 100
    assert len(tab._frame_pixmap_cache) == 100
    assert len(tab.tile._scale_cache) == 100

    tab.stop_timers()
    tab.deleteLater()
    qapp.processEvents()


def test_video_tab_1280x704_steady_state_tick_latency(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    pil_calls = 0
    scale_calls = 0
    orig_vt_conv = vt.pil_to_qpixmap
    orig_scaled = QPixmap.scaled

    def counting_vt_conv(img: Image.Image) -> QPixmap:
        nonlocal pil_calls
        pil_calls += 1
        return orig_vt_conv(img)

    def counting_scaled(self: QPixmap, *args, **kwargs):
        nonlocal scale_calls
        scale_calls += 1
        return orig_scaled(self, *args, **kwargs)

    monkeypatch.setattr(vt, "pil_to_qpixmap", counting_vt_conv)
    monkeypatch.setattr(QPixmap, "scaled", counting_scaled)

    tab = vt.VideoGenTab(_DummyEngine(), {"models": []}, {}, lambda: None)
    tab.tile.resize(640, 360)
    n_frames = 25
    frames = [_make_img((1280, 704), ((i * 9) % 256, 80, (i * 5) % 256)) for i in range(n_frames)]

    tab.handle_stream_event({"type": "run_start", "run_id": "bench_hd", "seeds": [11]})
    tab.handle_stream_event({"type": "step", "step": 1, "total_steps": 1, "stage": "final", "pil_videos": [frames]})
    _force_paint(tab.tile)

    # Pass 1 (cold): converts PIL -> QPixmap and runs SmoothTransformation scaling at 1280x704
    t0 = time.perf_counter()
    for _ in range(n_frames - 1):
        tab._on_vid_tick()
        _force_paint(tab.tile)
    cold_ms_per_tick = ((time.perf_counter() - t0) * 1000.0) / (n_frames - 1)
    assert pil_calls == n_frames
    assert scale_calls == n_frames

    # Pass 2 (steady-state cached): zero PIL conversions and zero SmoothTransformation rescales
    t1 = time.perf_counter()
    for _ in range(n_frames):
        tab._on_vid_tick()
        _force_paint(tab.tile)
    warm_ms_per_tick = ((time.perf_counter() - t1) * 1000.0) / n_frames

    assert pil_calls == n_frames
    assert scale_calls == n_frames
    assert warm_ms_per_tick < cold_ms_per_tick / 5.0
    assert warm_ms_per_tick < 5.0

    tab.stop_timers()
    tab.deleteLater()
    qapp.processEvents()


# ---------------------------------------------------------------------------
# Requirement 9: MaskCanvasWidget scaled base pixmap & display mask overlay
# ---------------------------------------------------------------------------

def test_mask_canvas_caches_base_pixmap_and_avoids_expensive_stroke_repaints(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    pil_calls = 0
    scale_calls = 0
    extrema_calls = 0
    orig_tw_conv = tw.pil_to_qpixmap
    orig_scaled = QPixmap.scaled
    orig_getextrema = Image.Image.getextrema

    def counting_tw_conv(img: Image.Image) -> QPixmap:
        nonlocal pil_calls
        pil_calls += 1
        return orig_tw_conv(img)

    def counting_scaled(self: QPixmap, *args, **kwargs):
        nonlocal scale_calls
        scale_calls += 1
        return orig_scaled(self, *args, **kwargs)

    def counting_getextrema(self: Image.Image):
        nonlocal extrema_calls
        extrema_calls += 1
        return orig_getextrema(self)

    monkeypatch.setattr(tw, "pil_to_qpixmap", counting_tw_conv)
    monkeypatch.setattr(QPixmap, "scaled", counting_scaled)
    monkeypatch.setattr(Image.Image, "getextrema", counting_getextrema)

    canvas = MaskCanvasWidget()
    canvas.resize(260, 140)
    canvas.set_image(_make_img((1024, 1024), (40, 120, 200)))
    assert pil_calls == 1
    assert scale_calls == 0
    assert extrema_calls == 0

    # First paint scales base pixmap once; repeated paints hit cache
    _force_paint(canvas)
    assert pil_calls == 1
    assert scale_calls == 1
    assert extrema_calls == 0
    _force_paint(canvas)
    _force_paint(canvas)
    assert scale_calls == 1

    # Paint, overlapping paint, and erase strokes must trigger zero pil_to_qpixmap,
    # zero QPixmap.scaled, and zero getextrema calls during repaints
    for _ in range(5):
        canvas._stamp_stroke((300.0, 300.0), (700.0, 700.0), 255)
        _force_paint(canvas)
    canvas._stamp_stroke((300.0, 300.0), (450.0, 450.0), 0)
    _force_paint(canvas)
    assert pil_calls == 1
    assert scale_calls == 1
    assert extrema_calls == 0

    # Overlapping paint strokes must not compound alpha past 140 (~55%)
    assert canvas._mask_overlay is not None
    ow, oh = canvas._mask_overlay.width(), canvas._mask_overlay.height()
    px_overlap = canvas._mask_overlay.pixelColor(int(ow * 0.65), int(oh * 0.65))
    assert px_overlap.alpha() == 140

    # clear_mask preserves scaled base pixmap without rescaling
    canvas.clear_mask()
    _force_paint(canvas)
    assert pil_calls == 1
    assert scale_calls == 1
    assert extrema_calls == 0

    # Resizing invalidates and rebuilds scaled cache once
    old_size = canvas.size()
    canvas.resize(320, 150)
    QCoreApplication.sendEvent(canvas, QResizeEvent(QSize(320, 150), old_size))
    _force_paint(canvas)
    assert pil_calls == 1
    assert scale_calls == 2
    assert extrema_calls == 0
    _force_paint(canvas)
    assert scale_calls == 2

    canvas.deleteLater()
    qapp.processEvents()


def test_mask_canvas_paint_erase_clear_resize_and_edge_cases(qapp: QApplication) -> None:
    canvas = MaskCanvasWidget()

    # Empty state & set_image(None)
    canvas.set_image(None)
    _force_paint(canvas)
    assert canvas._display_rect.isEmpty()
    assert canvas.has_mask_strokes() is False
    assert canvas.get_mask_pil() is None
    assert canvas.get_image_pil() is None

    # Zero-size and tiny initial rects before first layout must defer cache allocation safely
    img = _make_img((1024, 1024), (30, 90, 150))
    canvas.resize(0, 0)
    canvas.set_image(img)
    _force_paint(canvas)
    assert canvas._scaled_base_pix is None
    assert canvas._mask_overlay is None
    assert canvas._display_rect.isEmpty()

    canvas.resize(6, 6)
    _force_paint(canvas)
    assert canvas._scaled_base_pix is None
    assert canvas._mask_overlay is None

    # Valid resize builds display caches and exports unchanged full-res base image
    canvas.resize(260, 140)
    QCoreApplication.sendEvent(canvas, QResizeEvent(QSize(260, 140), QSize(6, 6)))
    _force_paint(canvas)
    assert canvas._scaled_base_pix is not None
    assert canvas._mask_overlay is not None
    assert not canvas._display_rect.isEmpty()
    exported_base = canvas.get_image_pil()
    assert exported_base is not None and exported_base.size == (1024, 1024)

    # Paint stroke at center updates both full-res mask_pil and display-res overlay
    canvas.brush_radius = 24
    canvas._stamp_stroke((512.0, 512.0), (512.0, 512.0), 255)
    _force_paint(canvas)
    assert canvas.has_mask_strokes() is True
    mask_pil = canvas.get_mask_pil()
    assert mask_pil is not None
    assert mask_pil.size == (1024, 1024)
    assert mask_pil.mode == "L"
    assert mask_pil.getpixel((512, 512)) == 255
    assert mask_pil.getpixel((0, 0)) == 0

    ow, oh = canvas._mask_overlay.width(), canvas._mask_overlay.height()
    assert canvas._mask_overlay.pixelColor(ow // 2, oh // 2).alpha() == 140
    assert canvas._mask_overlay.pixelColor(0, 0).alpha() == 0

    # Resize rebuilds overlay from mask_pil so existing stroke stays aligned at center
    old_size = canvas.size()
    canvas.resize(340, 150)
    QCoreApplication.sendEvent(canvas, QResizeEvent(QSize(340, 150), old_size))
    _force_paint(canvas)
    assert canvas._mask_overlay is not None
    ow2, oh2 = canvas._mask_overlay.width(), canvas._mask_overlay.height()
    assert (ow2, oh2) != (ow, oh)
    assert canvas._mask_overlay.pixelColor(ow2 // 2, oh2 // 2).alpha() > 100
    assert canvas._mask_overlay.pixelColor(0, 0).alpha() == 0

    # Erase stroke clears center on both full-res mask_pil and overlay
    canvas.brush_radius = 36
    canvas._stamp_stroke((512.0, 512.0), (512.0, 512.0), 0)
    _force_paint(canvas)
    assert canvas.mask_pil is not None
    assert canvas.mask_pil.getpixel((512, 512)) == 0
    assert canvas._mask_overlay.pixelColor(ow2 // 2, oh2 // 2).alpha() == 0

    # Paint again then clear_mask resets both mask_pil and overlay
    canvas._stamp_stroke((256.0, 256.0), (768.0, 768.0), 255)
    assert canvas.has_mask_strokes() is True
    canvas.clear_mask()
    _force_paint(canvas)
    assert canvas.has_mask_strokes() is False
    assert canvas.get_mask_pil() is None
    assert canvas._mask_overlay.pixelColor(ow2 // 2, oh2 // 2).alpha() == 0

    # set_image(None) clears all caches cleanly
    canvas.set_image(None)
    _force_paint(canvas)
    assert canvas._base_pix is None
    assert canvas._scaled_base_pix is None
    assert canvas._mask_overlay is None
    assert canvas._display_rect.isEmpty()

    canvas.deleteLater()
    qapp.processEvents()


def test_mask_canvas_2048x2048_stroke_repaint_latency(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    pil_calls = 0
    scale_calls = 0
    extrema_calls = 0
    orig_tw_conv = tw.pil_to_qpixmap
    orig_scaled = QPixmap.scaled
    orig_getextrema = Image.Image.getextrema

    def counting_tw_conv(img: Image.Image) -> QPixmap:
        nonlocal pil_calls
        pil_calls += 1
        return orig_tw_conv(img)

    def counting_scaled(self: QPixmap, *args, **kwargs):
        nonlocal scale_calls
        scale_calls += 1
        return orig_scaled(self, *args, **kwargs)

    def counting_getextrema(self: Image.Image):
        nonlocal extrema_calls
        extrema_calls += 1
        return orig_getextrema(self)

    monkeypatch.setattr(tw, "pil_to_qpixmap", counting_tw_conv)
    monkeypatch.setattr(QPixmap, "scaled", counting_scaled)
    monkeypatch.setattr(Image.Image, "getextrema", counting_getextrema)

    canvas = MaskCanvasWidget()
    canvas.resize(260, 140)
    canvas.set_image(_make_img((2048, 2048), (40, 120, 200)))
    _force_paint(canvas)
    canvas._stamp_stroke((200.0, 200.0), (1800.0, 1800.0), 255)
    assert pil_calls == 1
    assert scale_calls == 1
    assert extrema_calls == 0

    n_paints = 50
    t0 = time.perf_counter()
    for _ in range(n_paints):
        _force_paint(canvas)
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / n_paints

    assert pil_calls == 1
    assert scale_calls == 1
    assert extrema_calls == 0
    assert avg_ms < 5.0

    canvas.deleteLater()
    qapp.processEvents()


# ---------------------------------------------------------------------------
# Requirement 10: ImageGenTab bounded LRU pixmap caching & word-glow reuse
# ---------------------------------------------------------------------------

def test_image_tab_replay_scrub_and_word_glow_reuse_caches(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    blend_calls = 0
    pil_calls = 0
    scale_calls = 0
    orig_it_blend = it.blend_attention
    orig_it_conv = it.pil_to_qpixmap
    orig_tc_conv = tc.pil_to_qpixmap
    orig_scaled = QPixmap.scaled

    def counting_blend(img: Image.Image, heat_map: np.ndarray, opacity: float = 0.6) -> Image.Image:
        nonlocal blend_calls
        blend_calls += 1
        return orig_it_blend(img, heat_map, opacity=opacity)

    def counting_it_conv(img: Image.Image) -> QPixmap:
        nonlocal pil_calls
        pil_calls += 1
        return orig_it_conv(img)

    def counting_tc_conv(img: Image.Image) -> QPixmap:
        nonlocal pil_calls
        pil_calls += 1
        return orig_tc_conv(img)

    def counting_scaled(self: QPixmap, *args, **kwargs):
        nonlocal scale_calls
        scale_calls += 1
        return orig_scaled(self, *args, **kwargs)

    monkeypatch.setattr(it, "blend_attention", counting_blend)
    monkeypatch.setattr(it, "pil_to_qpixmap", counting_it_conv)
    monkeypatch.setattr(tc, "pil_to_qpixmap", counting_tc_conv)
    monkeypatch.setattr(QPixmap, "scaled", counting_scaled)

    tab = it.ImageGenTab(_DummyEngine(), {"models": []}, {}, lambda: None)
    grid = 2
    n_tiles = grid * grid
    n_steps = 6

    tab.handle_stream_event(
        {
            "type": "run_start",
            "run_id": "img_run_1",
            "grid": grid,
            "seeds": [10, 11, 12, 13],
            "labels": [f"Seed {i}" for i in range(n_tiles)],
        }
    )
    for tile in tab.tiles:
        tile.resize(220, 220)

    def _paint_all_tiles() -> None:
        for tile in tab.tiles:
            _force_paint(tile)

    for s in range(n_steps):
        stage = "final" if s == n_steps - 1 else "x0"
        imgs = [
            _make_img((256, 256), ((s * 30 + i * 17) % 256, (i * 50 + 40) % 256, 120))
            for i in range(n_tiles)
        ]
        tab.handle_stream_event(
            {
                "type": "step",
                "step": s + 1,
                "total_steps": n_steps,
                "stage": stage,
                "pil_images": imgs,
            }
        )
        _paint_all_tiles()

    expected_base = n_steps * n_tiles
    assert blend_calls == 0
    assert pil_calls == expected_base
    assert scale_calls == expected_base
    assert len(tab._step_pixmap_cache) == expected_base
    assert all(tile._max_scale_cache >= 32 for tile in tab.tiles)

    # run_complete delivers token_maps while preserving non-glow entries for warm replay
    rng = np.random.default_rng(7)
    token_maps = [
        {"token": "cat", "maps": rng.random((n_tiles, 16, 16), dtype=np.float32)},
        {"token": "neon", "maps": rng.random((n_tiles, 16, 16), dtype=np.float32)},
    ]
    tab.handle_stream_event({"type": "run_complete", "token_maps": token_maps})
    assert len(tab._step_pixmap_cache) == expected_base

    # First replay pass warms any cross-stage morph (final Smooth -> x0 Fast) once;
    # subsequent replay ticks, slider scrubs, and step_delta hit both caches with zero conversions/scales.
    tab._step_idx = -1
    for _ in range(n_steps):
        tab._on_replay_tick()
        _paint_all_tiles()
    assert blend_calls == 0
    assert pil_calls == expected_base
    warm_scale_baseline = scale_calls
    assert warm_scale_baseline <= expected_base + n_tiles

    tab._step_idx = -1
    for _ in range(n_steps):
        tab._on_replay_tick()
        _paint_all_tiles()
    for idx in (0, 3, 5, 2, 4, 1):
        tab._on_step_scrub(idx)
        _paint_all_tiles()
    tab.step_delta(1)
    _paint_all_tiles()
    tab.step_delta(-1)
    _paint_all_tiles()
    assert blend_calls == 0
    assert pil_calls == expected_base
    assert scale_calls == warm_scale_baseline

    # Enabling word glow computes blend_attention, pil_to_qpixmap, and scaled once per tile/step
    tab._on_word_glow_clicked(0)
    _paint_all_tiles()
    assert blend_calls == n_tiles
    assert pil_calls == expected_base + n_tiles
    assert scale_calls == warm_scale_baseline + n_tiles

    # Toggling word glow off -> on hits both caches with zero extra work
    tab._on_word_glow_clicked(-1)
    _paint_all_tiles()
    tab._on_word_glow_clicked(0)
    _paint_all_tiles()
    assert blend_calls == n_tiles
    assert pil_calls == expected_base + n_tiles
    assert scale_calls == warm_scale_baseline + n_tiles

    # Full replay with word glow enabled populates remaining steps once;
    # after wrapping final -> step 0 once, a full steady-state replay pass is 100% warm
    tab._step_idx = -1
    for _ in range(n_steps):
        tab._on_replay_tick()
        _paint_all_tiles()
    expected_with_glow = expected_base * 2
    assert blend_calls == expected_base
    assert pil_calls == expected_with_glow

    # One wrap-around pass warms final(glow) in FastTransformation if morph is enabled
    tab._step_idx = -1
    for _ in range(n_steps):
        tab._on_replay_tick()
        _paint_all_tiles()
    glow_scale_baseline = scale_calls
    assert glow_scale_baseline <= warm_scale_baseline + expected_base + n_tiles

    # Steady-state replay pass with word glow enabled: zero blend, pil, or scale calls
    tab._step_idx = -1
    for _ in range(n_steps):
        tab._on_replay_tick()
        _paint_all_tiles()
    assert blend_calls == expected_base
    assert pil_calls == expected_with_glow
    assert scale_calls == glow_scale_baseline

    # Resizing tiles invalidates tile scale caches while _step_pixmap_cache avoids re-blending/converting
    for tile in tab.tiles:
        old_size = tile.size()
        tile.resize(280, 280)
        QCoreApplication.sendEvent(tile, QResizeEvent(QSize(280, 280), old_size))
        assert len(tile._scale_cache) == 0
    _paint_all_tiles()
    assert blend_calls == expected_base
    assert pil_calls == expected_with_glow
    assert scale_calls == glow_scale_baseline + n_tiles
    _paint_all_tiles()
    assert scale_calls == glow_scale_baseline + n_tiles

    # _rebuild_tiles clears _step_pixmap_cache, increments generation, and resets tile scale caches
    gen_before_rebuild = tab._cache_generation
    tab._rebuild_tiles(grid)
    assert len(tab._step_pixmap_cache) == 0
    assert tab._cache_generation > gen_before_rebuild
    assert all(len(tile._scale_cache) == 0 for tile in tab.tiles)

    # Bounded LRU capacity never evicts the active step even when len(tiles) > _max_step_pixmap_cache
    tab._max_step_pixmap_cache = 2
    tab._render_step(0)
    assert len(tab._step_pixmap_cache) == n_tiles

    # run_start clears both _step_pixmap_cache and tile scale caches and increments generation
    gen_before_run_start = tab._cache_generation
    tab.handle_stream_event({"type": "run_start", "run_id": "img_run_2", "grid": 1, "seeds": [99]})
    assert len(tab._step_pixmap_cache) == 0
    assert tab._cache_generation > gen_before_run_start
    assert all(len(tile._scale_cache) == 0 for tile in tab.tiles)

    tab.stop_timers()
    tab.deleteLater()
    qapp.processEvents()


def test_image_tab_768x768_grid_steady_state_tick_latency(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    blend_calls = 0
    pil_calls = 0
    scale_calls = 0
    orig_it_blend = it.blend_attention
    orig_it_conv = it.pil_to_qpixmap
    orig_scaled = QPixmap.scaled

    def counting_blend(img: Image.Image, heat_map: np.ndarray, opacity: float = 0.6) -> Image.Image:
        nonlocal blend_calls
        blend_calls += 1
        return orig_it_blend(img, heat_map, opacity=opacity)

    def counting_it_conv(img: Image.Image) -> QPixmap:
        nonlocal pil_calls
        pil_calls += 1
        return orig_it_conv(img)

    def counting_scaled(self: QPixmap, *args, **kwargs):
        nonlocal scale_calls
        scale_calls += 1
        return orig_scaled(self, *args, **kwargs)

    monkeypatch.setattr(it, "blend_attention", counting_blend)
    monkeypatch.setattr(it, "pil_to_qpixmap", counting_it_conv)
    monkeypatch.setattr(QPixmap, "scaled", counting_scaled)

    tab = it.ImageGenTab(_DummyEngine(), {"models": []}, {}, lambda: None)
    grid = 2
    n_tiles = grid * grid
    n_steps = 5

    tab.handle_stream_event(
        {
            "type": "run_start",
            "run_id": "bench_img_768",
            "grid": grid,
            "seeds": list(range(n_tiles)),
            "labels": [f"Tile {i}" for i in range(n_tiles)],
        }
    )
    for tile in tab.tiles:
        tile.resize(260, 260)

    for s in range(n_steps):
        imgs = [
            _make_img((768, 768), ((s * 40 + i * 25) % 256, 90, (i * 35 + 40) % 256))
            for i in range(n_tiles)
        ]
        tab.handle_stream_event(
            {
                "type": "step",
                "step": s + 1,
                "total_steps": n_steps,
                "stage": "final",
                "pil_images": imgs,
            }
        )

    rng = np.random.default_rng(13)
    token_maps = [{"token": "glow", "maps": rng.random((n_tiles, 24, 24), dtype=np.float32)}]
    tab.handle_stream_event({"type": "run_complete", "token_maps": token_maps})
    tab._active_attn_token = 0

    def _paint_all_tiles() -> None:
        for tile in tab.tiles:
            _force_paint(tile)

    # Pass 1 (cold with word glow): blends attention, converts PIL -> QPixmap, and scales at 768x768
    blend_calls = 0
    pil_calls = 0
    scale_calls = 0
    tab._step_idx = -1
    t0 = time.perf_counter()
    for _ in range(n_steps):
        tab._on_replay_tick()
        _paint_all_tiles()
    cold_ms_per_tick = ((time.perf_counter() - t0) * 1000.0) / n_steps
    assert blend_calls == n_steps * n_tiles
    assert pil_calls == n_steps * n_tiles
    assert scale_calls == n_steps * n_tiles

    # Pass 2 (warm steady-state cached): zero blend_attention, pil_to_qpixmap, and QPixmap.scaled calls
    tab._step_idx = -1
    t1 = time.perf_counter()
    for _ in range(n_steps):
        tab._on_replay_tick()
        _paint_all_tiles()
    warm_ms_per_tick = ((time.perf_counter() - t1) * 1000.0) / n_steps

    assert blend_calls == n_steps * n_tiles
    assert pil_calls == n_steps * n_tiles
    assert scale_calls == n_steps * n_tiles
    assert warm_ms_per_tick < cold_ms_per_tick / 5.0

    tab.stop_timers()
    tab.deleteLater()
    qapp.processEvents()
