"""Regression tests for PictureTile scaling cache, coalesced updates, shared morph clock,
VideoGenTab frame pixmap caching, and tab-switch pause/resume behavior.
"""
from __future__ import annotations

import gc
import os
from pathlib import Path
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from PIL import Image
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QRect, Qt, QTimer
from PySide6.QtGui import QPaintEvent, QPixmap
from PySide6.QtWidgets import QApplication, QTabWidget, QVBoxLayout

import magic_mirror as mm
import tabs.common as tc
from tabs.common import BaseWorkspaceTab, PictureTile, get_shared_morph_clock, pil_to_qpixmap
import tabs.video_tab as vt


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
