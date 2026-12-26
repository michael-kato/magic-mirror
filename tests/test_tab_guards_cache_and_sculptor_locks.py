"""Regression tests for tab guards, RAM+disk snippet cache clearing, lock-safe sculptor reads, and 3D scan error reset."""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import magic_mirror
import model_atlas
from error_recovery import RecoveryInfo, RecoveryOperation
from reverse_lens import AxisDecoding, HeadDictionaryEntry, ModelDictionaryResult
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.model_viewer_tab import ModelViewerTab
from tabs.sculpt_tab import SculptTab
from xray import NegativeLoRASculptor, SuppressionRule


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def _wait_until(qapp: QApplication, predicate: Any, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    qapp.processEvents()
    assert predicate(), "Timed out waiting for condition"


def _make_dict_entry(layer_idx: int = 0, head_idx: int = 1) -> HeadDictionaryEntry:
    ax0 = AxisDecoding(
        axis_idx=0,
        singular_value=2.0,
        energy_fraction=0.65,
        vector=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        pos_words=[("watermark", 0.9), ("logo", 0.8)],
        neg_words=[("clean", -0.7)],
    )
    return HeadDictionaryEntry(
        layer_idx=layer_idx,
        layer_name="block_0",
        head_idx=head_idx,
        total_energy=3.0,
        axes=[ax0],
    )


def _make_dict_result(entry: HeadDictionaryEntry) -> ModelDictionaryResult:
    return ModelDictionaryResult(
        mode="concept_atlas",
        vocab_size=128,
        text_dim=4,
        layer_names=["block_0"],
        layer_heads=[2],
        entries=[entry],
        entry_map={(entry.layer_idx, entry.head_idx): entry},
    )


# ---------------------------------------------------------------------------
# 1. Hosted mode blocks ModelViewerTab controls, shortcuts, and handlers
# ---------------------------------------------------------------------------


def test_hosted_mode_disables_subview_controls_and_blocks_shortcuts_and_handlers(qapp: QApplication) -> None:
    engine = SimpleNamespace(
        pipe=SimpleNamespace(is_hosted=True),
        model_id="hosted:pollinations:flux",
        sculptor=NegativeLoRASculptor(),
    )
    tab = ModelViewerTab(engine)
    try:
        tab.edit_search.setText("volcano")
        tab.edit_xray_word.setText("watermark")
        tab.edit_xray_base.setText("clean")

        tab.on_model_loaded({"capabilities": {"is_hosted": True}})
        # Even after on_busy_changed(False), Hosted controls must remain disabled
        tab.on_busy_changed(False)

        hosted_gated = [
            tab.edit_search,
            tab.combo_heat_mode,
            tab.btn_scan,
            tab.btn_demo_scan,
            tab.btn_search,
            tab.edit_xray_word,
            tab.edit_xray_base,
            tab.btn_xray_scan,
            tab.xray_heatmap,
            tab.slider_brush_scale,
            tab.combo_dampen_mode,
            tab.chk_dampen_enabled,
            tab.spin_auto_pct,
            tab.btn_auto_shrink,
            tab.btn_reset_regions,
            tab.list_top_regions,
            tab.combo_dict_mode,
            tab.btn_dict_decode,
            tab.edit_dict_filter,
            tab.list_dict_heads,
            tab.spin_dict_scale,
            tab.btn_probe,
            tab.chk_auto_resolve,
        ]
        for ctrl in hosted_gated:
            assert ctrl.isEnabled() is False, f"Expected {ctrl} to stay disabled in Hosted mode"
            assert "Get Models" in ctrl.toolTip()

        search_calls: list[tuple[str, str]] = []
        xray_calls: list[tuple[str, str]] = []
        dict_calls: list[str] = []
        tab.search_heatmap_requested.connect(lambda q, m: search_calls.append((q, m)))
        tab.scan_xray_2d_requested.connect(lambda w, b: xray_calls.append((w, b)))
        tab.decode_dictionary_requested.connect(dict_calls.append)

        # Ctrl+Enter across all three sub-views must no-op in Hosted mode
        for idx in (0, 1, 2):
            tab._switch_subview(idx)
            assert tab.trigger_primary_action() is True

        # Direct handler calls must also no-op in Hosted mode
        tab._on_search_submit()
        tab._on_scan_xray_clicked()
        tab._on_decode_dict_clicked()

        assert search_calls == []
        assert xray_calls == []
        assert dict_calls == []
    finally:
        tab.close()


# ---------------------------------------------------------------------------
# 2. _ensure_model_loaded & _on_busy_done capability gating
# ---------------------------------------------------------------------------


def test_ensure_model_loaded_blocks_hosted_selection_and_on_busy_done_skips_hosted_callback(
    qapp: QApplication,
) -> None:
    with (
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            win.show()
            qapp.processEvents()
            win.engine.pipe = None
            win.image_tab.selected_model_id = MagicMock(return_value="hosted:pollinations:flux")
            win.video_tab.selected_model_id = MagicMock(return_value="")

            load_calls: list[tuple[Any, ...]] = []
            win.sig_load.disconnect()
            win.sig_load.connect(lambda *args: load_calls.append(args))

            ran: list[str] = []
            ok = win._ensure_model_loaded(RecoveryOperation.SCAN_3D, lambda: ran.append("scan"))

            assert ok is False
            assert load_calls == []
            assert win._pending_post_load_cb is None
            assert ran == []
            assert win.recovery_banner.isVisible()

            # Even if a post-load callback were queued and a Hosted pipe ended up loaded,
            # _on_busy_done must NOT run it.
            win._pending_post_load_cb = lambda: ran.append("should_not_run")
            win.engine.pipe = SimpleNamespace(is_hosted=True)
            win._on_busy_done()
            assert ran == []
            assert win._pending_post_load_cb is None

            # Already-loaded Hosted pipe is also rejected by _ensure_model_loaded
            ok2 = win._ensure_model_loaded(RecoveryOperation.SCAN_XRAY_2D, lambda: ran.append("xray"))
            assert ok2 is False
            assert load_calls == []
            assert ran == []
        finally:
            win.close()


# ---------------------------------------------------------------------------
# 3. Thread-safe SnippetResolver RAM + disk cache clearing via MirrorWorker
# ---------------------------------------------------------------------------


def test_clear_cards_via_worker_clears_ram_and_disk_caches_off_ui_thread(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")

    with (
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            model_key = "local-model-clear-test.safetensors"
            other_key = "other-model.safetensors"
            win.engine.model_id = model_key

            img = Image.new("RGB", (16, 16), color=(12, 34, 56))
            win._worker.resolver._store(model_key, "volcano", "glimpse", img)
            win._worker.resolver._store(other_key, "ocean", "glimpse", img)

            # Verify both RAM and disk are populated before clearing
            assert win._worker.resolver.get_cached(model_key, "volcano") is not None
            model_dir = model_atlas.snippet_cache_dir_for_model(model_key)
            assert list(model_dir.glob("*.png"))

            clear_threads: list[QThread | None] = []
            orig_clear = model_atlas.clear_snippet_cache

            def _wrapped_clear(mk: str | None = None) -> int:
                clear_threads.append(QThread.currentThread())
                return orig_clear(mk)

            import app_worker as app_worker_mod

            monkeypatch.setattr(app_worker_mod, "clear_snippet_cache", _wrapped_clear)

            toasts: list[str] = []
            win.viewer_tab.toast_requested.connect(toasts.append)

            win.viewer_tab.btn_clear_snips.click()
            _wait_until(qapp, lambda: win.viewer_tab.btn_clear_snips.isEnabled() and len(toasts) == 1)

            # Disk deletion ran off the Qt main thread
            assert len(clear_threads) == 1
            assert clear_threads[0] is not qapp.thread()

            # Both RAM (_mem_cache) and disk PNGs for model_key are gone
            assert win._worker.resolver.get_cached(model_key, "volcano") is None
            assert list(model_dir.glob("*.png")) == []

            # Unrelated model's cache entry remains intact
            assert win._worker.resolver.get_cached(other_key, "ocean") is not None
        finally:
            win.close()


def test_snippet_resolver_clear_memory_cache_thread_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")
    resolver = model_atlas.SnippetResolver()
    img = Image.new("RGB", (8, 8), color=(90, 90, 90))
    errors: list[Exception] = []

    def _writer() -> None:
        try:
            for i in range(40):
                resolver._store("m1", f"word_{i}", "glimpse", img)
        except Exception as exc:
            errors.append(exc)

    def _clearer() -> None:
        try:
            for _ in range(40):
                resolver.clear_memory_cache("m1")
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_writer)
    t2 = threading.Thread(target=_clearer)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert errors == []


# ---------------------------------------------------------------------------
# 4. Unloaded SculptTab guards & tooltips + lock-protected sculptor reads
# ---------------------------------------------------------------------------


def test_sculpt_tab_unloaded_guards_disable_controls_with_tooltips(qapp: QApplication) -> None:
    eng = SimpleNamespace(pipe=None, model_id="", sculptor=NegativeLoRASculptor())
    tab = SculptTab(eng)
    try:
        gated = (
            tab.btn_add,
            tab.btn_remove_rule,
            tab.btn_clear_rules,
            tab.btn_reset_heads,
            tab.btn_rebuild,
            tab.btn_save,
            tab.btn_load,
            tab.btn_compare,
            tab.slider_scale,
        )
        for ctrl in gated:
            assert ctrl.isEnabled() is False
            assert "local model" in ctrl.toolTip().lower()

        # Loading a local model re-enables all gated controls
        eng.pipe = SimpleNamespace(is_hosted=False)
        tab.on_model_loaded({"capabilities": {"is_hosted": False}})
        for ctrl in gated:
            assert ctrl.isEnabled() is True
    finally:
        tab.close()


def test_sculpt_tab_and_model_viewer_use_locked_sculptor_helpers(qapp: QApplication) -> None:
    sc = NegativeLoRASculptor()
    sc.add_rule(SuppressionRule(erase="watermark", label="watermark"))
    sc.set_head_scale(0, 1, 0.35)

    eng = SimpleNamespace(pipe=SimpleNamespace(is_hosted=False), model_id="local.safetensors", sculptor=sc)
    sculpt_tab = SculptTab(eng)
    viewer_tab = ModelViewerTab(eng)
    try:
        with patch.object(sc, "get_snapshot", wraps=sc.get_snapshot) as mock_snap:
            assert sculpt_tab._has_exportable_sculpt() is True
            assert mock_snap.call_count >= 1

        entry = _make_dict_entry(0, 1)
        viewer_tab.set_dictionary_result(_make_dict_result(entry))
        with patch.object(sc, "get_head_scales", wraps=sc.get_head_scales) as mock_scales:
            viewer_tab._on_dict_head_selected(0)
            assert mock_scales.call_count == 1
            assert "scale 0.35" in viewer_tab.lbl_dict_selected.text()
    finally:
        sculpt_tab.close()
        viewer_tab.close()


# ---------------------------------------------------------------------------
# 5. SCAN_3D error resets lbl_atlas_stats away from scanning text
# ---------------------------------------------------------------------------


def test_scan_3d_error_resets_atlas_stats_label(qapp: QApplication) -> None:
    with (
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            win.engine.pipe = SimpleNamespace(is_hosted=False)
            win.viewer_tab.on_model_loaded({"capabilities": {"is_hosted": False}})
            assert "scanning 3d embedding space" in win.viewer_tab.lbl_atlas_stats.text().lower()

            win._on_error(
                RecoveryInfo(
                    title="3D model scan failed",
                    guidance="Retry scanning or check memory.",
                    category="generic",
                    operation=RecoveryOperation.SCAN_3D,
                )
            )
            txt = win.viewer_tab.lbl_atlas_stats.text().lower()
            assert "scanning" not in txt
            assert "failed" in txt
        finally:
            win.close()
