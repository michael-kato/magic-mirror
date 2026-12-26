"""Headless PySide6 regression tests for Image TE/VAE restore, Image/Video seed-lock sync, and Comic busy guards."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tabs.comic_tab import STORY_PRESETS, ComicTab
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.image_tab import ImageGenTab
from tabs.settings_store import AppSettingsStore
from tabs.video_tab import VideoGenTab


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def _sample_local_assets() -> dict[str, Any]:
    return {
        "models": [
            {
                "id": "/models/cosmos_test.safetensors",
                "name": "Cosmos Test",
                "family": "cosmos_image",
                "arch": "cosmos_image",
                "default_steps": 20,
                "default_cfg": 4.0,
            },
            {
                "id": "/models/wan_video_test.safetensors",
                "name": "Wan Video Test",
                "family": "wan",
                "arch": "wan22",
                "is_video": True,
                "default_steps": 16,
                "default_cfg": 5.0,
            },
        ],
        "text_encoders": [
            {"name": "Qwen3-4B TE", "path": "/models/text_encoders/qwen3_4b.safetensors"},
            {"name": "UMT5-XXL TE", "path": "/models/text_encoders/umt5_xxl.safetensors"},
        ],
        "vaes": [
            {"name": "Qwen Image VAE", "path": "/models/vae/qwen_image_vae.safetensors"},
            {"name": "Wan 2.2 VAE", "path": "/models/vae/wan22_vae.safetensors"},
        ],
    }


def _make_image_tab(
    local_assets: dict[str, Any] | None = None,
    settings_store: AppSettingsStore | None = None,
) -> ImageGenTab:
    return ImageGenTab(
        engine=SimpleNamespace(),
        local_assets=local_assets if local_assets is not None else _sample_local_assets(),
        settings_store=settings_store if settings_store is not None else AppSettingsStore.in_memory(),
    )


def _make_video_tab(
    local_assets: dict[str, Any] | None = None,
    settings_store: AppSettingsStore | None = None,
) -> VideoGenTab:
    return VideoGenTab(
        engine=SimpleNamespace(),
        local_assets=local_assets if local_assets is not None else _sample_local_assets(),
        settings_store=settings_store if settings_store is not None else AppSettingsStore.in_memory(),
    )


def _make_comic_tab(local_assets: dict[str, Any] | None = None) -> ComicTab:
    return ComicTab(
        engine=SimpleNamespace(),
        local_assets=local_assets if local_assets is not None else _sample_local_assets(),
        settings_store=AppSettingsStore.in_memory(),
    )


def test_image_tab_save_and_load_restores_te_and_vae_with_auto_fallback(qapp: QApplication) -> None:
    store = AppSettingsStore.in_memory()
    tab = _make_image_tab(settings_store=store)
    try:
        mid = tab.selected_model_id()
        assert mid == "/models/cosmos_test.safetensors"

        te_path = "/models/text_encoders/qwen3_4b.safetensors"
        vae_path = "/models/vae/qwen_image_vae.safetensors"
        tab.combo_te.setCurrentIndex(tab.combo_te.findData(te_path))
        tab.combo_vae.setCurrentIndex(tab.combo_vae.findData(vae_path))
        assert tab.combo_te.currentData() == te_path
        assert tab.combo_vae.currentData() == vae_path

        # Save settings for current model
        tab._on_save_for_model_clicked()
        saved = store.get_model_settings(mid)
        assert saved["text_encoder_path"] == te_path
        assert saved["vae_path"] == vae_path

        # Change both selectors to different values, then restore via Load Saved
        tab.combo_te.setCurrentIndex(0)
        tab.combo_vae.setCurrentIndex(tab.combo_vae.findData("/models/vae/wan22_vae.safetensors"))
        tab._on_load_saved_model_cfg_clicked()
        assert tab.combo_te.currentData() == te_path
        assert tab.combo_vae.currentData() == vae_path

        # Applying a preset without TE/VAE keys leaves current TE/VAE untouched
        tab._apply_settings_dict({"steps": 12, "cfg": 2.5})
        assert tab.combo_te.currentData() == te_path
        assert tab.combo_vae.currentData() == vae_path

        # Explicit None restores Auto (index 0)
        store.set_model_settings(mid, {**saved, "text_encoder_path": None, "vae_path": None})
        tab._on_load_saved_model_cfg_clicked()
        assert tab.combo_te.currentIndex() == 0
        assert tab.combo_te.currentData() is None
        assert tab.combo_vae.currentIndex() == 0
        assert tab.combo_vae.currentData() is None

        # Missing local asset paths fall back to Auto (index 0)
        tab.combo_te.setCurrentIndex(tab.combo_te.findData(te_path))
        tab.combo_vae.setCurrentIndex(tab.combo_vae.findData(vae_path))
        store.set_model_settings(
            mid,
            {
                **saved,
                "text_encoder_path": "/models/text_encoders/deleted_te.safetensors",
                "vae_path": "/models/vae/deleted_vae.safetensors",
            },
        )
        tab._on_load_saved_model_cfg_clicked()
        assert tab.combo_te.currentIndex() == 0
        assert tab.combo_te.currentData() is None
        assert tab.combo_vae.currentIndex() == 0
        assert tab.combo_vae.currentData() is None
    finally:
        tab.close()


def test_image_tab_seed_spin_and_lock_button_bidirectional_sync(qapp: QApplication) -> None:
    tab = _make_image_tab()
    try:
        toasts: list[str] = []
        spin_signals: list[int] = []
        toggle_signals: list[bool] = []
        tab.toast_requested.connect(toasts.append)
        tab.spin_seed.valueChanged.connect(spin_signals.append)
        tab.btn_lock_seed.toggled.connect(toggle_signals.append)

        # Startup state: Random (-1), unlocked
        assert tab.spin_seed.value() == -1
        assert tab.btn_lock_seed.isChecked() is False
        assert tab.btn_lock_seed.text() == "🔓 Seed"

        # Typing a fixed seed updates btn_lock_seed without firing toggled or toast
        tab.spin_seed.setValue(42)
        assert tab.btn_lock_seed.isChecked() is True
        assert tab.btn_lock_seed.text() == "🔒 Seed"
        assert toggle_signals == []
        assert toasts == []

        # Seed 0 is also a valid fixed seed
        tab.spin_seed.setValue(0)
        assert tab.btn_lock_seed.isChecked() is True
        assert tab.btn_lock_seed.text() == "🔒 Seed"
        assert toggle_signals == []
        assert toasts == []

        # Resetting to Random (-1) unchecks btn_lock_seed without toast
        tab.spin_seed.setValue(-1)
        assert tab.btn_lock_seed.isChecked() is False
        assert tab.btn_lock_seed.text() == "🔓 Seed"
        assert toggle_signals == []
        assert toasts == []

        # Toggling btn_lock_seed ON picks a valid seed, updates label, emits one toast, no spin feedback loop
        spin_signals.clear()
        tab._active_seeds = [1337]
        tab.btn_lock_seed.setChecked(True)
        assert tab.spin_seed.value() == 1337
        assert tab.btn_lock_seed.text() == "🔒 Seed"
        assert len(toasts) == 1
        assert "1337" in toasts[0]
        assert spin_signals == []

        # Toggling btn_lock_seed OFF resets spin_seed to -1 with no feedback loop or extra toast
        tab.btn_lock_seed.setChecked(False)
        assert tab.spin_seed.value() == -1
        assert tab.btn_lock_seed.text() == "🔓 Seed"
        assert len(toasts) == 1
        assert spin_signals == []

        # New Random resets locked seed cleanly with zero toasts
        toasts.clear()
        tab.spin_seed.setValue(999)
        assert tab.btn_lock_seed.isChecked() is True
        tab.edit_prompt.setText("")  # keep _on_generate_clicked a no-op
        tab._on_next_seeds()
        assert tab.spin_seed.value() == -1
        assert tab.btn_lock_seed.isChecked() is False
        assert tab.btn_lock_seed.text() == "🔓 Seed"
        assert toasts == []
    finally:
        tab.close()


def test_video_tab_seed_spin_and_lock_button_bidirectional_sync(qapp: QApplication) -> None:
    tab = _make_video_tab()
    try:
        toasts: list[str] = []
        spin_signals: list[int] = []
        toggle_signals: list[bool] = []
        tab.toast_requested.connect(toasts.append)
        tab.spin_seed.valueChanged.connect(spin_signals.append)
        tab.btn_lock_seed.toggled.connect(toggle_signals.append)

        # Startup state
        assert tab.spin_seed.value() == -1
        assert tab.btn_lock_seed.isChecked() is False
        assert tab.btn_lock_seed.text() == "🔓 Seed"

        # Typing a fixed seed checks btn_lock_seed without toggled loop or toast
        tab.spin_seed.setValue(42)
        assert tab.btn_lock_seed.isChecked() is True
        assert tab.btn_lock_seed.text() == "🔒 Seed"
        assert toggle_signals == []
        assert toasts == []

        # Seed 0 is locked
        tab.spin_seed.setValue(0)
        assert tab.btn_lock_seed.isChecked() is True
        assert tab.btn_lock_seed.text() == "🔒 Seed"
        assert toggle_signals == []
        assert toasts == []

        # Resetting to Random (-1) unlocks without toast
        tab.spin_seed.setValue(-1)
        assert tab.btn_lock_seed.isChecked() is False
        assert tab.btn_lock_seed.text() == "🔓 Seed"
        assert toggle_signals == []
        assert toasts == []

        # Toggling btn_lock_seed ON picks a valid seed, emits one toast, blocks spin_seed signal loop
        spin_signals.clear()
        tab._active_seeds = [2026]
        tab.btn_lock_seed.setChecked(True)
        assert tab.spin_seed.value() == 2026
        assert tab.btn_lock_seed.text() == "🔒 Seed"
        assert len(toasts) == 1
        assert "2026" in toasts[0]
        assert spin_signals == []

        # Toggling btn_lock_seed OFF resets to -1 without loop or toast
        tab.btn_lock_seed.setChecked(False)
        assert tab.spin_seed.value() == -1
        assert tab.btn_lock_seed.text() == "🔓 Seed"
        assert len(toasts) == 1
        assert spin_signals == []

        # New Random resets locked seed cleanly with zero toasts
        toasts.clear()
        tab.spin_seed.setValue(777)
        assert tab.btn_lock_seed.isChecked() is True
        tab.edit_prompt.setText("")  # keep _on_generate_clicked a no-op
        tab._on_next_seed()
        assert tab.spin_seed.value() == -1
        assert tab.btn_lock_seed.isChecked() is False
        assert tab.btn_lock_seed.text() == "🔓 Seed"
        assert toasts == []
    finally:
        tab.close()


def test_comic_tab_busy_guards_disable_controls_and_preserve_live_tiles(qapp: QApplication) -> None:
    tab = _make_comic_tab()
    try:
        # Ensure we start with 4 panels and a reference image so btn_clear_ref is visible too
        idx_four = tab.combo_count.findData(4)
        assert idx_four >= 0
        tab.combo_count.setCurrentIndex(idx_four)
        tab.set_reference_image(Image.new("RGB", (64, 64), (80, 120, 200)), "Hero Ref")
        assert len(tab._tiles) == 4
        original_tiles = list(tab._tiles)

        # Enter busy state
        tab.on_busy_changed(True)
        assert tab.btn_gen.isEnabled() is True
        assert tab.btn_gen.text() == "Stop"
        for ctrl in (
            tab.btn_load,
            tab.btn_presets,
            tab.combo_count,
            tab.combo_model,
            tab.combo_res,
            tab.btn_pick_ref,
            tab.btn_clear_ref,
        ):
            assert ctrl.isEnabled() is False

        # Programmatic panel count change and preset apply while busy must not rebuild tiles
        idx_two = tab.combo_count.findData(2)
        assert idx_two >= 0
        tab.combo_count.setCurrentIndex(idx_two)
        tab._on_panel_count_changed()
        preset_name, preset_cfg = STORY_PRESETS[0]
        tab._apply_story_preset(preset_name, preset_cfg)

        assert len(tab._tiles) == 4
        assert tab._tiles == original_tiles

        # Streaming step and final events update all 4 active tiles cleanly
        step_imgs = [Image.new("RGB", (64, 64), (i * 50, 40, 180)) for i in range(4)]
        tab.handle_comic_event(
            {
                "type": "step",
                "step": 2,
                "total_steps": 4,
                "stage": "x0",
                "decoder": "tiny_cpu_micro",
                "step_ms": 15,
                "pil_images": step_imgs,
            }
        )
        final_imgs = [Image.new("RGB", (64, 64), (20, i * 60, 140)) for i in range(4)]
        tab.handle_comic_event(
            {
                "type": "step",
                "step": 4,
                "total_steps": 4,
                "stage": "final",
                "decoder": "tiny_cpu_micro",
                "step_ms": 18,
                "pil_images": final_imgs,
            }
        )
        assert len(tab._final_pils) == 4
        assert tab.btn_save_page.isEnabled() is True
        assert tab.btn_lock_sel.isEnabled() is True
        assert tab.btn_to_vid.isEnabled() is True

        # Exit busy state -> all controls re-enabled and panel count changes work again
        tab.on_busy_changed(False)
        assert tab.btn_gen.isEnabled() is True
        assert tab.btn_gen.text() == "Generate Panels"
        for ctrl in (
            tab.btn_load,
            tab.btn_presets,
            tab.combo_count,
            tab.combo_model,
            tab.combo_res,
            tab.btn_pick_ref,
            tab.btn_clear_ref,
        ):
            assert ctrl.isEnabled() is True

        tab._on_panel_count_changed()
        assert len(tab._tiles) == 2
    finally:
        tab.close()
