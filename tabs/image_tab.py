"""Image Generation Tab — Full-canvas live streaming image diffusion studio."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMenu,
    QWidget,
)

from engine import MODEL_PRESETS
from native_runtime.backend import classify_local_model
from prompt_probe import get_family_presets

from .common import (
    TILE_ACTION_COMPARE,
    TILE_ACTION_COPY,
    TILE_ACTION_INPUT,
    TILE_ACTION_SAVE,
    TILE_ACTION_SEND_VIDEO,
    BaseWorkspaceTab,
    blend_attention,
    pil_to_qpixmap,
    safe_open_image,
    safe_save_image,
)
from .image_tab_panels import (
    apply_settings_dict,
    build_generate_request_kwargs,
    build_image_tab_ui,
    collect_model_settings,
    populate_asset_combos,
    populate_model_combo,
    rebuild_tiles_grid,
    rebuild_word_strip_panel,
    sync_combo_selection,
)


class ImageGenTab(BaseWorkspaceTab):
    """Spacious dedicated Image Generation workspace (1x1..NxN grid, live streaming, attention glow, A/B compare)."""

    tab_id = "image_gen"
    tab_title = "Image Generation"

    load_model_requested = Signal(str, str, object, object, bool)
    generate_requested = Signal(object)
    compare_requested = Signal(object)
    cancel_requested = Signal()
    send_frame_to_video_requested = Signal(object, str)  # (PIL, label)
    probe_model_requested = Signal()
    toast_requested = Signal(str)

    _SIZE_STEPS = (256, 512, 640, 768, 1024)
    _WORKFLOW_PRESETS: tuple[tuple[str, dict[str, Any]], ...] = (
        ("Draft  (8 steps · 512px · 1×1)", {"steps": 8, "cfg": 3.5, "width": 512, "height": 512, "grid": 1, "decoder": "latent_rgb"}),
        ("Survey  (10 steps · 512px · 3×3)", {"steps": 10, "cfg": 4.0, "width": 512, "height": 512, "grid": 3, "decoder": "latent_rgb"}),
        ("Balanced  (18 steps · 768px · 1×1)", {"steps": 18, "cfg": 4.5, "width": 768, "height": 768, "grid": 1, "decoder": "latent_rgb"}),
        ("Detail  (32 steps · 1024px · 1×1)", {"steps": 32, "cfg": 5.5, "width": 1024, "height": 1024, "grid": 1, "decoder": "latent_rgb"}),
    )

    def __init__(
        self,
        engine: Any,
        local_assets: dict[str, Any],
        model_settings: dict[str, dict[str, Any]],
        save_settings_cb: Any,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self._local_assets = local_assets
        self._assets_loaded: bool = bool(
            local_assets.get("models") or local_assets.get("text_encoders") or local_assets.get("vaes")
        )
        self._manual_models: dict[str, dict[str, Any]] = {}
        self._model_settings = model_settings
        self._save_settings_cb = save_settings_cb
        self._preset_by_id: dict[str, dict[str, Any]] = {}
        self._last_auto_neg: str = ""

        self._busy = False
        self._grid = 1
        self._selected_tile = 0
        self._active_run_id = ""
        self._active_labels: list[str] = []
        self._active_seeds: list[int] = []
        self._ab_mode = False
        self._history: list[dict[str, Any]] = []
        self._step_idx = -1
        self._token_maps: list[dict[str, Any]] = []
        self._active_attn_token: int | None = None
        self._input_pil: Image.Image | None = None
        self._pending_live_regen = False

        self._replay_timer = QTimer(self)
        self._replay_timer.setInterval(180)
        self._replay_timer.timeout.connect(self._on_replay_tick)

        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(450)
        self._live_timer.timeout.connect(self._trigger_live_regen)

        self._build_ui()
        self._populate_models()

    def _build_ui(self) -> None:
        build_image_tab_ui(self)

    # ------------------------------------------------------------------
    # Public Helpers & Lifecycle
    # ------------------------------------------------------------------

    def set_local_assets(self, local_assets: dict[str, Any]) -> None:
        populate_asset_combos(self, local_assets)

    def _populate_models(self, preserve_selection: str = "") -> None:
        populate_model_combo(self, preserve_selection=preserve_selection)

    def _on_online_presets_toggled(self, checked: bool) -> None:
        if not checked:
            self.edit_custom_model.setVisible(False)
        self._populate_models()

    def selected_model_id(self) -> str:
        data = str(self.combo_model.currentData() or "")
        if data == "__custom__":
            return self.edit_custom_model.text().strip()
        return data

    def allow_online_download(self) -> bool:
        if not self.chk_online_presets.isChecked():
            return False
        data = str(self.combo_model.currentData() or "")
        if data == "__custom__":
            return True
        return any(p["id"] == data for p in MODEL_PRESETS)

    def set_prompt(self, text: str) -> None:
        self.edit_prompt.setText(text)
        self.edit_prompt.setFocus()

    def get_current_pil(self) -> Image.Image | None:
        if not self._history or not (0 <= self._step_idx < len(self._history)):
            return None
        imgs = self._history[self._step_idx].get("pil_images") or []
        if not imgs:
            return None
        return imgs[min(self._selected_tile, len(imgs) - 1)]

    def on_busy_changed(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self.btn_gen.setText("Stop")
            self.btn_gen.setObjectName("StopBtn")
        else:
            self.btn_gen.setText("Generate")
            self.btn_gen.setObjectName("PrimaryBtn")
        self.btn_gen.style().unpolish(self.btn_gen)
        self.btn_gen.style().polish(self.btn_gen)
        for b in (self.btn_load, self.btn_browse, self.btn_next_seeds, self.btn_compare):
            b.setEnabled(not busy)
        self.insights_drawer.set_busy(busy)
        if not busy and self._pending_live_regen and self.btn_live_mode.isChecked():
            self._pending_live_regen = False
            self._on_generate_clicked()

    def handle_stream_event(self, ev: dict[str, Any]) -> None:
        t = ev.get("type")
        if t == "run_start":
            self._stop_replay()
            self._active_run_id = ev["run_id"]
            self._active_labels = ev.get("labels", [])
            self._active_seeds = [int(s) for s in (ev.get("seeds") or [])]
            self._history = []
            self._step_idx = -1
            self._token_maps = []
            self._active_attn_token = None
            self._rebuild_word_strip()
            self._rebuild_tiles(int(ev.get("grid", 1)), ab_mode=False)
        elif t == "step":
            self._history.append(ev)
            self.slider_step.blockSignals(True)
            self.slider_step.setRange(0, len(self._history) - 1)
            self.slider_step.setValue(len(self._history) - 1)
            self.slider_step.blockSignals(False)
            self._render_step(len(self._history) - 1)
        elif t == "run_complete":
            self._token_maps = ev.get("token_maps") or []
            self._rebuild_word_strip()

    def handle_ab_event(self, side: str, ev: dict[str, Any]) -> None:
        if ev.get("type") != "step":
            return
        idx = 0 if side == "base" else 1
        cap = "Original" if side == "base" else "Sculpted"
        imgs = ev.get("pil_images") or []
        if imgs and idx < len(self.tiles):
            self.tiles[idx].set_content(imgs[0], f"{cap} · {ev['step']}/{ev['total_steps']}")

    def trigger_generate(self) -> None:
        self._on_generate_clicked()

    def trigger_compare(self) -> None:
        self._on_compare_clicked()

    def trigger_next_seeds(self) -> None:
        self._on_next_seeds()

    def apply_preset_index(self, idx: int) -> None:
        if 0 <= idx < len(self._WORKFLOW_PRESETS):
            label, cfg = self._WORKFLOW_PRESETS[idx]
            self._apply_preset(label.split()[0], cfg)

    def step_delta(self, delta: int) -> None:
        if not self._history:
            return
        nxt = max(0, min(len(self._history) - 1, self._step_idx + delta))
        self.slider_step.blockSignals(True)
        self.slider_step.setValue(nxt)
        self.slider_step.blockSignals(False)
        self._render_step(nxt)

    def stop_timers(self) -> None:
        self._stop_replay()
        self._live_timer.stop()

    # ------------------------------------------------------------------
    # Settings & Presets
    # ------------------------------------------------------------------

    def _show_presets_menu(self) -> None:
        menu = QMenu(self)
        for i, (label, cfg) in enumerate(self._WORKFLOW_PRESETS):
            act = menu.addAction(f"{label}   Alt+{i + 1}")
            act.triggered.connect(lambda _c=False, name=label.split()[0], d=cfg: self._apply_preset(name, d))
        menu.exec(self.btn_presets.mapToGlobal(self.btn_presets.rect().bottomLeft()))

    def _apply_preset(self, name: str, cfg: dict[str, Any]) -> None:
        self._apply_settings_dict(cfg)
        if not self._busy:
            self._rebuild_tiles(self._grid)
        self.toast_requested.emit(f"Preset: {name}")

    def _apply_settings_dict(self, cfg_dict: dict[str, Any]) -> None:
        apply_settings_dict(self, cfg_dict)

    def _on_save_for_model_clicked(self) -> None:
        mid = self.selected_model_id()
        if not mid:
            return
        self._model_settings[mid] = collect_model_settings(self)
        self._save_settings_cb()
        self._refresh_model_cfg_buttons()
        self.toast_requested.emit(f"Saved settings for {Path(mid).name}")

    def _on_load_saved_model_cfg_clicked(self) -> None:
        mid = self.selected_model_id()
        if mid in self._model_settings:
            self._apply_settings_dict(self._model_settings[mid])
            self.toast_requested.emit(f"Loaded saved settings for {Path(mid).name}")

    def _refresh_model_cfg_buttons(self) -> None:
        has_saved = self.selected_model_id() in self._model_settings
        self.btn_load_model_cfg.setEnabled(has_saved)
        self.btn_load_model_cfg.setText("Load Saved" if has_saved else "No Saved")

    def _on_model_changed(self) -> None:
        is_custom = str(self.combo_model.currentData() or "") == "__custom__"
        self.edit_custom_model.setVisible(is_custom and self.chk_online_presets.isChecked())
        self._refresh_model_cfg_buttons()
        mid = self.selected_model_id()
        preset = self._preset_by_id.get(mid) or {}
        if mid in self._model_settings:
            self._apply_settings_dict(self._model_settings[mid])
        elif preset:
            self._apply_settings_dict(preset)
        fam_presets = get_family_presets(str(preset.get("family", "custom")))

        self.combo_neg_preset.blockSignals(True)
        self.combo_neg_preset.clear()
        self.combo_neg_preset.addItem("Negative Presets…", None)
        for label, neg_txt in fam_presets.get("negative_presets") or []:
            self.combo_neg_preset.addItem(label, neg_txt)
        self.combo_neg_preset.blockSignals(False)

        cur_neg = self.edit_neg.text().strip()
        rec_neg = str(preset.get("default_negative_prompt") or fam_presets.get("default_negative") or "")
        if rec_neg and (not cur_neg or cur_neg == self._last_auto_neg):
            self.edit_neg.setText(rec_neg)
            self._last_auto_neg = rec_neg

    def _on_neg_preset_selected(self, idx: int) -> None:
        txt = self.combo_neg_preset.itemData(idx)
        if txt:
            self.edit_neg.setText(str(txt))
            self._last_auto_neg = str(txt)
            self.toast_requested.emit(f"Applied negative preset: {self.combo_neg_preset.currentText()}")

    def append_prompt(self, suffix: str) -> None:
        cur = self.edit_prompt.text().strip()
        self.edit_prompt.setText(f"{cur}, {suffix}" if cur else suffix)

    def set_negative_prompt(self, text: str) -> None:
        self.edit_neg.setText(text)
        self._last_auto_neg = text

    def _on_browse_model(self) -> None:
        models_dir = Path.home() / "models"
        start_dir = str(models_dir) if models_dir.is_dir() else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "Choose Image Model", start_dir, "Models (*.safetensors *.ckpt)")
        if not path:
            return
        te_files = (
            [Path(e["path"]) for e in (self._local_assets.get("text_encoders") or [])]
            if self._assets_loaded
            else None
        )
        vae_files = (
            [Path(v["path"]) for v in (self._local_assets.get("vaes") or [])]
            if self._assets_loaded
            else None
        )
        meta = classify_local_model(Path(path), text_encoder_files=te_files, vae_files=vae_files)
        self._manual_models[meta["id"]] = meta
        self._preset_by_id[meta["id"]] = meta
        existing = self.combo_model.findData(meta["id"])
        if existing >= 0:
            self.combo_model.setCurrentIndex(existing)
        else:
            self.combo_model.insertItem(0, meta["name"], meta["id"])
            self.combo_model.setCurrentIndex(0)

    def _on_pick_input_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Pick Input Image", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if not path:
            self._on_clear_input_image()
            return
        img, err = safe_open_image(path, convert_rgb=True)
        if err is not None or img is None:
            if err is not None:
                self.recovery_requested.emit(err, self._on_pick_input_image)
            return
        self._input_pil = img
        self.mask_canvas.set_image(self._input_pil)
        self.lbl_input_img.setText(Path(path).name)

    def _on_clear_input_image(self) -> None:
        self._input_pil = None
        self.mask_canvas.set_image(None)
        self.lbl_input_img.setText("None")

    def _on_paint_mask_toggled(self, checked: bool) -> None:
        self.mask_canvas.paint_enabled = checked
        self.mask_canvas.update()

    def _on_clear_mask(self) -> None:
        self.mask_canvas.clear_mask()

    def _on_mask_brush_changed(self, val: int) -> None:
        self.mask_canvas.brush_radius = int(val)
        self.lbl_mask_brush.setText(f"Mask Brush: {val}px")

    def _toggle_mask_panel(self, checked: bool) -> None:
        self.mask_panel.setVisible(checked)
        if checked and not self.drawer.isVisible():
            self.btn_more.setChecked(True)

    def _toggle_insights_drawer(self, checked: bool) -> None:
        self.insights_drawer.setVisible(checked)
        if checked:
            total = max(900, self.workspace_splitter.width())
            self.workspace_splitter.setSizes([int(total * 0.65), int(total * 0.35)])

    def set_probe_report(self, report: Any) -> None:
        self.insights_drawer.set_probe_report(report)

    def _on_apply_insight_negative(self, neg_text: str) -> None:
        self.set_negative_prompt(neg_text)
        self.toast_requested.emit("Applied recommended negative prompt")

    def _on_append_insight_prompt(self, text: str) -> None:
        self.append_prompt(text)
        self.toast_requested.emit("Appended insight tags to prompt")

    def _toggle_drawer(self, checked: bool) -> None:
        self.drawer.setVisible(checked)
        self.btn_more.setText("More Settings ▴" if checked else "More Settings ▾")

    # ------------------------------------------------------------------
    # Sliders & Grid
    # ------------------------------------------------------------------

    def _on_steps_slider_changed(self, val: int) -> None:
        self.lbl_steps_val.setText(f"Steps: {val}")
        self.spin_steps.blockSignals(True)
        self.spin_steps.setValue(val)
        self.spin_steps.blockSignals(False)

    def _on_steps_spin_changed(self, val: int) -> None:
        self.lbl_steps_val.setText(f"Steps: {val}")
        self.slider_steps.blockSignals(True)
        self.slider_steps.setValue(max(1, min(60, val)))
        self.slider_steps.blockSignals(False)

    def _on_cfg_slider_changed(self, val: int) -> None:
        cfg = val * 0.5
        self.lbl_cfg_val.setText(f"CFG: {cfg:.1f}")
        self.spin_cfg.blockSignals(True)
        self.spin_cfg.setValue(cfg)
        self.spin_cfg.blockSignals(False)

    def _on_cfg_spin_changed(self, val: float) -> None:
        self.lbl_cfg_val.setText(f"CFG: {val:.1f}")
        self.slider_cfg.blockSignals(True)
        self.slider_cfg.setValue(max(0, min(30, int(round(val * 2)))))
        self.slider_cfg.blockSignals(False)

    def _on_size_slider_changed(self, idx: int) -> None:
        sz = self._SIZE_STEPS[max(0, min(len(self._SIZE_STEPS) - 1, idx))]
        self.lbl_size_val.setText(f"Size: {sz}")
        for i in range(self.combo_res.count()):
            if self.combo_res.itemData(i) == (sz, sz):
                self.combo_res.blockSignals(True)
                self.combo_res.setCurrentIndex(i)
                self.combo_res.blockSignals(False)
                break

    def _on_fast_dec_changed(self, _idx: int) -> None:
        sync_combo_selection(self.combo_fast_dec, self.combo_decoder)

    def _on_drawer_dec_changed(self, _idx: int) -> None:
        sync_combo_selection(self.combo_decoder, self.combo_fast_dec)

    def _rebuild_tiles(self, grid: int, ab_mode: bool = False) -> None:
        rebuild_tiles_grid(self, grid, ab_mode=ab_mode)

    def _on_tile_clicked(self, idx: int) -> None:
        self._selected_tile = idx
        for i, t in enumerate(self.tiles):
            t.set_selected(i == idx)

    def _on_grid_changed(self, grid: int) -> None:
        self._grid = max(1, min(8, int(grid)))
        self.lbl_grid_count.setText(f"{self._grid}×{self._grid} = {self._grid * self._grid}")
        if not self._busy:
            self._rebuild_tiles(self._grid)

    def _on_tile_context_action(self, idx: int, action: str) -> None:
        self._on_tile_clicked(idx)
        im = self.get_current_pil()
        if action == TILE_ACTION_SAVE:
            self.save_png()
        elif action == TILE_ACTION_COPY and im is not None:
            QApplication.clipboard().setPixmap(pil_to_qpixmap(im))
            self.toast_requested.emit("Copied image to clipboard")
        elif action == TILE_ACTION_INPUT and im is not None:
            self._input_pil = im.copy()
            self.mask_canvas.set_image(self._input_pil)
            self.lbl_input_img.setText(f"Tile {idx + 1}")
            self.toast_requested.emit(f"Using tile {idx + 1} as img2img input")
        elif action == TILE_ACTION_SEND_VIDEO and im is not None:
            self.send_frame_to_video_requested.emit(im.copy(), f"Image Tile {idx + 1}")
        elif action == TILE_ACTION_COMPARE:
            self._on_compare_clicked()

    # ------------------------------------------------------------------
    # Generation Actions
    # ------------------------------------------------------------------

    def _build_req_kwargs(self, grid_override: int | None = None) -> dict[str, Any]:
        return build_generate_request_kwargs(self, grid_override=grid_override)

    def _on_load_clicked(self) -> None:
        if self._busy:
            return
        mid = self.selected_model_id()
        if mid:
            self.load_model_requested.emit(
                mid, "auto", self.combo_te.currentData(), self.combo_vae.currentData(), self.allow_online_download()
            )

    def _on_generate_clicked(self) -> None:
        if self._busy:
            self.cancel_requested.emit()
            return
        if not self.edit_prompt.text().strip() and self._input_pil is None:
            self.edit_prompt.setFocus()
            return
        self._rebuild_tiles(self._grid, ab_mode=False)
        self.generate_requested.emit(self._build_req_kwargs())

    def _on_compare_clicked(self) -> None:
        if self._busy:
            return
        if not self.edit_prompt.text().strip():
            self.edit_prompt.setFocus()
            return
        self._rebuild_tiles(1, ab_mode=True)
        self.compare_requested.emit(self._build_req_kwargs(grid_override=1))

    def _on_live_mode_toggled(self, checked: bool) -> None:
        self.btn_live_mode.setText("⚡ Live ON" if checked else "⚡ Live")
        if checked:
            self.toast_requested.emit("Live Mode ON — pause typing (0.45 s) to auto-stream")
        else:
            self._live_timer.stop()
            self._pending_live_regen = False

    def _on_live_input_edited(self, _text: str = "") -> None:
        if self.btn_live_mode.isChecked() and self.edit_prompt.text().strip():
            self._live_timer.start()

    def _trigger_live_regen(self) -> None:
        if not self.btn_live_mode.isChecked() or not self.edit_prompt.text().strip():
            return
        if self._busy:
            self._pending_live_regen = True
            self.cancel_requested.emit()
            return
        self._on_generate_clicked()

    def _on_lock_seed_toggled(self, checked: bool) -> None:
        if checked:
            sv = int(self.spin_seed.value())
            if sv < 0:
                if self._active_seeds and 0 <= self._selected_tile < len(self._active_seeds):
                    sv = int(self._active_seeds[self._selected_tile])
                elif self._active_seeds:
                    sv = int(self._active_seeds[0])
                else:
                    sv = random.SystemRandom().randint(0, 2**31 - 1)
                self.spin_seed.setValue(sv)
            self.btn_lock_seed.setText("🔒 Seed")
            self.toast_requested.emit(f"Locked seed {sv}")
        else:
            self.spin_seed.setValue(-1)
            self.btn_lock_seed.setText("🔓 Seed")

    def _on_next_seeds(self) -> None:
        if self._busy:
            return
        if self.btn_lock_seed.isChecked():
            self.btn_lock_seed.blockSignals(True)
            self.btn_lock_seed.setChecked(False)
            self.btn_lock_seed.setText("🔓 Seed")
            self.btn_lock_seed.blockSignals(False)
        self.spin_seed.setValue(-1)
        self._on_generate_clicked()

    # ------------------------------------------------------------------
    # Rendering, Replay & Word Glow
    # ------------------------------------------------------------------

    def _render_step(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._history):
            return
        self._step_idx = idx
        rec = self._history[idx]
        step = rec.get("step", 0)
        tot = rec.get("total_steps", 0)
        stage = str(rec.get("stage", ""))
        step_ms = int(rec.get("step_ms", 0))
        is_live = stage not in ("final",)
        do_morph = is_live and step > 0 and self.chk_morph.isChecked()
        prog = (float(step) / float(tot)) if (is_live and tot > 0) else 0.0
        if isinstance(step, float) and not step.is_integer():
            step_str = f"{int(step)}½" if abs((step % 1) - 0.5) < 0.08 else f"{step:.1f}"
        else:
            step_str = str(int(step))
        tag_str = f" · {stage}" if (stage and stage not in ("x0", "xt", "final")) else ""
        ms_txt = f" · {step_ms} ms" if step_ms > 0 else ""
        self.lbl_step.setText(f"Step {step_str}/{tot}{tag_str}{ms_txt}")

        imgs = rec.get("pil_images") or []
        for i, tile in enumerate(self.tiles):
            if i < len(imgs):
                im = imgs[i]
                if self._active_attn_token is not None and self._active_attn_token < len(self._token_maps):
                    maps = self._token_maps[self._active_attn_token]["maps"]
                    if i < maps.shape[0]:
                        im = blend_attention(im, maps[i], opacity=0.6)
                cap = self._active_labels[i] if i < len(self._active_labels) else ""
                tile.set_progress(prog)
                tile.set_content(im, cap, fast_scale=is_live, morph=do_morph)

    def _on_step_scrub(self, idx: int) -> None:
        self._stop_replay()
        self._render_step(idx)

    def toggle_replay(self) -> None:
        if self._replay_timer.isActive():
            self._stop_replay()
            return
        if len(self._history) <= 1:
            return
        if self._step_idx >= len(self._history) - 1:
            self._step_idx = -1
        self.btn_replay.setText("⏸ Pause")
        self._replay_timer.start()

    def _stop_replay(self) -> None:
        self._replay_timer.stop()
        self.btn_replay.setText("▶ Replay")

    def _on_replay_tick(self) -> None:
        nxt = self._step_idx + 1
        if nxt >= len(self._history):
            self._stop_replay()
            return
        self.slider_step.blockSignals(True)
        self.slider_step.setValue(nxt)
        self.slider_step.blockSignals(False)
        self._render_step(nxt)

    def _rebuild_word_strip(self) -> None:
        rebuild_word_strip_panel(self)

    def _on_word_glow_clicked(self, idx: int) -> None:
        self._active_attn_token = None if idx < 0 else idx
        self._render_step(self._step_idx)

    def _on_send_current_to_video(self) -> None:
        im = self.get_current_pil()
        if im is None:
            self.toast_requested.emit("Generate an image first to send as a Video start frame")
            return
        self.send_frame_to_video_requested.emit(im.copy(), f"Image Tile {self._selected_tile + 1}")

    def save_png(self) -> None:
        im = self.get_current_pil()
        if im is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Picture", "magic_mirror.png", "PNG Image (*.png)")
        if path:
            err = safe_save_image(im, path)
            if err is not None:
                self.recovery_requested.emit(err, self.save_png)
                return
            self.toast_requested.emit(f"Saved {Path(path).name}")
