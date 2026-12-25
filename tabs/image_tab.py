"""Image Generation Tab — Full-canvas live streaming image diffusion studio."""
from __future__ import annotations

import random
import uuid
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from prompt_probe import get_family_presets

from .common import (
    BaseWorkspaceTab,
    ModalityNoticeBar,
    PictureTile,
    blend_attention,
    is_video_model_meta,
    pil_to_qpixmap,
)


class ImageGenTab(BaseWorkspaceTab):
    """Spacious dedicated Image Generation workspace (1x1..NxN grid, live streaming, attention glow, A/B compare)."""

    tab_id = "image_gen"
    tab_title = "Image Generation"

    load_model_requested = Signal(str, str, object, object)
    generate_requested = Signal(object)
    compare_requested = Signal(object)
    cancel_requested = Signal()
    send_frame_to_video_requested = Signal(object, str)  # (PIL, label)
    toast_requested = Signal(str)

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
        self._model_settings = model_settings
        self._save_settings_cb = save_settings_cb
        self._preset_by_id: dict[str, dict[str, Any]] = {}
        self._global_model_id: str = ""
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

        for m in list(self._local_assets.get("models") or []):
            self._preset_by_id[m["id"]] = m

        self._build_ui()
        self._refresh_negative_presets(self._active_model_meta())
        self._refresh_modality_notice()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(8)

        # 1) Compact Two-Row PromptBar
        pbar = QFrame()
        pbar.setObjectName("PromptBar")
        p_outer = QVBoxLayout(pbar)
        p_outer.setContentsMargins(10, 7, 10, 7)
        p_outer.setSpacing(6)

        # Row 1: Prompt + Grid + Generate + Live + Seed + New Random + Compare + Inspector Toggle
        row1 = QHBoxLayout()
        row1.setSpacing(6)
        self.edit_prompt = QLineEdit()
        self.edit_prompt.setPlaceholderText("What do you want to see? (e.g. bioluminescent jellyfish, volcano, neon alley)")
        self.edit_prompt.returnPressed.connect(self._on_generate_clicked)
        self.edit_prompt.textEdited.connect(self._on_live_input_edited)

        grid_lbl = QLabel("Grid")
        grid_lbl.setObjectName("MutedText")
        self.spin_grid = QSpinBox()
        self.spin_grid.setRange(1, 8)
        self.spin_grid.setValue(1)
        self.spin_grid.setFixedWidth(52)
        self.spin_grid.valueChanged.connect(self._on_grid_changed)
        self.lbl_grid_count = QLabel("1×1")
        self.lbl_grid_count.setObjectName("MutedText")
        self.lbl_grid_count.setFixedWidth(28)

        self.btn_gen = QPushButton("Generate")
        self.btn_gen.setObjectName("PrimaryBtn")
        self.btn_gen.setMinimumWidth(92)
        self.btn_gen.clicked.connect(self._on_generate_clicked)

        self.btn_live_mode = QPushButton("⚡ Live")
        self.btn_live_mode.setObjectName("ChipBtn")
        self.btn_live_mode.setCheckable(True)
        self.btn_live_mode.toggled.connect(self._on_live_mode_toggled)

        self.btn_lock_seed = QPushButton("🔓 Seed")
        self.btn_lock_seed.setObjectName("ChipBtn")
        self.btn_lock_seed.setCheckable(True)
        self.btn_lock_seed.toggled.connect(self._on_lock_seed_toggled)

        self.btn_next_seeds = QPushButton("New Random ↻")
        self.btn_next_seeds.clicked.connect(self._on_next_seeds)

        self.btn_compare = QPushButton("Compare A/B")
        self.btn_compare.setToolTip("Side-by-side: Original vs Sculpted, same random seed (Ctrl+D)")
        self.btn_compare.clicked.connect(self._on_compare_clicked)

        self.btn_inspector = QPushButton("⚙ Inspector")
        self.btn_inspector.setObjectName("SegBtn")
        self.btn_inspector.setCheckable(True)
        self.btn_inspector.setChecked(True)
        self.btn_inspector.setToolTip("Show or hide the right settings inspector")
        self.btn_inspector.toggled.connect(self._toggle_inspector)

        row1.addWidget(self.edit_prompt, 1)
        row1.addWidget(grid_lbl)
        row1.addWidget(self.spin_grid)
        row1.addWidget(self.lbl_grid_count)
        row1.addWidget(self.btn_gen)
        row1.addWidget(self.btn_live_mode)
        row1.addWidget(self.btn_lock_seed)
        row1.addWidget(self.btn_next_seeds)
        row1.addWidget(self.btn_compare)
        row1.addWidget(self.btn_inspector)
        p_outer.addLayout(row1)

        # Row 2: Negative Prompt (Avoid) + Negative Preset + Input Image + Presets
        row2 = QHBoxLayout()
        row2.setSpacing(6)
        neg_lbl = QLabel("Avoid")
        neg_lbl.setObjectName("MutedText")
        self.edit_neg = QLineEdit()
        self.edit_neg.setPlaceholderText("Negative prompt (auto-seeded per model family)")

        self.combo_neg_preset = QComboBox()
        self.combo_neg_preset.setFixedWidth(168)
        self.combo_neg_preset.currentIndexChanged.connect(self._on_neg_preset_selected)

        self.btn_pick_img = QPushButton("Input Image: None")
        self.btn_pick_img.setObjectName("GhostBtn")
        self.btn_pick_img.setToolTip("Choose an input image for img2img")
        self.btn_pick_img.clicked.connect(self._on_pick_input_image)

        self.btn_clear_img = QPushButton("✕")
        self.btn_clear_img.setObjectName("GhostBtn")
        self.btn_clear_img.setFixedWidth(28)
        self.btn_clear_img.setToolTip("Clear input image")
        self.btn_clear_img.setVisible(False)
        self.btn_clear_img.clicked.connect(self._on_clear_input_image)

        self.btn_presets = QPushButton("Presets ▾")
        self.btn_presets.setObjectName("PresetPill")
        self.btn_presets.clicked.connect(self._show_presets_menu)

        row2.addWidget(neg_lbl)
        row2.addWidget(self.edit_neg, 1)
        row2.addWidget(self.combo_neg_preset)
        row2.addWidget(self.btn_pick_img)
        row2.addWidget(self.btn_clear_img)
        row2.addWidget(self.btn_presets)
        p_outer.addLayout(row2)

        root.addWidget(pbar)

        # Inline modality notice (hidden unless loaded model does not match Image tab)
        self.modality_notice = ModalityNoticeBar()
        self.modality_notice.switch_requested.connect(self._on_switch_modality_model)
        root.addWidget(self.modality_notice)

        # 2) Main Studio Split: Left = Hero Canvas + Footer; Right = Collapsible Side Inspector
        body = QHBoxLayout()
        body.setSpacing(8)

        canvas_col = QVBoxLayout()
        canvas_col.setSpacing(6)

        self.tile_area = QWidget()
        self.tile_grid = QGridLayout(self.tile_area)
        self.tile_grid.setContentsMargins(0, 0, 0, 0)
        self.tile_grid.setSpacing(8)
        self.tiles: list[PictureTile] = []
        self._rebuild_tiles(1)
        canvas_col.addWidget(self.tile_area, 1)

        # Word Cross-Attention Glow Strip + Save / Send-to-Video
        wg_row = QHBoxLayout()
        wg_row.setSpacing(6)
        wg_lbl = QLabel("Glow word:")
        wg_lbl.setObjectName("MutedText")
        self.word_scroll = QScrollArea()
        self.word_scroll.setWidgetResizable(True)
        self.word_scroll.setFixedHeight(30)
        self.word_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.word_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._word_strip = QWidget()
        self._word_strip_lay = QHBoxLayout(self._word_strip)
        self._word_strip_lay.setContentsMargins(0, 0, 0, 0)
        self._word_strip_lay.setSpacing(5)
        self._word_strip_lay.addStretch(1)
        self.word_scroll.setWidget(self._word_strip)

        self.btn_to_vid = QPushButton("→ Video I2V")
        self.btn_to_vid.setObjectName("GhostBtn")
        self.btn_to_vid.clicked.connect(self._on_send_current_to_video)

        self.btn_save_img = QPushButton("Save PNG")
        self.btn_save_img.setObjectName("GhostBtn")
        self.btn_save_img.clicked.connect(self.save_png)

        wg_row.addWidget(wg_lbl)
        wg_row.addWidget(self.word_scroll, 1)
        wg_row.addWidget(self.btn_to_vid)
        wg_row.addWidget(self.btn_save_img)
        canvas_col.addLayout(wg_row)

        # Step Replay Bar
        tl_row = QHBoxLayout()
        tl_row.setSpacing(8)
        self.btn_replay = QPushButton("▶ Replay")
        self.btn_replay.setObjectName("GhostBtn")
        self.btn_replay.clicked.connect(self.toggle_replay)
        self.slider_step = QSlider(Qt.Orientation.Horizontal)
        self.slider_step.setRange(0, 0)
        self.slider_step.valueChanged.connect(self._on_step_scrub)
        self.lbl_step = QLabel("Step 0/0")
        self.lbl_step.setObjectName("MutedText")
        self.lbl_step.setMinimumWidth(140)
        self.lbl_step.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        tl_row.addWidget(self.btn_replay)
        tl_row.addWidget(self.slider_step, 1)
        tl_row.addWidget(self.lbl_step)
        canvas_col.addLayout(tl_row)

        body.addLayout(canvas_col, 1)

        # 3) Collapsible Right Side Inspector (#SidePanel)
        self.side_panel = QFrame()
        self.side_panel.setObjectName("SidePanel")
        self.side_panel.setFixedWidth(308)
        sp_outer = QVBoxLayout(self.side_panel)
        sp_outer.setContentsMargins(12, 10, 12, 10)
        sp_outer.setSpacing(8)

        # Inspector Header
        hdr = QHBoxLayout()
        lbl_insp = QLabel("INSPECTOR")
        lbl_insp.setObjectName("InspectorHeader")
        lbl_badge = QLabel("Single-Source")
        lbl_badge.setObjectName("InspectorBadge")
        hdr.addWidget(lbl_insp)
        hdr.addStretch(1)
        hdr.addWidget(lbl_badge)
        sp_outer.addLayout(hdr)

        # Scrollable Controls Container
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        insp_body = QWidget()
        il = QVBoxLayout(insp_body)
        il.setContentsMargins(0, 2, 4, 2)
        il.setSpacing(10)

        # Steps (canonical 1..80)
        steps_hdr = QHBoxLayout()
        lbl_st = QLabel("Steps")
        lbl_st.setObjectName("MutedText")
        self.lbl_steps_val = QLabel("18")
        self.lbl_steps_val.setObjectName("MonoValue")
        steps_hdr.addWidget(lbl_st)
        steps_hdr.addStretch(1)
        steps_hdr.addWidget(self.lbl_steps_val)
        self.slider_steps = QSlider(Qt.Orientation.Horizontal)
        self.slider_steps.setRange(1, 80)
        self.slider_steps.setValue(18)
        self.slider_steps.valueChanged.connect(lambda v: self.lbl_steps_val.setText(str(v)))
        il.addLayout(steps_hdr)
        il.addWidget(self.slider_steps)

        # CFG (canonical 0.0..16.0 in 0.5 increments)
        cfg_hdr = QHBoxLayout()
        lbl_cfg = QLabel("CFG")
        lbl_cfg.setObjectName("MutedText")
        self.lbl_cfg_val = QLabel("4.5")
        self.lbl_cfg_val.setObjectName("MonoValue")
        cfg_hdr.addWidget(lbl_cfg)
        cfg_hdr.addStretch(1)
        cfg_hdr.addWidget(self.lbl_cfg_val)
        self.slider_cfg = QSlider(Qt.Orientation.Horizontal)
        self.slider_cfg.setRange(0, 32)
        self.slider_cfg.setValue(9)
        self.slider_cfg.valueChanged.connect(lambda v: self.lbl_cfg_val.setText(f"{v * 0.5:.1f}"))
        il.addLayout(cfg_hdr)
        il.addWidget(self.slider_cfg)

        # Exact Size (all square & non-square resolutions)
        lbl_res = QLabel("Exact Size")
        lbl_res.setObjectName("MutedText")
        self.combo_res = QComboBox()
        for w, h in ((512, 512), (640, 384), (704, 480), (768, 768), (832, 480), (1024, 1024), (256, 256)):
            self.combo_res.addItem(f"{w} × {h}", (w, h))
        self.combo_res.setCurrentIndex(3)  # 768 x 768 default
        il.addWidget(lbl_res)
        il.addWidget(self.combo_res)

        # Decoder (all 3 canonical options)
        lbl_dec = QLabel("Decoder")
        lbl_dec.setObjectName("MutedText")
        self.combo_decoder = QComboBox()
        self.combo_decoder.addItem("Fast Preview (Latent RGB)", "latent_rgb")
        self.combo_decoder.addItem("Crisp Preview (TAESD)", "taesd")
        self.combo_decoder.addItem("Full VAE (Exact)", "vae")
        il.addWidget(lbl_dec)
        il.addWidget(self.combo_decoder)

        # Sampler
        lbl_samp = QLabel("Sampler")
        lbl_samp.setObjectName("MutedText")
        self.combo_sampler = QComboBox()
        self.combo_sampler.addItem("Euler · simple (Default)", "euler")
        self.combo_sampler.addItem("Euler a", "euler_a")
        self.combo_sampler.addItem("ER-SDE · simple", "er_sde")
        self.combo_sampler.addItem("DPM++ 2M · karras", "dpmpp_2m")
        self.combo_sampler.addItem("DDIM", "ddim")
        il.addWidget(lbl_samp)
        il.addWidget(self.combo_sampler)

        # Live View
        lbl_stage = QLabel("Live View")
        lbl_stage.setObjectName("MutedText")
        self.combo_stage = QComboBox()
        self.combo_stage.addItem("Predicted Image (smooth)", "x0")
        self.combo_stage.addItem("Raw Noise Clearing", "xt")
        il.addWidget(lbl_stage)
        il.addWidget(self.combo_stage)

        # Seed
        seed_row = QHBoxLayout()
        lbl_seed = QLabel("Seed")
        lbl_seed.setObjectName("MutedText")
        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(-1, 2147483647)
        self.spin_seed.setValue(-1)
        self.spin_seed.setSpecialValueText("Random")
        seed_row.addWidget(lbl_seed)
        seed_row.addWidget(self.spin_seed, 1)
        il.addLayout(seed_row)

        # Text Encoder & VAE overrides
        lbl_te = QLabel("Text Encoder")
        lbl_te.setObjectName("MutedText")
        self.combo_te = QComboBox()
        self.combo_te.addItem("Auto (match model)", None)
        for enc in self._local_assets.get("text_encoders") or []:
            self.combo_te.addItem(enc["name"], enc["path"])
        il.addWidget(lbl_te)
        il.addWidget(self.combo_te)

        lbl_vae = QLabel("VAE")
        lbl_vae.setObjectName("MutedText")
        self.combo_vae = QComboBox()
        self.combo_vae.addItem("Auto (match model)", None)
        for v in self._local_assets.get("vaes") or []:
            self.combo_vae.addItem(v["name"], v["path"])
        il.addWidget(lbl_vae)
        il.addWidget(self.combo_vae)

        for cb in (self.combo_res, self.combo_decoder, self.combo_sampler, self.combo_stage, self.combo_te, self.combo_vae):
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(10)

        il.addStretch(1)

        # Collapsed Speed & Streaming Accordion (Default: Full Quality)
        self.btn_speed_section = QPushButton("Speed && Streaming (Full Quality) ▾")
        self.btn_speed_section.setObjectName("AccordionBtn")
        self.btn_speed_section.setCheckable(True)
        self.btn_speed_section.setChecked(False)
        self.btn_speed_section.toggled.connect(self._toggle_speed_section)
        il.addWidget(self.btn_speed_section)

        self.speed_section_body = QWidget()
        self.speed_section_body.setVisible(False)
        sbl = QVBoxLayout(self.speed_section_body)
        sbl.setContentsMargins(4, 4, 4, 4)
        sbl.setSpacing(6)

        self.chk_progressive = QCheckBox("Progressive 256→")
        self.chk_progressive.setChecked(False)

        ecfg_row = QHBoxLayout()
        lbl_ecfg = QLabel("Early CFG")
        lbl_ecfg.setObjectName("MutedText")
        self.combo_cfg_cutoff = QComboBox()
        self.combo_cfg_cutoff.addItem("Always", 1.0)
        self.combo_cfg_cutoff.addItem("First 50%", 0.50)
        self.combo_cfg_cutoff.addItem("First 35%", 0.35)
        self.combo_cfg_cutoff.addItem("Off (1.0)", 0.0)
        self.combo_cfg_cutoff.setCurrentIndex(0)  # Default: Always (1.0)
        ecfg_row.addWidget(lbl_ecfg)
        ecfg_row.addWidget(self.combo_cfg_cutoff, 1)

        self.chk_half_step = QCheckBox("½-Step CFG")
        self.chk_half_step.setChecked(False)  # Default: Full Quality (unchecked)
        self.chk_teacache = QCheckBox("Fast Cache")
        self.chk_teacache.setChecked(False)
        self.chk_crisp_stages = QCheckBox("Live Crisp VAE")
        self.chk_crisp_stages.setChecked(True)
        self.chk_morph = QCheckBox("Sub-steps")
        self.chk_morph.setChecked(True)

        sbl.addWidget(self.chk_progressive)
        sbl.addLayout(ecfg_row)
        sbl.addWidget(self.chk_half_step)
        sbl.addWidget(self.chk_teacache)
        sbl.addWidget(self.chk_crisp_stages)
        sbl.addWidget(self.chk_morph)
        il.addWidget(self.speed_section_body)

        scroll.setWidget(insp_body)
        sp_outer.addWidget(scroll, 1)
        body.addWidget(self.side_panel)

        root.addLayout(body, 1)
        self._rebuild_word_strip()

    # ------------------------------------------------------------------
    # Public Helpers & Lifecycle
    # ------------------------------------------------------------------

    def _effective_model_id(self) -> str:
        """Return the loaded engine model_id to avoid unintended VRAM reloads; fallback to TopBar selection."""
        if getattr(self.engine, "pipe", None) is not None and getattr(self.engine, "model_id", None):
            return str(self.engine.model_id)
        return self._global_model_id

    def selected_model_id(self) -> str:
        return self._effective_model_id()

    def _active_model_meta(self) -> dict[str, Any]:
        mid = self._effective_model_id()
        if mid and mid in self._preset_by_id:
            return self._preset_by_id[mid]
        if mid:
            return {"id": mid, "name": Path(mid).name, "family": str(getattr(self.engine, "family", "custom") or "custom")}
        return {}

    def _best_image_model(self) -> dict[str, Any] | None:
        for m in self._preset_by_id.values():
            if not is_video_model_meta(m):
                return m
        return None

    def _refresh_modality_notice(self) -> None:
        loaded_mid = str(getattr(self.engine, "model_id", "") or "")
        if not loaded_mid:
            self.modality_notice.clear_mismatch()
            return
        meta = self._preset_by_id.get(loaded_mid) or {
            "id": loaded_mid,
            "name": Path(loaded_mid).name,
            "family": str(getattr(self.engine, "family", "") or ""),
        }
        if is_video_model_meta(meta):
            target = self._best_image_model()
            sw_id = str(target["id"]) if target else ""
            sw_lbl = f"Switch to {Path(str(target['name'])).stem[:24]}" if target else ""
            self.modality_notice.show_mismatch(
                loaded_mid,
                f"Active model “{meta.get('name', Path(loaded_mid).name)}” is a Video model. Switch to an Image model to avoid mismatch.",
                switch_model_id=sw_id,
                switch_label=sw_lbl,
            )
        else:
            self.modality_notice.clear_mismatch()

    def _on_switch_modality_model(self, target_mid: str) -> None:
        if not self._busy and target_mid:
            self.load_model_requested.emit(target_mid, "auto", self.combo_te.currentData(), self.combo_vae.currentData())

    def on_activated(self) -> None:
        self._refresh_modality_notice()

    def on_model_loaded(self, status: dict[str, Any]) -> None:
        mid = str((status or {}).get("model_id") or getattr(self.engine, "model_id", "") or "")
        if mid:
            self._global_model_id = mid
            if mid not in self._preset_by_id:
                self._preset_by_id[mid] = {
                    "id": mid,
                    "name": Path(mid).name,
                    "family": str((status or {}).get("family") or getattr(self.engine, "family", "custom") or "custom"),
                }
        self._refresh_negative_presets(self._active_model_meta())
        self._refresh_modality_notice()

    def on_model_selection_changed(self, model_id: str, meta: dict[str, Any]) -> None:
        self._global_model_id = model_id
        if model_id and meta:
            self._preset_by_id[model_id] = meta
        if getattr(self.engine, "pipe", None) is None:
            self._refresh_negative_presets(meta)
        self._refresh_modality_notice()

    def get_loader_overrides(self) -> tuple[Any, Any]:
        return (self.combo_te.currentData(), self.combo_vae.currentData())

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
        for b in (self.btn_next_seeds, self.btn_compare):
            b.setEnabled(not busy)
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
    # Settings, Inspector & Presets
    # ------------------------------------------------------------------

    def _toggle_inspector(self, checked: bool) -> None:
        self.side_panel.setVisible(checked)

    def _toggle_speed_section(self, checked: bool) -> None:
        self.speed_section_body.setVisible(checked)
        arrow = "▴" if checked else "▾"
        self.btn_speed_section.setText(f"Speed && Streaming (Full Quality) {arrow}")

    def _show_presets_menu(self) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background:#121728; border:1px solid #2b3556; border-radius:8px; padding:4px; color:#e9eef8; }"
            "QMenu::item { padding:6px 14px; border-radius:5px; }"
            "QMenu::item:selected { background:#2b365a; }"
        )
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
        steps = max(1, min(80, int(cfg_dict.get("steps", cfg_dict.get("default_steps", 18)))))
        cfg = max(0.0, min(16.0, float(cfg_dict.get("cfg", cfg_dict.get("default_cfg", 4.5)))))
        grid = max(1, min(8, int(cfg_dict.get("grid", 1))))
        w = int(cfg_dict.get("width", cfg_dict.get("default_width", cfg_dict.get("default_size", 768))))
        h = int(cfg_dict.get("height", cfg_dict.get("default_height", cfg_dict.get("default_size", 768))))
        dec = str(cfg_dict.get("decoder", "latent_rgb"))
        stage = str(cfg_dict.get("stage", "x0"))

        self.slider_steps.setValue(steps)
        self.lbl_steps_val.setText(str(steps))
        self.slider_cfg.setValue(int(round(cfg * 2)))
        self.lbl_cfg_val.setText(f"{cfg:.1f}")
        self.spin_grid.setValue(grid)
        self._grid = grid
        self.lbl_grid_count.setText(f"{grid}×{grid}")

        for i in range(self.combo_res.count()):
            if self.combo_res.itemData(i) == (w, h):
                self.combo_res.setCurrentIndex(i)
                break

        for i in range(self.combo_decoder.count()):
            if self.combo_decoder.itemData(i) == dec:
                self.combo_decoder.setCurrentIndex(i)
                break

        for i in range(self.combo_stage.count()):
            if self.combo_stage.itemData(i) == stage:
                self.combo_stage.setCurrentIndex(i)
                break

        if "negative_prompt" in cfg_dict:
            self.edit_neg.setText(str(cfg_dict["negative_prompt"]))
        if "progressive" in cfg_dict:
            self.chk_progressive.setChecked(bool(cfg_dict["progressive"]))
        if "cfg_cutoff" in cfg_dict:
            cc = float(cfg_dict["cfg_cutoff"])
            for i in range(self.combo_cfg_cutoff.count()):
                if abs(float(self.combo_cfg_cutoff.itemData(i)) - cc) < 0.05:
                    self.combo_cfg_cutoff.setCurrentIndex(i)
                    break
        if "half_step_cfg" in cfg_dict:
            self.chk_half_step.setChecked(bool(cfg_dict["half_step_cfg"]))
        if "teacache" in cfg_dict:
            self.chk_teacache.setChecked(bool(cfg_dict["teacache"]))
        if "crisp_stages" in cfg_dict:
            self.chk_crisp_stages.setChecked(bool(cfg_dict["crisp_stages"]))
        if "scheduler" in cfg_dict:
            for i in range(self.combo_sampler.count()):
                if self.combo_sampler.itemData(i) == cfg_dict["scheduler"]:
                    self.combo_sampler.setCurrentIndex(i)
                    break

    def export_model_settings(self) -> dict[str, Any]:
        w, h = self.combo_res.currentData() or (768, 768)
        return {
            "steps": int(self.slider_steps.value()),
            "cfg": float(self.slider_cfg.value() * 0.5),
            "grid": int(self.spin_grid.value()),
            "width": int(w),
            "height": int(h),
            "decoder": str(self.combo_decoder.currentData() or "latent_rgb"),
            "stage": str(self.combo_stage.currentData() or "x0"),
            "text_encoder_path": self.combo_te.currentData(),
            "vae_path": self.combo_vae.currentData(),
            "negative_prompt": self.edit_neg.text(),
            "progressive": bool(self.chk_progressive.isChecked()),
            "cfg_cutoff": float(self.combo_cfg_cutoff.currentData() if self.combo_cfg_cutoff.currentData() is not None else 1.0),
            "half_step_cfg": bool(self.chk_half_step.isChecked()),
            "teacache": bool(self.chk_teacache.isChecked()),
            "crisp_stages": bool(self.chk_crisp_stages.isChecked()),
            "scheduler": str(self.combo_sampler.currentData() or "euler"),
        }

    def apply_model_settings(self, cfg: dict[str, Any]) -> None:
        self._apply_settings_dict(cfg)

    def _refresh_negative_presets(self, preset: dict[str, Any]) -> None:
        fam_presets = get_family_presets(str((preset or {}).get("family", "custom")))

        self.combo_neg_preset.blockSignals(True)
        self.combo_neg_preset.clear()
        self.combo_neg_preset.addItem("Negative Presets…", None)
        for label, neg_txt in fam_presets.get("negative_presets") or []:
            self.combo_neg_preset.addItem(label, neg_txt)
        self.combo_neg_preset.blockSignals(False)

        cur_neg = self.edit_neg.text().strip()
        rec_neg = str((preset or {}).get("default_negative_prompt") or fam_presets.get("default_negative") or "")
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

    def _set_input_image(self, pil_img: Image.Image | None, label: str = "None") -> None:
        self._input_pil = pil_img
        if pil_img is None:
            self.btn_pick_img.setText("Input Image: None")
            self.btn_clear_img.setVisible(False)
        else:
            short = label if len(label) <= 18 else (label[:15] + "…")
            self.btn_pick_img.setText(f"Input Image: {short}")
            self.btn_clear_img.setVisible(True)

    def _on_pick_input_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Pick Input Image", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if not path:
            return
        self._set_input_image(Image.open(path).convert("RGB"), Path(path).name)

    def _on_clear_input_image(self) -> None:
        self._set_input_image(None)

    # ------------------------------------------------------------------
    # Grid & Tiles
    # ------------------------------------------------------------------

    def _rebuild_tiles(self, grid: int, ab_mode: bool = False) -> None:
        while self.tile_grid.count():
            item = self.tile_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.tiles = []
        self._ab_mode = ab_mode
        if ab_mode:
            for idx, cap in enumerate(("Original", "Sculpted")):
                t = PictureTile(idx, placeholder=f"{cap} — waiting…")
                t.clicked.connect(self._on_tile_clicked)
                self.tile_grid.addWidget(t, 0, idx)
                self.tiles.append(t)
            return
        for i in range(grid * grid):
            t = PictureTile(i, placeholder="Your live image will stream here")
            t.clicked.connect(self._on_tile_clicked)
            t.double_clicked.connect(lambda _idx: self.save_png())
            t.context_action.connect(self._on_tile_context_action)
            t.set_selected(i == 0)
            r, c = divmod(i, grid)
            self.tile_grid.addWidget(t, r, c)
            self.tiles.append(t)
        self._selected_tile = 0

    def _on_tile_clicked(self, idx: int) -> None:
        self._selected_tile = idx
        for i, t in enumerate(self.tiles):
            t.set_selected(i == idx)

    def _on_grid_changed(self, grid: int) -> None:
        self._grid = max(1, min(8, int(grid)))
        self.lbl_grid_count.setText(f"{self._grid}×{self._grid}")
        if not self._busy:
            self._rebuild_tiles(self._grid)

    def _on_tile_context_action(self, idx: int, action: str) -> None:
        self._on_tile_clicked(idx)
        im = self.get_current_pil()
        if action == "save":
            self.save_png()
        elif action == "copy" and im is not None:
            QApplication.clipboard().setPixmap(pil_to_qpixmap(im))
            self.toast_requested.emit("Copied image to clipboard")
        elif action == "input" and im is not None:
            self._set_input_image(im.copy(), f"Tile {idx + 1}")
            self.toast_requested.emit(f"Using tile {idx + 1} as img2img input")
        elif action == "send_video" and im is not None:
            self.send_frame_to_video_requested.emit(im.copy(), f"Image Tile {idx + 1}")
        elif action == "compare":
            self._on_compare_clicked()

    # ------------------------------------------------------------------
    # Generation Actions
    # ------------------------------------------------------------------

    def _build_req_kwargs(self, grid_override: int | None = None) -> dict[str, Any]:
        w, h = self.combo_res.currentData() or (768, 768)
        mid = self._effective_model_id()
        preset = self._preset_by_id.get(mid) or {}
        is_class_only = preset.get("input_kind") == "class_labels"
        raw_txt = self.edit_prompt.text().strip()
        return {
            "run_id": uuid.uuid4().hex[:10],
            "prompt": "" if is_class_only else raw_txt,
            "class_labels": raw_txt if is_class_only else "",
            "negative_prompt": self.edit_neg.text().strip(),
            "grid": grid_override if grid_override is not None else self._grid,
            "steps": int(self.slider_steps.value()),
            "guidance_scale": float(self.slider_cfg.value() * 0.5),
            "width": int(w),
            "height": int(h),
            "num_frames": 1,
            "fps": 16,
            "seed": int(self.spin_seed.value()),
            "preview_decoder": str(self.combo_decoder.currentData() or "latent_rgb"),
            "preview_stage": str(self.combo_stage.currentData() or "x0"),
            "scheduler": str(self.combo_sampler.currentData() or "euler"),
            "model_id": mid,
            "text_encoder_path": self.combo_te.currentData(),
            "vae_path": self.combo_vae.currentData(),
            "input_image_pil": self._input_pil,
            "emit_pil": True,
            "capture_spatial_attn": True,
            "progressive": bool(self.chk_progressive.isChecked()),
            "cfg_cutoff": float(self.combo_cfg_cutoff.currentData() if self.combo_cfg_cutoff.currentData() is not None else 1.0),
            "half_step_cfg": bool(self.chk_half_step.isChecked()),
            "teacache": bool(self.chk_teacache.isChecked()),
            "crisp_stages": bool(self.chk_crisp_stages.isChecked()),
        }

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
        while self._word_strip_lay.count():
            item = self._word_strip_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        if not self._token_maps:
            hint = QLabel("Generate an image to glow its words")
            hint.setObjectName("MutedText")
            self._word_strip_lay.addWidget(hint)
            self._word_strip_lay.addStretch(1)
            return

        grp = QButtonGroup(self)
        grp.setExclusive(True)
        btn_off = QPushButton("Off")
        btn_off.setObjectName("ChipBtn")
        btn_off.setCheckable(True)
        btn_off.setChecked(True)
        grp.addButton(btn_off, -1)
        self._word_strip_lay.addWidget(btn_off)
        for i, tm in enumerate(self._token_maps):
            b = QPushButton(tm["token"])
            b.setObjectName("ChipBtn")
            b.setCheckable(True)
            grp.addButton(b, i)
            self._word_strip_lay.addWidget(b)
        self._word_strip_lay.addStretch(1)
        grp.idClicked.connect(self._on_word_glow_clicked)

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
            im.save(path)
            self.toast_requested.emit(f"Saved {Path(path).name}")
