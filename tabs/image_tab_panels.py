"""UI panel builders and control-synchronization helpers for ImageGenTab."""
from __future__ import annotations

import uuid
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from engine import MODEL_PRESETS

from .common import PictureTile, is_video_model_meta
from .model_insights import ModelInsightsDrawer
from .widgets import MaskCanvasWidget


# ------------------------------------------------------------------
# UI Panel Builders
# ------------------------------------------------------------------


def _build_model_picker_row(tab: Any) -> QHBoxLayout:
    mrow = QHBoxLayout()
    mrow.setSpacing(8)
    mlbl = QLabel("Image Model")
    mlbl.setObjectName("MutedText")
    tab.combo_model = QComboBox()
    tab.combo_model.setMinimumWidth(240)
    tab.combo_model.currentIndexChanged.connect(tab._on_model_changed)

    tab.edit_custom_model = QLineEdit()
    tab.edit_custom_model.setPlaceholderText("owner/repo-id (e.g. black-forest-labs/FLUX.1-schnell)")
    tab.edit_custom_model.setVisible(False)
    tab.edit_custom_model.setMinimumWidth(200)

    tab.chk_online_presets = QCheckBox("Online Presets")
    tab.chk_online_presets.setChecked(False)
    tab.chk_online_presets.setToolTip(
        "Enable HuggingFace model presets and custom repo IDs (disabled by default to keep local-only privacy)"
    )
    tab.chk_online_presets.toggled.connect(tab._on_online_presets_toggled)

    tab.btn_load = QPushButton("Load Model")
    tab.btn_load.setObjectName("TealBtn")
    tab.btn_load.clicked.connect(tab._on_load_clicked)
    tab.btn_browse = QPushButton("Browse…")
    tab.btn_browse.setObjectName("GhostBtn")
    tab.btn_browse.clicked.connect(tab._on_browse_model)

    tab.btn_inpaint_mask = QPushButton("Inpaint Mask")
    tab.btn_inpaint_mask.setObjectName("ChipBtn")
    tab.btn_inpaint_mask.setCheckable(True)
    tab.btn_inpaint_mask.setToolTip("Toggle interactive inpainting mask painter")
    tab.btn_inpaint_mask.toggled.connect(tab._toggle_mask_panel)

    tab.btn_more = QPushButton("More Settings ▾")
    tab.btn_more.setObjectName("GhostBtn")
    tab.btn_more.setCheckable(True)
    tab.btn_more.toggled.connect(tab._toggle_drawer)

    tab.btn_insights = QPushButton("Model Insights")
    tab.btn_insights.setObjectName("TealBtn")
    tab.btn_insights.setCheckable(True)
    tab.btn_insights.setToolTip("Toggle inline Model Insights drawer (checkpoint forensics & prompt probing)")
    tab.btn_insights.toggled.connect(tab._toggle_insights_drawer)

    mrow.addWidget(mlbl)
    mrow.addWidget(tab.combo_model, 1)
    mrow.addWidget(tab.edit_custom_model, 1)
    mrow.addWidget(tab.chk_online_presets)
    mrow.addWidget(tab.btn_load)
    mrow.addWidget(tab.btn_browse)
    mrow.addWidget(tab.btn_inpaint_mask)
    mrow.addWidget(tab.btn_more)
    mrow.addWidget(tab.btn_insights)
    return mrow


def _build_prompt_and_actions_row(tab: Any) -> QHBoxLayout:
    pl = QHBoxLayout()
    pl.setSpacing(8)
    tab.edit_prompt = QLineEdit()
    tab.edit_prompt.setPlaceholderText("What do you want to see? (e.g. bioluminescent jellyfish, volcano, neon alley)")
    tab.edit_prompt.returnPressed.connect(tab._on_generate_clicked)
    tab.edit_prompt.textEdited.connect(tab._on_live_input_edited)

    grid_lbl = QLabel("Grid")
    grid_lbl.setObjectName("MutedText")
    tab.spin_grid = QSpinBox()
    tab.spin_grid.setRange(1, 8)
    tab.spin_grid.setValue(1)
    tab.spin_grid.setFixedWidth(54)
    tab.spin_grid.valueChanged.connect(tab._on_grid_changed)
    tab.lbl_grid_count = QLabel("1×1 = 1")
    tab.lbl_grid_count.setObjectName("MutedText")
    tab.lbl_grid_count.setFixedWidth(54)

    tab.btn_gen = QPushButton("Generate")
    tab.btn_gen.setObjectName("PrimaryBtn")
    tab.btn_gen.setMinimumWidth(98)
    tab.btn_gen.clicked.connect(tab._on_generate_clicked)

    tab.btn_live_mode = QPushButton("⚡ Live")
    tab.btn_live_mode.setObjectName("ChipBtn")
    tab.btn_live_mode.setCheckable(True)
    tab.btn_live_mode.toggled.connect(tab._on_live_mode_toggled)

    tab.btn_lock_seed = QPushButton("🔓 Seed")
    tab.btn_lock_seed.setObjectName("ChipBtn")
    tab.btn_lock_seed.setCheckable(True)
    tab.btn_lock_seed.toggled.connect(tab._on_lock_seed_toggled)

    tab.btn_next_seeds = QPushButton("New Random ↻")
    tab.btn_next_seeds.clicked.connect(tab._on_next_seeds)

    tab.btn_compare = QPushButton("Compare A/B")
    tab.btn_compare.setToolTip("Side-by-side: Original vs Sculpted, same random seed (Ctrl+D)")
    tab.btn_compare.clicked.connect(tab._on_compare_clicked)

    pl.addWidget(tab.edit_prompt, 1)
    pl.addWidget(grid_lbl)
    pl.addWidget(tab.spin_grid)
    pl.addWidget(tab.lbl_grid_count)
    pl.addWidget(tab.btn_gen)
    pl.addWidget(tab.btn_live_mode)
    pl.addWidget(tab.btn_lock_seed)
    pl.addWidget(tab.btn_next_seeds)
    pl.addWidget(tab.btn_compare)
    return pl


def _build_live_sliders_row(tab: Any) -> QHBoxLayout:
    sl_row = QHBoxLayout()
    sl_row.setSpacing(10)
    tab.lbl_steps_val = QLabel("Steps: 24")
    tab.lbl_steps_val.setObjectName("MutedText")
    tab.lbl_steps_val.setFixedWidth(68)
    tab.slider_steps = QSlider(Qt.Orientation.Horizontal)
    tab.slider_steps.setRange(1, 60)
    tab.slider_steps.setValue(24)
    tab.slider_steps.valueChanged.connect(tab._on_steps_slider_changed)

    tab.lbl_cfg_val = QLabel("CFG: 4.5")
    tab.lbl_cfg_val.setObjectName("MutedText")
    tab.lbl_cfg_val.setFixedWidth(60)
    tab.slider_cfg = QSlider(Qt.Orientation.Horizontal)
    tab.slider_cfg.setRange(0, 30)
    tab.slider_cfg.setValue(9)
    tab.slider_cfg.valueChanged.connect(tab._on_cfg_slider_changed)

    tab.lbl_size_val = QLabel("Size: 768")
    tab.lbl_size_val.setObjectName("MutedText")
    tab.lbl_size_val.setFixedWidth(64)
    tab.slider_size = QSlider(Qt.Orientation.Horizontal)
    tab.slider_size.setRange(0, 4)
    tab.slider_size.setValue(3)
    tab.slider_size.setFixedWidth(96)
    tab.slider_size.valueChanged.connect(tab._on_size_slider_changed)

    tab.combo_fast_dec = QComboBox()
    tab.combo_fast_dec.addItem("Fast RGB Stream", "latent_rgb")
    tab.combo_fast_dec.addItem("Full VAE (Slower)", "vae")
    tab.combo_fast_dec.setFixedWidth(142)
    tab.combo_fast_dec.currentIndexChanged.connect(tab._on_fast_dec_changed)

    sl_row.addWidget(tab.lbl_steps_val)
    sl_row.addWidget(tab.slider_steps, 1)
    sl_row.addSpacing(8)
    sl_row.addWidget(tab.lbl_cfg_val)
    sl_row.addWidget(tab.slider_cfg, 1)
    sl_row.addSpacing(8)
    sl_row.addWidget(tab.lbl_size_val)
    sl_row.addWidget(tab.slider_size)
    sl_row.addSpacing(6)
    sl_row.addWidget(tab.combo_fast_dec)
    return sl_row


def _build_streaming_controls_row(tab: Any) -> QHBoxLayout:
    rt_row = QHBoxLayout()
    rt_row.setSpacing(10)
    tab.chk_half_step = QCheckBox("½-Step Preview")
    tab.chk_half_step.setChecked(True)
    tab.chk_half_step.setToolTip(
        "Lossless live preview: shows the positive-pass preview halfway through each full CFG step "
        "(zero impact on final image quality)."
    )
    tab.chk_teacache = QCheckBox("LiteCa Cache (Exp)")
    tab.chk_teacache.setChecked(False)
    tab.chk_teacache.setToolTip(
        "Experimental opt-in speed cache (OFF by default for maximum quality & checkpoint fidelity). "
        "Uses low-rank AdaLN gate caching + online TTC on middle DiT blocks — lock a seed to A/B test."
    )
    tab.chk_crisp_stages = QCheckBox("Live Crisp VAE")
    tab.chk_crisp_stages.setChecked(True)
    tab.chk_morph = QCheckBox("Sub-steps")
    tab.chk_morph.setChecked(True)

    tab.btn_save_model_cfg = QPushButton("Save for Model")
    tab.btn_save_model_cfg.setObjectName("GhostBtn")
    tab.btn_save_model_cfg.clicked.connect(tab._on_save_for_model_clicked)
    tab.btn_load_model_cfg = QPushButton("Load Saved")
    tab.btn_load_model_cfg.setObjectName("GhostBtn")
    tab.btn_load_model_cfg.clicked.connect(tab._on_load_saved_model_cfg_clicked)
    tab.btn_presets = QPushButton("Presets ▾")
    tab.btn_presets.setObjectName("PresetPill")
    tab.btn_presets.clicked.connect(tab._show_presets_menu)

    rt_row.addWidget(tab.chk_half_step)
    rt_row.addWidget(tab.chk_teacache)
    rt_row.addWidget(tab.chk_crisp_stages)
    rt_row.addWidget(tab.chk_morph)
    rt_row.addStretch(1)
    rt_row.addWidget(tab.btn_save_model_cfg)
    rt_row.addWidget(tab.btn_load_model_cfg)
    rt_row.addWidget(tab.btn_presets)
    return rt_row


def build_prompt_and_model_bar(tab: Any) -> QFrame:
    """Build the top prompt, model picker, live sliders, and streaming toggles bar."""
    pbar = QFrame()
    pbar.setObjectName("PromptBar")
    p_outer = QVBoxLayout(pbar)
    p_outer.setContentsMargins(10, 7, 10, 7)
    p_outer.setSpacing(6)
    p_outer.addLayout(_build_model_picker_row(tab))
    p_outer.addLayout(_build_prompt_and_actions_row(tab))
    p_outer.addLayout(_build_live_sliders_row(tab))
    p_outer.addLayout(_build_streaming_controls_row(tab))
    return pbar


def build_hero_grid_panel(tab: Any) -> QSplitter:
    """Build the full-width hero image grid canvas and inline Model Insights drawer."""
    tab.workspace_splitter = QSplitter(Qt.Orientation.Horizontal)
    tab.workspace_splitter.setHandleWidth(6)

    tab.tile_area = QWidget()
    tab.tile_grid = QGridLayout(tab.tile_area)
    tab.tile_grid.setContentsMargins(0, 0, 0, 0)
    tab.tile_grid.setSpacing(8)
    tab.tiles = []
    tab._rebuild_tiles(1)

    tab.tile_scroll = QScrollArea()
    tab.tile_scroll.setWidgetResizable(True)
    tab.tile_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    tab.tile_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    tab.tile_scroll.setWidget(tab.tile_area)

    tab.insights_drawer = ModelInsightsDrawer()
    tab.insights_drawer.setVisible(False)
    tab.insights_drawer.probe_model_requested.connect(tab.probe_model_requested.emit)
    tab.insights_drawer.apply_negative_requested.connect(tab._on_apply_insight_negative)
    tab.insights_drawer.append_prompt_requested.connect(tab._on_append_insight_prompt)

    tab.workspace_splitter.addWidget(tab.tile_scroll)
    tab.workspace_splitter.addWidget(tab.insights_drawer)
    tab.workspace_splitter.setStretchFactor(0, 13)
    tab.workspace_splitter.setStretchFactor(1, 7)
    return tab.workspace_splitter


def build_word_glow_and_replay_bars(tab: Any) -> tuple[QHBoxLayout, QHBoxLayout]:
    """Build the word cross-attention glow strip and step replay bar."""
    wg_row = QHBoxLayout()
    wg_row.setSpacing(6)
    wg_lbl = QLabel("Glow word:")
    wg_lbl.setObjectName("MutedText")
    tab.word_scroll = QScrollArea()
    tab.word_scroll.setWidgetResizable(True)
    tab.word_scroll.setFixedHeight(40)
    tab.word_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    tab.word_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    tab._word_strip = QWidget()
    tab._word_strip_lay = QHBoxLayout(tab._word_strip)
    tab._word_strip_lay.setContentsMargins(0, 0, 0, 0)
    tab._word_strip_lay.setSpacing(5)
    tab._word_strip_lay.addStretch(1)
    tab.word_scroll.setWidget(tab._word_strip)

    tab.btn_to_vid = QPushButton("→ Video I2V")
    tab.btn_to_vid.setObjectName("GhostBtn")
    tab.btn_to_vid.clicked.connect(tab._on_send_current_to_video)

    tab.btn_save_img = QPushButton("Save PNG")
    tab.btn_save_img.setObjectName("GhostBtn")
    tab.btn_save_img.clicked.connect(tab.save_png)

    wg_row.addWidget(wg_lbl)
    wg_row.addWidget(tab.word_scroll, 1)
    wg_row.addWidget(tab.btn_to_vid)
    wg_row.addWidget(tab.btn_save_img)

    tl_row = QHBoxLayout()
    tl_row.setSpacing(8)
    tab.btn_replay = QPushButton("▶ Replay")
    tab.btn_replay.setObjectName("GhostBtn")
    tab.btn_replay.clicked.connect(tab.toggle_replay)
    tab.slider_step = QSlider(Qt.Orientation.Horizontal)
    tab.slider_step.setRange(0, 0)
    tab.slider_step.valueChanged.connect(tab._on_step_scrub)
    tab.lbl_step = QLabel("Step 0/0")
    tab.lbl_step.setObjectName("MutedText")
    tab.lbl_step.setMinimumWidth(180)
    tab.lbl_step.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    tl_row.addWidget(tab.btn_replay)
    tl_row.addWidget(tab.slider_step, 1)
    tl_row.addWidget(tab.lbl_step)
    return wg_row, tl_row


def build_inpainting_mask_drawer(tab: Any) -> QFrame:
    """Build the collapsible inpainting mask painter panel."""
    tab.mask_panel = QFrame()
    tab.mask_panel.setObjectName("MetaCard")
    tab.mask_panel.setVisible(False)
    mp_lay = QVBoxLayout(tab.mask_panel)
    mp_lay.setContentsMargins(10, 8, 10, 8)
    mp_lay.setSpacing(6)

    mp_hdr = QHBoxLayout()
    mp_hdr.setSpacing(6)
    mp_title = QLabel("Inpainting Mask Painter")
    mp_title.setObjectName("SectionTitle")
    tab.btn_mask_clear_img = QPushButton("Clear Input")
    tab.btn_mask_clear_img.setObjectName("GhostBtn")
    tab.btn_mask_clear_img.clicked.connect(tab._on_clear_input_image)
    tab.btn_paint_mask = QPushButton("Paint Mask")
    tab.btn_paint_mask.setObjectName("ChipBtn")
    tab.btn_paint_mask.setCheckable(True)
    tab.btn_paint_mask.toggled.connect(tab._on_paint_mask_toggled)
    tab.btn_clear_mask = QPushButton("Clear Mask")
    tab.btn_clear_mask.setObjectName("GhostBtn")
    tab.btn_clear_mask.clicked.connect(tab._on_clear_mask)
    mp_hdr.addWidget(mp_title)
    mp_hdr.addStretch(1)
    mp_hdr.addWidget(tab.btn_mask_clear_img)
    mp_hdr.addWidget(tab.btn_paint_mask)
    mp_hdr.addWidget(tab.btn_clear_mask)
    mp_lay.addLayout(mp_hdr)

    tab.mask_canvas = MaskCanvasWidget()
    mp_lay.addWidget(tab.mask_canvas)

    mp_sliders = QHBoxLayout()
    mp_sliders.setSpacing(10)
    tab.lbl_mask_brush = QLabel("Mask Brush: 24px")
    tab.lbl_mask_brush.setObjectName("MutedText")
    tab.slider_mask_brush = QSlider(Qt.Orientation.Horizontal)
    tab.slider_mask_brush.setRange(4, 80)
    tab.slider_mask_brush.setValue(24)
    tab.slider_mask_brush.valueChanged.connect(tab._on_mask_brush_changed)

    tab.lbl_strength = QLabel("Strength: 0.75")
    tab.lbl_strength.setObjectName("MutedText")
    tab.slider_strength = QSlider(Qt.Orientation.Horizontal)
    tab.slider_strength.setRange(5, 100)
    tab.slider_strength.setValue(75)
    tab.slider_strength.valueChanged.connect(
        lambda v: tab.lbl_strength.setText(f"Strength: {v / 100.0:.2f}")
    )
    mp_sliders.addWidget(tab.lbl_mask_brush)
    mp_sliders.addWidget(tab.slider_mask_brush, 1)
    mp_sliders.addSpacing(8)
    mp_sliders.addWidget(tab.lbl_strength)
    mp_sliders.addWidget(tab.slider_strength, 1)
    mp_lay.addLayout(mp_sliders)
    return tab.mask_panel


def build_settings_drawer(tab: Any) -> QFrame:
    """Build the collapsible advanced image generation settings drawer."""
    tab.drawer = QFrame()
    tab.drawer.setObjectName("SettingsDrawer")
    tab.drawer.setVisible(False)
    dl = QGridLayout(tab.drawer)
    dl.setContentsMargins(12, 10, 12, 10)
    dl.setSpacing(8)

    tab.spin_steps = QSpinBox()
    tab.spin_steps.setRange(1, 80)
    tab.spin_steps.setValue(24)
    tab.spin_cfg = QDoubleSpinBox()
    tab.spin_cfg.setRange(0.0, 16.0)
    tab.spin_cfg.setSingleStep(0.5)
    tab.spin_cfg.setValue(4.5)
    tab.spin_seed = QSpinBox()
    tab.spin_seed.setRange(-1, 2147483647)
    tab.spin_seed.setValue(-1)
    tab.spin_seed.setSpecialValueText("Random")

    tab.combo_res = QComboBox()
    for w, h in ((512, 512), (640, 384), (704, 480), (768, 768), (832, 480), (1024, 1024), (256, 256)):
        tab.combo_res.addItem(f"{w} × {h}", (w, h))

    tab.combo_stage = QComboBox()
    tab.combo_stage.addItem("Predicted Image (smooth)", "x0")
    tab.combo_stage.addItem("Raw Noise Clearing", "xt")

    tab.combo_decoder = QComboBox()
    tab.combo_decoder.addItem("Fast Preview (Latent RGB)", "latent_rgb")
    tab.combo_decoder.addItem("Crisp Preview (TAESD)", "taesd")
    tab.combo_decoder.addItem("Full VAE (Exact)", "vae")

    tab.combo_sampler = QComboBox()
    tab.combo_sampler.addItem("Euler · simple (Default)", "euler")
    tab.combo_sampler.addItem("Euler a", "euler_a")
    tab.combo_sampler.addItem("ER-SDE · simple", "er_sde")
    tab.combo_sampler.addItem("DPM++ 2M · karras", "dpmpp_2m")
    tab.combo_sampler.addItem("DDIM", "ddim")

    tab.combo_liteca_mode = QComboBox()
    tab.combo_liteca_mode.addItem("Balanced (K=2)", "balanced")
    tab.combo_liteca_mode.addItem("Fast (K=2, 2× skip)", "fast")
    tab.combo_liteca_mode.setToolTip("LiteCa caching aggressiveness when LiteCa Cache is enabled.")

    tab.combo_te = QComboBox()
    tab.combo_te.addItem("Auto (match model)", None)
    for enc in tab._local_assets.get("text_encoders") or []:
        tab.combo_te.addItem(enc["name"], enc["path"])

    tab.combo_vae = QComboBox()
    tab.combo_vae.addItem("Auto (match model)", None)
    for v in tab._local_assets.get("vaes") or []:
        tab.combo_vae.addItem(v["name"], v["path"])

    tab.edit_neg = QLineEdit()
    tab.edit_neg.setPlaceholderText("Negative prompt (auto-seeded per model family)")
    tab.combo_neg_preset = QComboBox()
    tab.combo_neg_preset.setFixedWidth(210)
    tab.combo_neg_preset.currentIndexChanged.connect(tab._on_neg_preset_selected)

    tab.btn_pick_img = QPushButton("Input Image (img2img)…")
    tab.btn_pick_img.setObjectName("GhostBtn")
    tab.btn_pick_img.clicked.connect(tab._on_pick_input_image)
    tab.lbl_input_img = QLabel("None")
    tab.lbl_input_img.setObjectName("MutedText")

    dl.addWidget(QLabel("Steps"), 0, 0)
    dl.addWidget(tab.spin_steps, 0, 1)
    dl.addWidget(QLabel("CFG"), 0, 2)
    dl.addWidget(tab.spin_cfg, 0, 3)
    dl.addWidget(QLabel("Seed"), 0, 4)
    dl.addWidget(tab.spin_seed, 0, 5)
    dl.addWidget(QLabel("Exact Size"), 0, 6)
    dl.addWidget(tab.combo_res, 0, 7)

    dl.addWidget(QLabel("Live View"), 1, 0)
    dl.addWidget(tab.combo_stage, 1, 1)
    dl.addWidget(QLabel("Decoder"), 1, 2)
    dl.addWidget(tab.combo_decoder, 1, 3)
    dl.addWidget(QLabel("Sampler"), 1, 4)
    dl.addWidget(tab.combo_sampler, 1, 5)
    dl.addWidget(tab.btn_pick_img, 1, 6)
    dl.addWidget(tab.lbl_input_img, 1, 7)

    dl.addWidget(QLabel("Text Encoder"), 2, 0)
    dl.addWidget(tab.combo_te, 2, 1, 1, 3)
    dl.addWidget(QLabel("VAE"), 2, 4)
    dl.addWidget(tab.combo_vae, 2, 5, 1, 3)

    dl.addWidget(QLabel("Avoid"), 3, 0)
    dl.addWidget(tab.edit_neg, 3, 1, 1, 3)
    dl.addWidget(tab.combo_neg_preset, 3, 4, 1, 2)
    dl.addWidget(QLabel("LiteCa"), 3, 6)
    dl.addWidget(tab.combo_liteca_mode, 3, 7)

    dl.addWidget(build_inpainting_mask_drawer(tab), 4, 0, 1, 8)
    tab.combo_decoder.currentIndexChanged.connect(tab._on_drawer_dec_changed)
    tab.spin_steps.valueChanged.connect(tab._on_steps_spin_changed)
    tab.spin_cfg.valueChanged.connect(tab._on_cfg_spin_changed)
    return tab.drawer


def build_image_tab_ui(tab: Any) -> None:
    """Assemble all ImageGenTab panels and initialize the word glow strip."""
    root = QVBoxLayout(tab)
    root.setContentsMargins(4, 4, 4, 4)
    root.setSpacing(8)
    root.addWidget(build_prompt_and_model_bar(tab))
    root.addWidget(build_hero_grid_panel(tab), 1)
    wg_row, tl_row = build_word_glow_and_replay_bars(tab)
    root.addLayout(wg_row)
    root.addLayout(tl_row)
    root.addWidget(build_settings_drawer(tab))
    tab._rebuild_word_strip()


# ------------------------------------------------------------------
# Panel State, Combo, Grid & Word-Strip Helpers
# ------------------------------------------------------------------


def populate_asset_combos(tab: Any, local_assets: dict[str, Any]) -> None:
    """Refresh text encoder and VAE dropdowns while preserving selections."""
    prev_mid = tab.selected_model_id()
    prev_te = tab.combo_te.currentData()
    prev_vae = tab.combo_vae.currentData()
    tab._local_assets = local_assets
    tab._assets_loaded = True

    tab.combo_te.blockSignals(True)
    tab.combo_te.clear()
    tab.combo_te.addItem("Auto (match model)", None)
    for enc in tab._local_assets.get("text_encoders") or []:
        tab.combo_te.addItem(enc["name"], enc["path"])
    if prev_te is not None:
        idx = tab.combo_te.findData(prev_te)
        if idx >= 0:
            tab.combo_te.setCurrentIndex(idx)
    tab.combo_te.blockSignals(False)

    tab.combo_vae.blockSignals(True)
    tab.combo_vae.clear()
    tab.combo_vae.addItem("Auto (match model)", None)
    for v in tab._local_assets.get("vaes") or []:
        tab.combo_vae.addItem(v["name"], v["path"])
    if prev_vae is not None:
        idx = tab.combo_vae.findData(prev_vae)
        if idx >= 0:
            tab.combo_vae.setCurrentIndex(idx)
    tab.combo_vae.blockSignals(False)

    tab._populate_models(preserve_selection=prev_mid)


def populate_model_combo(tab: Any, preserve_selection: str = "") -> None:
    """Populate the image model dropdown with local models and optional HF presets."""
    prev_id = preserve_selection or tab.selected_model_id()
    tab.combo_model.blockSignals(True)
    tab.combo_model.clear()
    tab._preset_by_id.clear()
    all_m = list(tab._local_assets.get("models") or [])
    discovered_ids = {m["id"] for m in all_m}
    manual_extra = [m for mid, m in tab._manual_models.items() if mid not in discovered_ids]
    img_models = [m for m in all_m if not is_video_model_meta(m)]
    vid_models = [m for m in all_m if is_video_model_meta(m)]
    for m in manual_extra + img_models + vid_models:
        tab.combo_model.addItem(m["name"], m["id"])
        tab._preset_by_id[m["id"]] = m
    if tab.chk_online_presets.isChecked():
        if tab.combo_model.count() > 0:
            tab.combo_model.insertSeparator(tab.combo_model.count())
        hf_img = [p for p in MODEL_PRESETS if not is_video_model_meta(p)]
        hf_vid = [p for p in MODEL_PRESETS if is_video_model_meta(p)]
        for preset in hf_img + hf_vid:
            tab._preset_by_id[preset["id"]] = preset
            tab.combo_model.addItem(f"[HF] {preset['name']}", preset["id"])
        tab.combo_model.addItem("Custom HuggingFace Repo ID...", "__custom__")

    restored = False
    if prev_id:
        idx = tab.combo_model.findData(prev_id)
        if idx >= 0:
            tab.combo_model.setCurrentIndex(idx)
            restored = True
    tab.combo_model.blockSignals(False)

    if tab.combo_model.count() > 0:
        if restored:
            tab._refresh_model_cfg_buttons()
        else:
            tab._on_model_changed()
    else:
        tab.edit_custom_model.setVisible(False)


def apply_settings_dict(tab: Any, cfg_dict: dict[str, Any]) -> None:
    """Apply a preset or per-model saved settings dictionary to all ImageGenTab controls."""
    steps = int(cfg_dict.get("steps", cfg_dict.get("default_steps", 24)))
    cfg = float(cfg_dict.get("cfg", cfg_dict.get("default_cfg", 4.5)))
    grid = max(1, min(8, int(cfg_dict.get("grid", 1))))
    w = int(cfg_dict.get("width", cfg_dict.get("default_width", cfg_dict.get("default_size", 768))))
    h = int(cfg_dict.get("height", cfg_dict.get("default_height", cfg_dict.get("default_size", 768))))
    dec = str(cfg_dict.get("decoder", "latent_rgb"))
    stage = str(cfg_dict.get("stage", "x0"))

    tab.spin_steps.setValue(steps)
    tab.slider_steps.setValue(max(1, min(60, steps)))
    tab.lbl_steps_val.setText(f"Steps: {steps}")
    tab.spin_cfg.setValue(cfg)
    tab.slider_cfg.setValue(max(0, min(30, int(round(cfg * 2)))))
    tab.lbl_cfg_val.setText(f"CFG: {cfg:.1f}")
    tab.spin_grid.setValue(grid)
    tab._grid = grid
    tab.lbl_grid_count.setText(f"{grid}×{grid} = {grid * grid}")

    for i in range(tab.combo_res.count()):
        if tab.combo_res.itemData(i) == (w, h):
            tab.combo_res.setCurrentIndex(i)
            break
    nearest = min(range(len(tab._SIZE_STEPS)), key=lambda i: abs(tab._SIZE_STEPS[i] - max(w, h)))
    tab.slider_size.setValue(nearest)
    tab.lbl_size_val.setText(f"Size: {max(w, h)}")

    for combo in (tab.combo_decoder, tab.combo_fast_dec):
        for i in range(combo.count()):
            if combo.itemData(i) == dec:
                combo.setCurrentIndex(i)
                break
    for i in range(tab.combo_stage.count()):
        if tab.combo_stage.itemData(i) == stage:
            tab.combo_stage.setCurrentIndex(i)
            break
    if "negative_prompt" in cfg_dict:
        tab.edit_neg.setText(str(cfg_dict["negative_prompt"]))
    if "half_step_cfg" in cfg_dict:
        tab.chk_half_step.setChecked(bool(cfg_dict["half_step_cfg"]))
    if "teacache" in cfg_dict:
        tab.chk_teacache.setChecked(bool(cfg_dict["teacache"]))
    elif "default_teacache" in cfg_dict:
        tab.chk_teacache.setChecked(bool(cfg_dict["default_teacache"]))
    if "liteca_mode" in cfg_dict:
        for i in range(tab.combo_liteca_mode.count()):
            if tab.combo_liteca_mode.itemData(i) == cfg_dict["liteca_mode"]:
                tab.combo_liteca_mode.setCurrentIndex(i)
                break
    if "crisp_stages" in cfg_dict:
        tab.chk_crisp_stages.setChecked(bool(cfg_dict["crisp_stages"]))
    sched = cfg_dict.get("scheduler", cfg_dict.get("default_scheduler"))
    if sched:
        for i in range(tab.combo_sampler.count()):
            if tab.combo_sampler.itemData(i) == sched:
                tab.combo_sampler.setCurrentIndex(i)
                break


def collect_model_settings(tab: Any) -> dict[str, Any]:
    """Snapshot current ImageGenTab widget values for per-model persistence."""
    w, h = tab.combo_res.currentData() or (768, 768)
    return {
        "steps": int(tab.spin_steps.value()),
        "cfg": float(tab.spin_cfg.value()),
        "grid": int(tab.spin_grid.value()),
        "width": int(w),
        "height": int(h),
        "decoder": str(tab.combo_decoder.currentData() or "latent_rgb"),
        "stage": str(tab.combo_stage.currentData() or "x0"),
        "text_encoder_path": tab.combo_te.currentData(),
        "vae_path": tab.combo_vae.currentData(),
        "negative_prompt": tab.edit_neg.text(),
        "half_step_cfg": bool(tab.chk_half_step.isChecked()),
        "teacache": bool(tab.chk_teacache.isChecked()),
        "liteca_mode": str(tab.combo_liteca_mode.currentData() or "balanced"),
        "crisp_stages": bool(tab.chk_crisp_stages.isChecked()),
        "scheduler": str(tab.combo_sampler.currentData() or "euler"),
    }


def sync_combo_selection(src: QComboBox, dst: QComboBox) -> None:
    """Sync currentData from one combo box to a paired combo box without re-triggering signals."""
    val = src.currentData()
    for i in range(dst.count()):
        if dst.itemData(i) == val:
            dst.blockSignals(True)
            dst.setCurrentIndex(i)
            dst.blockSignals(False)
            break


def rebuild_tiles_grid(tab: Any, grid: int, ab_mode: bool = False) -> None:
    """Rebuild the hero PictureTile grid for NxN generation or 2-tile A/B compare."""
    while tab.tile_grid.count():
        item = tab.tile_grid.takeAt(0)
        w = item.widget()
        if w is not None:
            w.deleteLater()
    tab.tiles = []
    tab._ab_mode = ab_mode
    if ab_mode:
        for idx, cap in enumerate(("Original", "Sculpted")):
            t = PictureTile(idx, placeholder=f"{cap} — waiting…")
            t.clicked.connect(tab._on_tile_clicked)
            tab.tile_grid.addWidget(t, 0, idx)
            tab.tiles.append(t)
        return
    for i in range(grid * grid):
        t = PictureTile(i, placeholder="Your live image will stream here")
        t.clicked.connect(tab._on_tile_clicked)
        t.double_clicked.connect(lambda _idx: tab.save_png())
        t.context_action.connect(tab._on_tile_context_action)
        t.set_selected(i == 0)
        r, c = divmod(i, grid)
        tab.tile_grid.addWidget(t, r, c)
        tab.tiles.append(t)
    tab._selected_tile = 0


def rebuild_word_strip_panel(tab: Any) -> None:
    """Rebuild the clickable prompt-token attention glow strip."""
    while tab._word_strip_lay.count():
        item = tab._word_strip_lay.takeAt(0)
        w = item.widget()
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()
    if not tab._token_maps:
        hint = QLabel("Generate an image to glow its words")
        hint.setObjectName("MutedText")
        tab._word_strip_lay.addWidget(hint)
        tab._word_strip_lay.addStretch(1)
        return

    grp = QButtonGroup(tab)
    grp.setExclusive(True)
    btn_off = QPushButton("Off")
    btn_off.setObjectName("ChipBtn")
    btn_off.setCheckable(True)
    btn_off.setChecked(True)
    grp.addButton(btn_off, -1)
    tab._word_strip_lay.addWidget(btn_off)
    for i, tm in enumerate(tab._token_maps):
        b = QPushButton(tm["token"])
        b.setObjectName("ChipBtn")
        b.setCheckable(True)
        grp.addButton(b, i)
        tab._word_strip_lay.addWidget(b)
    tab._word_strip_lay.addStretch(1)
    grp.idClicked.connect(tab._on_word_glow_clicked)


def build_generate_request_kwargs(tab: Any, grid_override: int | None = None) -> dict[str, Any]:
    """Assemble the worker GenerateRequest kwargs dictionary from ImageGenTab controls."""
    w, h = tab.combo_res.currentData() or (768, 768)
    preset = tab._preset_by_id.get(tab.selected_model_id()) or {}
    is_class_only = preset.get("input_kind") == "class_labels"
    raw_txt = tab.edit_prompt.text().strip()
    return {
        "run_id": uuid.uuid4().hex[:10],
        "prompt": "" if is_class_only else raw_txt,
        "class_labels": raw_txt if is_class_only else "",
        "negative_prompt": tab.edit_neg.text().strip(),
        "grid": grid_override if grid_override is not None else tab._grid,
        "steps": int(tab.spin_steps.value()),
        "guidance_scale": float(tab.spin_cfg.value()),
        "width": int(w),
        "height": int(h),
        "num_frames": 1,
        "fps": 16,
        "seed": int(tab.spin_seed.value()),
        "preview_decoder": str(tab.combo_decoder.currentData() or "latent_rgb"),
        "preview_stage": str(tab.combo_stage.currentData() or "x0"),
        "scheduler": str(tab.combo_sampler.currentData() or "euler"),
        "model_id": tab.selected_model_id(),
        "text_encoder_path": tab.combo_te.currentData(),
        "vae_path": tab.combo_vae.currentData(),
        "input_image_pil": tab.mask_canvas.get_image_pil() if tab.mask_canvas.base_pil is not None else tab._input_pil,
        "mask_image_pil": tab.mask_canvas.get_mask_pil(),
        "strength": tab.slider_strength.value() / 100.0,
        "capture_spatial_attn": True,
        "half_step_cfg": bool(tab.chk_half_step.isChecked()),
        "teacache": bool(tab.chk_teacache.isChecked()),
        "liteca_mode": str(tab.combo_liteca_mode.currentData() or "balanced"),
        "crisp_stages": bool(tab.chk_crisp_stages.isChecked()),
    }
