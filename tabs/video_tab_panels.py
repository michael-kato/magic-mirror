"""UI panel builders for VideoGenTab."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
)

from .common import PictureTile
from .model_insights import ModelInsightsDrawer


def build_model_and_prompt_bar(tab: Any) -> QFrame:
    """Build the top video model picker, prompt row, parameter controls, and I2V strip."""
    pbar = QFrame()
    pbar.setObjectName("PromptBar")
    p_outer = QVBoxLayout(pbar)
    p_outer.setContentsMargins(10, 7, 10, 7)
    p_outer.setSpacing(7)

    mrow = QHBoxLayout()
    mrow.setSpacing(8)
    mlbl = QLabel("Video Model")
    mlbl.setObjectName("MutedText")
    tab.combo_model = QComboBox()
    tab.combo_model.setMinimumWidth(240)
    tab.combo_model.currentIndexChanged.connect(tab._on_model_changed)

    tab.edit_custom_model = QLineEdit()
    tab.edit_custom_model.setPlaceholderText("owner/repo-id (e.g. Wan-AI/Wan2.2-TI2V-5B-Diffusers)")
    tab.edit_custom_model.setVisible(False)
    tab.edit_custom_model.setMinimumWidth(200)

    tab.chk_online_presets = QCheckBox("Online Presets")
    tab.chk_online_presets.setChecked(False)
    tab.chk_online_presets.setToolTip(
        "Enable HuggingFace model presets and custom repo IDs (disabled by default to keep local-only privacy)"
    )
    tab.chk_online_presets.toggled.connect(tab._on_online_presets_toggled)

    tab.btn_load = QPushButton("Load Video Model")
    tab.btn_load.setObjectName("TealBtn")
    tab.btn_load.clicked.connect(tab._on_load_clicked)
    tab.btn_browse = QPushButton("Browse…")
    tab.btn_browse.setObjectName("GhostBtn")
    tab.btn_browse.clicked.connect(tab._on_browse_model)
    tab.btn_motion_presets = QPushButton("Motion Presets ▾")
    tab.btn_motion_presets.setObjectName("PresetPill")
    tab.btn_motion_presets.setToolTip("Apply realistic character motion prompt + optimal video sampling defaults")
    tab.btn_motion_presets.clicked.connect(tab._show_motion_presets_menu)
    tab.btn_more = QPushButton("Video Settings ▾")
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
    mrow.addWidget(tab.btn_motion_presets)
    mrow.addWidget(tab.btn_more)
    mrow.addWidget(tab.btn_insights)
    p_outer.addLayout(mrow)

    pl = QHBoxLayout()
    pl.setSpacing(8)
    tab.edit_prompt = QLineEdit()
    tab.edit_prompt.setPlaceholderText("Describe the motion & scene (e.g. camera pans across a bioluminescent reef, gentle waves)…")
    tab.edit_prompt.returnPressed.connect(tab._on_generate_clicked)

    tab.btn_gen = QPushButton("Generate Video")
    tab.btn_gen.setObjectName("PrimaryBtn")
    tab.btn_gen.setMinimumWidth(124)
    tab.btn_gen.clicked.connect(tab._on_generate_clicked)

    tab.btn_lock_seed = QPushButton("🔓 Seed")
    tab.btn_lock_seed.setObjectName("ChipBtn")
    tab.btn_lock_seed.setCheckable(True)
    tab.btn_lock_seed.toggled.connect(tab._on_lock_seed_toggled)

    tab.btn_next = QPushButton("New Random ↻")
    tab.btn_next.clicked.connect(tab._on_next_seed)

    pl.addWidget(tab.edit_prompt, 1)
    pl.addWidget(tab.btn_gen)
    pl.addWidget(tab.btn_lock_seed)
    pl.addWidget(tab.btn_next)
    p_outer.addLayout(pl)

    p_outer.addLayout(build_video_params_row(tab))
    p_outer.addLayout(build_i2v_start_frame_strip(tab))
    return pbar


def build_video_params_row(tab: Any) -> QHBoxLayout:
    """Build the video parameters row (Frames, FPS, Resolution, Steps, CFG, Accelerations)."""
    vrow = QHBoxLayout()
    vrow.setSpacing(10)

    lbl_fr = QLabel("Frames")
    lbl_fr.setObjectName("MutedText")
    tab.spin_frames = QSpinBox()
    tab.spin_frames.setRange(5, 81)
    tab.spin_frames.setSingleStep(4)
    tab.spin_frames.setValue(25)
    tab.spin_frames.setFixedWidth(64)

    lbl_fps = QLabel("FPS")
    lbl_fps.setObjectName("MutedText")
    tab.spin_fps = QSpinBox()
    tab.spin_fps.setRange(6, 30)
    tab.spin_fps.setValue(16)
    tab.spin_fps.setFixedWidth(58)

    lbl_res = QLabel("Resolution")
    lbl_res.setObjectName("MutedText")
    tab.combo_res = QComboBox()
    for w, h in ((1280, 704), (832, 480), (960, 544), (1024, 576), (704, 480), (704, 416), (640, 384), (512, 512), (480, 640), (384, 640)):
        tab.combo_res.addItem(f"{w} × {h}", (w, h))
    tab.combo_res.setCurrentIndex(1)  # default 832 × 480
    tab.combo_res.setToolTip(
        "Wan 2.2 TI2V-5B works natively at 832×480, 704×480, and 1280×704 (32px stride); "
        "Cosmos 720p needs >=832×480 (13–17f) or 1024×576 (9f)."
    )
    tab.combo_res.setFixedWidth(116)

    lbl_st = QLabel("Steps")
    lbl_st.setObjectName("MutedText")
    tab.spin_steps = QSpinBox()
    tab.spin_steps.setRange(1, 60)
    tab.spin_steps.setValue(24)
    tab.spin_steps.setFixedWidth(60)

    lbl_cfg = QLabel("CFG")
    lbl_cfg.setObjectName("MutedText")
    tab.spin_cfg = QDoubleSpinBox()
    tab.spin_cfg.setRange(0.0, 15.0)
    tab.spin_cfg.setSingleStep(0.5)
    tab.spin_cfg.setValue(6.5)
    tab.spin_cfg.setFixedWidth(66)

    tab.chk_half_step = QCheckBox("½-Step")
    tab.chk_half_step.setChecked(True)
    tab.chk_half_step.setToolTip(
        "Lossless live preview: shows the positive-pass preview halfway through each full CFG step."
    )
    tab.chk_teacache = QCheckBox("LiteCa Cache (Exp)")
    tab.chk_teacache.setChecked(False)
    tab.chk_teacache.setToolTip(
        "Experimental opt-in speed cache (OFF by default for maximum quality & motion fidelity). "
        "Low-rank AdaLN gate caching + online TTC (~160 MB cache VRAM)."
    )

    vrow.addWidget(lbl_fr)
    vrow.addWidget(tab.spin_frames)
    vrow.addWidget(lbl_fps)
    vrow.addWidget(tab.spin_fps)
    vrow.addWidget(lbl_res)
    vrow.addWidget(tab.combo_res)
    vrow.addWidget(lbl_st)
    vrow.addWidget(tab.spin_steps)
    vrow.addWidget(lbl_cfg)
    vrow.addWidget(tab.spin_cfg)
    vrow.addWidget(tab.chk_half_step)
    vrow.addWidget(tab.chk_teacache)
    vrow.addStretch(1)
    return vrow


def build_i2v_start_frame_strip(tab: Any) -> QHBoxLayout:
    """Build the Image-to-Video (I2V) start-frame thumbnail and picker strip."""
    i2v = QHBoxLayout()
    i2v.setSpacing(8)
    tab.lbl_i2v_thumb = QLabel("T2V")
    tab.lbl_i2v_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
    tab.lbl_i2v_thumb.setFixedSize(46, 30)
    tab.lbl_i2v_thumb.setStyleSheet(
        "background:#0b0e18; border:1px solid #242e48; border-radius:6px; color:#7786a8; font-size:10px;"
    )

    tab.lbl_i2v_info = QLabel("Start Frame (I2V): None — pure Text-to-Video")
    tab.lbl_i2v_info.setObjectName("MutedText")

    tab.btn_pick_i2v = QPushButton("Pick Start Frame…")
    tab.btn_pick_i2v.setObjectName("GhostBtn")
    tab.btn_pick_i2v.clicked.connect(tab._on_pick_start_frame)

    tab.btn_grab_img = QPushButton("Grab from Image Tab")
    tab.btn_grab_img.setObjectName("GhostBtn")
    tab.btn_grab_img.clicked.connect(tab.grab_from_image_requested.emit)

    tab.btn_clear_i2v = QPushButton("Clear")
    tab.btn_clear_i2v.setObjectName("GhostBtn")
    tab.btn_clear_i2v.setVisible(False)
    tab.btn_clear_i2v.clicked.connect(tab._on_clear_start_frame)

    i2v.addWidget(tab.lbl_i2v_thumb)
    i2v.addWidget(tab.lbl_i2v_info, 1)
    i2v.addWidget(tab.btn_pick_i2v)
    i2v.addWidget(tab.btn_grab_img)
    i2v.addWidget(tab.btn_clear_i2v)
    return i2v


def build_preview_canvas_panel(tab: Any) -> QSplitter:
    """Build the full-canvas video preview tile and collapsible Model Insights drawer."""
    tab.workspace_splitter = QSplitter(Qt.Orientation.Horizontal)
    tab.workspace_splitter.setHandleWidth(6)

    tab.tile = PictureTile(0, placeholder="Your live video frames will stream & loop here")

    tab.insights_drawer = ModelInsightsDrawer()
    tab.insights_drawer.setVisible(False)
    tab.insights_drawer.probe_model_requested.connect(tab.probe_model_requested.emit)
    tab.insights_drawer.apply_negative_requested.connect(tab._on_apply_insight_negative)
    tab.insights_drawer.append_prompt_requested.connect(tab._on_append_insight_prompt)

    tab.workspace_splitter.addWidget(tab.tile)
    tab.workspace_splitter.addWidget(tab.insights_drawer)
    tab.workspace_splitter.setStretchFactor(0, 13)
    tab.workspace_splitter.setStretchFactor(1, 7)
    return tab.workspace_splitter


def build_transport_and_scrubber_bars(tab: Any) -> tuple[QFrame, QHBoxLayout]:
    """Build the video transport/export bar and diffusion step replay scrubber."""
    tbar = QFrame()
    tbar.setObjectName("BottomBar")
    tl = QHBoxLayout(tbar)
    tl.setContentsMargins(10, 6, 10, 6)
    tl.setSpacing(8)

    tab.btn_vid_play = QPushButton("▶ Play Clip")
    tab.btn_vid_play.setObjectName("TealBtn")
    tab.btn_vid_play.clicked.connect(tab._toggle_vid_play)

    tab.slider_vid = QSlider(Qt.Orientation.Horizontal)
    tab.slider_vid.setRange(0, 0)
    tab.slider_vid.valueChanged.connect(tab._on_vid_scrub)

    tab.lbl_vid = QLabel("Frame 0/0")
    tab.lbl_vid.setObjectName("MutedText")
    tab.lbl_vid.setFixedWidth(82)

    tab.btn_mp4 = QPushButton("Save MP4")
    tab.btn_mp4.setObjectName("PrimaryBtn")
    tab.btn_mp4.clicked.connect(lambda: tab._export_video("mp4"))

    tab.btn_gif = QPushButton("Save GIF")
    tab.btn_gif.setObjectName("GhostBtn")
    tab.btn_gif.clicked.connect(lambda: tab._export_video("gif"))

    tl.addWidget(tab.btn_vid_play)
    tl.addWidget(tab.slider_vid, 1)
    tl.addWidget(tab.lbl_vid)
    tl.addWidget(tab.btn_mp4)
    tl.addWidget(tab.btn_gif)

    sr = QHBoxLayout()
    sr.setSpacing(8)
    tab.btn_replay = QPushButton("▶ Replay Steps")
    tab.btn_replay.setObjectName("GhostBtn")
    tab.btn_replay.clicked.connect(tab._toggle_replay)
    tab.slider_step = QSlider(Qt.Orientation.Horizontal)
    tab.slider_step.setRange(0, 0)
    tab.slider_step.valueChanged.connect(tab._on_step_scrub)
    tab.lbl_step = QLabel("Step 0/0")
    tab.lbl_step.setObjectName("MutedText")
    tab.lbl_step.setMinimumWidth(160)
    tab.lbl_step.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    sr.addWidget(tab.btn_replay)
    sr.addWidget(tab.slider_step, 1)
    sr.addWidget(tab.lbl_step)
    return tbar, sr


def build_video_settings_drawer(tab: Any) -> QFrame:
    """Build the collapsible extra video engine settings drawer."""
    tab.drawer = QFrame()
    tab.drawer.setObjectName("SettingsDrawer")
    tab.drawer.setVisible(False)
    dl = QGridLayout(tab.drawer)
    dl.setContentsMargins(12, 10, 12, 10)
    dl.setSpacing(8)

    tab.spin_seed = QSpinBox()
    tab.spin_seed.setRange(-1, 2147483647)
    tab.spin_seed.setValue(-1)
    tab.spin_seed.setSpecialValueText("Random")

    tab.edit_neg = QLineEdit()
    tab.edit_neg.setPlaceholderText("Negative prompt (auto-seeded per model family)")

    tab.combo_neg_preset = QComboBox()
    tab.combo_neg_preset.setFixedWidth(210)
    tab.combo_neg_preset.currentIndexChanged.connect(tab._on_neg_preset_selected)

    tab.combo_te = QComboBox()
    tab.combo_te.addItem("Auto (match video model)", None)
    for enc in tab._local_assets.get("text_encoders") or []:
        tab.combo_te.addItem(enc["name"], enc["path"])

    tab.combo_vae = QComboBox()
    tab.combo_vae.addItem("Auto (match video model)", None)
    for v in tab._local_assets.get("vaes") or []:
        tab.combo_vae.addItem(v["name"], v["path"])

    tab.combo_liteca_mode = QComboBox()
    tab.combo_liteca_mode.addItem("LiteCa Balanced (K=2)", "balanced")
    tab.combo_liteca_mode.addItem("LiteCa Fast (K=2, 2× skip)", "fast")
    tab.combo_liteca_mode.setToolTip("Select LiteCa caching aggressiveness when LiteCa Cache is enabled.")

    dl.addWidget(QLabel("Seed"), 0, 0)
    dl.addWidget(tab.spin_seed, 0, 1)
    dl.addWidget(QLabel("Avoid"), 0, 2)
    dl.addWidget(tab.edit_neg, 0, 3, 1, 2)
    dl.addWidget(tab.combo_neg_preset, 0, 5)
    dl.addWidget(QLabel("Text Encoder"), 1, 0)
    dl.addWidget(tab.combo_te, 1, 1, 1, 2)
    dl.addWidget(QLabel("VAE"), 1, 3)
    dl.addWidget(tab.combo_vae, 1, 4, 1, 2)
    dl.addWidget(QLabel("LiteCa Mode"), 2, 0)
    dl.addWidget(tab.combo_liteca_mode, 2, 1, 1, 2)
    return tab.drawer


def build_video_tab_ui(tab: Any) -> None:
    """Assemble all VideoGenTab panels."""
    root = QVBoxLayout(tab)
    root.setContentsMargins(4, 4, 4, 4)
    root.setSpacing(8)
    root.addWidget(build_model_and_prompt_bar(tab))
    root.addWidget(build_preview_canvas_panel(tab), 1)
    tbar, sr = build_transport_and_scrubber_bars(tab)
    root.addWidget(tbar)
    root.addLayout(sr)
    root.addWidget(build_video_settings_drawer(tab))
