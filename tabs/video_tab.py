"""Video Generation Tab — Dedicated temporal diffusion studio (Wan 2.x, I2V/T2V)."""
from __future__ import annotations

import random
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from domain_types import ModelFamily, PreviewDecoder, StreamEventType
from engine import CATALOG_MODEL_PRESETS
from hosted_backend import is_hosted_model_id, is_hosted_status
from native_runtime.backend import classify_local_model
from native_runtime.cpu_flow import BUILTIN_MODEL_PRESETS, is_builtin_model_id
from prompt_probe import compose_motion_preset_prompt, extract_best_positive_prompt, get_family_presets

from .common import (
    TILE_ACTION_COMPARE,
    TILE_ACTION_COPY,
    TILE_ACTION_INPUT,
    TILE_ACTION_SAVE,
    TILE_ACTION_SEND_VIDEO,
    BaseWorkspaceTab,
    PictureTile,
    WorkspaceTabId,
    is_video_model_meta,
    pil_to_qpixmap,
    safe_open_image,
    safe_save_image,
    submit_classify_local_model,
    submit_save_image,
)
from .export_service import CATEGORY_VIDEOS, ExportNameSpec, build_export_path, set_export_dir
from .image_input_guard import ImageInputGuardController
from .model_insights import ModelInsightsDrawer
from .settings_store import AppSettingsStore, coerce_tab_settings_args


class VideoGenTab(BaseWorkspaceTab):
    """Spacious dedicated Video Generation & I2V temporal streaming workspace."""

    tab_id = WorkspaceTabId.VIDEO_GEN
    tab_title = "Video Generation"

    load_model_requested = Signal(str, str, object, object, bool)  # (model_id, offload, te, vae, allow_online)
    generate_requested = Signal(object)                          # req_kwargs dict
    cancel_requested = Signal()
    export_video_requested = Signal(str, int, str, int)          # (run_id, tile_idx, path, fps)
    grab_from_image_requested = Signal()
    send_frame_to_image_requested = Signal(object, str)          # (PIL.Image, label)
    compare_prompt_requested = Signal(str)                       # prompt text
    probe_model_requested = Signal()
    auto_probe_model_requested = Signal()
    toast_requested = Signal(str)

    _ALL_RESOLUTIONS: tuple[tuple[int, int], ...] = (
        (64, 64),
        (96, 96),
        (128, 128),
        (128, 192),
        (192, 128),
        (256, 160),
        (256, 256),
        (1280, 704),
        (832, 480),
        (960, 544),
        (1024, 576),
        (704, 480),
        (704, 416),
        (640, 384),
        (512, 512),
        (480, 640),
        (384, 640),
    )
    _RES_TOOLTIP_DEFAULT = "Wan 2.2 TI2V-5B works natively at 832×480, 704×480, and 1280×704 (32px stride)."

    def __init__(
        self,
        engine: Any,
        local_assets: dict[str, Any],
        settings_store: AppSettingsStore | dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        resolved_store, resolved_parent = coerce_tab_settings_args(settings_store, parent)
        super().__init__(resolved_parent)
        self.engine = engine
        self._local_assets = local_assets
        self._assets_loaded: bool = bool(
            local_assets.get("models") or local_assets.get("text_encoders") or local_assets.get("vaes")
        )
        self._manual_models: dict[str, dict[str, Any]] = {}
        self._settings_store: AppSettingsStore = resolved_store
        self._preset_by_id: dict[str, dict[str, Any]] = {}
        self._last_auto_neg: str = ""
        self._last_auto_prompt: str = ""
        self._last_probe_report: Any = None
        self._last_loaded_model_id: str = ""
        self._active_motion_preset: dict[str, Any] | None = None
        self._cpu_decode_default: bool = False

        self._busy = False
        self._is_hosted = False
        self._is_video = True
        self._supports_video_export = True
        self._min_size: int | None = None
        self._max_size: int | None = None
        self._active_run_id = ""
        self._active_seeds: list[int] = []
        self._history: list[dict[str, Any]] = []
        self._step_idx = -1
        self._image_input = ImageInputGuardController(
            self,
            task_key="pick_start_frame",
            enabled_tooltip="",
            disabled_tooltip=self._I2V_TOOLTIP_DISABLED,
            supports_image=True,
            busy=False,
        )

        self._vid_timer = QTimer(self)
        self._vid_timer.timeout.connect(self._on_vid_tick)
        self._vid_frame_idx = 0
        self._vid_playing = False
        self._resume_vid_on_activate = False
        self._frame_pixmap_cache: OrderedDict[tuple[int, int], QPixmap] = OrderedDict()
        self._max_frame_pixmap_cache = 96

        self._replay_timer = QTimer(self)
        self._replay_timer.setInterval(200)
        self._replay_timer.timeout.connect(self._on_replay_tick)

        self._build_ui()
        self._populate_models()

    @property
    def _input_pil(self) -> Image.Image | None:
        return self._image_input.image

    @_input_pil.setter
    def _input_pil(self, value: Image.Image | None) -> None:
        self._image_input.image = value

    @property
    def _supports_image(self) -> bool:
        return self._image_input.supports_image

    @_supports_image.setter
    def _supports_image(self, value: bool) -> None:
        self._image_input.set_supports_image(bool(value))

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(8)

        # 1) Model + Prompt Bar
        pbar = QFrame()
        pbar.setObjectName("PromptBar")
        p_outer = QVBoxLayout(pbar)
        p_outer.setContentsMargins(10, 7, 10, 7)
        p_outer.setSpacing(7)

        # Model row (video models prioritized!)
        mrow = QHBoxLayout()
        mrow.setSpacing(8)
        mlbl = QLabel("Video Model")
        mlbl.setObjectName("MutedText")
        self.combo_model = QComboBox()
        self.combo_model.setAccessibleName("Video model selector")
        self.combo_model.setMinimumWidth(240)
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
        mlbl.setBuddy(self.combo_model)

        self.edit_custom_model = QLineEdit()
        self.edit_custom_model.setAccessibleName("Custom video model repository ID")
        self.edit_custom_model.setPlaceholderText("owner/repo-id (e.g. Wan-AI/Wan2.2-TI2V-5B-Diffusers)")
        self.edit_custom_model.setVisible(False)
        self.edit_custom_model.setMinimumWidth(200)

        self.chk_online_presets = QCheckBox("Online Presets")
        self.chk_online_presets.setAccessibleName("Enable online video model presets")
        self.chk_online_presets.setChecked(False)
        self.chk_online_presets.setToolTip(
            "Enable HuggingFace model presets and custom repo IDs (disabled by default to keep local-only privacy)"
        )
        self.chk_online_presets.toggled.connect(self._on_online_presets_toggled)

        self.btn_load = QPushButton("Load Video Model")
        self.btn_load.setObjectName("TealBtn")
        self.btn_load.setAccessibleName("Load selected video model")
        self.btn_load.clicked.connect(self._on_load_clicked)
        self.btn_browse = QPushButton("Browse…")
        self.btn_browse.setObjectName("GhostBtn")
        self.btn_browse.setAccessibleName("Browse local video model file")
        self.btn_browse.clicked.connect(self._on_browse_model)
        self.btn_motion_presets = QPushButton("Motion Presets ▾")
        self.btn_motion_presets.setObjectName("PresetPill")
        self.btn_motion_presets.setAccessibleName("Choose motion preset")
        self.btn_motion_presets.setToolTip("Apply realistic character motion prompt + optimal video sampling defaults")
        self.btn_motion_presets.clicked.connect(self._show_motion_presets_menu)
        self.btn_more = QPushButton("Video Settings ▾")
        self.btn_more.setObjectName("GhostBtn")
        self.btn_more.setAccessibleName("Toggle video settings drawer")
        self.btn_more.setCheckable(True)
        self.btn_more.toggled.connect(self._toggle_drawer)

        self.btn_insights = QPushButton("Model Insights")
        self.btn_insights.setObjectName("TealBtn")
        self.btn_insights.setAccessibleName("Toggle model insights drawer")
        self.btn_insights.setCheckable(True)
        self.btn_insights.setToolTip("Toggle inline Model Insights drawer (checkpoint forensics & prompt probing)")
        self.btn_insights.toggled.connect(self._toggle_insights_drawer)

        mrow.addWidget(mlbl)
        mrow.addWidget(self.combo_model, 1)
        mrow.addWidget(self.edit_custom_model, 1)
        mrow.addWidget(self.chk_online_presets)
        mrow.addWidget(self.btn_load)
        mrow.addWidget(self.btn_browse)
        mrow.addWidget(self.btn_motion_presets)
        mrow.addWidget(self.btn_more)
        mrow.addWidget(self.btn_insights)
        p_outer.addLayout(mrow)

        # Prompt row
        pl = QHBoxLayout()
        pl.setSpacing(8)
        self.edit_prompt = QLineEdit()
        self.edit_prompt.setAccessibleName("Video generation prompt")
        self.edit_prompt.setPlaceholderText("Describe the motion & scene (e.g. camera pans across a bioluminescent reef, gentle waves)…")
        self.edit_prompt.returnPressed.connect(self._on_generate_clicked)

        self.btn_gen = QPushButton("Generate Video")
        self.btn_gen.setObjectName("PrimaryBtn")
        self.btn_gen.setAccessibleName("Generate video")
        self.btn_gen.setMinimumWidth(124)
        self.btn_gen.clicked.connect(self._on_generate_clicked)

        self.btn_lock_seed = QPushButton("🔓 Seed")
        self.btn_lock_seed.setObjectName("ChipBtn")
        self.btn_lock_seed.setAccessibleName("Lock video seed")
        self.btn_lock_seed.setCheckable(True)
        self.btn_lock_seed.toggled.connect(self._on_lock_seed_toggled)

        self.btn_next = QPushButton("New Random ↻")
        self.btn_next.setAccessibleName("Generate with new random seed")
        self.btn_next.clicked.connect(self._on_next_seed)

        pl.addWidget(self.edit_prompt, 1)
        pl.addWidget(self.btn_gen)
        pl.addWidget(self.btn_lock_seed)
        pl.addWidget(self.btn_next)
        p_outer.addLayout(pl)

        # Video Parameters Row (Frames, FPS, Resolution, Steps, CFG, Accelerations)
        vrow = QHBoxLayout()
        vrow.setSpacing(10)

        lbl_fr = QLabel("Frames")
        lbl_fr.setObjectName("MutedText")
        self.spin_frames = QSpinBox()
        self.spin_frames.setAccessibleName("Video frame count")
        self.spin_frames.setRange(1, 81)
        self.spin_frames.setSingleStep(4)
        self.spin_frames.setValue(25)
        self.spin_frames.setFixedWidth(64)
        lbl_fr.setBuddy(self.spin_frames)

        lbl_fps = QLabel("FPS")
        lbl_fps.setObjectName("MutedText")
        self.spin_fps = QSpinBox()
        self.spin_fps.setAccessibleName("Video frames per second")
        self.spin_fps.setRange(6, 30)
        self.spin_fps.setValue(24)
        self.spin_fps.setFixedWidth(58)
        lbl_fps.setBuddy(self.spin_fps)
        self.spin_fps.valueChanged.connect(self._on_fps_changed)

        lbl_res = QLabel("Resolution")
        lbl_res.setObjectName("MutedText")
        self.combo_res = QComboBox()
        self.combo_res.setAccessibleName("Video resolution")
        for w, h in (
            (256, 256),
            (384, 256),
            (512, 320),
            (512, 512),
            (640, 384),
            (704, 416),
            (704, 480),
            (832, 480),
            (960, 544),
            (1024, 576),
            (1280, 704),
            (480, 640),
            (384, 640),
        ):
            self.combo_res.addItem(f"{w} × {h}", (w, h))
        for i in range(self.combo_res.count()):
            if self.combo_res.itemData(i) == (832, 480):
                self.combo_res.setCurrentIndex(i)  # default 832 × 480
                break
        self.combo_res.setToolTip(self._RES_TOOLTIP_DEFAULT)
        self.combo_res.setFixedWidth(116)
        lbl_res.setBuddy(self.combo_res)

        lbl_st = QLabel("Steps")
        lbl_st.setObjectName("MutedText")
        self.spin_steps = QSpinBox()
        self.spin_steps.setAccessibleName("Video inference steps")
        self.spin_steps.setRange(1, 60)
        self.spin_steps.setValue(24)
        self.spin_steps.setFixedWidth(60)
        lbl_st.setBuddy(self.spin_steps)

        lbl_cfg = QLabel("CFG")
        lbl_cfg.setObjectName("MutedText")
        self.spin_cfg = QDoubleSpinBox()
        self.spin_cfg.setAccessibleName("Video guidance scale CFG")
        self.spin_cfg.setRange(0.0, 15.0)
        self.spin_cfg.setSingleStep(0.5)
        self.spin_cfg.setValue(5.0)
        self.spin_cfg.setFixedWidth(66)
        lbl_cfg.setBuddy(self.spin_cfg)

        self.chk_half_step = QCheckBox("½-Step")
        self.chk_half_step.setAccessibleName("Enable half-step live video preview")
        self.chk_half_step.setChecked(False)
        self.chk_half_step.setToolTip(
            "Show a mid-step positive-pass preview halfway through each CFG step. "
            "Disabled by default: enabling ½-step previews disables batched CFG and doubles GGUF weight dequantization."
        )
        self.chk_auto_weight_prompt = QCheckBox("Auto Weight Prompt")
        self.chk_auto_weight_prompt.setAccessibleName("Auto-pull best positive prompt from model weights")
        self.chk_auto_weight_prompt.setChecked(True)
        self.chk_auto_weight_prompt.setToolTip(
            "Automatically pull the highest-activating positive prompt from the loaded model's cross-attention weights "
            "(same analysis as Model Insights) when a video model is loaded, probed, or a motion preset is applied."
        )
        self.chk_auto_weight_prompt.toggled.connect(self._on_auto_weight_prompt_toggled)

        vrow.addWidget(lbl_fr)
        vrow.addWidget(self.spin_frames)
        vrow.addWidget(lbl_fps)
        vrow.addWidget(self.spin_fps)
        vrow.addWidget(lbl_res)
        vrow.addWidget(self.combo_res)
        vrow.addWidget(lbl_st)
        vrow.addWidget(self.spin_steps)
        vrow.addWidget(lbl_cfg)
        vrow.addWidget(self.spin_cfg)
        vrow.addWidget(self.chk_half_step)
        vrow.addWidget(self.chk_auto_weight_prompt)
        vrow.addStretch(1)
        p_outer.addLayout(vrow)

        # I2V Start Frame Strip
        i2v = QHBoxLayout()
        i2v.setSpacing(8)
        self.lbl_i2v_thumb = QLabel("T2V")
        self.lbl_i2v_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_i2v_thumb.setFixedSize(46, 30)
        self.lbl_i2v_thumb.setStyleSheet("background:#0b0e18; border:1px solid #242e48; border-radius:6px; color:#7786a8; font-size:10px;")

        self.lbl_i2v_info = QLabel("Start Frame (I2V): None — pure Text-to-Video")
        self.lbl_i2v_info.setObjectName("MutedText")

        self.btn_pick_i2v = QPushButton("Pick Start Frame…")
        self.btn_pick_i2v.setObjectName("GhostBtn")
        self.btn_pick_i2v.setAccessibleName("Pick start frame image for I2V")
        self.btn_pick_i2v.clicked.connect(self._on_pick_start_frame)

        self.btn_grab_img = QPushButton("Grab from Image Tab")
        self.btn_grab_img.setObjectName("GhostBtn")
        self.btn_grab_img.setAccessibleName("Grab start frame from Image Tab")
        self.btn_grab_img.clicked.connect(self.grab_from_image_requested.emit)
        self._image_input.register_picker_buttons(self.btn_pick_i2v, self.btn_grab_img)

        self.btn_clear_i2v = QPushButton("Clear")
        self.btn_clear_i2v.setObjectName("GhostBtn")
        self.btn_clear_i2v.setAccessibleName("Clear I2V start frame")
        self.btn_clear_i2v.setVisible(False)
        self.btn_clear_i2v.clicked.connect(self._on_clear_start_frame)

        i2v.addWidget(self.lbl_i2v_thumb)
        i2v.addWidget(self.lbl_i2v_info, 1)
        i2v.addWidget(self.btn_pick_i2v)
        i2v.addWidget(self.btn_grab_img)
        i2v.addWidget(self.btn_clear_i2v)
        p_outer.addLayout(i2v)

        root.addWidget(pbar)

        # 2) Full-Canvas Video Preview Tile + Collapsible Inline Model Insights Side Drawer
        self.workspace_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.workspace_splitter.setHandleWidth(6)

        self.tile = PictureTile(0, placeholder="Your live video frames will stream & loop here")
        self.tile.set_scale_cache_capacity(self._max_frame_pixmap_cache)
        self.tile.double_clicked.connect(lambda _idx: self.save_frame_png())
        self.tile.context_action.connect(self._on_tile_context_action)

        self.insights_drawer = ModelInsightsDrawer()
        self.insights_drawer.setVisible(False)
        self.insights_drawer.probe_model_requested.connect(self.probe_model_requested.emit)
        self.insights_drawer.apply_negative_requested.connect(self._on_apply_insight_negative)
        self.insights_drawer.append_prompt_requested.connect(self._on_append_insight_prompt)
        self.insights_drawer.toast_requested.connect(self.toast_requested.emit)
        self.insights_drawer.recovery_requested.connect(self.recovery_requested.emit)

        self.workspace_splitter.addWidget(self.tile)
        self.workspace_splitter.addWidget(self.insights_drawer)
        self.workspace_splitter.setStretchFactor(0, 13)
        self.workspace_splitter.setStretchFactor(1, 7)
        root.addWidget(self.workspace_splitter, 1)

        # 3) Dedicated Video Transport & Export Bar
        tbar = QFrame()
        tbar.setObjectName("BottomBar")
        tl = QHBoxLayout(tbar)
        tl.setContentsMargins(10, 6, 10, 6)
        tl.setSpacing(8)

        self.btn_vid_play = QPushButton("▶ Play Clip")
        self.btn_vid_play.setObjectName("TealBtn")
        self.btn_vid_play.setAccessibleName("Play or pause video clip")
        self.btn_vid_play.clicked.connect(self._toggle_vid_play)

        self.slider_vid = QSlider(Qt.Orientation.Horizontal)
        self.slider_vid.setAccessibleName("Video frame scrubber")
        self.slider_vid.setRange(0, 0)
        self.slider_vid.valueChanged.connect(self._on_vid_scrub)

        self.lbl_vid = QLabel("Frame 0/0")
        self.lbl_vid.setObjectName("MutedText")
        self.lbl_vid.setFixedWidth(82)

        self.btn_mp4 = QPushButton("Save MP4")
        self.btn_mp4.setObjectName("PrimaryBtn")
        self.btn_mp4.setAccessibleName("Save video as MP4")
        self.btn_mp4.clicked.connect(lambda: self._export_video("mp4"))

        self.btn_gif = QPushButton("Save GIF")
        self.btn_gif.setObjectName("GhostBtn")
        self.btn_gif.setAccessibleName("Save video as GIF")
        self.btn_gif.clicked.connect(lambda: self._export_video("gif"))

        tl.addWidget(self.btn_vid_play)
        tl.addWidget(self.slider_vid, 1)
        tl.addWidget(self.lbl_vid)
        tl.addWidget(self.btn_mp4)
        tl.addWidget(self.btn_gif)
        root.addWidget(tbar)

        # 4) Step Replay Scrubber
        sr = QHBoxLayout()
        sr.setSpacing(8)
        self.btn_replay = QPushButton("▶ Replay Steps")
        self.btn_replay.setObjectName("GhostBtn")
        self.btn_replay.setAccessibleName("Replay video diffusion steps")
        self.btn_replay.clicked.connect(self._toggle_replay)
        self.slider_step = QSlider(Qt.Orientation.Horizontal)
        self.slider_step.setAccessibleName("Video diffusion step scrubber")
        self.slider_step.setRange(0, 0)
        self.slider_step.valueChanged.connect(self._on_step_scrub)
        self.lbl_step = QLabel("Step 0/0")
        self.lbl_step.setObjectName("MutedText")
        self.lbl_step.setMinimumWidth(160)
        self.lbl_step.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        sr.addWidget(self.btn_replay)
        sr.addWidget(self.slider_step, 1)
        sr.addWidget(self.lbl_step)
        root.addLayout(sr)

        # 5) Collapsible Extra Video Engine Settings Drawer
        self.drawer = QFrame()
        self.drawer.setObjectName("SettingsDrawer")
        self.drawer.setVisible(False)
        dl = QGridLayout(self.drawer)
        dl.setContentsMargins(12, 10, 12, 10)
        dl.setSpacing(8)

        self.spin_seed = QSpinBox()
        self.spin_seed.setAccessibleName("Video generation seed")
        self.spin_seed.setRange(-1, 2147483647)
        self.spin_seed.setValue(-1)
        self.spin_seed.setSpecialValueText("Random")
        self.spin_seed.valueChanged.connect(self._on_seed_spin_changed)

        self.edit_neg = QLineEdit()
        self.edit_neg.setAccessibleName("Video negative prompt")
        self.edit_neg.setPlaceholderText("Negative prompt (auto-seeded per model family)")

        self.combo_neg_preset = QComboBox()
        self.combo_neg_preset.setAccessibleName("Video negative prompt preset")
        self.combo_neg_preset.setFixedWidth(210)
        self.combo_neg_preset.currentIndexChanged.connect(self._on_neg_preset_selected)

        self.combo_te = QComboBox()
        self.combo_te.setAccessibleName("Video text encoder selector")
        self.combo_te.addItem("Auto (match video model)", None)
        for enc in self._local_assets.get("text_encoders") or []:
            self.combo_te.addItem(enc["name"], enc["path"])

        self.combo_vae = QComboBox()
        self.combo_vae.setAccessibleName("Video VAE selector")
        self.combo_vae.addItem("Auto (match video model)", None)
        for v in self._local_assets.get("vaes") or []:
            self.combo_vae.addItem(v["name"], v["path"])

        self.combo_decoder = QComboBox()
        self.combo_decoder.setAccessibleName("Video preview decoder selector")
        self.combo_decoder.addItem("Auto (Full VAE on GPU / CPU Decode)", PreviewDecoder.LATENT_RGB)
        self.combo_decoder.addItem("CPU Decode (No VAE)", PreviewDecoder.CPU)
        self.combo_decoder.addItem("Full VAE (Exact)", PreviewDecoder.VAE)
        self.combo_decoder.setToolTip("Selects the latent decoder only (use the top-bar device toggle for full CPU execution).")

        lbl_seed = QLabel("Seed")
        lbl_seed.setBuddy(self.spin_seed)
        lbl_neg = QLabel("Avoid")
        lbl_neg.setBuddy(self.edit_neg)
        lbl_te = QLabel("Text Encoder")
        lbl_te.setBuddy(self.combo_te)
        lbl_vae = QLabel("VAE")
        lbl_vae.setBuddy(self.combo_vae)
        lbl_decoder = QLabel("Decoder")
        lbl_decoder.setBuddy(self.combo_decoder)

        dl.addWidget(lbl_seed, 0, 0)
        dl.addWidget(self.spin_seed, 0, 1)
        dl.addWidget(lbl_neg, 0, 2)
        dl.addWidget(self.edit_neg, 0, 3, 1, 2)
        dl.addWidget(self.combo_neg_preset, 0, 5)
        dl.addWidget(lbl_te, 1, 0)
        dl.addWidget(self.combo_te, 1, 1, 1, 2)
        dl.addWidget(lbl_vae, 1, 3)
        dl.addWidget(self.combo_vae, 1, 4, 1, 2)
        dl.addWidget(lbl_decoder, 2, 0)
        dl.addWidget(self.combo_decoder, 2, 1, 1, 2)
        root.addWidget(self.drawer)

        tab_chain = (
            self.combo_model,
            self.edit_custom_model,
            self.chk_online_presets,
            self.btn_load,
            self.btn_browse,
            self.btn_motion_presets,
            self.btn_more,
            self.btn_insights,
            self.edit_prompt,
            self.btn_gen,
            self.btn_lock_seed,
            self.btn_next,
            self.spin_frames,
            self.spin_fps,
            self.combo_res,
            self.spin_steps,
            self.spin_cfg,
            self.chk_half_step,
            self.chk_auto_weight_prompt,
            self.btn_pick_i2v,
            self.btn_grab_img,
            self.btn_clear_i2v,
            self.btn_vid_play,
            self.slider_vid,
            self.btn_mp4,
            self.btn_gif,
            self.btn_replay,
            self.slider_step,
            self.spin_seed,
            self.edit_neg,
            self.combo_neg_preset,
            self.combo_te,
            self.combo_vae,
            self.combo_decoder,
        )
        for first, second in zip(tab_chain, tab_chain[1:], strict=False):
            self.setTabOrder(first, second)

    # ------------------------------------------------------------------
    # Public Helpers & Lifecycle
    # ------------------------------------------------------------------

    _HOSTED_VIDEO_TOOLTIP = (
        "Video generation requires a local video model (such as Wan 2.1 or Wan 2.2) — "
        "select one above or download one via '⬇ Get Models'."
    )
    _FRAMES_TOOLTIP_ENABLED = "Number of video frames to synthesize"
    _FRAMES_TOOLTIP_DISABLED = "The active model does not support multi-frame video synthesis"
    _FPS_TOOLTIP_ENABLED = "Playback frame rate (FPS)"
    _FPS_TOOLTIP_DISABLED = "Playback FPS is disabled for single-frame CPU presets — load a local video model to configure FPS."
    _I2V_TOOLTIP_DISABLED = "Start-frame image conditioning (I2V) is unavailable for the active model — load a local I2V video model to enable it."
    _VIDEO_EXPORT_TOOLTIP_DISABLED = (
        "Multi-frame MP4/GIF export requires a local video model (such as Wan 2.1 or Wan 2.2) — "
        "Built-in CPU renders a single 1-frame preview."
    )

    def _sync_video_export_buttons(self) -> None:
        supported = self._is_video and self._supports_video_export
        can_export = (not self._busy) and supported
        tip = "" if supported else self._VIDEO_EXPORT_TOOLTIP_DISABLED
        for btn in (self.btn_mp4, self.btn_gif):
            btn.setEnabled(can_export)
            btn.setToolTip(tip)

    def _apply_size_bounds(self, min_size: int | None, max_size: int | None) -> None:
        self._min_size = int(min_size) if min_size is not None else None
        self._max_size = int(max_size) if max_size is not None else None
        allowed = [
            (w, h)
            for (w, h) in self._ALL_RESOLUTIONS
            if (self._min_size is None or (w >= self._min_size and h >= self._min_size))
            and (self._max_size is None or (w <= self._max_size and h <= self._max_size))
        ] or list(self._ALL_RESOLUTIONS)

        cur_data = self.combo_res.currentData()
        cur_w, cur_h = (int(cur_data[0]), int(cur_data[1])) if isinstance(cur_data, tuple) and len(cur_data) == 2 else (832, 480)

        self.combo_res.blockSignals(True)
        self.combo_res.clear()
        for w, h in allowed:
            self.combo_res.addItem(f"{w} × {h}", (w, h))
        if (cur_w, cur_h) in allowed:
            target_idx = allowed.index((cur_w, cur_h))
        else:
            target_idx = min(range(len(allowed)), key=lambda i: abs(allowed[i][0] - cur_w) + abs(allowed[i][1] - cur_h))
        self.combo_res.setCurrentIndex(target_idx)
        self.combo_res.blockSignals(False)

        if self._min_size is not None or self._max_size is not None:
            lo = self._min_size if self._min_size is not None else min(min(w, h) for w, h in allowed)
            hi = self._max_size if self._max_size is not None else max(max(w, h) for w, h in allowed)
            self.combo_res.setToolTip(
                f"Resolution is limited to {lo}–{hi}px for Built-in CPU — load a local video model for higher resolutions."
            )
        else:
            self.combo_res.setToolTip(self._RES_TOOLTIP_DEFAULT)

    def _set_video_capabilities(
        self,
        *,
        is_video: bool,
        supports_image: bool,
        supports_video_export: bool | None = None,
    ) -> None:
        self._is_video = bool(is_video)
        self._supports_video_export = bool(
            self._is_video and (self._is_video if supports_video_export is None else supports_video_export)
        )
        self.spin_frames.setEnabled(is_video)
        self.spin_frames.setToolTip(self._FRAMES_TOOLTIP_ENABLED if is_video else self._FRAMES_TOOLTIP_DISABLED)
        if not is_video:
            self.spin_frames.blockSignals(True)
            self.spin_frames.setValue(1)
            self.spin_frames.blockSignals(False)
        self.spin_fps.setEnabled(is_video)
        self.spin_fps.setToolTip(self._FPS_TOOLTIP_ENABLED if is_video else self._FPS_TOOLTIP_DISABLED)
        self._image_input.set_supports_image(supports_image)
        self._sync_video_export_buttons()

    def _sync_hosted_capability_state(self) -> None:
        mid = self.selected_model_id()
        blocked = self._is_hosted and (not mid or is_hosted_model_id(mid))
        if self._busy:
            self.btn_gen.setEnabled(True)
            self.btn_gen.setToolTip("Stop current video generation")
            self.btn_next.setEnabled(False)
            self.btn_next.setToolTip("")
            return
        self.btn_gen.setEnabled(not blocked)
        self.btn_next.setEnabled(not blocked)
        tip = self._HOSTED_VIDEO_TOOLTIP if blocked else ""
        self.btn_gen.setToolTip(tip)
        self.btn_next.setToolTip(tip)

    def _apply_device_defaults(self, status: dict[str, Any], *, force_gpu_restore: bool = False) -> None:
        """Apply CPU video defaults when entering CPU mode or restore GPU defaults on GPU mode."""
        is_cpu_default = bool(
            status.get(
                "cpu_decode_default",
                str(status.get("device") or "").strip().lower() == "cpu" and not is_hosted_status(status),
            )
        )
        was_cpu_default = self._cpu_decode_default
        self._cpu_decode_default = is_cpu_default

        if not is_cpu_default and not was_cpu_default and not force_gpu_restore and self.combo_decoder.currentData() != PreviewDecoder.CPU:
            return

        mid = str(status.get("model_id") or self.selected_model_id() or "")
        saved = self._settings_store.get_model_settings(mid) if mid else {}
        caps = status.get("capabilities") or {}
        is_builtin = bool(caps.get("is_builtin")) or is_builtin_model_id(mid)

        target_dec = PreviewDecoder.CPU if is_cpu_default else PreviewDecoder.LATENT_RGB
        target_res = ((512, 320) if is_builtin else (384, 256)) if is_cpu_default else (832, 480)
        target_frames = (16 if is_builtin else 5) if is_cpu_default else 25
        target_steps = 8 if is_cpu_default else 24

        if "decoder" not in saved:
            idx = self.combo_decoder.findData(target_dec)
            if idx >= 0:
                self.combo_decoder.blockSignals(True)
                self.combo_decoder.setCurrentIndex(idx)
                self.combo_decoder.blockSignals(False)

        if "width" not in saved and "height" not in saved:
            for i in range(self.combo_res.count()):
                if self.combo_res.itemData(i) == target_res:
                    self.combo_res.blockSignals(True)
                    self.combo_res.setCurrentIndex(i)
                    self.combo_res.blockSignals(False)
                    break

        if "num_frames" not in saved:
            self.spin_frames.blockSignals(True)
            self.spin_frames.setValue(target_frames)
            self.spin_frames.blockSignals(False)

        if "steps" not in saved:
            self.spin_steps.blockSignals(True)
            self.spin_steps.setValue(target_steps)
            self.spin_steps.blockSignals(False)

    def on_model_loaded(self, status: dict[str, Any]) -> None:
        """Gate unsupported video controls, hosted capability state, and CPU or GPU defaults."""
        model_id = str(status.get("model_id") or "")
        if model_id != self._last_loaded_model_id:
            self._last_loaded_model_id = model_id
            self._last_probe_report = None
        caps = status.get("capabilities") or {}
        is_builtin = bool(caps.get("is_builtin")) or is_builtin_model_id(str(status.get("model_id") or ""))
        is_video = bool(caps.get("is_video", True)) or is_builtin
        supports_image = bool(caps.get("supports_image", True)) or is_builtin
        supports_video_export = bool(caps.get("supports_video_export", is_video)) and is_video
        min_size = caps.get("min_size")
        max_size = caps.get("max_size")
        self._set_video_capabilities(
            is_video=is_video,
            supports_image=supports_image,
            supports_video_export=supports_video_export,
        )
        self._apply_size_bounds(min_size, max_size)
        self._is_hosted = is_hosted_status(status)
        self._sync_hosted_capability_state()
        self.insights_drawer.set_model_capabilities(status, pipe=getattr(self.engine, "pipe", None))
        self._apply_device_defaults(status, force_gpu_restore=False)

    def on_model_unloaded(self, status: dict[str, Any] | None = None) -> None:
        """Reset video and hosted capability locks back to idle defaults."""
        self._last_loaded_model_id = ""
        self._last_probe_report = None
        self._active_motion_preset = None
        self._is_hosted = False
        self._set_video_capabilities(is_video=True, supports_image=True)
        self._sync_hosted_capability_state()

    def on_device_changed(self, status: dict[str, Any]) -> None:
        """Sync CPU or GPU video defaults immediately when switching execution device."""
        self._apply_device_defaults(status, force_gpu_restore=True)

    def set_local_assets(self, local_assets: dict[str, Any]) -> None:
        was_loaded = self._assets_loaded
        prev_mid = self.selected_model_id()
        prev_te = self.combo_te.currentData()
        prev_vae = self.combo_vae.currentData()
        self._local_assets = local_assets
        self._assets_loaded = True
        if not was_loaded and is_builtin_model_id(prev_mid) and (local_assets.get("models") or []):
            prev_mid = ""

        self.combo_te.blockSignals(True)
        self.combo_te.clear()
        self.combo_te.addItem("Auto (match video model)", None)
        for enc in self._local_assets.get("text_encoders") or []:
            self.combo_te.addItem(enc["name"], enc["path"])
        if prev_te is not None:
            idx = self.combo_te.findData(prev_te)
            if idx >= 0:
                self.combo_te.setCurrentIndex(idx)
        self.combo_te.blockSignals(False)

        self.combo_vae.blockSignals(True)
        self.combo_vae.clear()
        self.combo_vae.addItem("Auto (match video model)", None)
        for v in self._local_assets.get("vaes") or []:
            self.combo_vae.addItem(v["name"], v["path"])
        if prev_vae is not None:
            idx = self.combo_vae.findData(prev_vae)
            if idx >= 0:
                self.combo_vae.setCurrentIndex(idx)
        self.combo_vae.blockSignals(False)

        self._populate_models(preserve_selection=prev_mid)

    def _populate_models(self, preserve_selection: str = "") -> None:
        prev_id = preserve_selection or self.selected_model_id()
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        self._preset_by_id.clear()
        all_m = list(self._local_assets.get("models") or [])
        discovered_ids = {m["id"] for m in all_m}
        manual_extra = [m for mid, m in self._manual_models.items() if mid not in discovered_ids]
        vid_models = [m for m in all_m if is_video_model_meta(m)]
        native_vid = [m for m in vid_models if m.get("native_supported")]
        other_vid = [m for m in vid_models if not m.get("native_supported")]
        other_models = [m for m in all_m if not is_video_model_meta(m)]

        # Order: manually browsed + native video models -> Built-in CPU (offline video) -> other local video -> other image models
        for m in manual_extra + native_vid:
            self.combo_model.addItem(m["name"], m["id"])
            self._preset_by_id[m["id"]] = m
        if self._assets_loaded or self.chk_online_presets.isChecked():
            if self.combo_model.count() > 0:
                self.combo_model.insertSeparator(self.combo_model.count())
            for bpreset in BUILTIN_MODEL_PRESETS:
                self._preset_by_id[bpreset["id"]] = bpreset
                self.combo_model.addItem(bpreset["name"], bpreset["id"])
        if other_vid:
            if self.combo_model.count() > 0:
                self.combo_model.insertSeparator(self.combo_model.count())
            for m in other_vid:
                self.combo_model.addItem(m["name"], m["id"])
                self._preset_by_id[m["id"]] = m
        if other_models:
            if self.combo_model.count() > 0:
                self.combo_model.insertSeparator(self.combo_model.count())
            for m in other_models:
                self.combo_model.addItem(f"[Other] {m['name']}", m["id"])
                self._preset_by_id[m["id"]] = m
        if self.chk_online_presets.isChecked():
            if self.combo_model.count() > 0:
                self.combo_model.insertSeparator(self.combo_model.count())
            hf_vid = [p for p in CATALOG_MODEL_PRESETS if is_video_model_meta(p)]
            hf_other = [p for p in CATALOG_MODEL_PRESETS if not is_video_model_meta(p)]
            for preset in hf_vid + hf_other:
                self._preset_by_id[preset["id"]] = preset
                self.combo_model.addItem(f"[HF] {preset['name']}", preset["id"])
            self.combo_model.addItem("Custom HuggingFace Repo ID...", "__custom__")

        restored = False
        if prev_id:
            idx = self.combo_model.findData(prev_id)
            if idx >= 0:
                self.combo_model.setCurrentIndex(idx)
                restored = True
        self.combo_model.blockSignals(False)
        if not restored:
            self._on_model_changed()

    def _on_online_presets_toggled(self, checked: bool) -> None:
        if not checked:
            self.edit_custom_model.setVisible(False)
        self._populate_models()

    def selected_model_id(self) -> str:
        data = str(self.combo_model.currentData() or "")
        if data == "__custom__":
            return self.edit_custom_model.text().strip()
        return data

    def select_model_by_id(self, model_id: str) -> bool:
        idx = self.combo_model.findData(model_id)
        if idx >= 0:
            self.combo_model.setCurrentIndex(idx)
            return True
        return False

    def allow_online_download(self) -> bool:
        if not self.chk_online_presets.isChecked():
            return False
        data = str(self.combo_model.currentData() or "")
        if data == "__custom__":
            return True
        return any(p["id"] == data for p in CATALOG_MODEL_PRESETS)

    def set_prompt(self, text: str) -> None:
        self._active_motion_preset = None
        self.edit_prompt.setText(text)
        self.edit_prompt.setFocus()

    def append_prompt(self, suffix: str) -> None:
        cur = self.edit_prompt.text().strip()
        self.edit_prompt.setText(f"{cur}, {suffix}" if cur else suffix)

    def set_negative_prompt(self, text: str) -> None:
        self.edit_neg.setText(text)
        self._last_auto_neg = text

    def get_current_frame_pil(self) -> Image.Image | None:
        if not self._history or not (0 <= self._step_idx < len(self._history)):
            return None
        rec = self._history[self._step_idx]
        vids = rec.get("pil_videos") or []
        if vids and vids[0]:
            frames = vids[0]
            fi = max(0, min(self._vid_frame_idx, len(frames) - 1))
            return frames[fi]
        imgs = rec.get("pil_images") or []
        if imgs:
            return imgs[0]
        return None

    def _current_frame_label(self) -> str:
        if 0 <= self._step_idx < len(self._history):
            vids = self._history[self._step_idx].get("pil_videos") or []
            if vids and vids[0]:
                fi = max(0, min(self._vid_frame_idx, len(vids[0]) - 1))
                return f"Video Frame {fi + 1}"
        return "Video Frame 1"

    def _video_seed(self) -> int | None:
        if self._active_seeds and int(self._active_seeds[0]) >= 0:
            return int(self._active_seeds[0])
        sv = int(self.spin_seed.value())
        return sv if sv >= 0 else None

    def _build_frame_export_metadata(self, im: Image.Image, frame_num: int) -> dict[str, Any]:
        model_id = self.selected_model_id() or str(getattr(self.engine, "model_id", "") or "")
        preset = self._preset_by_id.get(model_id) or {}
        w, h = im.size
        meta: dict[str, Any] = {
            "prompt": self.edit_prompt.text().strip(),
            "negative_prompt": self.edit_neg.text().strip(),
            "seed": self._video_seed(),
            "steps": int(self.spin_steps.value()),
            "guidance_scale": float(self.spin_cfg.value()),
            "scheduler": str(preset.get("default_scheduler") or "euler"),
            "width": int(w),
            "height": int(h),
            "model_id": model_id,
            "frame_index": int(frame_num),
            "num_frames": int(self.spin_frames.value()),
            "fps": int(self.spin_fps.value()),
        }
        return meta

    def save_frame_png(self) -> None:
        im = self.get_current_frame_pil()
        if im is None:
            return
        frame_num = 1
        if 0 <= self._step_idx < len(self._history):
            vids = self._history[self._step_idx].get("pil_videos") or []
            if vids and vids[0]:
                frame_num = max(0, min(self._vid_frame_idx, len(vids[0]) - 1)) + 1
        meta = self._build_frame_export_metadata(im, frame_num)
        slug_src = meta["prompt"] or Path(meta["model_id"]).stem or "magic_mirror"
        spec_kwargs: dict[str, Any] = {
            "slug_source": slug_src,
            "ext": "png",
            "suffix": f"frame{frame_num}",
            "fallback": "magic_mirror",
        }
        if meta.get("seed") is not None:
            spec_kwargs["seed"] = meta["seed"]
        default_path = build_export_path(CATEGORY_VIDEOS, ExportNameSpec(**spec_kwargs))
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Video Frame", default_path, "PNG Image (*.png)"
        )
        if not path:
            return

        def _on_saved(dest: Path) -> None:
            set_export_dir(CATEGORY_VIDEOS, dest)
            self.toast_requested.emit(f"Saved {dest.name}")

        submit_save_image(
            im,
            path,
            metadata=meta,
            owner=self,
            key="save_frame_png",
            save_fn=safe_save_image,
            on_success=_on_saved,
            on_error=lambda info: self.recovery_requested.emit(info, self.save_frame_png),
        )

    def _on_tile_context_action(self, _idx: int, action: str) -> None:
        im = self.get_current_frame_pil()
        if im is None:
            return
        label = self._current_frame_label()
        if action == TILE_ACTION_SAVE:
            self.save_frame_png()
        elif action == TILE_ACTION_COPY:
            QApplication.clipboard().setPixmap(pil_to_qpixmap(im))
            self.toast_requested.emit("Copied video frame to clipboard")
        elif action == TILE_ACTION_INPUT:
            self.send_frame_to_image_requested.emit(im.copy(), label)
        elif action == TILE_ACTION_SEND_VIDEO:
            self.set_start_frame(im, label)
            self.toast_requested.emit(f"Using {label} as Video Start Frame (I2V)")
        elif action == TILE_ACTION_COMPARE:
            self.compare_prompt_requested.emit(self.edit_prompt.text().strip())

    def set_start_frame(self, pil_img: Image.Image, label: str = "Image Tab frame") -> None:
        stored = self._image_input.set_image(pil_img)
        pix = pil_to_qpixmap(stored).scaled(
            44, 28, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.lbl_i2v_thumb.setText("")
        self.lbl_i2v_thumb.setPixmap(pix)
        self.lbl_i2v_info.setText(f"Start Frame (I2V): {label}")
        self.btn_clear_i2v.setVisible(True)

    def on_busy_changed(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self.btn_gen.setText("Stop")
            self.btn_gen.setObjectName("StopBtn")
        else:
            self.btn_gen.setText("Generate Video")
            self.btn_gen.setObjectName("PrimaryBtn")
        self.btn_gen.style().unpolish(self.btn_gen)
        self.btn_gen.style().polish(self.btn_gen)
        for b in (self.btn_load, self.btn_browse):
            b.setEnabled(not busy)
        self._image_input.set_busy(busy)
        self._sync_video_export_buttons()
        self._sync_hosted_capability_state()
        self.insights_drawer.set_busy(busy)

    def on_deactivated(self) -> None:
        super().on_deactivated()
        if self._vid_playing:
            self._resume_vid_on_activate = True
            self._vid_timer.stop()

    def on_activated(self) -> None:
        super().on_activated()
        if self._resume_vid_on_activate:
            self._resume_vid_on_activate = False
            if self._vid_playing and self._history:
                self._start_vid_play()

    def handle_stream_event(self, ev: dict[str, Any]) -> None:
        t = ev.get("type")
        if t == StreamEventType.RUN_START:
            self._stop_replay()
            self._stop_vid()
            self._frame_pixmap_cache.clear()
            self._max_frame_pixmap_cache = 96
            self.tile.clear_scale_cache()
            self.tile.set_scale_cache_capacity(self._max_frame_pixmap_cache)
            self._active_run_id = ev["run_id"]
            self._active_seeds = [int(s) for s in (ev.get("seeds") or [])]
            self._history = []
            self._step_idx = -1
        elif t == StreamEventType.STEP:
            self._history.append(ev)
            self.slider_step.blockSignals(True)
            self.slider_step.setRange(0, len(self._history) - 1)
            self.slider_step.setValue(len(self._history) - 1)
            self.slider_step.blockSignals(False)
            self._render_step(len(self._history) - 1)
            if not self._vid_playing and ev.get("pil_videos") and ev["pil_videos"][0] and len(ev["pil_videos"][0]) > 1:
                self._start_vid_play()
        elif t == StreamEventType.RUN_COMPLETE:
            if self._history:
                vids = self._history[-1].get("pil_videos") or []
                if vids and len(vids[0]) > 1:
                    self._start_vid_play()

    def stop_timers(self) -> None:
        self._stop_vid()
        self._stop_replay()

    def on_shutdown(self) -> None:
        self.stop_timers()
        if hasattr(self, "insights_drawer"):
            self.insights_drawer.on_shutdown()
        super().on_shutdown()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _on_model_changed(self) -> None:
        is_custom = str(self.combo_model.currentData() or "") == "__custom__"
        self.edit_custom_model.setVisible(is_custom and self.chk_online_presets.isChecked())
        mid = self.selected_model_id()
        preset = self._preset_by_id.get(mid) or {}
        family = str(preset.get("family", ModelFamily.WAN))
        fam_presets = get_family_presets(family)
        if preset:
            is_builtin_preset = bool(preset.get("is_builtin")) or is_builtin_model_id(mid)
            if is_builtin_preset:
                self.spin_frames.blockSignals(True)
                self.spin_frames.setValue(1)
                self.spin_frames.blockSignals(False)
            elif self.spin_frames.isEnabled():
                self.spin_frames.setValue(int(preset.get("default_frames") or 25))
            if self.spin_fps.isEnabled():
                self.spin_fps.setValue(int(preset.get("default_fps") or 24))
            self.spin_steps.setValue(int(preset.get("default_steps", 24)))
            self.spin_cfg.setValue(float(preset.get("default_cfg", 5.0)))
            dw = int(preset.get("default_width", 832))
            dh = int(preset.get("default_height", 480))
            for i in range(self.combo_res.count()):
                if self.combo_res.itemData(i) == (dw, dh):
                    self.combo_res.setCurrentIndex(i)
                    break
            if self._cpu_decode_default:
                self._apply_device_defaults({"cpu_decode_default": True, "model_id": mid})

        # Refresh negative preset dropdown for this model family
        self.combo_neg_preset.blockSignals(True)
        self.combo_neg_preset.clear()
        self.combo_neg_preset.addItem("Negative Presets…", None)
        for label, neg_txt in fam_presets.get("negative_presets") or []:
            self.combo_neg_preset.addItem(label, neg_txt)
        self.combo_neg_preset.blockSignals(False)

        # Auto-seed recommended negative prompt if blank or previously auto-populated
        cur_neg = self.edit_neg.text().strip()
        rec_neg = str(preset.get("default_negative_prompt") or fam_presets.get("default_negative") or "")
        if rec_neg and (not cur_neg or cur_neg == self._last_auto_neg):
            self.edit_neg.setText(rec_neg)
            self._last_auto_neg = rec_neg
        self._sync_hosted_capability_state()

    def _on_neg_preset_selected(self, idx: int) -> None:
        txt = self.combo_neg_preset.itemData(idx)
        if txt:
            self.edit_neg.setText(str(txt))
            self._last_auto_neg = str(txt)
            self.toast_requested.emit(f"Applied negative preset: {self.combo_neg_preset.currentText()}")

    def auto_weight_prompt_enabled(self) -> bool:
        return bool(self.chk_auto_weight_prompt.isChecked())

    def _can_probe_loaded_model(self) -> bool:
        return bool(
            getattr(self.engine, "pipe", None) is not None
            and getattr(self.insights_drawer, "_supports_weight_inspection", False)
            and not self._busy
        )

    def _apply_weight_prompt_from_report(self, report: Any, *, force: bool = False) -> bool:
        best_prompt = extract_best_positive_prompt(report)
        if not best_prompt:
            return False
        cur = self.edit_prompt.text().strip()
        if not force and cur and cur != self._last_auto_prompt:
            return False
        target = best_prompt
        if self._active_motion_preset is not None:
            target = compose_motion_preset_prompt(self._active_motion_preset, report, use_weight_prompt=True)
        self.edit_prompt.setText(target)
        self._last_auto_prompt = target
        return True

    def _pull_best_weight_prompt(self) -> None:
        if self._last_probe_report is not None:
            if self._apply_weight_prompt_from_report(self._last_probe_report, force=True):
                self.toast_requested.emit("Pulled best positive prompt from model weights")
            else:
                self.toast_requested.emit("No positive prompt phrases found in probe report")
            return
        if self._can_probe_loaded_model():
            self._last_auto_prompt = self.edit_prompt.text().strip()
            self.probe_model_requested.emit()
            self.toast_requested.emit("Probing model weights for best positive prompt…")
        else:
            self.toast_requested.emit("Load a local video model first to pull the best prompt from its weights")

    def _on_auto_weight_prompt_toggled(self, checked: bool) -> None:
        if not checked:
            return
        if self._last_probe_report is not None:
            if self._apply_weight_prompt_from_report(self._last_probe_report, force=False):
                self.toast_requested.emit("Auto-pulled best positive prompt from model weights")
        elif self._can_probe_loaded_model():
            self.auto_probe_model_requested.emit()

    def _show_motion_presets_menu(self) -> None:
        mid = self.selected_model_id()
        family = str((self._preset_by_id.get(mid) or {}).get("family", ModelFamily.WAN))
        fam_presets = get_family_presets(family)
        m_list = fam_presets.get("motion_presets") or get_family_presets(ModelFamily.WAN)["motion_presets"]
        menu = QMenu(self)
        menu.addAction("⚡ Pull Best Prompt from Model Weights", self._pull_best_weight_prompt)
        groups = {"Human Motion": [], "Idle & Camera": []}
        for label, cfg in m_list:
            group = "Human Motion" if cfg.get("group") == "Human Motion" else "Idle & Camera"
            groups[group].append((label, cfg))
        for group, items in groups.items():
            if not items:
                continue
            menu.addSection(group)
            for label, cfg in items:
                act = menu.addAction(label)
                act.triggered.connect(lambda _c=False, name=label, c=cfg: self._apply_motion_preset(name, c))
        menu.exec(self.btn_motion_presets.mapToGlobal(self.btn_motion_presets.rect().bottomLeft()))

    def _apply_motion_preset(self, name: str, cfg: dict[str, Any]) -> None:
        self._active_motion_preset = dict(cfg)
        if cfg.get("negative"):
            self.edit_neg.setText(str(cfg["negative"]))
            self._last_auto_neg = str(cfg["negative"])
        if "frames" in cfg and self.spin_frames.isEnabled():
            self.spin_frames.setValue(int(cfg["frames"]))
        if "fps" in cfg and self.spin_fps.isEnabled():
            self.spin_fps.setValue(int(cfg["fps"]))
        if "steps" in cfg:
            self.spin_steps.setValue(int(cfg["steps"]))
        if "cfg" in cfg:
            self.spin_cfg.setValue(float(cfg["cfg"]))
        short_name = name.split("(")[0].strip()
        auto = self.auto_weight_prompt_enabled()
        prompt_txt = (
            compose_motion_preset_prompt(cfg, self._last_probe_report, use_weight_prompt=True)
            if auto else str(cfg.get("prompt") or "")
        )
        if prompt_txt:
            self.edit_prompt.setText(prompt_txt)
            self._last_auto_prompt = prompt_txt
        if auto and extract_best_positive_prompt(self._last_probe_report):
            self.toast_requested.emit(f"Motion preset: {short_name} (+ model weight prompt)")
        elif auto and self._can_probe_loaded_model():
            self.auto_probe_model_requested.emit()
            self.toast_requested.emit(f"Motion preset: {short_name} — probing model weights…")
        else:
            self.toast_requested.emit(f"Motion preset: {short_name}")

    def _on_browse_model(self) -> None:
        models_dir = Path.home() / "models"
        start_dir = str(models_dir) if models_dir.is_dir() else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "Choose Video Model", start_dir, "Models (*.safetensors *.gguf *.ckpt)")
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
        self.btn_browse.setEnabled(False)

        def _apply_model(meta: dict[str, Any]) -> None:
            self._manual_models[meta["id"]] = meta
            self._preset_by_id[meta["id"]] = meta
            existing = self.combo_model.findData(meta["id"])
            if existing >= 0:
                self.combo_model.setCurrentIndex(existing)
            else:
                self.combo_model.insertItem(0, meta["name"], meta["id"])
                self.combo_model.setCurrentIndex(0)

        submit_classify_local_model(
            path,
            text_encoder_files=te_files,
            vae_files=vae_files,
            owner=self,
            key="browse_model",
            classify_fn=classify_local_model,
            on_success=_apply_model,
            on_error=lambda info: self.recovery_requested.emit(info, self._on_browse_model),
            on_finally=lambda: self.btn_browse.setEnabled(not self._busy),
        )

    def _on_load_clicked(self) -> None:
        if self._busy:
            return
        mid = self.selected_model_id()
        if mid:
            self.load_model_requested.emit(
                mid, "auto", self.combo_te.currentData(), self.combo_vae.currentData(), self.allow_online_download()
            )

    def trigger_primary_action(self) -> bool:
        self._on_generate_clicked()
        return True

    def trigger_next_seed(self) -> bool:
        self._on_next_seed()
        return True

    def trigger_save(self) -> bool:
        self._export_video("mp4")
        return True

    def prompt_redaction_texts(self) -> list[str]:
        texts: list[str] = []
        for widget in (getattr(self, "edit_prompt", None), getattr(self, "edit_neg", None)):
            if widget is not None and hasattr(widget, "text"):
                txt = str(widget.text() or "").strip()
                if len(txt) >= 3:
                    texts.append(txt)
        return texts

    def _on_generate_clicked(self) -> None:
        if self._busy:
            self.cancel_requested.emit()
            return
        if not self.edit_prompt.text().strip() and self._image_input.payload_image() is None:
            self.edit_prompt.setFocus()
            return
        w, h = self.combo_res.currentData() or (832, 480)
        mid = self.selected_model_id()
        preset = self._preset_by_id.get(mid) or {}
        kw = {
            "run_id": uuid.uuid4().hex[:10],
            "prompt": self.edit_prompt.text().strip(),
            "negative_prompt": self.edit_neg.text().strip(),
            "grid": 1,
            "steps": int(self.spin_steps.value()),
            "guidance_scale": float(self.spin_cfg.value()),
            "width": int(w),
            "height": int(h),
            "num_frames": int(self.spin_frames.value()),
            "fps": int(self.spin_fps.value()),
            "is_video": True,
            "seed": int(self.spin_seed.value()),
            "preview_decoder": str(self.combo_decoder.currentData() or PreviewDecoder.LATENT_RGB),
            "preview_stage": "x0",
            "scheduler": str(preset.get("default_scheduler") or "euler"),
            "model_id": mid,
            "text_encoder_path": self.combo_te.currentData(),
            "vae_path": self.combo_vae.currentData(),
            "input_image_pil": self._image_input.payload_image(),
            "capture_spatial_attn": False,
            "half_step_cfg": bool(self.chk_half_step.isChecked()),
            "teacache": False,
            "liteca_mode": "off",
            "crisp_stages": True,
            "allow_online": self.allow_online_download(),
        }
        self.generate_requested.emit(kw)

    def _on_seed_spin_changed(self, value: int) -> None:
        locked = int(value) >= 0
        self.btn_lock_seed.blockSignals(True)
        self.btn_lock_seed.setChecked(locked)
        self.btn_lock_seed.setText("🔒 Seed" if locked else "🔓 Seed")
        self.btn_lock_seed.blockSignals(False)

    def _on_lock_seed_toggled(self, checked: bool) -> None:
        if checked:
            sv = int(self.spin_seed.value())
            if sv < 0:
                sv = self._active_seeds[0] if self._active_seeds else random.SystemRandom().randint(0, 2**31 - 1)
                self.spin_seed.blockSignals(True)
                self.spin_seed.setValue(sv)
                self.spin_seed.blockSignals(False)
            self.btn_lock_seed.setText("🔒 Seed")
            self.toast_requested.emit(f"Locked video seed {sv}")
        else:
            self.spin_seed.blockSignals(True)
            self.spin_seed.setValue(-1)
            self.spin_seed.blockSignals(False)
            self.btn_lock_seed.setText("🔓 Seed")

    def _on_next_seed(self) -> None:
        if self._busy:
            return
        if self.btn_lock_seed.isChecked():
            self.btn_lock_seed.blockSignals(True)
            self.btn_lock_seed.setChecked(False)
            self.btn_lock_seed.setText("🔓 Seed")
            self.btn_lock_seed.blockSignals(False)
        self.spin_seed.setValue(-1)
        self._on_generate_clicked()

    def _on_pick_start_frame(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Pick Video Start Frame", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if not path:
            return
        file_name = Path(path).name
        self._image_input.load_file(
            path,
            convert_rgb=True,
            open_fn=safe_open_image,
            on_success=lambda img, name=file_name: self.set_start_frame(img, name),
            on_error=lambda info: self.recovery_requested.emit(info, self._on_pick_start_frame),
        )

    def _on_clear_start_frame(self) -> None:
        self._image_input.clear()
        self.lbl_i2v_thumb.setPixmap(pil_to_qpixmap(Image.new("RGB", (1, 1), (11, 14, 24))))
        self.lbl_i2v_thumb.setText("T2V")
        self.lbl_i2v_info.setText("Start Frame (I2V): None — pure Text-to-Video")
        self.btn_clear_i2v.setVisible(False)

    def _toggle_drawer(self, checked: bool) -> None:
        self.drawer.setVisible(checked)
        self.btn_more.setText("Video Settings ▴" if checked else "Video Settings ▾")

    def _toggle_insights_drawer(self, checked: bool) -> None:
        self.insights_drawer.setVisible(checked)
        if checked:
            total = max(900, self.workspace_splitter.width())
            self.workspace_splitter.setSizes([int(total * 0.65), int(total * 0.35)])

    def set_probe_report(self, report: Any) -> None:
        self._last_probe_report = report
        self.insights_drawer.set_probe_report(report)
        if self.auto_weight_prompt_enabled() and self._apply_weight_prompt_from_report(report, force=False):
            self.toast_requested.emit("Auto-pulled best positive prompt from model weights")

    def _on_apply_insight_negative(self, neg_text: str) -> None:
        self.set_negative_prompt(neg_text)
        self.toast_requested.emit("Applied recommended negative prompt")

    def _on_append_insight_prompt(self, text: str) -> None:
        self.append_prompt(text)
        self.toast_requested.emit("Appended insight tags to prompt")

    def _ensure_frame_cache_capacity(self, num_frames: int) -> None:
        cap = max(96, int(num_frames))
        if self._max_frame_pixmap_cache < cap:
            self._max_frame_pixmap_cache = cap
        self.tile.set_scale_cache_capacity(self._max_frame_pixmap_cache)

    def _render_video_frame(self, idx: int, rec: dict[str, Any], frames: list[Image.Image]) -> None:
        n_f = len(frames)
        if n_f <= 0:
            return
        self._ensure_frame_cache_capacity(n_f)
        fi = max(0, min(self._vid_frame_idx, n_f - 1))
        caption = f"Frame {fi + 1}/{n_f}"
        self.lbl_vid.setText(caption)
        key = (idx, fi)
        pix = self._frame_pixmap_cache.get(key)
        if pix is None:
            pix = pil_to_qpixmap(frames[fi])
            self._cache_frame_pixmap(key, pix, min_capacity=n_f)
        else:
            self._frame_pixmap_cache.move_to_end(key)
        is_live = str(rec.get("stage", "")) not in ("final",)
        self.tile.set_pixmap(pix, caption, fast_scale=is_live, morph=False)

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
        prog = (float(step) / float(tot)) if (is_live and tot > 0) else 0.0
        ms_txt = f" · {step_ms} ms" if step_ms > 0 else ""
        self.lbl_step.setText(f"Step {step}/{tot}{ms_txt}")

        vids = rec.get("pil_videos") or []
        if vids and vids[0]:
            frames = vids[0]
            n_f = len(frames)
            self.slider_vid.blockSignals(True)
            self.slider_vid.setRange(0, max(0, n_f - 1))
            self.slider_vid.blockSignals(False)
            self.tile.set_progress(prog)
            self._render_video_frame(idx, rec, frames)
        else:
            imgs = rec.get("pil_images") or []
            if imgs:
                key = (idx, 0)
                pix = self._frame_pixmap_cache.get(key)
                if pix is None:
                    pix = pil_to_qpixmap(imgs[0])
                    self._cache_frame_pixmap(key, pix)
                else:
                    self._frame_pixmap_cache.move_to_end(key)
                self.tile.set_progress(prog)
                self.tile.set_pixmap(pix, "", fast_scale=is_live, morph=False)

    def _cache_frame_pixmap(self, key: tuple[int, int], pix: QPixmap, *, min_capacity: int = 96) -> None:
        cap = max(96, int(min_capacity))
        if self._max_frame_pixmap_cache < cap:
            self._max_frame_pixmap_cache = cap
        self._frame_pixmap_cache[key] = pix
        self._frame_pixmap_cache.move_to_end(key)
        while len(self._frame_pixmap_cache) > self._max_frame_pixmap_cache:
            self._frame_pixmap_cache.popitem(last=False)

    def _toggle_vid_play(self) -> None:
        if self._vid_playing:
            self._stop_vid()
        else:
            self._start_vid_play()

    def _start_vid_play(self) -> None:
        if not (0 <= self._step_idx < len(self._history)):
            return
        vids = self._history[self._step_idx].get("pil_videos") or []
        if not vids or not vids[0]:
            return
        self._vid_playing = True
        self.btn_vid_play.setText("⏸ Pause")
        if not self._tab_active:
            self._resume_vid_on_activate = True
            self._vid_timer.stop()
            return
        self._vid_timer.start(max(20, int(1000 / max(1, int(self.spin_fps.value())))))

    def _stop_vid(self) -> None:
        self._vid_playing = False
        self._resume_vid_on_activate = False
        self._vid_timer.stop()
        self.btn_vid_play.setText("▶ Play Clip")

    def _on_fps_changed(self, fps: int) -> None:
        if self._vid_playing and self._vid_timer.isActive():
            self._vid_timer.setInterval(max(20, int(1000 / max(1, int(fps)))))

    def _on_vid_scrub(self, fi: int) -> None:
        self._stop_vid()
        self._vid_frame_idx = fi
        if self._step_idx < 0 or self._step_idx >= len(self._history):
            return
        rec = self._history[self._step_idx]
        vids = rec.get("pil_videos") or []
        if not vids or not vids[0]:
            return
        self._render_video_frame(self._step_idx, rec, vids[0])

    def _on_vid_tick(self) -> None:
        if self._step_idx < 0 or self._step_idx >= len(self._history):
            return
        rec = self._history[self._step_idx]
        vids = rec.get("pil_videos") or []
        if not vids or not vids[0]:
            return
        frames = vids[0]
        self._vid_frame_idx = (self._vid_frame_idx + 1) % len(frames)
        self.slider_vid.blockSignals(True)
        self.slider_vid.setValue(self._vid_frame_idx)
        self.slider_vid.blockSignals(False)
        self._render_video_frame(self._step_idx, rec, frames)

    def _on_step_scrub(self, idx: int) -> None:
        self._stop_replay()
        self._render_step(idx)

    def _toggle_replay(self) -> None:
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
        self.btn_replay.setText("▶ Replay Steps")

    def _on_replay_tick(self) -> None:
        nxt = self._step_idx + 1
        if nxt >= len(self._history):
            self._stop_replay()
            return
        self.slider_step.blockSignals(True)
        self.slider_step.setValue(nxt)
        self.slider_step.blockSignals(False)
        self._render_step(nxt)

    def _has_exportable_video(self) -> bool:
        if not (self._is_video and self._supports_video_export):
            return False
        if not self._active_run_id:
            return False
        if self._history:
            has_video_frames = any(
                bool((rec.get("pil_videos") or [None])[0])
                for rec in self._history
            )
            if not has_video_frames:
                return False
        cached = getattr(self.engine, "_last_run_videos", None)
        if isinstance(cached, dict) and not cached.get(self._active_run_id):
            return False
        return True

    def _export_video(self, fmt: str) -> None:
        if not (self._is_video and self._supports_video_export):
            self.toast_requested.emit(
                "Multi-frame video export requires a local video model — Built-in CPU renders single-frame previews only."
            )
            return
        if not self._active_run_id:
            self.toast_requested.emit("Generate a video clip first before exporting")
            return
        if not self._has_exportable_video():
            self.toast_requested.emit(
                "No multi-frame video clip is available to export — generate with a local video model or save the current frame as PNG."
            )
            return
        seed = int(self._active_seeds[0]) if self._active_seeds else (
            int(self.spin_seed.value()) if int(self.spin_seed.value()) >= 0 else None
        )
        slug_src = (
            self.edit_prompt.text().strip()
            or Path(self.selected_model_id() or str(getattr(self.engine, "model_id", "") or "")).stem
            or "magic_mirror"
        )
        default_path = build_export_path(
            CATEGORY_VIDEOS,
            ExportNameSpec(
                slug_source=slug_src,
                ext=fmt,
                seed=seed,
                fallback="magic_mirror",
            ),
        )
        path, _ = QFileDialog.getSaveFileName(
            self, f"Save {fmt.upper()}", default_path, f"{fmt.upper()} (*.{fmt})"
        )
        if path:
            set_export_dir(CATEGORY_VIDEOS, path)
            self.export_video_requested.emit(self._active_run_id, 0, path, int(self.spin_fps.value()))
