"""Image Generation Tab — Full-canvas live streaming image diffusion studio."""
from __future__ import annotations

from collections import OrderedDict
import random
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QIntValidator, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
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
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from backend_contracts import resolve_sculpt_capability
from domain_types import ModelFamily, PreviewDecoder, StreamEventType
from engine import CATALOG_MODEL_PRESETS
from hosted_backend import HOSTED_MODEL_PRESETS, get_hosted_preset, is_hosted_model_id, is_hosted_status
from native_runtime.backend import classify_local_model
from native_runtime.nano_flow import (
    BUILTIN_MODEL_PRESETS,
    NANOFLOW_MODEL_ID,
    get_builtin_preset,
    is_builtin_model_id,
)
from prompt_probe import get_family_presets

from .common import (
    TILE_ACTION_COMPARE,
    TILE_ACTION_COPY,
    TILE_ACTION_INPUT,
    TILE_ACTION_SAVE,
    TILE_ACTION_SEND_VIDEO,
    BaseWorkspaceTab,
    BatchSaveResult,
    PictureTile,
    WorkspaceTabId,
    blend_attention,
    is_video_model_meta,
    pil_to_qpixmap,
    safe_open_image,
    safe_save_image,
    submit_classify_local_model,
    submit_save_image,
    submit_save_images_batch,
)
from .export_service import (
    CATEGORY_IMAGES,
    ExportNameSpec,
    build_export_filename,
    build_export_path,
    get_export_dir,
    set_export_dir,
)
from .image_input_guard import ImageInputGuardController
from .model_insights import ModelInsightsDrawer
from .settings_store import AppSettingsStore, coerce_tab_settings_args
from .widgets import MaskCanvasWidget


class ImageGenTab(BaseWorkspaceTab):
    """Spacious dedicated Image Generation workspace (1x1..NxN grid, live streaming, attention glow, A/B compare)."""

    tab_id = WorkspaceTabId.IMAGE_GEN
    tab_title = "Image Generation"

    load_model_requested = Signal(str, str, object, object, bool)
    compress_cpu_requested = Signal(float)  # sparsity ratio (0.0 .. 0.65)
    generate_requested = Signal(object)
    compare_requested = Signal(object)
    cancel_requested = Signal()
    send_frame_to_video_requested = Signal(object, str)  # (PIL, label)
    probe_model_requested = Signal()
    get_models_requested = Signal()
    toast_requested = Signal(str)

    _SIZE_STEPS = (64, 96, 128, 192, 256, 512, 640, 768, 1024)
    _ALL_RESOLUTIONS: tuple[tuple[int, int], ...] = (
        (64, 64),
        (96, 96),
        (128, 128),
        (192, 192),
        (256, 256),
        (512, 512),
        (640, 384),
        (640, 640),
        (704, 480),
        (768, 768),
        (832, 480),
        (1024, 1024),
    )
    _MASK_TOOLTIP_ENABLED = "Toggle interactive inpainting mask painter"
    _MASK_TOOLTIP_DISABLED = "The active model does not support inpainting masks — download a local model via '⬇ Get Models'."
    _IMG2IMG_TOOLTIP_ENABLED = "Pick an input image for image-to-image generation"
    _IMG2IMG_TOOLTIP_DISABLED = "Input image (img2img) requires a local model — download one via '⬇ Get Models'."
    _STRENGTH_TOOLTIP_ENABLED = "Controls how strongly img2img and inpainting alter the input image"
    _STRENGTH_TOOLTIP_DISABLED = "Denoise strength requires a local model with img2img support — download one via '⬇ Get Models'."
    _COMPARE_TOOLTIP_ENABLED = "Side-by-side: Original vs Sculpted, same random seed (Ctrl+D)"
    _COMPARE_TOOLTIP_DISABLED = "A/B Compare requires a local model with Negative Sculpt support — download one via '⬇ Get Models'."
    _WORKFLOW_PRESETS: tuple[tuple[str, dict[str, Any]], ...] = (
        ("Draft  (8 steps · 512px · 1×1)", {"steps": 8, "cfg": 3.5, "width": 512, "height": 512, "grid": 1, "decoder": PreviewDecoder.LATENT_RGB}),
        ("Survey  (10 steps · 512px · 3×3)", {"steps": 10, "cfg": 4.0, "width": 512, "height": 512, "grid": 3, "decoder": PreviewDecoder.LATENT_RGB}),
        ("Balanced  (18 steps · 768px · 1×1)", {"steps": 18, "cfg": 4.5, "width": 768, "height": 768, "grid": 1, "decoder": PreviewDecoder.LATENT_RGB}),
        ("Detail  (32 steps · 1024px · 1×1)", {"steps": 32, "cfg": 5.5, "width": 1024, "height": 1024, "grid": 1, "decoder": PreviewDecoder.LATENT_RGB}),
        ("CPU Fast 256px  (6 steps · 256px · 1×1)", {"steps": 6, "cfg": 3.5, "width": 256, "height": 256, "grid": 1, "decoder": PreviewDecoder.TINY_CPU}),
        ("CPU Crisp 512px  (8 steps · 512px · 1×1)", {"steps": 8, "cfg": 4.0, "width": 512, "height": 512, "grid": 1, "decoder": PreviewDecoder.TINY_CPU}),
    )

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
        self._cpu_decode_default: bool = False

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
        self._step_pixmap_cache: OrderedDict[tuple[int, int, int, int | None], QPixmap] = OrderedDict()
        self._max_step_pixmap_cache = 256
        self._cache_generation = 0
        self._image_input = ImageInputGuardController(
            self,
            task_key="pick_input_image",
            enabled_tooltip=self._IMG2IMG_TOOLTIP_ENABLED,
            disabled_tooltip=self._IMG2IMG_TOOLTIP_DISABLED,
            supports_image=True,
            busy=False,
        )
        self._is_hosted: bool = False
        self._is_builtin: bool = False
        self._min_size: int | None = None
        self._max_size: int | None = None
        self._active_size_steps: list[int] = list(self._SIZE_STEPS)
        self._supports_mask: bool = True
        self._supports_strength: bool = True
        self._supports_compare: bool = True
        self._compare_disabled_reason: str = ""
        self._pending_live_regen = False
        self._no_local_banner_dismissed = False

        self._replay_timer = QTimer(self)
        self._replay_timer.setInterval(180)
        self._replay_timer.timeout.connect(self._on_replay_tick)

        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(450)
        self._live_timer.timeout.connect(self._trigger_live_regen)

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

        # 1) Prompt + Model + Live Sliders Bar
        pbar = QFrame()
        pbar.setObjectName("PromptBar")
        p_outer = QVBoxLayout(pbar)
        p_outer.setContentsMargins(10, 7, 10, 7)
        p_outer.setSpacing(6)

        # Row 0: Image Model Picker + Online Presets + Inpaint Mask + Model Insights
        mrow = QHBoxLayout()
        mrow.setSpacing(8)
        mlbl = QLabel("Image Model")
        mlbl.setObjectName("MutedText")
        self.combo_model = QComboBox()
        self.combo_model.setAccessibleName("Image model selector")
        self.combo_model.setMinimumWidth(240)
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
        mlbl.setBuddy(self.combo_model)

        self.edit_custom_model = QLineEdit()
        self.edit_custom_model.setAccessibleName("Custom image model repository ID")
        self.edit_custom_model.setPlaceholderText("owner/repo-id (e.g. black-forest-labs/FLUX.1-schnell)")
        self.edit_custom_model.setVisible(False)
        self.edit_custom_model.setMinimumWidth(200)

        self.chk_online_presets = QCheckBox("Online Presets")
        self.chk_online_presets.setAccessibleName("Enable online image model presets")
        self.chk_online_presets.setChecked(False)
        self.chk_online_presets.setToolTip(
            "Enable HuggingFace model presets and custom repo IDs (disabled by default to keep local-only privacy)"
        )
        self.chk_online_presets.toggled.connect(self._on_online_presets_toggled)

        self.btn_load = QPushButton("Load Model")
        self.btn_load.setObjectName("TealBtn")
        self.btn_load.setAccessibleName("Load selected image model")
        self.btn_load.clicked.connect(self._on_load_clicked)
        self.btn_browse = QPushButton("Browse…")
        self.btn_browse.setObjectName("GhostBtn")
        self.btn_browse.setAccessibleName("Browse local image model file")
        self.btn_browse.clicked.connect(self._on_browse_model)

        self.btn_inpaint_mask = QPushButton("Inpaint Mask")
        self.btn_inpaint_mask.setObjectName("ChipBtn")
        self.btn_inpaint_mask.setAccessibleName("Toggle inpaint mask painter")
        self.btn_inpaint_mask.setCheckable(True)
        self.btn_inpaint_mask.setToolTip(self._MASK_TOOLTIP_ENABLED)
        self.btn_inpaint_mask.toggled.connect(self._toggle_mask_panel)

        self.btn_more = QPushButton("More Settings ▾")
        self.btn_more.setObjectName("GhostBtn")
        self.btn_more.setAccessibleName("Toggle more image settings drawer")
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
        mrow.addWidget(self.btn_inpaint_mask)
        mrow.addWidget(self.btn_more)
        mrow.addWidget(self.btn_insights)
        p_outer.addLayout(mrow)

        # Row 1: Prompt + Grid + Generate + Live + Seed + Compare
        pl = QHBoxLayout()
        pl.setSpacing(8)
        self.edit_prompt = QLineEdit()
        self.edit_prompt.setAccessibleName("Image generation prompt")
        self.edit_prompt.setPlaceholderText("What do you want to see? (e.g. bioluminescent jellyfish, volcano, neon alley)")
        self.edit_prompt.returnPressed.connect(self._on_generate_clicked)
        self.edit_prompt.textEdited.connect(self._on_live_input_edited)

        grid_lbl = QLabel("Grid")
        grid_lbl.setObjectName("MutedText")
        self.spin_grid = QSpinBox()
        self.spin_grid.setAccessibleName("Image grid size")
        self.spin_grid.setRange(1, 8)
        self.spin_grid.setValue(1)
        self.spin_grid.setFixedWidth(54)
        self.spin_grid.valueChanged.connect(self._on_grid_changed)
        grid_lbl.setBuddy(self.spin_grid)
        self.lbl_grid_count = QLabel("1×1 = 1")
        self.lbl_grid_count.setObjectName("MutedText")
        self.lbl_grid_count.setFixedWidth(54)

        self.btn_gen = QPushButton("Generate")
        self.btn_gen.setObjectName("PrimaryBtn")
        self.btn_gen.setAccessibleName("Generate image")
        self.btn_gen.setMinimumWidth(98)
        self.btn_gen.clicked.connect(self._on_generate_clicked)

        self.btn_live_mode = QPushButton("⚡ Live")
        self.btn_live_mode.setObjectName("ChipBtn")
        self.btn_live_mode.setAccessibleName("Toggle live regeneration mode")
        self.btn_live_mode.setCheckable(True)
        self.btn_live_mode.toggled.connect(self._on_live_mode_toggled)

        self.btn_lock_seed = QPushButton("🔓 Seed")
        self.btn_lock_seed.setObjectName("ChipBtn")
        self.btn_lock_seed.setAccessibleName("Lock image seed")
        self.btn_lock_seed.setCheckable(True)
        self.btn_lock_seed.toggled.connect(self._on_lock_seed_toggled)

        self.btn_next_seeds = QPushButton("New Random ↻")
        self.btn_next_seeds.setAccessibleName("Generate with new random seeds")
        self.btn_next_seeds.clicked.connect(self._on_next_seeds)

        self.btn_compare = QPushButton("Compare A/B")
        self.btn_compare.setAccessibleName("Compare original and sculpted image A/B")
        self.btn_compare.setToolTip("Side-by-side: Original vs Sculpted, same random seed (Ctrl+D)")
        self.btn_compare.clicked.connect(self._on_compare_clicked)

        pl.addWidget(self.edit_prompt, 1)
        pl.addWidget(grid_lbl)
        pl.addWidget(self.spin_grid)
        pl.addWidget(self.lbl_grid_count)
        pl.addWidget(self.btn_gen)
        pl.addWidget(self.btn_live_mode)
        pl.addWidget(self.btn_lock_seed)
        pl.addWidget(self.btn_next_seeds)
        pl.addWidget(self.btn_compare)
        p_outer.addLayout(pl)

        # Row 2: Live Sliders
        sl_row = QHBoxLayout()
        sl_row.setSpacing(10)
        self.lbl_steps_val = QLabel("Steps: 24")
        self.lbl_steps_val.setObjectName("MutedText")
        self.lbl_steps_val.setFixedWidth(68)
        self.slider_steps = QSlider(Qt.Orientation.Horizontal)
        self.slider_steps.setAccessibleName("Image inference steps slider")
        self.slider_steps.setRange(1, 60)
        self.slider_steps.setValue(24)
        self.slider_steps.valueChanged.connect(self._on_steps_slider_changed)
        self.lbl_steps_val.setBuddy(self.slider_steps)

        self.lbl_cfg_val = QLabel("CFG: 4.5")
        self.lbl_cfg_val.setObjectName("MutedText")
        self.lbl_cfg_val.setFixedWidth(60)
        self.slider_cfg = QSlider(Qt.Orientation.Horizontal)
        self.slider_cfg.setAccessibleName("Image guidance scale CFG slider")
        self.slider_cfg.setRange(0, 30)
        self.slider_cfg.setValue(9)
        self.slider_cfg.valueChanged.connect(self._on_cfg_slider_changed)
        self.lbl_cfg_val.setBuddy(self.slider_cfg)

        self.lbl_size_val = QLabel("Size: 768")
        self.lbl_size_val.setObjectName("MutedText")
        self.lbl_size_val.setMinimumWidth(72)
        self._res_validator = QIntValidator(16, 4096, self)
        self.edit_width = QLineEdit("768")
        self.edit_width.setObjectName("ResInput")
        self.edit_width.setAccessibleName("Image width in pixels")
        self.edit_width.setValidator(self._res_validator)
        self.edit_width.setFixedWidth(54)
        self.edit_width.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.edit_width.setToolTip("Output image width in pixels (snapped to a multiple of 8)")
        self.edit_width.editingFinished.connect(self._on_res_text_edited)
        self.lbl_res_x = QLabel("×")
        self.lbl_res_x.setObjectName("MutedText")
        self.edit_height = QLineEdit("768")
        self.edit_height.setObjectName("ResInput")
        self.edit_height.setAccessibleName("Image height in pixels")
        self.edit_height.setValidator(self._res_validator)
        self.edit_height.setFixedWidth(54)
        self.edit_height.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.edit_height.setToolTip("Output image height in pixels (snapped to a multiple of 8)")
        self.edit_height.editingFinished.connect(self._on_res_text_edited)
        self.lbl_size_val.setBuddy(self.edit_width)

        self.combo_fast_dec = QComboBox()
        self.combo_fast_dec.setAccessibleName("Live preview decoder mode")
        self.combo_fast_dec.addItem("Fast RGB Stream", PreviewDecoder.LATENT_RGB)
        self.combo_fast_dec.addItem("CPU Decode", PreviewDecoder.TINY_CPU)
        self.combo_fast_dec.addItem("Crisp Preview (TAESD)", PreviewDecoder.TAESD)
        self.combo_fast_dec.addItem("Full VAE (Slower)", PreviewDecoder.VAE)
        self.combo_fast_dec.setToolTip("Selects the latent preview/final decoder only (use the top-bar device toggle for full CPU execution).")
        self.combo_fast_dec.setMinimumWidth(148)
        self.combo_fast_dec.currentIndexChanged.connect(self._on_fast_dec_changed)

        sl_row.addWidget(self.lbl_steps_val)
        sl_row.addWidget(self.slider_steps, 1)
        sl_row.addSpacing(8)
        sl_row.addWidget(self.lbl_cfg_val)
        sl_row.addWidget(self.slider_cfg, 1)
        sl_row.addSpacing(8)
        sl_row.addWidget(self.lbl_size_val)
        sl_row.addWidget(self.edit_width)
        sl_row.addWidget(self.lbl_res_x)
        sl_row.addWidget(self.edit_height)
        sl_row.addSpacing(6)
        sl_row.addWidget(self.combo_fast_dec)
        p_outer.addLayout(sl_row)

        # Row 3: Live streaming controls & optional speed cache (OFF by default — full CFG & native resolution always!)
        rt_row = QHBoxLayout()
        rt_row.setSpacing(10)
        self.chk_half_step = QCheckBox("½-Step Preview")
        self.chk_half_step.setAccessibleName("Enable half-step live image preview")
        self.chk_half_step.setChecked(True)
        self.chk_half_step.setToolTip(
            "Lossless live preview: shows the positive-pass preview halfway through each full CFG step "
            "(zero impact on final image quality)."
        )
        self.chk_teacache = QCheckBox("LiteCa Cache (Exp)")
        self.chk_teacache.setAccessibleName("Enable experimental LiteCa image cache")
        self.chk_teacache.setChecked(False)
        self.chk_teacache.setToolTip(
            "Experimental opt-in speed cache (OFF by default for maximum quality & checkpoint fidelity). "
            "Uses low-rank AdaLN gate caching + online TTC on middle DiT blocks — lock a seed to A/B test."
        )
        self.chk_crisp_stages = QCheckBox("Live Crisp VAE")
        self.chk_crisp_stages.setAccessibleName("Enable live crisp VAE decoding")
        self.chk_crisp_stages.setChecked(True)
        self.chk_morph = QCheckBox("Sub-steps")
        self.chk_morph.setAccessibleName("Enable smooth sub-step morphing")
        self.chk_morph.setChecked(True)

        self.combo_sparse_level = QComboBox()
        self.combo_sparse_level.setAccessibleName("Sparse CPU pruning level")
        self.combo_sparse_level.addItem("INT8 (0% prune)", 0.0)
        self.combo_sparse_level.addItem("INT8 + 15% Sparse", 0.15)
        self.combo_sparse_level.addItem("INT8 + 30% Sparse", 0.30)
        self.combo_sparse_level.addItem("INT8 + 50% Sparse", 0.50)
        self.combo_sparse_level.setToolTip(
            "Select how much structured MLP neuron pruning to apply alongside Selective INT8 quantization."
        )
        self.combo_sparse_level.setFixedWidth(156)

        self.btn_sparse_cpu = QPushButton("⚡ Sparse CPU")
        self.btn_sparse_cpu.setObjectName("TealBtn")
        self.btn_sparse_cpu.setAccessibleName("Override loaded model with Sparse CPU INT8 build")
        self.btn_sparse_cpu.setToolTip(
            "Override the currently loaded model in RAM with a fast low-res Sparse CPU INT8 build "
            "(does not modify files on disk; click Load Model to restore full weights)."
        )
        self.btn_sparse_cpu.clicked.connect(self._on_compress_cpu_clicked)

        self.btn_save_model_cfg = QPushButton("Save for Model")
        self.btn_save_model_cfg.setObjectName("GhostBtn")
        self.btn_save_model_cfg.setAccessibleName("Save settings for current model")
        self.btn_save_model_cfg.clicked.connect(self._on_save_for_model_clicked)
        self.btn_load_model_cfg = QPushButton("Load Saved")
        self.btn_load_model_cfg.setObjectName("GhostBtn")
        self.btn_load_model_cfg.setAccessibleName("Load saved settings for current model")
        self.btn_load_model_cfg.clicked.connect(self._on_load_saved_model_cfg_clicked)
        self.btn_presets = QPushButton("Presets ▾")
        self.btn_presets.setObjectName("PresetPill")
        self.btn_presets.setAccessibleName("Choose image workflow preset")
        self.btn_presets.clicked.connect(self._show_presets_menu)

        rt_row.addWidget(self.chk_half_step)
        rt_row.addWidget(self.chk_teacache)
        rt_row.addWidget(self.chk_crisp_stages)
        rt_row.addWidget(self.chk_morph)
        rt_row.addStretch(1)
        rt_row.addWidget(self.combo_sparse_level)
        rt_row.addWidget(self.btn_sparse_cpu)
        rt_row.addWidget(self.btn_save_model_cfg)
        rt_row.addWidget(self.btn_load_model_cfg)
        rt_row.addWidget(self.btn_presets)
        p_outer.addLayout(rt_row)

        # Row 4: Contextual Built-in CPU controls (visible when Built-in CPU model is selected)
        self.nano_panel = QFrame()
        self.nano_panel.setObjectName("MetaCard")
        self.nano_panel.setVisible(False)
        np_lay = QHBoxLayout(self.nano_panel)
        np_lay.setContentsMargins(10, 5, 10, 5)
        np_lay.setSpacing(8)

        lbl_nano_hdr = QLabel("CPU Controls")
        lbl_nano_hdr.setObjectName("SectionTitle")
        self.combo_nano_archetype = QComboBox()
        self.combo_nano_archetype.setAccessibleName("CPU scene layout")
        for label, key in (
            ("Scene: Auto", "auto"),
            ("Landscape", "landscape"),
            ("Seascape", "seascape"),
            ("Forest", "forest"),
            ("Desert", "desert"),
            ("City", "city"),
            ("Space", "space"),
            ("Orb / Subject", "orb"),
            ("Abstract", "abstract"),
        ):
            self.combo_nano_archetype.addItem(label, key)
        self.combo_nano_archetype.setToolTip("Override the scene layout inferred from the prompt.")

        self.combo_nano_mood = QComboBox()
        self.combo_nano_mood.setAccessibleName("CPU lighting mood")
        for label, key in (
            ("Mood: Auto", "auto"),
            ("Daylight", "day"),
            ("Sunset", "sunset"),
            ("Night", "night"),
            ("Snow / Ice", "snow"),
            ("Noir (B&W)", "noir"),
        ):
            self.combo_nano_mood.addItem(label, key)
        self.combo_nano_mood.setToolTip("Override the lighting and color mood inferred from the prompt.")

        lbl_nano_shift = QLabel("Shift")
        lbl_nano_shift.setObjectName("MutedText")
        self.spin_nano_shift = QDoubleSpinBox()
        self.spin_nano_shift.setAccessibleName("CPU sigma shift")
        self.spin_nano_shift.setRange(0.5, 8.0)
        self.spin_nano_shift.setSingleStep(0.25)
        self.spin_nano_shift.setValue(3.0)
        self.spin_nano_shift.setFixedWidth(64)
        self.spin_nano_shift.setToolTip("Flow-matching sigma schedule shift (higher concentrates steps at high noise).")
        lbl_nano_shift.setBuddy(self.spin_nano_shift)

        lbl_nano_pstr = QLabel("Prompt")
        lbl_nano_pstr.setObjectName("MutedText")
        self.spin_nano_prompt_strength = QDoubleSpinBox()
        self.spin_nano_prompt_strength.setAccessibleName("CPU prompt influence")
        self.spin_nano_prompt_strength.setRange(0.0, 2.0)
        self.spin_nano_prompt_strength.setSingleStep(0.1)
        self.spin_nano_prompt_strength.setValue(1.0)
        self.spin_nano_prompt_strength.setFixedWidth(62)
        self.spin_nano_prompt_strength.setToolTip("Strength of prompt-driven color shift, horizon, and palette modulation.")
        lbl_nano_pstr.setBuddy(self.spin_nano_prompt_strength)

        lbl_nano_detail = QLabel("Detail")
        lbl_nano_detail.setObjectName("MutedText")
        self.spin_nano_detail = QDoubleSpinBox()
        self.spin_nano_detail.setAccessibleName("CPU detail sharpness")
        self.spin_nano_detail.setRange(0.0, 1.5)
        self.spin_nano_detail.setSingleStep(0.05)
        self.spin_nano_detail.setValue(0.40)
        self.spin_nano_detail.setFixedWidth(62)
        self.spin_nano_detail.setToolTip("Sharpness / unsharp-mask detail strength on final decode.")
        lbl_nano_detail.setBuddy(self.spin_nano_detail)

        self.chk_nano_raw_decode = QCheckBox("Raw latent")
        self.chk_nano_raw_decode.setAccessibleName("CPU raw latent decode")
        self.chk_nano_raw_decode.setChecked(False)
        self.chk_nano_raw_decode.setToolTip("Skip post-decode contrast/color polish and show the raw decoded latent.")

        np_lay.addWidget(lbl_nano_hdr)
        np_lay.addWidget(self.combo_nano_archetype)
        np_lay.addWidget(self.combo_nano_mood)
        np_lay.addWidget(lbl_nano_shift)
        np_lay.addWidget(self.spin_nano_shift)
        np_lay.addWidget(lbl_nano_pstr)
        np_lay.addWidget(self.spin_nano_prompt_strength)
        np_lay.addWidget(lbl_nano_detail)
        np_lay.addWidget(self.spin_nano_detail)
        np_lay.addWidget(self.chk_nano_raw_decode)
        np_lay.addStretch(1)
        p_outer.addWidget(self.nano_panel)

        root.addWidget(pbar)

        # 1.5) Onboarding Banner (only visible when zero local models are found on disk)
        self.no_local_banner = QFrame()
        self.no_local_banner.setObjectName("MetaCard")
        self.no_local_banner.setVisible(False)
        nl_lay = QHBoxLayout(self.no_local_banner)
        nl_lay.setContentsMargins(12, 7, 12, 7)
        nl_lay.setSpacing(8)

        lbl_nl = QLabel(
            "⚡ No local models found in ~/models — generate offline right away with Built-in · CPU, "
            "use a Free Hosted model (no sign-up), or download local weights."
        )
        lbl_nl.setObjectName("CardSub")
        lbl_nl.setWordWrap(True)

        self.btn_banner_use_builtin = QPushButton("⚡ Use Built-in CPU (Offline)")
        self.btn_banner_use_builtin.setObjectName("PrimaryBtn")
        self.btn_banner_use_builtin.setToolTip(
            "Generate 64–1024px images locally on CPU (100% offline, zero downloads)"
        )
        self.btn_banner_use_builtin.clicked.connect(self._on_use_builtin_cpu_clicked)

        self.btn_banner_use_hosted = QPushButton("☁ Use Free Hosted")
        self.btn_banner_use_hosted.setObjectName("TealBtn")
        self.btn_banner_use_hosted.clicked.connect(self._on_use_default_hosted_clicked)

        self.btn_banner_get_models = QPushButton("⬇ Get Models & Links…")
        self.btn_banner_get_models.setObjectName("GhostBtn")
        self.btn_banner_get_models.clicked.connect(self.get_models_requested.emit)

        self.btn_banner_dismiss = QPushButton("✕")
        self.btn_banner_dismiss.setObjectName("GhostBtn")
        self.btn_banner_dismiss.setFixedWidth(28)
        self.btn_banner_dismiss.clicked.connect(self._on_dismiss_no_local_banner)

        nl_lay.addWidget(lbl_nl, 1)
        nl_lay.addWidget(self.btn_banner_use_builtin)
        nl_lay.addWidget(self.btn_banner_use_hosted)
        nl_lay.addWidget(self.btn_banner_get_models)
        nl_lay.addWidget(self.btn_banner_dismiss)
        root.addWidget(self.no_local_banner)

        # 2) Full-Width Hero Image Grid Canvas + Collapsible Inline Model Insights Side Drawer
        self.workspace_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.workspace_splitter.setHandleWidth(6)

        self.tile_area = QWidget()
        self.tile_grid = QGridLayout(self.tile_area)
        self.tile_grid.setContentsMargins(0, 0, 0, 0)
        self.tile_grid.setSpacing(8)
        self.tiles: list[PictureTile] = []
        self._rebuild_tiles(1)

        self.tile_scroll = QScrollArea()
        self.tile_scroll.setWidgetResizable(True)
        self.tile_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.tile_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.tile_scroll.setWidget(self.tile_area)

        self.insights_drawer = ModelInsightsDrawer()
        self.insights_drawer.setVisible(False)
        self.insights_drawer.probe_model_requested.connect(self.probe_model_requested.emit)
        self.insights_drawer.apply_negative_requested.connect(self._on_apply_insight_negative)
        self.insights_drawer.append_prompt_requested.connect(self._on_append_insight_prompt)
        self.insights_drawer.toast_requested.connect(self.toast_requested.emit)
        self.insights_drawer.recovery_requested.connect(self.recovery_requested.emit)

        self.workspace_splitter.addWidget(self.tile_scroll)
        self.workspace_splitter.addWidget(self.insights_drawer)
        self.workspace_splitter.setStretchFactor(0, 13)
        self.workspace_splitter.setStretchFactor(1, 7)
        root.addWidget(self.workspace_splitter, 1)

        # 3) Word Cross-Attention Glow Strip + Save / Send-to-Video
        wg_row = QHBoxLayout()
        wg_row.setSpacing(6)
        wg_lbl = QLabel("Glow word:")
        wg_lbl.setObjectName("MutedText")
        self.word_scroll = QScrollArea()
        self.word_scroll.setWidgetResizable(True)
        self.word_scroll.setFixedHeight(40)
        self.word_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.word_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._word_strip = QWidget()
        self._word_strip_lay = QHBoxLayout(self._word_strip)
        self._word_strip_lay.setContentsMargins(0, 0, 0, 0)
        self._word_strip_lay.setSpacing(5)
        self._word_strip_lay.addStretch(1)
        self.word_scroll.setWidget(self._word_strip)

        self.btn_to_vid = QPushButton("→ Video I2V")
        self.btn_to_vid.setObjectName("GhostBtn")
        self.btn_to_vid.setAccessibleName("Send selected image to Video I2V")
        self.btn_to_vid.clicked.connect(self._on_send_current_to_video)

        self.btn_save_img = QPushButton("Save PNG")
        self.btn_save_img.setObjectName("GhostBtn")
        self.btn_save_img.setAccessibleName("Save selected image as PNG")
        self.btn_save_img.clicked.connect(self.save_png)

        self.btn_save_all = QPushButton("Save All")
        self.btn_save_all.setObjectName("GhostBtn")
        self.btn_save_all.setToolTip("Save every tile in the current grid to a folder with per-tile seeds and PNG metadata")
        self.btn_save_all.clicked.connect(self.save_all_pngs)

        wg_row.addWidget(wg_lbl)
        wg_row.addWidget(self.word_scroll, 1)
        wg_row.addWidget(self.btn_to_vid)
        wg_row.addWidget(self.btn_save_img)
        wg_row.addWidget(self.btn_save_all)
        root.addLayout(wg_row)

        # 4) Step Replay Bar
        tl_row = QHBoxLayout()
        tl_row.setSpacing(8)
        self.btn_replay = QPushButton("▶ Replay")
        self.btn_replay.setObjectName("GhostBtn")
        self.btn_replay.setAccessibleName("Replay image diffusion steps")
        self.btn_replay.clicked.connect(self.toggle_replay)
        self.slider_step = QSlider(Qt.Orientation.Horizontal)
        self.slider_step.setAccessibleName("Image diffusion step scrubber")
        self.slider_step.setRange(0, 0)
        self.slider_step.valueChanged.connect(self._on_step_scrub)
        self.lbl_step = QLabel("Step 0/0")
        self.lbl_step.setObjectName("MutedText")
        self.lbl_step.setMinimumWidth(180)
        self.lbl_step.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        tl_row.addWidget(self.btn_replay)
        tl_row.addWidget(self.slider_step, 1)
        tl_row.addWidget(self.lbl_step)
        root.addLayout(tl_row)

        # 5) Collapsible Settings Drawer
        self.drawer = QFrame()
        self.drawer.setObjectName("SettingsDrawer")
        self.drawer.setVisible(False)
        dl = QGridLayout(self.drawer)
        dl.setContentsMargins(12, 10, 12, 10)
        dl.setSpacing(8)

        self.spin_steps = QSpinBox()
        self.spin_steps.setAccessibleName("Exact image inference steps")
        self.spin_steps.setRange(1, 80)
        self.spin_steps.setValue(24)
        self.spin_cfg = QDoubleSpinBox()
        self.spin_cfg.setAccessibleName("Exact image guidance scale CFG")
        self.spin_cfg.setRange(0.0, 16.0)
        self.spin_cfg.setSingleStep(0.5)
        self.spin_cfg.setValue(4.5)
        self.spin_seed = QSpinBox()
        self.spin_seed.setAccessibleName("Image generation seed")
        self.spin_seed.setRange(-1, 2147483647)
        self.spin_seed.setValue(-1)
        self.spin_seed.setSpecialValueText("Random")
        self.spin_seed.valueChanged.connect(self._on_seed_spin_changed)

        self.combo_res = QComboBox()
        self.combo_res.setAccessibleName("Exact image resolution")
        for w, h in self._ALL_RESOLUTIONS:
            self.combo_res.addItem(f"{w} × {h}", (w, h))
        for i in range(self.combo_res.count()):
            if self.combo_res.itemData(i) == (768, 768):
                self.combo_res.setCurrentIndex(i)
                break

        self.combo_stage = QComboBox()
        self.combo_stage.setAccessibleName("Live preview stage")
        self.combo_stage.addItem("Predicted Image (smooth)", "x0")
        self.combo_stage.addItem("Raw Noise Clearing", "xt")

        self.combo_decoder = QComboBox()
        self.combo_decoder.setAccessibleName("Image preview decoder")
        self.combo_decoder.addItem("Fast Preview (Latent RGB)", PreviewDecoder.LATENT_RGB)
        self.combo_decoder.addItem("CPU Decode (No VAE)", PreviewDecoder.TINY_CPU)
        self.combo_decoder.addItem("Crisp Preview (TAESD)", PreviewDecoder.TAESD)
        self.combo_decoder.addItem("Full VAE (Exact)", PreviewDecoder.VAE)
        self.combo_decoder.setToolTip("Selects the latent decoder only (use the top-bar device toggle for full CPU execution).")

        self.combo_sampler = QComboBox()
        self.combo_sampler.setAccessibleName("Image diffusion sampler")
        self.combo_sampler.addItem("Euler · simple (Default)", "euler")
        self.combo_sampler.addItem("Euler a", "euler_a")
        self.combo_sampler.addItem("ER-SDE · simple", "er_sde")
        self.combo_sampler.addItem("DPM++ 2M · karras", "dpmpp_2m")
        self.combo_sampler.addItem("DDIM", "ddim")

        self.combo_liteca_mode = QComboBox()
        self.combo_liteca_mode.setAccessibleName("Image LiteCa caching mode")
        self.combo_liteca_mode.addItem("Balanced (K=2)", "balanced")
        self.combo_liteca_mode.addItem("Fast (K=2, 2× skip)", "fast")
        self.combo_liteca_mode.setToolTip("LiteCa caching aggressiveness when LiteCa Cache is enabled.")

        self.combo_te = QComboBox()
        self.combo_te.setAccessibleName("Image text encoder selector")
        self.combo_te.addItem("Auto (match model)", None)
        for enc in self._local_assets.get("text_encoders") or []:
            self.combo_te.addItem(enc["name"], enc["path"])

        self.combo_vae = QComboBox()
        self.combo_vae.setAccessibleName("Image VAE selector")
        self.combo_vae.addItem("Auto (match model)", None)
        for v in self._local_assets.get("vaes") or []:
            self.combo_vae.addItem(v["name"], v["path"])

        self.edit_neg = QLineEdit()
        self.edit_neg.setAccessibleName("Image negative prompt")
        self.edit_neg.setPlaceholderText("Negative prompt (auto-seeded per model family)")
        self.combo_neg_preset = QComboBox()
        self.combo_neg_preset.setAccessibleName("Image negative prompt preset")
        self.combo_neg_preset.setFixedWidth(210)
        self.combo_neg_preset.currentIndexChanged.connect(self._on_neg_preset_selected)

        self.btn_pick_img = QPushButton("Input Image (img2img)…")
        self.btn_pick_img.setObjectName("GhostBtn")
        self.btn_pick_img.setAccessibleName("Pick input image for img2img")
        self.btn_pick_img.clicked.connect(self._on_pick_input_image)
        self._image_input.register_picker_buttons(self.btn_pick_img)
        self.lbl_input_img = QLabel("None")
        self.lbl_input_img.setObjectName("MutedText")

        lbl_steps = QLabel("Steps")
        lbl_steps.setBuddy(self.spin_steps)
        lbl_cfg = QLabel("CFG")
        lbl_cfg.setBuddy(self.spin_cfg)
        lbl_seed = QLabel("Seed")
        lbl_seed.setBuddy(self.spin_seed)
        lbl_exact_size = QLabel("Exact Size")
        lbl_exact_size.setBuddy(self.combo_res)
        lbl_live_view = QLabel("Live View")
        lbl_live_view.setBuddy(self.combo_stage)
        lbl_decoder = QLabel("Decoder")
        lbl_decoder.setBuddy(self.combo_decoder)
        lbl_sampler = QLabel("Sampler")
        lbl_sampler.setBuddy(self.combo_sampler)
        lbl_te = QLabel("Text Encoder")
        lbl_te.setBuddy(self.combo_te)
        lbl_vae = QLabel("VAE")
        lbl_vae.setBuddy(self.combo_vae)
        lbl_avoid = QLabel("Avoid")
        lbl_avoid.setBuddy(self.edit_neg)
        lbl_liteca = QLabel("LiteCa")
        lbl_liteca.setBuddy(self.combo_liteca_mode)

        dl.addWidget(lbl_steps, 0, 0)
        dl.addWidget(self.spin_steps, 0, 1)
        dl.addWidget(lbl_cfg, 0, 2)
        dl.addWidget(self.spin_cfg, 0, 3)
        dl.addWidget(lbl_seed, 0, 4)
        dl.addWidget(self.spin_seed, 0, 5)
        dl.addWidget(lbl_exact_size, 0, 6)
        dl.addWidget(self.combo_res, 0, 7)

        dl.addWidget(lbl_live_view, 1, 0)
        dl.addWidget(self.combo_stage, 1, 1)
        dl.addWidget(lbl_decoder, 1, 2)
        dl.addWidget(self.combo_decoder, 1, 3)
        dl.addWidget(lbl_sampler, 1, 4)
        dl.addWidget(self.combo_sampler, 1, 5)
        dl.addWidget(self.btn_pick_img, 1, 6)
        dl.addWidget(self.lbl_input_img, 1, 7)

        dl.addWidget(lbl_te, 2, 0)
        dl.addWidget(self.combo_te, 2, 1, 1, 3)
        dl.addWidget(lbl_vae, 2, 4)
        dl.addWidget(self.combo_vae, 2, 5, 1, 3)

        dl.addWidget(lbl_avoid, 3, 0)
        dl.addWidget(self.edit_neg, 3, 1, 1, 3)
        dl.addWidget(self.combo_neg_preset, 3, 4, 1, 2)
        dl.addWidget(lbl_liteca, 3, 6)
        dl.addWidget(self.combo_liteca_mode, 3, 7)

        # Collapsible Inpainting Mask Painter (collapsed by default)
        self.mask_panel = QFrame()
        self.mask_panel.setObjectName("MetaCard")
        self.mask_panel.setVisible(False)
        mp_lay = QVBoxLayout(self.mask_panel)
        mp_lay.setContentsMargins(10, 8, 10, 8)
        mp_lay.setSpacing(6)

        mp_hdr = QHBoxLayout()
        mp_hdr.setSpacing(6)
        mp_title = QLabel("Inpainting Mask Painter")
        mp_title.setObjectName("SectionTitle")
        self.btn_mask_clear_img = QPushButton("Clear Input")
        self.btn_mask_clear_img.setObjectName("GhostBtn")
        self.btn_mask_clear_img.clicked.connect(self._on_clear_input_image)
        self.btn_paint_mask = QPushButton("Paint Mask")
        self.btn_paint_mask.setObjectName("ChipBtn")
        self.btn_paint_mask.setCheckable(True)
        self.btn_paint_mask.toggled.connect(self._on_paint_mask_toggled)
        self.btn_clear_mask = QPushButton("Clear Mask")
        self.btn_clear_mask.setObjectName("GhostBtn")
        self.btn_clear_mask.clicked.connect(self._on_clear_mask)
        mp_hdr.addWidget(mp_title)
        mp_hdr.addStretch(1)
        mp_hdr.addWidget(self.btn_mask_clear_img)
        mp_hdr.addWidget(self.btn_paint_mask)
        mp_hdr.addWidget(self.btn_clear_mask)
        mp_lay.addLayout(mp_hdr)

        self.mask_canvas = MaskCanvasWidget()
        mp_lay.addWidget(self.mask_canvas)

        mp_sliders = QHBoxLayout()
        mp_sliders.setSpacing(10)
        self.lbl_mask_brush = QLabel("Mask Brush: 24px")
        self.lbl_mask_brush.setObjectName("MutedText")
        self.slider_mask_brush = QSlider(Qt.Orientation.Horizontal)
        self.slider_mask_brush.setAccessibleName("Inpaint mask brush size")
        self.slider_mask_brush.setRange(4, 80)
        self.slider_mask_brush.setValue(24)
        self.slider_mask_brush.valueChanged.connect(self._on_mask_brush_changed)
        self.lbl_mask_brush.setBuddy(self.slider_mask_brush)

        self.lbl_strength = QLabel("Strength: 0.75")
        self.lbl_strength.setObjectName("MutedText")
        self.slider_strength = QSlider(Qt.Orientation.Horizontal)
        self.slider_strength.setAccessibleName("Img2img and inpaint denoise strength")
        self.slider_strength.setRange(5, 100)
        self.slider_strength.setValue(75)
        self.slider_strength.valueChanged.connect(
            lambda v: self.lbl_strength.setText(f"Strength: {v / 100.0:.2f}")
        )
        self.lbl_strength.setBuddy(self.slider_strength)
        mp_sliders.addWidget(self.lbl_mask_brush)
        mp_sliders.addWidget(self.slider_mask_brush, 1)
        mp_sliders.addSpacing(8)
        mp_sliders.addWidget(self.lbl_strength)
        mp_sliders.addWidget(self.slider_strength, 1)
        mp_lay.addLayout(mp_sliders)

        tab_chain = (
            self.combo_model,
            self.edit_custom_model,
            self.chk_online_presets,
            self.btn_load,
            self.btn_browse,
            self.btn_inpaint_mask,
            self.btn_more,
            self.btn_insights,
            self.edit_prompt,
            self.spin_grid,
            self.btn_gen,
            self.btn_live_mode,
            self.btn_lock_seed,
            self.btn_next_seeds,
            self.btn_compare,
            self.slider_steps,
            self.slider_cfg,
            self.edit_width,
            self.edit_height,
            self.combo_fast_dec,
            self.chk_half_step,
            self.chk_teacache,
            self.chk_crisp_stages,
            self.chk_morph,
            self.btn_save_model_cfg,
            self.btn_load_model_cfg,
            self.btn_presets,
            self.btn_to_vid,
            self.btn_save_img,
            self.btn_replay,
            self.slider_step,
            self.spin_steps,
            self.spin_cfg,
            self.spin_seed,
            self.combo_res,
            self.combo_stage,
            self.combo_decoder,
            self.combo_sampler,
            self.btn_pick_img,
            self.combo_te,
            self.combo_vae,
            self.edit_neg,
            self.combo_neg_preset,
            self.combo_liteca_mode,
        )
        for first, second in zip(tab_chain, tab_chain[1:], strict=False):
            self.setTabOrder(first, second)

        dl.addWidget(self.mask_panel, 4, 0, 1, 8)

        self.combo_res.currentIndexChanged.connect(self._on_res_combo_changed)
        self.combo_decoder.currentIndexChanged.connect(self._on_drawer_dec_changed)
        self.spin_steps.valueChanged.connect(self._on_steps_spin_changed)
        self.spin_cfg.valueChanged.connect(self._on_cfg_spin_changed)
        root.addWidget(self.drawer)

        self._rebuild_word_strip()

    # ------------------------------------------------------------------
    # Public Helpers & Lifecycle
    # ------------------------------------------------------------------

    def set_local_assets(self, local_assets: dict[str, Any]) -> None:
        was_loaded = self._assets_loaded
        prev_mid = self.selected_model_id()
        prev_te = self.combo_te.currentData()
        prev_vae = self.combo_vae.currentData()
        self._local_assets = local_assets
        self._assets_loaded = True
        if (
            not was_loaded
            and (is_hosted_model_id(prev_mid) or is_builtin_model_id(prev_mid))
            and (local_assets.get("models") or [])
        ):
            prev_mid = ""

        self.combo_te.blockSignals(True)
        self.combo_te.clear()
        self.combo_te.addItem("Auto (match model)", None)
        for enc in self._local_assets.get("text_encoders") or []:
            self.combo_te.addItem(enc["name"], enc["path"])
        if prev_te is not None:
            idx = self.combo_te.findData(prev_te)
            if idx >= 0:
                self.combo_te.setCurrentIndex(idx)
        self.combo_te.blockSignals(False)

        self.combo_vae.blockSignals(True)
        self.combo_vae.clear()
        self.combo_vae.addItem("Auto (match model)", None)
        for v in self._local_assets.get("vaes") or []:
            self.combo_vae.addItem(v["name"], v["path"])
        if prev_vae is not None:
            idx = self.combo_vae.findData(prev_vae)
            if idx >= 0:
                self.combo_vae.setCurrentIndex(idx)
        self.combo_vae.blockSignals(False)

        self._populate_models(preserve_selection=prev_mid)

    def _populate_models(self, preserve_selection: str | None = None) -> None:
        prev_id = self.selected_model_id() if preserve_selection is None else preserve_selection
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        self._preset_by_id.clear()
        all_m = list(self._local_assets.get("models") or [])
        discovered_ids = {m["id"] for m in all_m}
        manual_extra = [m for mid, m in self._manual_models.items() if mid not in discovered_ids]
        img_models = [m for m in all_m if not is_video_model_meta(m)]
        vid_models = [m for m in all_m if is_video_model_meta(m)]
        for m in manual_extra + img_models + vid_models:
            self.combo_model.addItem(m["name"], m["id"])
            self._preset_by_id[m["id"]] = m

        # Built-in offline CPU presets (listed below local models and above hosted presets)
        if self._assets_loaded or self.chk_online_presets.isChecked():
            if self.combo_model.count() > 0:
                self.combo_model.insertSeparator(self.combo_model.count())
            for bpreset in BUILTIN_MODEL_PRESETS:
                self._preset_by_id[bpreset["id"]] = bpreset
                self.combo_model.addItem(bpreset["name"], bpreset["id"])

        # Free no-sign-up hosted models (added once local discovery finishes so startup stays empty until ready,
        # and listed below local models and built-in CPU presets)
        if self._assets_loaded or self.chk_online_presets.isChecked():
            if self.combo_model.count() > 0:
                self.combo_model.insertSeparator(self.combo_model.count())
            for hpreset in HOSTED_MODEL_PRESETS:
                self._preset_by_id[hpreset["id"]] = hpreset
                self.combo_model.addItem(hpreset["name"], hpreset["id"])

        if self.chk_online_presets.isChecked():
            if self.combo_model.count() > 0:
                self.combo_model.insertSeparator(self.combo_model.count())
            hf_img = [p for p in CATALOG_MODEL_PRESETS if not is_video_model_meta(p)]
            hf_vid = [p for p in CATALOG_MODEL_PRESETS if is_video_model_meta(p)]
            for preset in hf_img + hf_vid:
                self._preset_by_id[preset["id"]] = preset
                self.combo_model.addItem(f"[HF] {preset['name']}", preset["id"])
            self.combo_model.addItem("Custom HuggingFace Repo ID...", "__custom__")

        has_any_local = bool(manual_extra or img_models or vid_models)
        self.no_local_banner.setVisible(
            self._assets_loaded and not has_any_local and not self._no_local_banner_dismissed
        )

        restored = False
        if prev_id:
            idx = self.combo_model.findData(prev_id)
            if idx >= 0:
                self.combo_model.setCurrentIndex(idx)
                restored = True
        self.combo_model.blockSignals(False)

        if self.combo_model.count() > 0:
            if restored:
                self._refresh_model_cfg_buttons()
            else:
                self._on_model_changed()
        else:
            self.edit_custom_model.setVisible(False)

    def _on_dismiss_no_local_banner(self) -> None:
        self._no_local_banner_dismissed = True
        self.no_local_banner.setVisible(False)

    def _on_use_builtin_cpu_clicked(self) -> None:
        if self.select_model_by_id(NANOFLOW_MODEL_ID):
            self._on_load_clicked()

    def _on_use_default_hosted_clicked(self) -> None:
        if self.select_model_by_id("hosted:pollinations:flux"):
            self._on_load_clicked()

    def select_model_by_id(self, model_id: str) -> bool:
        idx = self.combo_model.findData(model_id)
        if idx < 0 and is_builtin_model_id(model_id):
            preset = get_builtin_preset(model_id)
            if preset is not None:
                self._preset_by_id[preset["id"]] = preset
                self.combo_model.addItem(preset["name"], preset["id"])
                idx = self.combo_model.findData(model_id)
        if idx >= 0:
            self.combo_model.setCurrentIndex(idx)
            return True
        return False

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
        data = str(self.combo_model.currentData() or "")
        if is_hosted_model_id(data):
            return True
        if not self.chk_online_presets.isChecked():
            return False
        if data == "__custom__":
            return True
        return any(p["id"] == data for p in CATALOG_MODEL_PRESETS)

    def set_prompt(self, text: str) -> None:
        self.edit_prompt.setText(text)
        self.edit_prompt.setFocus()

    def set_input_image(self, pil_img: Image.Image, label: str = "Input image") -> None:
        stored = self._image_input.set_image(pil_img)
        self.mask_canvas.set_image(stored)
        self.lbl_input_img.setText(label)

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
        for b in (self.btn_load, self.btn_browse, self.btn_next_seeds, self.btn_sparse_cpu):
            b.setEnabled(not busy)
        self._image_input.set_busy(busy)
        self._sync_capability_controls()
        self.insights_drawer.set_busy(busy)
        if not busy and self._tab_active and self._pending_live_regen and self.btn_live_mode.isChecked():
            self._pending_live_regen = False
            self._on_generate_clicked()

    def handle_stream_event(self, ev: dict[str, Any]) -> None:
        t = ev.get("type")
        if t == StreamEventType.RUN_START:
            self._stop_replay()
            self._clear_step_pixmap_cache()
            for tile in getattr(self, "tiles", ()):
                tile.clear_scale_cache()
            self._active_run_id = ev["run_id"]
            self._active_labels = ev.get("labels", [])
            self._active_seeds = [int(s) for s in (ev.get("seeds") or [])]
            self._history = []
            self._step_idx = -1
            self._token_maps = []
            self._active_attn_token = None
            self._rebuild_word_strip()
            self._rebuild_tiles(int(ev.get("grid", 1)), ab_mode=False)
        elif t == StreamEventType.STEP:
            self._history.append(ev)
            self.slider_step.blockSignals(True)
            self.slider_step.setRange(0, len(self._history) - 1)
            self.slider_step.setValue(len(self._history) - 1)
            self.slider_step.blockSignals(False)
            self._render_step(len(self._history) - 1)
        elif t == StreamEventType.RUN_COMPLETE:
            self._token_maps = ev.get("token_maps") or []
            for k in [k for k in self._step_pixmap_cache if k[3] is not None]:
                del self._step_pixmap_cache[k]
            self._rebuild_word_strip()

    def handle_ab_event(self, side: str, ev: dict[str, Any]) -> None:
        ev_type = ev.get("type")
        idx = 0 if side == "base" else 1
        cap = "Original" if side == "base" else "Sculpted"
        if ev_type == StreamEventType.STEP:
            imgs = ev.get("pil_images") or []
            if imgs and idx < len(self.tiles):
                self.tiles[idx].set_content(imgs[0], f"{cap} · {ev['step']}/{ev['total_steps']}")
        elif ev_type == StreamEventType.ERROR:
            if idx < len(self.tiles):
                self.tiles[idx].set_content(None)
                self.tiles[idx].set_placeholder(f"{cap} — failed")
            if side == "base" and len(self.tiles) > 1:
                self.tiles[1].set_content(None)
                self.tiles[1].set_placeholder("Sculpted — skipped (Original failed)")
        elif ev_type == StreamEventType.CANCELLED:
            if idx < len(self.tiles):
                self.tiles[idx].set_content(None)
                self.tiles[idx].set_placeholder(f"{cap} — cancelled")
            if side == "base" and len(self.tiles) > 1:
                self.tiles[1].set_content(None)
                self.tiles[1].set_placeholder("Sculpted — cancelled")

    def trigger_generate(self) -> None:
        self._on_generate_clicked()

    def trigger_primary_action(self) -> bool:
        self.trigger_generate()
        return True

    def trigger_compare(self) -> None:
        self._on_compare_clicked()

    def trigger_next_seeds(self) -> None:
        self._on_next_seeds()

    def trigger_next_seed(self) -> bool:
        self.trigger_next_seeds()
        return True

    def trigger_save(self) -> bool:
        self.save_png()
        return True

    def prompt_redaction_texts(self) -> list[str]:
        texts: list[str] = []
        for widget in (getattr(self, "edit_prompt", None), getattr(self, "edit_neg", None)):
            if widget is not None and hasattr(widget, "text"):
                txt = str(widget.text() or "").strip()
                if len(txt) >= 3:
                    texts.append(txt)
        return texts

    def apply_preset_index(self, idx: int) -> None:
        if 0 <= idx < len(self._WORKFLOW_PRESETS):
            label, cfg = self._WORKFLOW_PRESETS[idx]
            self._apply_preset(label.split("  ")[0], cfg)

    def step_delta(self, delta: int) -> None:
        if not self._history:
            return
        nxt = max(0, min(len(self._history) - 1, self._step_idx + delta))
        self.slider_step.blockSignals(True)
        self.slider_step.setValue(nxt)
        self.slider_step.blockSignals(False)
        self._render_step(nxt)

    def on_deactivated(self) -> None:
        super().on_deactivated()
        self._live_timer.stop()
        self._pending_live_regen = False
        self._stop_replay()

    def stop_timers(self) -> None:
        self._stop_replay()
        self._live_timer.stop()

    def on_shutdown(self) -> None:
        self.stop_timers()
        if hasattr(self, "insights_drawer"):
            self.insights_drawer.on_shutdown()
        super().on_shutdown()

    # ------------------------------------------------------------------
    # Settings & Presets
    # ------------------------------------------------------------------

    def _is_cpu_only_host(self) -> bool:
        if self._cpu_decode_default:
            return True
        caps = getattr(self.engine, "capabilities", None)
        return bool(isinstance(caps, dict) and caps.get("cpu_decode_default"))

    def _show_presets_menu(self) -> None:
        menu = QMenu(self)
        for i, (label, cfg) in enumerate(self._WORKFLOW_PRESETS):
            shortcut_hint = f"   Alt+{i + 1}"
            act = menu.addAction(f"{label}{shortcut_hint}")
            preset_name = label.split("  ")[0]
            act.triggered.connect(lambda _c=False, name=preset_name, d=cfg: self._apply_preset(name, d))
        menu.exec(self.btn_presets.mapToGlobal(self.btn_presets.rect().bottomLeft()))

    def _apply_preset(self, name: str, cfg: dict[str, Any]) -> None:
        effective_cfg = dict(cfg)
        if self._is_cpu_only_host() and effective_cfg.get("decoder") == PreviewDecoder.LATENT_RGB:
            effective_cfg["decoder"] = PreviewDecoder.TINY_CPU
        self._apply_settings_dict(effective_cfg)
        if not self._busy:
            self._rebuild_tiles(self._grid)
        self.toast_requested.emit(f"Preset: {name}")

    def _apply_settings_dict(self, cfg_dict: dict[str, Any]) -> None:
        steps = int(cfg_dict.get("steps", cfg_dict.get("default_steps", 24)))
        cfg = float(cfg_dict.get("cfg", cfg_dict.get("default_cfg", 4.5)))
        grid = max(1, min(8, int(cfg_dict.get("grid", 1))))
        w = int(cfg_dict.get("width", cfg_dict.get("default_width", cfg_dict.get("default_size", 768))))
        h = int(cfg_dict.get("height", cfg_dict.get("default_height", cfg_dict.get("default_size", 768))))
        dec = str(cfg_dict.get("decoder", PreviewDecoder.LATENT_RGB))
        stage = str(cfg_dict.get("stage", "x0"))

        self.spin_steps.setValue(steps)
        self.slider_steps.setValue(max(1, min(60, steps)))
        self.lbl_steps_val.setText(f"Steps: {steps}")
        self.spin_cfg.setValue(cfg)
        self.slider_cfg.setValue(max(0, min(30, int(round(cfg * 2)))))
        self.lbl_cfg_val.setText(f"CFG: {cfg:.1f}")
        self.spin_grid.setValue(grid)
        self._grid = grid
        self.lbl_grid_count.setText(f"{grid}×{grid} = {grid * grid}")

        self._set_resolution_widgets(w, h)

        for combo in (self.combo_decoder, self.combo_fast_dec):
            for i in range(combo.count()):
                if combo.itemData(i) == dec:
                    combo.blockSignals(True)
                    combo.setCurrentIndex(i)
                    combo.blockSignals(False)
                    break
        for i in range(self.combo_stage.count()):
            if self.combo_stage.itemData(i) == stage:
                self.combo_stage.setCurrentIndex(i)
                break
        if "text_encoder_path" in cfg_dict:
            saved_te = cfg_dict["text_encoder_path"]
            matched_te = 0
            for i in range(self.combo_te.count()):
                if self.combo_te.itemData(i) == saved_te:
                    matched_te = i
                    break
            self.combo_te.setCurrentIndex(matched_te)
        if "vae_path" in cfg_dict:
            saved_vae = cfg_dict["vae_path"]
            matched_vae = 0
            for i in range(self.combo_vae.count()):
                if self.combo_vae.itemData(i) == saved_vae:
                    matched_vae = i
                    break
            self.combo_vae.setCurrentIndex(matched_vae)
        if "negative_prompt" in cfg_dict:
            self.edit_neg.setText(str(cfg_dict["negative_prompt"]))
        if "half_step_cfg" in cfg_dict:
            self.chk_half_step.setChecked(bool(cfg_dict["half_step_cfg"]))
        if "teacache" in cfg_dict:
            self.chk_teacache.setChecked(bool(cfg_dict["teacache"]))
        elif "default_teacache" in cfg_dict:
            self.chk_teacache.setChecked(bool(cfg_dict["default_teacache"]))
        if "liteca_mode" in cfg_dict:
            for i in range(self.combo_liteca_mode.count()):
                if self.combo_liteca_mode.itemData(i) == cfg_dict["liteca_mode"]:
                    self.combo_liteca_mode.setCurrentIndex(i)
                    break
        if "crisp_stages" in cfg_dict:
            self.chk_crisp_stages.setChecked(bool(cfg_dict["crisp_stages"]))
        if "nano_archetype" in cfg_dict:
            idx_a = self.combo_nano_archetype.findData(cfg_dict["nano_archetype"])
            if idx_a >= 0:
                self.combo_nano_archetype.setCurrentIndex(idx_a)
        if "nano_mood" in cfg_dict:
            idx_m = self.combo_nano_mood.findData(cfg_dict["nano_mood"])
            if idx_m >= 0:
                self.combo_nano_mood.setCurrentIndex(idx_m)
        if "nano_shift" in cfg_dict:
            self.spin_nano_shift.setValue(float(cfg_dict["nano_shift"]))
        if "nano_prompt_strength" in cfg_dict:
            self.spin_nano_prompt_strength.setValue(float(cfg_dict["nano_prompt_strength"]))
        if "nano_detail_strength" in cfg_dict:
            self.spin_nano_detail.setValue(float(cfg_dict["nano_detail_strength"]))
        if "nano_strict_decode" in cfg_dict:
            self.chk_nano_raw_decode.setChecked(bool(cfg_dict["nano_strict_decode"]))
        sched = cfg_dict.get("scheduler", cfg_dict.get("default_scheduler"))
        if sched:
            for i in range(self.combo_sampler.count()):
                if self.combo_sampler.itemData(i) == sched:
                    self.combo_sampler.setCurrentIndex(i)
                    break

    def _on_save_for_model_clicked(self) -> None:
        mid = self.selected_model_id()
        if not mid:
            return
        w, h = self._current_resolution()
        ok = self._settings_store.set_model_settings(
            mid,
            {
                "steps": int(self.spin_steps.value()),
                "cfg": float(self.spin_cfg.value()),
                "grid": int(self.spin_grid.value()),
                "width": int(w),
                "height": int(h),
                "decoder": str(self.combo_decoder.currentData() or PreviewDecoder.LATENT_RGB),
                "stage": str(self.combo_stage.currentData() or "x0"),
                "text_encoder_path": self.combo_te.currentData(),
                "vae_path": self.combo_vae.currentData(),
                "negative_prompt": self.edit_neg.text(),
                "half_step_cfg": bool(self.chk_half_step.isChecked()),
                "teacache": bool(self.chk_teacache.isChecked()),
                "liteca_mode": str(self.combo_liteca_mode.currentData() or "balanced"),
                "crisp_stages": bool(self.chk_crisp_stages.isChecked()),
                "scheduler": str(self.combo_sampler.currentData() or "euler"),
                "nano_archetype": str(self.combo_nano_archetype.currentData() or "auto"),
                "nano_mood": str(self.combo_nano_mood.currentData() or "auto"),
                "nano_shift": float(self.spin_nano_shift.value()),
                "nano_prompt_strength": float(self.spin_nano_prompt_strength.value()),
                "nano_detail_strength": float(self.spin_nano_detail.value()),
                "nano_strict_decode": bool(self.chk_nano_raw_decode.isChecked()),
            },
        )
        self._refresh_model_cfg_buttons()
        if ok:
            self.toast_requested.emit(f"Saved settings for {Path(mid).name}")
        else:
            err = self._settings_store.last_error or "Could not write settings file"
            self.toast_requested.emit(f"Failed to save settings: {err}")

    def _on_load_saved_model_cfg_clicked(self) -> None:
        mid = self.selected_model_id()
        if self._settings_store.has_model_settings(mid):
            self._apply_settings_dict(self._settings_store.get_model_settings(mid))
            self.toast_requested.emit(f"Loaded saved settings for {Path(mid).name}")

    def _refresh_model_cfg_buttons(self) -> None:
        has_saved = self._settings_store.has_model_settings(self.selected_model_id())
        self.btn_load_model_cfg.setEnabled(has_saved)
        self.btn_load_model_cfg.setText("Load Saved" if has_saved else "No Saved")

    def _on_model_changed(self) -> None:
        is_custom = str(self.combo_model.currentData() or "") == "__custom__"
        self.edit_custom_model.setVisible(is_custom and self.chk_online_presets.isChecked())
        self._refresh_model_cfg_buttons()
        mid = self.selected_model_id()
        is_cpu_builtin = is_builtin_model_id(mid)
        self.nano_panel.setVisible(is_cpu_builtin)
        for gpu_ctrl in (self.chk_half_step, self.chk_teacache, self.chk_crisp_stages, self.chk_morph, self.combo_fast_dec, self.combo_sparse_level, self.btn_sparse_cpu):
            gpu_ctrl.setVisible(not is_cpu_builtin)
        preset = self._preset_by_id.get(mid) or {}
        if self._settings_store.has_model_settings(mid):
            self._apply_settings_dict(self._settings_store.get_model_settings(mid))
        elif preset:
            self._apply_settings_dict(preset)
            if self._cpu_decode_default:
                self._apply_device_defaults({"cpu_decode_default": True, "model_id": mid})
        fam_presets = get_family_presets(str(preset.get("family", ModelFamily.CUSTOM)))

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
        path, _ = QFileDialog.getOpenFileName(self, "Choose Image Model", start_dir, "Models (*.safetensors *.ckpt *.gguf)")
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

    def _on_pick_input_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Pick Input Image", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if not path:
            self._on_clear_input_image()
            return
        file_name = Path(path).name

        def _apply_input_image(img: Image.Image) -> None:
            self.mask_canvas.set_image(img)
            self.lbl_input_img.setText(file_name)

        self._image_input.load_file(
            path,
            convert_rgb=True,
            open_fn=safe_open_image,
            on_success=_apply_input_image,
            on_error=lambda info: self.recovery_requested.emit(info, self._on_pick_input_image),
        )

    def _on_clear_input_image(self) -> None:
        self._image_input.clear()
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

    def _sync_capability_controls(self) -> None:
        can_strength = (not self._busy) and self._supports_strength
        can_compare = (not self._busy) and self._supports_compare

        self._image_input.sync()
        self.slider_strength.setEnabled(can_strength)
        self.slider_strength.setToolTip(
            self._STRENGTH_TOOLTIP_ENABLED if self._supports_strength else self._STRENGTH_TOOLTIP_DISABLED
        )
        self.btn_compare.setEnabled(can_compare)
        self.btn_compare.setToolTip(
            self._COMPARE_TOOLTIP_ENABLED
            if self._supports_compare
            else (self._compare_disabled_reason or self._COMPARE_TOOLTIP_DISABLED)
        )
        is_cpu_builtin = is_builtin_model_id(self.selected_model_id())
        self.nano_panel.setVisible(is_cpu_builtin)
        for gpu_ctrl in (self.chk_half_step, self.chk_teacache, self.chk_crisp_stages, self.chk_morph, self.combo_fast_dec, self.combo_sparse_level, self.btn_sparse_cpu):
            gpu_ctrl.setVisible(not is_cpu_builtin)

    def _set_mask_supported(self, supported: bool) -> None:
        self._supports_mask = bool(supported)
        tooltip = self._MASK_TOOLTIP_ENABLED if self._supports_mask else self._MASK_TOOLTIP_DISABLED
        self.btn_inpaint_mask.setEnabled(self._supports_mask)
        self.btn_inpaint_mask.setToolTip(tooltip)
        for ctrl in (self.btn_paint_mask, self.btn_clear_mask, self.mask_canvas, self.slider_mask_brush):
            ctrl.setEnabled(self._supports_mask)
            ctrl.setToolTip("" if self._supports_mask else self._MASK_TOOLTIP_DISABLED)
        if not self._supports_mask:
            if self.btn_paint_mask.isChecked():
                self.btn_paint_mask.setChecked(False)
            self.mask_canvas.paint_enabled = False
            if self.btn_inpaint_mask.isChecked():
                self.btn_inpaint_mask.setChecked(False)
            else:
                self.mask_panel.setVisible(False)

    def _toggle_mask_panel(self, checked: bool) -> None:
        if checked and not self._supports_mask:
            self.btn_inpaint_mask.blockSignals(True)
            self.btn_inpaint_mask.setChecked(False)
            self.btn_inpaint_mask.blockSignals(False)
            self.mask_panel.setVisible(False)
            return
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
        if not checked and (self.btn_inpaint_mask.isChecked() or not self.mask_panel.isHidden()):
            self.btn_inpaint_mask.blockSignals(True)
            self.btn_inpaint_mask.setChecked(False)
            self.btn_inpaint_mask.blockSignals(False)
            self.mask_panel.setVisible(False)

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

    def _clamp_res_dim(self, val: int) -> int:
        clamped = max(64, min(4096, int(val)))
        return max(64, (clamped // 8) * 8)

    def _current_resolution(self) -> tuple[int, int]:
        fallback = self.combo_res.currentData()
        fb_w, fb_h = (int(fallback[0]), int(fallback[1])) if isinstance(fallback, tuple) and len(fallback) == 2 else (768, 768)
        try:
            w = self._clamp_res_dim(int(self.edit_width.text().strip()))
        except ValueError:
            w = fb_w
        try:
            h = self._clamp_res_dim(int(self.edit_height.text().strip()))
        except ValueError:
            h = fb_h
        return w, h

    def _set_resolution_widgets(self, w: int, h: int) -> None:
        w = int(w)
        h = int(h)
        self.edit_width.blockSignals(True)
        self.edit_width.setText(str(w))
        self.edit_width.blockSignals(False)
        self.edit_height.blockSignals(True)
        self.edit_height.setText(str(h))
        self.edit_height.blockSignals(False)
        self.lbl_size_val.setText(f"Size: {w}" if w == h else f"Size: {w}×{h}")
        for i in range(self.combo_res.count()):
            if self.combo_res.itemData(i) == (w, h):
                self.combo_res.blockSignals(True)
                self.combo_res.setCurrentIndex(i)
                self.combo_res.blockSignals(False)
                break

    def _apply_size_bounds(self, min_size: int | None, max_size: int | None) -> None:
        self._min_size = int(min_size) if min_size is not None else None
        self._max_size = int(max_size) if max_size is not None else None
        allowed_res = [
            (w, h)
            for (w, h) in self._ALL_RESOLUTIONS
            if (self._min_size is None or (w >= self._min_size and h >= self._min_size))
            and (self._max_size is None or (w <= self._max_size and h <= self._max_size))
        ] or list(self._ALL_RESOLUTIONS)
        allowed_steps = [
            s
            for s in self._SIZE_STEPS
            if (self._min_size is None or s >= self._min_size)
            and (self._max_size is None or s <= self._max_size)
        ] or list(self._SIZE_STEPS)
        self._active_size_steps = allowed_steps
        self.combo_res.blockSignals(True)
        self.combo_res.clear()
        for rw, rh in allowed_res:
            self.combo_res.addItem(f"{rw} × {rh}", (rw, rh))
        self.combo_res.blockSignals(False)
        if self._min_size is not None or self._max_size is not None:
            lo = self._min_size if self._min_size is not None else min(allowed_steps)
            hi = self._max_size if self._max_size is not None else max(allowed_steps)
            tip = f"Resolution is limited to {lo}–{hi}px for this model."
        else:
            tip = ""
        self.combo_res.setToolTip(tip)

    def _on_res_text_edited(self) -> None:
        w, h = self._current_resolution()
        self._set_resolution_widgets(w, h)

    def _on_res_combo_changed(self, _idx: int) -> None:
        data = self.combo_res.currentData()
        if not isinstance(data, tuple) or len(data) != 2:
            return
        w, h = int(data[0]), int(data[1])
        self._set_resolution_widgets(w, h)

    def _on_fast_dec_changed(self, _idx: int) -> None:
        val = self.combo_fast_dec.currentData()
        for i in range(self.combo_decoder.count()):
            if self.combo_decoder.itemData(i) == val:
                self.combo_decoder.blockSignals(True)
                self.combo_decoder.setCurrentIndex(i)
                self.combo_decoder.blockSignals(False)
                break

    def _on_drawer_dec_changed(self, _idx: int) -> None:
        val = self.combo_decoder.currentData()
        for i in range(self.combo_fast_dec.count()):
            if self.combo_fast_dec.itemData(i) == val:
                self.combo_fast_dec.blockSignals(True)
                self.combo_fast_dec.setCurrentIndex(i)
                self.combo_fast_dec.blockSignals(False)
                break

    def _apply_device_defaults(self, status: dict[str, Any], *, force_gpu_restore: bool = False) -> None:
        """Apply tiny CPU defaults when entering CPU mode or restore GPU defaults when returning to GPU mode."""
        is_hosted = is_hosted_status(status)
        is_cpu_default = bool(
            status.get(
                "cpu_decode_default",
                str(status.get("device") or "").strip().lower() == "cpu" and not is_hosted,
            )
        )
        was_cpu_default = self._cpu_decode_default
        self._cpu_decode_default = is_cpu_default

        mid = str(status.get("model_id") or self.selected_model_id() or "")
        saved = self._settings_store.get_model_settings(mid) if mid else {}

        if not is_cpu_default and is_hosted:
            caps = status.get("capabilities") or {}
            if "width" not in saved and "height" not in saved:
                preset = self._preset_by_id.get(mid) or get_hosted_preset(mid) or {}
                default_size = int(preset.get("default_size", caps.get("default_size", 768)))
                default_w = int(preset.get("default_width", default_size))
                default_h = int(preset.get("default_height", default_size))
                self._set_resolution_widgets(default_w, default_h)
            return

        if not is_cpu_default and not was_cpu_default and not force_gpu_restore and self.combo_decoder.currentData() != PreviewDecoder.TINY_CPU:
            return

        is_builtin = is_builtin_model_id(mid)
        target_dec = PreviewDecoder.TINY_CPU if is_cpu_default else PreviewDecoder.LATENT_RGB
        target_res = (512, 512) if (is_builtin or is_cpu_default) else (768, 768)
        target_steps = 8 if is_builtin else (8 if is_cpu_default else 24)

        if "decoder" not in saved:
            for combo in (self.combo_decoder, self.combo_fast_dec):
                idx = combo.findData(target_dec)
                if idx >= 0:
                    combo.blockSignals(True)
                    combo.setCurrentIndex(idx)
                    combo.blockSignals(False)

        if "width" not in saved and "height" not in saved:
            self._set_resolution_widgets(target_res[0], target_res[1])

        if "steps" not in saved:
            self.spin_steps.blockSignals(True)
            self.spin_steps.setValue(target_steps)
            self.spin_steps.blockSignals(False)
            self.slider_steps.blockSignals(True)
            self.slider_steps.setValue(target_steps)
            self.slider_steps.blockSignals(False)
            self.lbl_steps_val.setText(f"Steps: {target_steps}")

    def on_model_loaded(self, status: dict[str, Any]) -> None:
        """Sync capability gating, hosted defaults, and Tiny CPU or GPU defaults."""
        pipe = getattr(self.engine, "pipe", None)
        caps = status.get("capabilities") or {}
        is_hosted = is_hosted_status(status)
        is_builtin = bool(caps.get("is_builtin")) or is_builtin_model_id(str(status.get("model_id") or ""))
        self._is_hosted = is_hosted
        self._is_builtin = is_builtin
        self._set_mask_supported(bool(caps.get("supports_mask", not (is_hosted or is_builtin))))
        self._supports_image = bool(caps.get("supports_image", not (is_hosted or is_builtin)))
        self._supports_strength = bool(caps.get("supports_strength", not (is_hosted or is_builtin)))
        self._supports_compare, self._compare_disabled_reason = resolve_sculpt_capability(
            status,
            pipe=pipe,
        )
        min_size = caps.get("min_size")
        max_size = caps.get("max_size")
        self._apply_size_bounds(min_size, max_size)
        self._sync_capability_controls()
        self.insights_drawer.set_model_capabilities(status, pipe=pipe)
        if caps.get("sparse_cpu_compressed"):
            rec_sz = int(caps.get("default_size", 256))
            self._set_resolution_widgets(rec_sz, rec_sz)
            self.spin_steps.blockSignals(True)
            self.spin_steps.setValue(6)
            self.spin_steps.blockSignals(False)
            self.slider_steps.blockSignals(True)
            self.slider_steps.setValue(6)
            self.slider_steps.blockSignals(False)
            self.lbl_steps_val.setText("Steps: 6")
            self.chk_half_step.setChecked(False)
            self.chk_crisp_stages.setChecked(False)
            for combo in (self.combo_decoder, self.combo_fast_dec):
                idx = combo.findData(PreviewDecoder.TINY_CPU)
                if idx >= 0:
                    combo.blockSignals(True)
                    combo.setCurrentIndex(idx)
                    combo.blockSignals(False)
        else:
            self._apply_device_defaults(status, force_gpu_restore=False)

    def _on_compress_cpu_clicked(self) -> None:
        if self._busy:
            return
        sparsity = float(self.combo_sparse_level.currentData() or 0.0)
        self.compress_cpu_requested.emit(sparsity)

    def on_model_unloaded(self, status: dict[str, Any] | None = None) -> None:
        """Reset hosted and model capability gates back to idle defaults."""
        self._is_hosted = False
        self._set_mask_supported(True)
        self._supports_image = True
        self._supports_strength = True
        self._supports_compare = True
        self._compare_disabled_reason = ""
        self._sync_capability_controls()
        self.insights_drawer.set_model_capabilities(status or {}, pipe=None)

    def on_device_changed(self, status: dict[str, Any]) -> None:
        """Sync Tiny CPU or GPU defaults immediately when switching execution device."""
        self._apply_device_defaults(status, force_gpu_restore=True)

    def _rebuild_tiles(self, grid: int, ab_mode: bool = False) -> None:
        self._clear_step_pixmap_cache()
        while self.tile_grid.count():
            item = self.tile_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                if isinstance(w, PictureTile):
                    w.clear_scale_cache()
                w.deleteLater()
        self.tiles = []
        self._ab_mode = ab_mode
        if ab_mode:
            for idx, cap in enumerate(("Original", "Sculpted")):
                t = PictureTile(idx, placeholder=f"{cap} — waiting…")
                t.clicked.connect(self._on_tile_clicked)
                self.tile_grid.addWidget(t, 0, idx)
                self.tiles.append(t)
            self._ensure_tile_scale_cache_capacity()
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
        self._ensure_tile_scale_cache_capacity()
        self._selected_tile = 0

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
            self.set_input_image(im, f"Tile {idx + 1}")
            self.toast_requested.emit(f"Using tile {idx + 1} as img2img input")
        elif action == TILE_ACTION_SEND_VIDEO and im is not None:
            self.send_frame_to_video_requested.emit(im.copy(), f"Image Tile {idx + 1}")
        elif action == TILE_ACTION_COMPARE:
            self._on_compare_clicked()

    # ------------------------------------------------------------------
    # Generation Actions
    # ------------------------------------------------------------------

    def _build_req_kwargs(self, grid_override: int | None = None) -> dict[str, Any]:
        w, h = self._current_resolution()
        preset = self._preset_by_id.get(self.selected_model_id()) or {}
        is_class_only = preset.get("input_kind") == "class_labels"
        raw_txt = self.edit_prompt.text().strip()
        extra_kwargs: dict[str, Any] = {}
        if is_builtin_model_id(self.selected_model_id()):
            extra_kwargs = {
                "nano_archetype": str(self.combo_nano_archetype.currentData() or "auto"),
                "nano_mood": str(self.combo_nano_mood.currentData() or "auto"),
                "nano_shift": float(self.spin_nano_shift.value()),
                "nano_prompt_strength": float(self.spin_nano_prompt_strength.value()),
                "nano_detail_strength": float(self.spin_nano_detail.value()),
                "nano_strict_decode": bool(self.chk_nano_raw_decode.isChecked()),
            }
        return {
            "run_id": uuid.uuid4().hex[:10],
            "prompt": "" if is_class_only else raw_txt,
            "class_labels": raw_txt if is_class_only else "",
            "negative_prompt": self.edit_neg.text().strip(),
            "grid": grid_override if grid_override is not None else self._grid,
            "steps": int(self.spin_steps.value()),
            "guidance_scale": float(self.spin_cfg.value()),
            "width": int(w),
            "height": int(h),
            "num_frames": 1,
            "fps": 16,
            "seed": int(self.spin_seed.value()),
            "preview_decoder": str(self.combo_decoder.currentData() or PreviewDecoder.LATENT_RGB),
            "preview_stage": str(self.combo_stage.currentData() or "x0"),
            "scheduler": str(self.combo_sampler.currentData() or "euler"),
            "model_id": self.selected_model_id(),
            "text_encoder_path": self.combo_te.currentData(),
            "vae_path": self.combo_vae.currentData(),
            "input_image_pil": self._image_input.payload_image(override=self.mask_canvas.get_image_pil()),
            "mask_image_pil": self.mask_canvas.get_mask_pil() if self._supports_mask else None,
            "strength": self.slider_strength.value() / 100.0,
            "capture_spatial_attn": True,
            "half_step_cfg": bool(self.chk_half_step.isChecked()),
            "teacache": bool(self.chk_teacache.isChecked()),
            "liteca_mode": str(self.combo_liteca_mode.currentData() or "balanced"),
            "crisp_stages": bool(self.chk_crisp_stages.isChecked()),
            "allow_online": self.allow_online_download(),
            "extra_kwargs": extra_kwargs,
        }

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
        if not self.edit_prompt.text().strip() and self._image_input.payload_image(override=self.mask_canvas.get_image_pil()) is None:
            self.edit_prompt.setFocus()
            return
        self._rebuild_tiles(self._grid, ab_mode=False)
        self.generate_requested.emit(self._build_req_kwargs())

    def _on_compare_clicked(self) -> None:
        if self._busy or not self._supports_compare:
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
        if not self._tab_active or not self.btn_live_mode.isChecked() or not self.edit_prompt.text().strip():
            return
        if self._busy:
            self._pending_live_regen = True
            self.cancel_requested.emit()
            return
        self._on_generate_clicked()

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
                if self._active_seeds and 0 <= self._selected_tile < len(self._active_seeds):
                    sv = int(self._active_seeds[self._selected_tile])
                elif self._active_seeds:
                    sv = int(self._active_seeds[0])
                else:
                    sv = random.SystemRandom().randint(0, 2**31 - 1)
                self.spin_seed.blockSignals(True)
                self.spin_seed.setValue(sv)
                self.spin_seed.blockSignals(False)
            self.btn_lock_seed.setText("🔒 Seed")
            self.toast_requested.emit(f"Locked seed {sv}")
        else:
            self.spin_seed.blockSignals(True)
            self.spin_seed.setValue(-1)
            self.spin_seed.blockSignals(False)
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

    def _clear_step_pixmap_cache(self) -> None:
        self._step_pixmap_cache.clear()
        self._cache_generation += 1

    def _cache_step_pixmap(self, key: tuple[int, int, int, int | None], pix: QPixmap) -> None:
        cap = max(1, self._max_step_pixmap_cache, len(self.tiles))
        self._step_pixmap_cache[key] = pix
        self._step_pixmap_cache.move_to_end(key)
        while len(self._step_pixmap_cache) > cap:
            self._step_pixmap_cache.popitem(last=False)

    def _ensure_tile_scale_cache_capacity(self) -> None:
        cap = max(32, min(128, max(1, len(self._history)) * 2))
        for tile in self.tiles:
            tile.set_scale_cache_capacity(cap)

    def _render_step(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._history):
            return
        self._step_idx = idx
        self._ensure_tile_scale_cache_capacity()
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
                glow_token: int | None = None
                attn_map = None
                if self._active_attn_token is not None and self._active_attn_token < len(self._token_maps):
                    maps = self._token_maps[self._active_attn_token]["maps"]
                    if i < maps.shape[0]:
                        glow_token = self._active_attn_token
                        attn_map = maps[i]
                key = (self._cache_generation, idx, i, glow_token)
                pix = self._step_pixmap_cache.get(key)
                if pix is None:
                    im = imgs[i]
                    if attn_map is not None:
                        im = blend_attention(im, attn_map, opacity=0.6)
                    pix = pil_to_qpixmap(im)
                    self._cache_step_pixmap(key, pix)
                else:
                    self._step_pixmap_cache.move_to_end(key)
                cap = self._active_labels[i] if i < len(self._active_labels) else ""
                tile.set_progress(prog)
                tile.set_pixmap(pix, cap, fast_scale=is_live, morph=do_morph)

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

    def _get_current_step_pils(self) -> list[Image.Image]:
        if not self._history or not (0 <= self._step_idx < len(self._history)):
            return []
        return list(self._history[self._step_idx].get("pil_images") or [])

    def _tile_seed(self, tile_idx: int) -> int | None:
        if 0 <= tile_idx < len(self._active_seeds):
            return int(self._active_seeds[tile_idx])
        sv = int(self.spin_seed.value())
        return sv if sv >= 0 else None

    def _build_export_metadata(self, im: Image.Image, tile_idx: int) -> dict[str, Any]:
        model_id = self.selected_model_id() or str(getattr(self.engine, "model_id", "") or "")
        w, h = im.size
        meta: dict[str, Any] = {
            "prompt": self.edit_prompt.text().strip(),
            "negative_prompt": self.edit_neg.text().strip(),
            "seed": self._tile_seed(tile_idx),
            "steps": int(self.spin_steps.value()),
            "guidance_scale": float(self.spin_cfg.value()),
            "scheduler": str(self.combo_sampler.currentData() or "euler"),
            "width": int(w),
            "height": int(h),
            "model_id": model_id,
            "tile_index": int(tile_idx),
        }
        return meta

    def save_png(self) -> None:
        imgs = self._get_current_step_pils()
        if not imgs:
            return
        tile_idx = min(self._selected_tile, len(imgs) - 1)
        im = imgs[tile_idx]
        meta = self._build_export_metadata(im, tile_idx)
        slug_src = meta["prompt"] or Path(meta["model_id"]).stem or "magic_mirror"
        default_path = build_export_path(
            CATEGORY_IMAGES,
            ExportNameSpec(
                slug_source=slug_src,
                ext="png",
                seed=meta.get("seed"),
                fallback="magic_mirror",
            ),
        )
        path, _ = QFileDialog.getSaveFileName(self, "Save Picture", default_path, "PNG Image (*.png)")
        if not path:
            return
        self.btn_save_img.setEnabled(False)

        def _on_saved(dest: Path) -> None:
            set_export_dir(CATEGORY_IMAGES, dest)
            self.toast_requested.emit(f"Saved {dest.name}")

        submit_save_image(
            im,
            path,
            metadata=meta,
            owner=self,
            key="save_png",
            save_fn=safe_save_image,
            on_success=_on_saved,
            on_error=lambda info: self.recovery_requested.emit(info, self.save_png),
            on_finally=lambda: self.btn_save_img.setEnabled(True),
        )

    def save_all_pngs(self) -> None:
        imgs = self._get_current_step_pils()
        if not imgs:
            self.toast_requested.emit("Generate an image first before saving all tiles")
            return
        start_dir = str(get_export_dir(CATEGORY_IMAGES))
        folder = QFileDialog.getExistingDirectory(self, "Save All Grid Tiles", start_dir)
        if not folder:
            return
        dest_dir = Path(folder)
        batch_ts = datetime.now()
        items: list[tuple[Image.Image, Path, dict[str, Any]]] = []
        for idx, im in enumerate(imgs):
            meta = self._build_export_metadata(im, idx)
            slug_src = meta["prompt"] or Path(meta["model_id"]).stem or "magic_mirror"
            filename = build_export_filename(
                ExportNameSpec(
                    slug_source=slug_src,
                    ext="png",
                    suffix=f"tile{idx + 1}",
                    seed=meta.get("seed"),
                    timestamp=batch_ts,
                    fallback="magic_mirror",
                )
            )
            items.append((im, dest_dir / filename, meta))

        self.btn_save_all.setEnabled(False)

        def _on_batch_complete(result: BatchSaveResult) -> None:
            if result.saved_count > 0:
                set_export_dir(CATEGORY_IMAGES, dest_dir)
            if result.first_error is not None:
                self.recovery_requested.emit(result.first_error, self.save_all_pngs)
                if result.saved_count > 0:
                    self.toast_requested.emit(
                        f"Saved {result.saved_count}/{result.total_count} tiles to {dest_dir.name} ({result.failed_count} failed)"
                    )
                return
            label = "tile" if result.saved_count == 1 else "tiles"
            self.toast_requested.emit(f"Saved {result.saved_count} {label} to {dest_dir.name}")

        submit_save_images_batch(
            items,
            owner=self,
            key="save_all_pngs",
            save_fn=safe_save_image,
            on_complete=_on_batch_complete,
            on_finally=lambda: self.btn_save_all.setEnabled(True),
        )
