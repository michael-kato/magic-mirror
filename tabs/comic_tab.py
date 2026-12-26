"""Comic & Character Sheet Tab — Consistent multi-panel Cosmos workflow with Shared KV & Reference Lock."""
from __future__ import annotations

import math
import random
import uuid
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import Qt, Signal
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
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from domain_types import ModelFamily, PreviewDecoder, StreamEventType
from error_recovery import RecoveryInfo, map_exception_to_recovery
from hosted_backend import is_hosted_model_id, is_hosted_status
from logging_utils import record_diagnostic
from native_runtime.consistent_char import compose_comic_page
from native_runtime.nano_flow import BUILTIN_MODEL_PRESETS, is_builtin_model_id
from prompt_probe import get_family_presets

from .common import (
    TILE_ACTION_COMPARE,
    TILE_ACTION_COPY,
    TILE_ACTION_INPUT,
    TILE_ACTION_SAVE,
    TILE_ACTION_SEND_VIDEO,
    BaseWorkspaceTab,
    PictureTile,
    get_shared_ui_task_runner,
    is_video_model_meta,
    pil_to_qpixmap,
    safe_open_image,
    safe_save_image,
    submit_save_image,
)
from .export_service import (
    CATEGORY_COMICS,
    ExportNameSpec,
    build_export_path,
    set_export_dir,
)
from .image_input_guard import ImageInputGuardController
from .settings_store import AppSettingsStore, coerce_tab_settings_args


STORY_PRESETS: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "Character Turnaround Sheet (4 Views)",
        {
            "character": (
                "1girl, solo, short silver-white bob hair, amber eyes, bright yellow bomber jacket with black stripes, "
                "aviator goggles on forehead, black fingerless gloves, comic book illustration, clean ink lineart, cel shaded"
            ),
            "panels": [
                "front view full body character sheet, standing straight, neutral white background, calm expression",
                "three-quarter close-up portrait, slight confident smirk, neutral light background, detailed eyes",
                "side profile view standing ready, neutral white background, clear silhouette and outfit detail",
                "back three-quarter view looking over shoulder, dynamic stance, neutral white background",
            ],
            "style": "concat_rope",
            "consistency": 0.65,
        },
    ),
    (
        "Cyberpunk Action Comic (4 Panels)",
        {
            "character": (
                "1girl, solo, short silver-white bob hair, amber eyes, bright yellow bomber jacket with black stripes, "
                "aviator goggles on forehead, black fingerless gloves, comic book illustration, clean ink lineart, cel shaded"
            ),
            "panels": [
                "front portrait standing straight, neutral studio light, calm focused expression",
                "running fast down a rain-soaked dark neon alley at night, looking back over shoulder, dynamic action",
                "sitting relaxed at a sunny wooden cafe table holding a red coffee mug, warm smile, daylight",
                "leaping dramatically across city rooftops at orange sunset, wide low-angle action shot",
            ],
            "style": "concat_rope",
            "consistency": 0.65,
        },
    ),
    (
        "Fantasy Adventure Comic (4 Panels)",
        {
            "character": (
                "1boy, solo, messy dark brown hair, green eyes, worn leather adventurer coat with brass buckles, "
                "red scarf, holding a lantern, graphic novel ink style, warm painterly cel shading"
            ),
            "panels": [
                "front upper body portrait, neutral light background, determined expression",
                "crouching beside ancient mossy stone ruins examining glowing runes in misty forest",
                "shielding eyes while walking across a windy golden mountain ridge under dramatic clouds",
                "close-up surprised reaction illuminated by warm lantern glow inside a dark cavern",
            ],
            "style": "concat_rope",
            "consistency": 0.65,
        },
    ),
    (
        "6-Panel Action Sequence (Free Pose)",
        {
            "character": (
                "1girl, solo, red ponytail, green eyes, white cropped hoodie, dark denim shorts, red sneakers, "
                "anime comic style, crisp black ink lines, vibrant colors"
            ),
            "panels": [
                "front portrait standing relaxed, neutral background, cheerful smile",
                "spotting something off-screen with wide surprised eyes on a sunny city street",
                "sprinting forward down concrete stairs, wind blowing hair back, motion lines",
                "vaulting cleanly over a metal railing in mid-air, dramatic upward camera angle",
                "landing in a low crouch on a rooftop looking up at the sky, determined expression",
                "close-up triumphant grin with city skyline glowing at sunset behind her",
            ],
            "style": "blend",
            "consistency": 0.65,
        },
    ),
)


class ComicTab(BaseWorkspaceTab):
    """Consistent multi-panel comic book & character turnaround studio for native Cosmos Image models."""

    tab_id = "comic_sheet"
    tab_title = "Comic & Sheet"

    load_model_requested = Signal(str, str, object, object)
    generate_comic_requested = Signal(object)              # dict of comic run kwargs
    cancel_requested = Signal()
    send_frame_to_video_requested = Signal(object, str)    # (PIL, label)
    compare_panel_requested = Signal(str)                  # panel prompt for A/B compare
    toast_requested = Signal(str)

    _ALL_RESOLUTIONS: tuple[tuple[int, int], ...] = (
        (64, 64),
        (96, 96),
        (128, 128),
        (192, 192),
        (256, 256),
        (512, 512),
        (640, 640),
        (640, 448),
        (448, 640),
        (768, 512),
        (512, 768),
    )
    _STYLE_TOOLTIP_ENABLED = (
        "Crisp Comic: razor-sharp backgrounds + tight face/style match (best for 4-panel pages & turnarounds).\n"
        "Free Pose: zero spatial bias (best for extreme angles & cross-page locked reference images)."
    )
    _CONSISTENCY_TOOLTIP_DISABLED = (
        "Cross-panel character consistency, style mode, and reference locking require a local Cosmos Image model — "
        "Built-in NanoFlow CPU renders each panel independently."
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
        self._settings_store: AppSettingsStore = resolved_store
        self._preset_by_id: dict[str, dict[str, Any]] = {}

        self._busy = False
        self._cpu_decode_default: bool = False
        self._is_hosted = False
        self._is_builtin = False
        self._supports_consistency = True
        self._min_size: int | None = None
        self._max_size: int | None = None
        self._panel_edits: list[QLineEdit] = []
        self._tiles: list[PictureTile] = []
        self._final_pils: list[Image.Image] = []
        self._last_seeds: list[int] = []
        self._image_input = ImageInputGuardController(
            self,
            task_key="pick_ref",
            supports_image=True,
            busy=False,
        )
        self._selected_panel = 0

        self._build_ui()
        self._populate_models()
        self._apply_story_preset(STORY_PRESETS[1][0], STORY_PRESETS[1][1], silent=True)

    @property
    def _ref_pil(self) -> Image.Image | None:
        return self._image_input.image

    @_ref_pil.setter
    def _ref_pil(self, value: Image.Image | None) -> None:
        self._image_input.image = value

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(8)

        # 1) Top Controls Bar (Model + Character Identity + Consistency Controls)
        top = QFrame()
        top.setObjectName("PromptBar")
        tl = QVBoxLayout(top)
        tl.setContentsMargins(10, 7, 10, 7)
        tl.setSpacing(6)

        # Row 0: Cosmos Model + Story Presets + Generate
        r0 = QHBoxLayout()
        r0.setSpacing(8)
        mlbl = QLabel("Model")
        mlbl.setObjectName("MutedText")
        self.combo_model = QComboBox()
        self.combo_model.setAccessibleName("Comic model selector")
        self.combo_model.setMinimumWidth(240)
        self.combo_model.currentIndexChanged.connect(lambda _idx: self._sync_hosted_capability_state())
        mlbl.setBuddy(self.combo_model)
        self.btn_load = QPushButton("Load Model")
        self.btn_load.setObjectName("TealBtn")
        self.btn_load.setAccessibleName("Load selected Cosmos model")
        self.btn_load.clicked.connect(self._on_load_clicked)

        self.btn_presets = QPushButton("Comic / Sheet Presets ▾")
        self.btn_presets.setObjectName("PresetPill")
        self.btn_presets.setAccessibleName("Choose comic or sheet preset")
        self.btn_presets.clicked.connect(self._show_story_presets_menu)

        self.btn_gen = QPushButton("Generate Panels")
        self.btn_gen.setObjectName("PrimaryBtn")
        self.btn_gen.setAccessibleName("Generate comic panels")
        self.btn_gen.setMinimumWidth(134)
        self.btn_gen.clicked.connect(self._on_generate_clicked)

        r0.addWidget(mlbl)
        r0.addWidget(self.combo_model, 1)
        r0.addWidget(self.btn_load)
        r0.addWidget(self.btn_presets)
        r0.addWidget(self.btn_gen)
        tl.addLayout(r0)

        # Row 1: Shared Character & Art Style Identity
        r1 = QHBoxLayout()
        r1.setSpacing(8)
        clbl = QLabel("Character + Style")
        clbl.setObjectName("MutedText")
        self.edit_char = QLineEdit()
        self.edit_char.setAccessibleName("Shared character and art style prompt")
        self.edit_char.setPlaceholderText("Shared character appearance, outfit & art style kept identical across every panel…")
        self.edit_char.returnPressed.connect(self._on_generate_clicked)
        clbl.setBuddy(self.edit_char)
        r1.addWidget(clbl)
        r1.addWidget(self.edit_char, 1)
        tl.addLayout(r1)

        # Row 2: Consistency Mode, Slider, Panel Count, Size, Steps, CFG, Seed
        r2 = QHBoxLayout()
        r2.setSpacing(8)

        lbl_mode = QLabel("Mode")
        lbl_mode.setObjectName("MutedText")
        self.combo_style = QComboBox()
        self.combo_style.setAccessibleName("Consistency mode")
        self.combo_style.addItem("Crisp Comic (Shared KV)", "concat_rope")
        self.combo_style.addItem("Free Pose (Position-Free)", "blend")
        self.combo_style.setToolTip(self._STYLE_TOOLTIP_ENABLED)
        self.combo_style.setFixedWidth(182)
        lbl_mode.setBuddy(self.combo_style)

        self.lbl_cons = QLabel("Consistency: 65%")
        self.lbl_cons.setObjectName("MutedText")
        self.lbl_cons.setFixedWidth(104)
        self.slider_cons = QSlider(Qt.Orientation.Horizontal)
        self.slider_cons.setAccessibleName("Character consistency strength")
        self.slider_cons.setRange(0, 100)
        self.slider_cons.setValue(65)
        self.slider_cons.setFixedWidth(110)
        self.slider_cons.valueChanged.connect(lambda v: self.lbl_cons.setText(f"Consistency: {v}%"))
        self.lbl_cons.setBuddy(self.slider_cons)

        lbl_n = QLabel("Panels")
        lbl_n.setObjectName("MutedText")
        self.combo_count = QComboBox()
        self.combo_count.setAccessibleName("Number of comic panels")
        for n in (1, 2, 4, 6):
            self.combo_count.addItem(f"{n}", n)
        idx_default_cnt = self.combo_count.findData(4)
        if idx_default_cnt >= 0:
            self.combo_count.setCurrentIndex(idx_default_cnt)  # 4 panels default
        self.combo_count.setFixedWidth(52)
        self.combo_count.currentIndexChanged.connect(self._on_panel_count_changed)
        lbl_n.setBuddy(self.combo_count)

        lbl_res = QLabel("Panel Size")
        lbl_res.setObjectName("MutedText")
        self.combo_res = QComboBox()
        self.combo_res.setAccessibleName("Panel resolution")
        for w, h in self._ALL_RESOLUTIONS:
            self.combo_res.addItem(f"{w}×{h}", (w, h))
        for i in range(self.combo_res.count()):
            if self.combo_res.itemData(i) == (512, 512):
                self.combo_res.setCurrentIndex(i)
                break
        self.combo_res.setFixedWidth(96)
        lbl_res.setBuddy(self.combo_res)

        lbl_st = QLabel("Steps")
        lbl_st.setObjectName("MutedText")
        self.spin_steps = QSpinBox()
        self.spin_steps.setAccessibleName("Comic panel inference steps")
        self.spin_steps.setRange(4, 40)
        self.spin_steps.setValue(16)
        self.spin_steps.setFixedWidth(54)
        lbl_st.setBuddy(self.spin_steps)

        lbl_cfg = QLabel("CFG")
        lbl_cfg.setObjectName("MutedText")
        self.spin_cfg = QDoubleSpinBox()
        self.spin_cfg.setAccessibleName("Comic guidance scale CFG")
        self.spin_cfg.setRange(1.0, 12.0)
        self.spin_cfg.setSingleStep(0.5)
        self.spin_cfg.setValue(4.5)
        self.spin_cfg.setFixedWidth(60)
        lbl_cfg.setBuddy(self.spin_cfg)

        lbl_sd = QLabel("Seed")
        lbl_sd.setObjectName("MutedText")
        self.spin_seed = QSpinBox()
        self.spin_seed.setAccessibleName("Comic generation seed")
        self.spin_seed.setRange(-1, 2147483647)
        self.spin_seed.setValue(-1)
        self.spin_seed.setSpecialValueText("Random")
        self.spin_seed.setFixedWidth(84)
        lbl_sd.setBuddy(self.spin_seed)

        r2.addWidget(lbl_mode)
        r2.addWidget(self.combo_style)
        r2.addWidget(self.lbl_cons)
        r2.addWidget(self.slider_cons)
        r2.addWidget(lbl_n)
        r2.addWidget(self.combo_count)
        r2.addWidget(lbl_res)
        r2.addWidget(self.combo_res)
        r2.addWidget(lbl_st)
        r2.addWidget(self.spin_steps)
        r2.addWidget(lbl_cfg)
        r2.addWidget(self.spin_cfg)
        r2.addWidget(lbl_sd)
        r2.addWidget(self.spin_seed)
        r2.addStretch(1)
        tl.addLayout(r2)

        # Row 3: Cross-Page Reference Character Anchor Strip + Negative Prompt
        r3 = QHBoxLayout()
        r3.setSpacing(8)
        self.lbl_ref_thumb = QLabel("AUTO")
        self.lbl_ref_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_ref_thumb.setFixedSize(40, 28)
        self.lbl_ref_thumb.setStyleSheet("background:#0b0e18; border:1px solid #242e48; border-radius:6px; color:#7786a8; font-size:9px;")
        self.lbl_ref_info = QLabel("Anchor: Panel 1 (self-anchored — lock any panel to carry character to Page 2+)")
        self.lbl_ref_info.setObjectName("MutedText")

        self.btn_pick_ref = QPushButton("Pick Ref Image…")
        self.btn_pick_ref.setObjectName("GhostBtn")
        self.btn_pick_ref.setAccessibleName("Pick reference character image")
        self.btn_pick_ref.clicked.connect(self._on_pick_ref)
        self._image_input.register_picker_buttons(self.btn_pick_ref)

        self.btn_lock_sel = QPushButton("📌 Lock Selected Panel")
        self.btn_lock_sel.setObjectName("GhostBtn")
        self.btn_lock_sel.setAccessibleName("Lock selected panel as reference")
        self.btn_lock_sel.setEnabled(False)
        self.btn_lock_sel.clicked.connect(self._on_lock_selected_panel)

        self.btn_clear_ref = QPushButton("Clear Ref")
        self.btn_clear_ref.setObjectName("GhostBtn")
        self.btn_clear_ref.setAccessibleName("Clear locked reference image")
        self.btn_clear_ref.setVisible(False)
        self.btn_clear_ref.clicked.connect(self._on_clear_ref)

        r3.addWidget(self.lbl_ref_thumb)
        r3.addWidget(self.lbl_ref_info, 1)
        r3.addWidget(self.btn_pick_ref)
        r3.addWidget(self.btn_lock_sel)
        r3.addWidget(self.btn_clear_ref)
        tl.addLayout(r3)
        root.addWidget(top)

        # 2) Main Split: Left = Per-Panel Prompts + Neg; Right = Live Multi-Panel Canvas
        body = QHBoxLayout()
        body.setSpacing(10)

        left_card = QFrame()
        left_card.setObjectName("SidePanel")
        left_card.setFixedWidth(360)
        ll = QVBoxLayout(left_card)
        ll.setContentsMargins(10, 10, 10, 10)
        ll.setSpacing(6)

        hdr_p = QLabel("Per-Panel Scene, Pose & Action")
        hdr_p.setObjectName("SectionTitle")
        ll.addWidget(hdr_p)

        self.panel_prompt_box = QWidget()
        self.panel_prompt_box.setObjectName("PanelPromptBox")
        self.panel_prompt_box.setStyleSheet("#PanelPromptBox { background: transparent; }")
        self.panel_prompt_lay = QVBoxLayout(self.panel_prompt_box)
        self.panel_prompt_lay.setContentsMargins(0, 0, 0, 0)
        self.panel_prompt_lay.setSpacing(6)

        self.panel_prompt_scroll = QScrollArea()
        self.panel_prompt_scroll.setWidgetResizable(True)
        self.panel_prompt_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.panel_prompt_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.panel_prompt_scroll.setWidget(self.panel_prompt_box)
        ll.addWidget(self.panel_prompt_scroll, 1)

        neg_lbl = QLabel("Avoid (Negative Prompt)")
        neg_lbl.setObjectName("MutedText")
        self.edit_neg = QLineEdit(get_family_presets(ModelFamily.COSMOS_IMAGE)["default_negative"])
        self.edit_neg.setAccessibleName("Comic negative prompt")
        neg_lbl.setBuddy(self.edit_neg)
        ll.addWidget(neg_lbl)
        ll.addWidget(self.edit_neg)

        dec_row = QHBoxLayout()
        dec_row.setSpacing(6)
        dec_lbl = QLabel("Decoder")
        dec_lbl.setObjectName("MutedText")
        self.combo_decoder = QComboBox()
        self.combo_decoder.addItem("Auto (Full VAE on GPU / CPU Decode)", PreviewDecoder.LATENT_RGB)
        self.combo_decoder.addItem("CPU Decode (No VAE)", PreviewDecoder.TINY_CPU)
        self.combo_decoder.addItem("Full VAE (Exact)", PreviewDecoder.VAE)
        dec_row.addWidget(dec_lbl)
        dec_row.addWidget(self.combo_decoder, 1)
        ll.addLayout(dec_row)

        self.chk_labels = QCheckBox("Stamp panel labels on exported page")
        self.chk_labels.setAccessibleName("Stamp panel labels on exported page")
        self.chk_labels.setChecked(False)
        ll.addWidget(self.chk_labels)

        exp_row = QHBoxLayout()
        exp_row.setSpacing(6)
        self.btn_save_page = QPushButton("Save Page PNG")
        self.btn_save_page.setObjectName("PrimaryBtn")
        self.btn_save_page.setAccessibleName("Save comic page as PNG")
        self.btn_save_page.setEnabled(False)
        self.btn_save_page.clicked.connect(self._on_save_page)

        self.btn_to_vid = QPushButton("→ Video I2V")
        self.btn_to_vid.setObjectName("TealBtn")
        self.btn_to_vid.setAccessibleName("Animate selected panel in Video tab")
        self.btn_to_vid.setEnabled(False)
        self.btn_to_vid.setToolTip("Send the selected consistent character panel directly to Video Generation (I2V)")
        self.btn_to_vid.clicked.connect(self._on_send_selected_to_video)

        exp_row.addWidget(self.btn_save_page, 1)
        exp_row.addWidget(self.btn_to_vid, 1)
        ll.addLayout(exp_row)

        self.lbl_status = QLabel("Pick a local model or Built-in CPU and click Generate Panels.")
        self.lbl_status.setObjectName("CardSub")
        self.lbl_status.setWordWrap(True)
        ll.addWidget(self.lbl_status)

        body.addWidget(left_card)

        # Right: Multi-panel live canvas
        self.grid_host = QWidget()
        self.grid_lay = QGridLayout(self.grid_host)
        self.grid_lay.setContentsMargins(0, 0, 0, 0)
        self.grid_lay.setSpacing(8)
        body.addWidget(self.grid_host, 1)
        root.addLayout(body, 1)

        self._rebuild_panel_slots(4)

    # ------------------------------------------------------------------
    # Model & Panel Slot Management
    # ------------------------------------------------------------------

    _HOSTED_COMIC_TOOLTIP = (
        "Comic & Sheet requires a local Cosmos Image model and cannot run on a remote hosted model — "
        "download a local model via '⬇ Get Models'."
    )

    def _sync_hosted_capability_state(self) -> None:
        mid = self.selected_model_id()
        blocked = self._is_hosted and (not mid or is_hosted_model_id(mid))
        if self._busy:
            self.btn_gen.setEnabled(True)
            self.btn_gen.setToolTip("Stop current comic generation")
            return
        self.btn_gen.setEnabled(not blocked)
        self.btn_gen.setToolTip(self._HOSTED_COMIC_TOOLTIP if blocked else "")

    def _apply_device_defaults(self, status: dict[str, Any], *, force_gpu_restore: bool = False) -> None:
        """Apply tiny CPU comic defaults when entering CPU mode or restore GPU defaults on GPU mode."""
        is_cpu_default = bool(
            status.get(
                "cpu_decode_default",
                str(status.get("device") or "").strip().lower() == "cpu" and not is_hosted_status(status),
            )
        )
        was_cpu_default = self._cpu_decode_default
        self._cpu_decode_default = is_cpu_default

        if not is_cpu_default and not was_cpu_default and not force_gpu_restore and self.combo_decoder.currentData() != PreviewDecoder.TINY_CPU:
            return

        mid = str(status.get("model_id") or self.selected_model_id() or "")
        saved = self._settings_store.get_model_settings(mid) if mid else {}

        target_dec = PreviewDecoder.TINY_CPU if is_cpu_default else PreviewDecoder.LATENT_RGB
        target_res = (512, 512)
        target_steps = 8 if is_cpu_default else 16
        target_panels = 4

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

        if "steps" not in saved:
            self.spin_steps.blockSignals(True)
            self.spin_steps.setValue(target_steps)
            self.spin_steps.blockSignals(False)

        if "panels" not in saved and "panel_count" not in saved:
            idx_cnt = self.combo_count.findData(target_panels)
            if idx_cnt >= 0 and self.combo_count.currentIndex() != idx_cnt:
                self.combo_count.setCurrentIndex(idx_cnt)

    def _sync_consistency_controls(self) -> None:
        can_cons = (not self._busy) and self._supports_consistency
        self.combo_style.setEnabled(can_cons)
        self.combo_style.setToolTip(
            self._STYLE_TOOLTIP_ENABLED if self._supports_consistency else self._CONSISTENCY_TOOLTIP_DISABLED
        )
        self.slider_cons.setEnabled(can_cons)
        self.slider_cons.setToolTip("" if self._supports_consistency else self._CONSISTENCY_TOOLTIP_DISABLED)
        self.btn_pick_ref.setEnabled(can_cons)
        self.btn_pick_ref.setToolTip("" if self._supports_consistency else self._CONSISTENCY_TOOLTIP_DISABLED)
        self.btn_clear_ref.setEnabled(can_cons)
        self.btn_clear_ref.setToolTip("" if self._supports_consistency else self._CONSISTENCY_TOOLTIP_DISABLED)
        self.btn_lock_sel.setEnabled(self._supports_consistency and bool(self._final_pils))
        self.btn_lock_sel.setToolTip("" if self._supports_consistency else self._CONSISTENCY_TOOLTIP_DISABLED)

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
        cur_w, cur_h = (int(cur_data[0]), int(cur_data[1])) if isinstance(cur_data, tuple) and len(cur_data) == 2 else (512, 512)

        self.combo_res.blockSignals(True)
        self.combo_res.clear()
        for w, h in allowed:
            self.combo_res.addItem(f"{w}×{h}", (w, h))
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
                f"Panel resolution is limited to {lo}–{hi}px for Built-in NanoFlow CPU — load a local Cosmos Image model for higher resolutions."
            )
        else:
            self.combo_res.setToolTip("")

    def on_model_loaded(self, status: dict[str, Any]) -> None:
        """Sync hosted/builtin capability gating and auto-select Tiny CPU or GPU comic defaults."""
        caps = status.get("capabilities") or {}
        is_hosted = is_hosted_status(status)
        is_builtin = bool(caps.get("is_builtin")) or is_builtin_model_id(str(status.get("model_id") or ""))
        self._is_hosted = is_hosted
        self._is_builtin = is_builtin
        self._supports_consistency = bool(caps.get("supports_consistency", not (is_hosted or is_builtin)))
        min_size = caps.get("min_size", 64 if is_builtin else None)
        max_size = caps.get("max_size", 256 if is_builtin else None)
        self._apply_size_bounds(min_size, max_size)
        self._sync_consistency_controls()
        self._sync_hosted_capability_state()
        if self._is_hosted and not self.selected_model_id():
            self.lbl_status.setText(
                "Free Hosted model active — Comic & Sheet requires a local Cosmos Image model. "
                "Download one via '⬇ Get Models'."
            )
        elif self._is_builtin:
            self.lbl_status.setText(
                "Built-in NanoFlow CPU active (offline, up to 256×256) — "
                "panels render independently without Cosmos character consistency."
            )
        elif not self._is_hosted:
            self.lbl_status.setText("Load any native Cosmos Image checkpoint and click Generate Panels.")
        self._apply_device_defaults(status, force_gpu_restore=False)

    def on_model_unloaded(self, status: dict[str, Any] | None = None) -> None:
        """Reset hosted capability gating and restore idle status prompt."""
        self._is_hosted = False
        self._sync_hosted_capability_state()
        self.lbl_status.setText("Load any native Cosmos Image checkpoint and click Generate Panels.")

    def on_device_changed(self, status: dict[str, Any]) -> None:
        """Sync Tiny CPU or GPU comic defaults immediately when switching execution device."""
        self._apply_device_defaults(status, force_gpu_restore=True)

    def set_local_assets(self, local_assets: dict[str, Any]) -> None:
        was_loaded = self._assets_loaded
        prev_mid = self.selected_model_id()
        self._local_assets = local_assets
        self._assets_loaded = True
        if not was_loaded and is_builtin_model_id(prev_mid) and (local_assets.get("models") or []):
            prev_mid = ""
        self._populate_models(preserve_selection=prev_mid)

    def _populate_models(self, preserve_selection: str = "") -> None:
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        self._preset_by_id.clear()
        all_m = list(self._local_assets.get("models") or [])
        cosmos_m = [m for m in all_m if m.get("family") == ModelFamily.COSMOS_IMAGE]
        other_m = [m for m in all_m if m.get("family") != ModelFamily.COSMOS_IMAGE and not is_video_model_meta(m)]
        for m in cosmos_m + other_m:
            self.combo_model.addItem(m["name"], m["id"])
            self._preset_by_id[m["id"]] = m
        if self._assets_loaded:
            if self.combo_model.count() > 0:
                self.combo_model.insertSeparator(self.combo_model.count())
            for bpreset in BUILTIN_MODEL_PRESETS:
                self._preset_by_id[bpreset["id"]] = bpreset
                self.combo_model.addItem(bpreset["name"], bpreset["id"])
        if preserve_selection:
            idx = self.combo_model.findData(preserve_selection)
            if idx >= 0:
                self.combo_model.setCurrentIndex(idx)
        self.combo_model.blockSignals(False)
        self._sync_hosted_capability_state()

    def selected_model_id(self) -> str:
        return str(self.combo_model.currentData() or "")

    def select_model_by_id(self, model_id: str) -> bool:
        idx = self.combo_model.findData(model_id)
        if idx >= 0:
            self.combo_model.setCurrentIndex(idx)
            return True
        return False

    def _rebuild_panel_slots(self, count: int) -> None:
        old_texts = [e.text() for e in self._panel_edits]
        while self.panel_prompt_lay.count():
            item = self.panel_prompt_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self._panel_edits.clear()

        for i in range(count):
            row_w = QWidget()
            rl = QVBoxLayout(row_w)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.setSpacing(2)
            tag = "Panel 1 (Anchor)" if (i == 0 and self._ref_pil is None) else f"Panel {i + 1}"
            lbl = QLabel(tag)
            lbl.setObjectName("MutedText")
            ed = QLineEdit(old_texts[i] if i < len(old_texts) else "")
            ed.setCursorPosition(0)
            ed.setAccessibleName(f"Panel {i + 1} scene and pose prompt")
            ed.setPlaceholderText(f"Scene, pose, expression & camera for panel {i + 1}…")
            ed.returnPressed.connect(self._on_generate_clicked)
            lbl.setBuddy(ed)
            rl.addWidget(lbl)
            rl.addWidget(ed)
            self.panel_prompt_lay.addWidget(row_w)
            self._panel_edits.append(ed)
        self.panel_prompt_lay.addStretch(1)
        self._wire_tab_order()

        # Rebuild preview tiles
        while self.grid_lay.count():
            item = self.grid_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._tiles.clear()
        self._final_pils.clear()
        self.btn_save_page.setEnabled(False)
        self.btn_lock_sel.setEnabled(False)
        self.btn_to_vid.setEnabled(False)
        cols = 1 if count == 1 else (2 if count <= 4 else 3)
        for i in range(count):
            tile = PictureTile(i, placeholder=f"Panel {i + 1}")
            tile.clicked.connect(self._on_tile_clicked)
            tile.double_clicked.connect(self._save_panel)
            tile.context_action.connect(self._on_tile_context)
            self.grid_lay.addWidget(tile, i // cols, i % cols)
            self._tiles.append(tile)
        self._selected_panel = 0
        if self._tiles:
            self._tiles[0].set_selected(True)

    def _wire_tab_order(self) -> None:
        tab_chain: list[QWidget] = [
            self.combo_model,
            self.btn_load,
            self.btn_presets,
            self.btn_gen,
            self.edit_char,
            self.combo_style,
            self.slider_cons,
            self.combo_count,
            self.combo_res,
            self.spin_steps,
            self.spin_cfg,
            self.spin_seed,
            self.btn_pick_ref,
            self.btn_lock_sel,
            self.btn_clear_ref,
            *self._panel_edits,
            self.edit_neg,
            self.chk_labels,
            self.btn_save_page,
            self.btn_to_vid,
        ]
        for first, second in zip(tab_chain, tab_chain[1:], strict=False):
            self.setTabOrder(first, second)

    def _on_panel_count_changed(self) -> None:
        if self._busy:
            return
        n = int(self.combo_count.currentData() or 4)
        self._rebuild_panel_slots(n)

    def _show_story_presets_menu(self) -> None:
        menu = QMenu(self)
        for name, cfg in STORY_PRESETS:
            act = menu.addAction(name)
            act.triggered.connect(lambda _c=False, nm=name, c=cfg: self._apply_story_preset(nm, c))
        menu.exec(self.btn_presets.mapToGlobal(self.btn_presets.rect().bottomLeft()))

    def _apply_story_preset(self, name: str, cfg: dict[str, Any], silent: bool = False) -> None:
        if self._busy:
            return
        panels = list(cfg.get("panels") or [])
        n = len(panels)
        self.combo_count.blockSignals(True)
        for i in range(self.combo_count.count()):
            if int(self.combo_count.itemData(i)) == n:
                self.combo_count.setCurrentIndex(i)
                break
        self.combo_count.blockSignals(False)
        self._rebuild_panel_slots(n)

        self.edit_char.setText(str(cfg.get("character", "")))
        self.edit_char.setCursorPosition(0)
        for i, txt in enumerate(panels):
            if i < len(self._panel_edits):
                self._panel_edits[i].setText(str(txt))
                self._panel_edits[i].setCursorPosition(0)
        st = str(cfg.get("style", "concat_rope"))
        if self.combo_style.isEnabled():
            for i in range(self.combo_style.count()):
                if self.combo_style.itemData(i) == st:
                    self.combo_style.setCurrentIndex(i)
                    break
        if "consistency" in cfg and self.slider_cons.isEnabled():
            self.slider_cons.setValue(int(round(float(cfg["consistency"]) * 100)))
        if not silent:
            self.toast_requested.emit(f"Loaded preset: {name}")

    # ------------------------------------------------------------------
    # Reference Locking, Events & Exports
    # ------------------------------------------------------------------

    def set_reference_image(self, pil_img: Image.Image, label: str = "Locked character") -> None:
        stored = self._image_input.set_image(pil_img)
        self._sync_consistency_controls()
        pix = pil_to_qpixmap(stored).scaled(
            38, 26, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.lbl_ref_thumb.setText("")
        self.lbl_ref_thumb.setPixmap(pix)
        self.lbl_ref_info.setText(f"Locked Reference: {label} (cross-page character continuity active)")
        self.btn_clear_ref.setVisible(True)
        # Position-free blend works cleanest for cross-page external reference images
        for i in range(self.combo_style.count()):
            if self.combo_style.itemData(i) == "blend":
                self.combo_style.setCurrentIndex(i)
                break

    def _on_pick_ref(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Pick Character Reference Image", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if not path:
            return
        file_name = Path(path).name
        self._image_input.load_file(
            path,
            convert_rgb=True,
            open_fn=safe_open_image,
            on_success=lambda img, name=file_name: self.set_reference_image(img, name),
            on_error=lambda info: self.recovery_requested.emit(info, self._on_pick_ref),
            on_finally=self._sync_consistency_controls,
        )

    def _on_lock_selected_panel(self) -> None:
        if 0 <= self._selected_panel < len(self._final_pils):
            self.set_reference_image(self._final_pils[self._selected_panel], f"Panel {self._selected_panel + 1}")
            self.toast_requested.emit(f"Locked Panel {self._selected_panel + 1} as cross-page character reference")

    def _on_clear_ref(self) -> None:
        self._image_input.clear()
        self._sync_consistency_controls()
        self.lbl_ref_thumb.setPixmap(pil_to_qpixmap(Image.new("RGB", (1, 1), (11, 14, 24))))
        self.lbl_ref_thumb.setText("AUTO")
        self.lbl_ref_info.setText("Anchor: Panel 1 (self-anchored — lock any panel to carry character to Page 2+)")
        self.btn_clear_ref.setVisible(False)

    def _on_load_clicked(self) -> None:
        if self._busy:
            return
        mid = self.selected_model_id()
        if not mid:
            msg = (
                "No local Cosmos Image checkpoint found. Place a .safetensors model in "
                "~/models (or models/) or click '⬇ Get Models' in the top bar."
            )
            self.lbl_status.setText(msg)
            self.toast_requested.emit(msg)
            return
        self.load_model_requested.emit(mid, "auto", None, None)

    def trigger_primary_action(self) -> bool:
        self._on_generate_clicked()
        return True

    def trigger_save(self) -> bool:
        self._on_save_page()
        return True

    def prompt_redaction_texts(self) -> list[str]:
        texts: list[str] = []
        for widget in (getattr(self, "edit_char", None), getattr(self, "edit_neg", None), *getattr(self, "_panel_edits", ())):
            if widget is not None and hasattr(widget, "text"):
                txt = str(widget.text() or "").strip()
                if len(txt) >= 3:
                    texts.append(txt)
        return texts

    def _on_generate_clicked(self) -> None:
        if self._busy:
            self.cancel_requested.emit()
            return
        char_txt = self.edit_char.text().strip()
        raw_scenes = [e.text().strip() for e in self._panel_edits]
        if not char_txt and not any(raw_scenes):
            self.edit_char.setFocus()
            return
        panel_prompts = [
            (f"{char_txt}, {sc}" if (char_txt and sc) else (char_txt or sc))
            for sc in raw_scenes
        ]
        base_seed = int(self.spin_seed.value())
        if base_seed < 0:
            base_seed = random.SystemRandom().randint(0, 2**31 - 1000)
        seeds = [base_seed + i * 101 for i in range(len(panel_prompts))]
        w, h = self.combo_res.currentData() or (512, 512)
        kw = {
            "run_id": uuid.uuid4().hex[:10],
            "model_id": self.selected_model_id(),
            "character_prompt": char_txt,
            "panel_prompts": panel_prompts,
            "negative_prompt": self.edit_neg.text().strip(),
            "seeds": seeds,
            "width": int(w),
            "height": int(h),
            "steps": int(self.spin_steps.value()),
            "cfg": float(self.spin_cfg.value()),
            "consistency": float(self.slider_cons.value()) / 100.0,
            "style": str(self.combo_style.currentData() or "concat_rope"),
            "preview_decoder": str(self.combo_decoder.currentData() or PreviewDecoder.LATENT_RGB),
            "reference_pil": self._image_input.payload_image(),
        }
        self._final_pils = []
        self._last_seeds = list(seeds)
        self.btn_save_page.setEnabled(False)
        self.btn_lock_sel.setEnabled(False)
        self.btn_to_vid.setEnabled(False)
        self.generate_comic_requested.emit(kw)

    def on_busy_changed(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self.btn_gen.setText("Stop")
            self.btn_gen.setObjectName("StopBtn")
        else:
            self.btn_gen.setText("Generate Panels")
            self.btn_gen.setObjectName("PrimaryBtn")
        self.btn_gen.style().unpolish(self.btn_gen)
        self.btn_gen.style().polish(self.btn_gen)
        for ctrl in (
            self.btn_load,
            self.btn_presets,
            self.combo_count,
            self.combo_model,
            self.combo_res,
            self.btn_clear_ref,
        ):
            ctrl.setEnabled(not busy)
        self._image_input.set_busy(busy)
        self._sync_consistency_controls()
        self._sync_hosted_capability_state()

    def handle_comic_event(self, ev: dict[str, Any]) -> None:
        t = ev.get("type")
        if t == StreamEventType.STATUS:
            msg = str(ev.get("message") or "").strip()
            if msg:
                self.lbl_status.setText(msg)
            return
        if t == StreamEventType.STEP:
            imgs = ev.get("pil_images") or []
            step = ev.get("step", 0)
            tot = ev.get("total_steps", 0)
            stage = str(ev.get("stage", ""))
            dec = str(ev.get("decoder") or "")
            dec_part = f" · {dec}" if dec else ""
            is_live = stage != "final"
            prog = (float(step) / float(tot)) if (is_live and tot > 0) else 0.0
            self.lbl_status.setText(f"Step {step}/{tot} · {stage}{dec_part} · {ev.get('step_ms', 0)} ms")
            for i, tile in enumerate(self._tiles):
                if i < len(imgs):
                    tile.set_progress(prog)
                    tile.set_content(imgs[i], f"Panel {i + 1}", fast_scale=is_live, morph=False)
            if not is_live and imgs:
                self._final_pils = list(imgs)
                self.btn_save_page.setEnabled(True)
                self._sync_consistency_controls()
                self.btn_to_vid.setEnabled(True)
                dec_note = f" ({dec})" if dec else ""
                if self._is_builtin or not self._supports_consistency:
                    self.lbl_status.setText(
                        f"Done{dec_note} — {len(imgs)} NanoFlow CPU panels ready (independent offline renders). "
                        "Save the comic page PNG or load a local Cosmos Image model for cross-panel consistency."
                    )
                else:
                    self.lbl_status.setText(
                        f"Done{dec_note} — {len(imgs)} consistent panels ready! Click any panel to lock as Ref or animate in Video I2V."
                    )

    def _on_tile_clicked(self, idx: int) -> None:
        self._selected_panel = idx
        for i, t in enumerate(self._tiles):
            t.set_selected(i == idx)

    def _panel_seed(self, idx: int) -> int | None:
        if 0 <= idx < len(self._last_seeds):
            return int(self._last_seeds[idx])
        sv = int(self.spin_seed.value())
        return sv if sv >= 0 else None

    def _build_comic_metadata(
        self,
        im: Image.Image | None = None,
        *,
        panel_idx: int | None = None,
        cols: int | None = None,
    ) -> dict[str, Any]:
        model_id = self.selected_model_id() or str(getattr(self.engine, "model_id", "") or "")
        char_txt = self.edit_char.text().strip()
        panel_count = max(1, len(self._final_pils) or int(self.combo_count.currentData() or 4))
        w, h = im.size if im is not None else (0, 0)
        meta: dict[str, Any] = {
            "character_prompt": char_txt,
            "negative_prompt": self.edit_neg.text().strip(),
            "steps": int(self.spin_steps.value()),
            "guidance_scale": float(self.spin_cfg.value()),
            "scheduler": str(self.combo_style.currentData() or "concat_rope"),
            "width": int(w),
            "height": int(h),
            "model_id": model_id,
            "panel_count": int(panel_count),
        }
        if panel_idx is not None:
            scene_txt = self._panel_edits[panel_idx].text().strip() if 0 <= panel_idx < len(self._panel_edits) else ""
            meta["prompt"] = self._panel_prompt_text(panel_idx)
            meta["panel_prompt"] = scene_txt
            meta["panel_index"] = int(panel_idx + 1)
            meta["panel_layout"] = f"panel {panel_idx + 1} of {panel_count}"
            meta["seed"] = self._panel_seed(panel_idx)
        else:
            panel_prompts = [e.text().strip() for e in self._panel_edits[:panel_count]]
            eff_cols = cols or (2 if panel_count <= 4 else 3)
            eff_cols = max(1, min(eff_cols, panel_count))
            rows = max(1, math.ceil(panel_count / eff_cols))
            meta["prompt"] = char_txt
            meta["panel_prompt"] = " | ".join(p for p in panel_prompts if p)
            meta["panel_prompts"] = panel_prompts
            meta["panel_layout"] = f"{rows}x{eff_cols} ({panel_count} panels)"
            meta["seed"] = self._panel_seed(0)
            if self._last_seeds:
                meta["seeds"] = list(self._last_seeds)
        return meta

    def _save_panel(self, idx: int) -> None:
        if not (0 <= idx < len(self._final_pils)):
            return
        im = self._final_pils[idx]
        meta = self._build_comic_metadata(im, panel_idx=idx)
        slug_src = meta.get("panel_prompt") or meta.get("character_prompt") or "comic"
        default_path = build_export_path(
            CATEGORY_COMICS,
            ExportNameSpec(
                slug_source=slug_src,
                ext="png",
                suffix=f"panel{idx + 1}",
                seed=meta.get("seed"),
                fallback=f"panel_{idx + 1}",
            ),
        )
        path, _ = QFileDialog.getSaveFileName(self, f"Save Panel {idx + 1}", default_path, "PNG (*.png)")
        if not path:
            return

        def _on_panel_saved(dest: Path) -> None:
            set_export_dir(CATEGORY_COMICS, dest)
            self.toast_requested.emit(f"Saved {dest.name}")

        submit_save_image(
            im,
            path,
            metadata=meta,
            owner=self,
            key=f"save_panel_{idx}",
            save_fn=safe_save_image,
            on_success=_on_panel_saved,
            on_error=lambda info, i=idx: self.recovery_requested.emit(info, lambda idx_retry=i: self._save_panel(idx_retry)),
        )

    def _panel_prompt_text(self, idx: int) -> str:
        char_txt = self.edit_char.text().strip()
        scene_txt = self._panel_edits[idx].text().strip() if 0 <= idx < len(self._panel_edits) else ""
        if char_txt and scene_txt:
            return f"{char_txt}, {scene_txt}"
        return char_txt or scene_txt

    def _on_tile_context(self, idx: int, action: str) -> None:
        self._on_tile_clicked(idx)
        if not (0 <= idx < len(self._final_pils)):
            return
        im = self._final_pils[idx]
        if action == TILE_ACTION_SAVE:
            self._save_panel(idx)
        elif action == TILE_ACTION_COPY:
            QApplication.clipboard().setPixmap(pil_to_qpixmap(im))
            self.toast_requested.emit(f"Copied Panel {idx + 1} to clipboard")
        elif action == TILE_ACTION_INPUT:
            self.set_reference_image(im, f"Panel {idx + 1}")
            self.toast_requested.emit(f"Locked Panel {idx + 1} as character reference")
        elif action == TILE_ACTION_SEND_VIDEO:
            self.send_frame_to_video_requested.emit(im.copy(), f"Comic Panel {idx + 1}")
            self.toast_requested.emit(f"Sent Panel {idx + 1} to Video Start Frame (I2V)")
        elif action == TILE_ACTION_COMPARE:
            self.compare_panel_requested.emit(self._panel_prompt_text(idx))
            self.toast_requested.emit(f"Comparing Panel {idx + 1} vs Original")

    def _on_send_selected_to_video(self) -> None:
        if 0 <= self._selected_panel < len(self._final_pils):
            self.send_frame_to_video_requested.emit(
                self._final_pils[self._selected_panel],
                f"Comic Panel {self._selected_panel + 1}",
            )

    def _on_save_page(self) -> None:
        if not self._final_pils:
            return
        slug_src = self.edit_char.text().strip() or "comic_page"
        default_path = build_export_path(
            CATEGORY_COMICS,
            ExportNameSpec(
                slug_source=slug_src,
                ext="png",
                suffix="page",
                seed=self._panel_seed(0),
                fallback="comic_page",
            ),
        )
        path, _ = QFileDialog.getSaveFileName(self, "Save Composed Comic Page", default_path, "PNG (*.png)")
        if not path:
            return
        panels = list(self._final_pils)
        cols = 2 if len(panels) <= 4 else 3
        labels = [f"Panel {i + 1}" for i in range(len(panels))] if self.chk_labels.isChecked() else None
        meta = self._build_comic_metadata(None, cols=cols)
        dest = Path(path)
        self.btn_save_page.setEnabled(False)

        def _compose_and_save() -> RecoveryInfo | None:
            page = compose_comic_page(panels, cols=cols, labels=labels)
            w, h = page.size
            meta["width"] = int(w)
            meta["height"] = int(h)
            return safe_save_image(page, dest, metadata=meta)

        def _on_done(err: RecoveryInfo | None) -> None:
            if err is not None:
                self.recovery_requested.emit(err, self._on_save_page)
                return
            set_export_dir(CATEGORY_COMICS, dest)
            self.toast_requested.emit(f"Saved comic page: {dest.name}")

        def _on_exc(exc: Exception) -> None:
            record_diagnostic("file_save", type(exc).__name__, str(exc), level="error")
            info = map_exception_to_recovery(exc, operation="save_image", context={"path": str(dest)})
            self.recovery_requested.emit(info, self._on_save_page)

        get_shared_ui_task_runner().submit(
            _compose_and_save,
            owner=self,
            key="save_page",
            on_success=_on_done,
            on_error=_on_exc,
            on_finally=lambda: self.btn_save_page.setEnabled(bool(self._final_pils) and not self._busy),
        )
