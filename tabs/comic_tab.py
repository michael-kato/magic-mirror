"""Comic & Character Sheet Tab — Consistent multi-panel Cosmos workflow with Shared KV & Reference Lock."""
from __future__ import annotations

import random
import uuid
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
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
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from native_runtime.backend import classify_local_model, get_default_browse_dir
from native_runtime.consistent_char import compose_comic_page
from prompt_probe import get_family_presets

from .common import (
    BaseWorkspaceTab,
    ModelSetupCard,
    PictureTile,
    build_centered_setup_page,
    is_video_model_meta,
    pil_to_qpixmap,
)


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
    toast_requested = Signal(str)
    add_model_folder_requested = Signal()
    rescan_models_requested = Signal()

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
        self._browsed_models: dict[str, dict[str, Any]] = {}

        self._busy = False
        self._panel_edits: list[QLineEdit] = []
        self._tiles: list[PictureTile] = []
        self._final_pils: list[Image.Image] = []
        self._ref_pil: Image.Image | None = None
        self._selected_panel = 0

        self._build_ui()
        self._populate_models()
        self._apply_story_preset(STORY_PRESETS[1][0], STORY_PRESETS[1][1], silent=True)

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
        mlbl = QLabel("Cosmos Model")
        mlbl.setObjectName("MutedText")
        self.combo_model = QComboBox()
        self.combo_model.setMinimumWidth(240)
        self.btn_load = QPushButton("Load Model")
        self.btn_load.setObjectName("TealBtn")
        self.btn_load.clicked.connect(self._on_load_clicked)

        self.btn_browse = QPushButton("Browse…")
        self.btn_browse.setObjectName("GhostBtn")
        self.btn_browse.clicked.connect(self._on_browse_model)

        self.btn_presets = QPushButton("Comic / Sheet Presets ▾")
        self.btn_presets.setObjectName("PresetPill")
        self.btn_presets.clicked.connect(self._show_story_presets_menu)

        self.btn_gen = QPushButton("Generate Panels")
        self.btn_gen.setObjectName("PrimaryBtn")
        self.btn_gen.setMinimumWidth(134)
        self.btn_gen.clicked.connect(self._on_generate_clicked)

        r0.addWidget(mlbl)
        r0.addWidget(self.combo_model, 1)
        r0.addWidget(self.btn_load)
        r0.addWidget(self.btn_browse)
        r0.addWidget(self.btn_presets)
        r0.addWidget(self.btn_gen)
        tl.addLayout(r0)

        # Row 1: Shared Character & Art Style Identity
        r1 = QHBoxLayout()
        r1.setSpacing(8)
        clbl = QLabel("Character + Style")
        clbl.setObjectName("MutedText")
        self.edit_char = QLineEdit()
        self.edit_char.setPlaceholderText("Shared character appearance, outfit & art style kept identical across every panel…")
        self.edit_char.returnPressed.connect(self._on_generate_clicked)
        r1.addWidget(clbl)
        r1.addWidget(self.edit_char, 1)
        tl.addLayout(r1)

        # Row 2: Consistency Mode, Slider, Panel Count, Size, Steps, CFG, Seed
        r2 = QHBoxLayout()
        r2.setSpacing(8)

        lbl_mode = QLabel("Mode")
        lbl_mode.setObjectName("MutedText")
        self.combo_style = QComboBox()
        self.combo_style.addItem("Crisp Comic (Shared KV)", "concat_rope")
        self.combo_style.addItem("Free Pose (Position-Free)", "blend")
        self.combo_style.setToolTip(
            "Crisp Comic: razor-sharp backgrounds + tight face/style match (best for 4-panel pages & turnarounds).\n"
            "Free Pose: zero spatial bias (best for extreme angles & cross-page locked reference images)."
        )
        self.combo_style.setFixedWidth(182)

        self.lbl_cons = QLabel("Consistency: 65%")
        self.lbl_cons.setObjectName("MutedText")
        self.lbl_cons.setFixedWidth(104)
        self.slider_cons = QSlider(Qt.Orientation.Horizontal)
        self.slider_cons.setRange(0, 100)
        self.slider_cons.setValue(65)
        self.slider_cons.setFixedWidth(110)
        self.slider_cons.valueChanged.connect(lambda v: self.lbl_cons.setText(f"Consistency: {v}%"))

        lbl_n = QLabel("Panels")
        lbl_n.setObjectName("MutedText")
        self.combo_count = QComboBox()
        for n in (2, 4, 6):
            self.combo_count.addItem(f"{n}", n)
        self.combo_count.setCurrentIndex(1)  # 4 panels default
        self.combo_count.setFixedWidth(52)
        self.combo_count.currentIndexChanged.connect(self._on_panel_count_changed)

        lbl_res = QLabel("Panel Size")
        lbl_res.setObjectName("MutedText")
        self.combo_res = QComboBox()
        for w, h in ((512, 512), (640, 640), (640, 448), (448, 640), (768, 512), (512, 768)):
            self.combo_res.addItem(f"{w}×{h}", (w, h))
        self.combo_res.setFixedWidth(96)

        lbl_st = QLabel("Steps")
        lbl_st.setObjectName("MutedText")
        self.spin_steps = QSpinBox()
        self.spin_steps.setRange(6, 40)
        self.spin_steps.setValue(16)
        self.spin_steps.setFixedWidth(54)

        lbl_cfg = QLabel("CFG")
        lbl_cfg.setObjectName("MutedText")
        self.spin_cfg = QDoubleSpinBox()
        self.spin_cfg.setRange(1.0, 12.0)
        self.spin_cfg.setSingleStep(0.5)
        self.spin_cfg.setValue(4.5)
        self.spin_cfg.setFixedWidth(60)

        lbl_sd = QLabel("Seed")
        lbl_sd.setObjectName("MutedText")
        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(-1, 2147483647)
        self.spin_seed.setValue(-1)
        self.spin_seed.setSpecialValueText("Random")
        self.spin_seed.setFixedWidth(84)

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
        self.btn_pick_ref.clicked.connect(self._on_pick_ref)

        self.btn_lock_sel = QPushButton("📌 Lock Selected Panel")
        self.btn_lock_sel.setObjectName("GhostBtn")
        self.btn_lock_sel.setEnabled(False)
        self.btn_lock_sel.clicked.connect(self._on_lock_selected_panel)

        self.btn_clear_ref = QPushButton("Clear Ref")
        self.btn_clear_ref.setObjectName("GhostBtn")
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
        self.panel_prompt_lay = QVBoxLayout(self.panel_prompt_box)
        self.panel_prompt_lay.setContentsMargins(0, 0, 0, 0)
        self.panel_prompt_lay.setSpacing(6)
        ll.addWidget(self.panel_prompt_box, 1)

        neg_lbl = QLabel("Avoid (Negative Prompt)")
        neg_lbl.setObjectName("MutedText")
        self.edit_neg = QLineEdit(get_family_presets("cosmos_image")["default_negative"])
        ll.addWidget(neg_lbl)
        ll.addWidget(self.edit_neg)

        self.chk_labels = QCheckBox("Stamp panel labels on exported page")
        self.chk_labels.setChecked(False)
        ll.addWidget(self.chk_labels)

        exp_row = QHBoxLayout()
        exp_row.setSpacing(6)
        self.btn_save_page = QPushButton("Save Comic Page PNG")
        self.btn_save_page.setObjectName("PrimaryBtn")
        self.btn_save_page.setEnabled(False)
        self.btn_save_page.clicked.connect(self._on_save_page)

        self.btn_to_vid = QPushButton("→ Animate Panel (I2V)")
        self.btn_to_vid.setObjectName("TealBtn")
        self.btn_to_vid.setEnabled(False)
        self.btn_to_vid.setToolTip("Send the selected consistent character panel directly to Video Generation (I2V)")
        self.btn_to_vid.clicked.connect(self._on_send_selected_to_video)

        exp_row.addWidget(self.btn_save_page, 1)
        exp_row.addWidget(self.btn_to_vid, 1)
        ll.addLayout(exp_row)

        self.lbl_status = QLabel("Load any native Cosmos Image checkpoint and click Generate Panels.")
        self.lbl_status.setObjectName("CardSub")
        self.lbl_status.setWordWrap(True)
        ll.addWidget(self.lbl_status)

        body.addWidget(left_card)

        # Right: Multi-panel live canvas (with inline Model Setup empty state)
        self.canvas_stack = QStackedWidget()
        self.setup_card = ModelSetupCard()
        self.setup_card.add_folder_requested.connect(self.add_model_folder_requested.emit)
        self.setup_card.rescan_requested.connect(self.rescan_models_requested.emit)
        self.setup_card.browse_file_requested.connect(self._on_browse_model)
        self.setup_page = build_centered_setup_page(self.setup_card)

        self.grid_host = QWidget()
        self.grid_lay = QGridLayout(self.grid_host)
        self.grid_lay.setContentsMargins(0, 0, 0, 0)
        self.grid_lay.setSpacing(8)

        self.canvas_stack.addWidget(self.setup_page)
        self.canvas_stack.addWidget(self.grid_host)
        body.addWidget(self.canvas_stack, 1)
        root.addLayout(body, 1)

        self._rebuild_panel_slots(4)

    # ------------------------------------------------------------------
    # Model & Panel Slot Management
    # ------------------------------------------------------------------

    def _populate_models(self, preserve_id: str | None = None) -> None:
        prev_id = preserve_id if preserve_id is not None else self.selected_model_id()
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        self._preset_by_id.clear()
        all_m = list(self._local_assets.get("models") or [])
        seen_ids = {m["id"] for m in all_m}
        for mid, meta in list(self._browsed_models.items()):
            if mid not in seen_ids and Path(mid).is_file():
                all_m.insert(0, meta)
                seen_ids.add(mid)
        cosmos_m = [m for m in all_m if m.get("family") == "cosmos_image"]
        other_m = [m for m in all_m if m.get("family") != "cosmos_image" and not is_video_model_meta(m)]
        ordered = cosmos_m + other_m
        if ordered:
            for m in ordered:
                self.combo_model.addItem(m["name"], m["id"])
                self._preset_by_id[m["id"]] = m
            if prev_id:
                idx = self.combo_model.findData(prev_id)
                if idx >= 0:
                    self.combo_model.setCurrentIndex(idx)
        else:
            self.combo_model.addItem("No local models found", "")
        self.combo_model.blockSignals(False)
        self.setup_card.update_assets(self._local_assets)
        self._sync_empty_state()

    def update_local_assets(self, local_assets: dict[str, Any]) -> None:
        self._local_assets = local_assets
        self._populate_models()

    def _sync_empty_state(self) -> None:
        has_model = bool(self.selected_model_id()) or any(
            bool(self.combo_model.itemData(i)) for i in range(self.combo_model.count())
        )
        self.canvas_stack.setCurrentWidget(self.grid_host if has_model else self.setup_page)

    def _prompt_select_model(self, message: str) -> None:
        self.canvas_stack.setCurrentWidget(self.setup_page)
        self.setup_card.show_inline_prompt(message)
        self.lbl_status.setText(message)
        self.toast_requested.emit(message)

    def _on_browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose Cosmos / Image Model", get_default_browse_dir(), "Models (*.safetensors *.ckpt)"
        )
        if not path:
            return
        meta = classify_local_model(Path(path))
        self._browsed_models[meta["id"]] = meta
        self._preset_by_id[meta["id"]] = meta
        self.combo_model.blockSignals(True)
        empty_idx = self.combo_model.findData("")
        if empty_idx >= 0:
            self.combo_model.removeItem(empty_idx)
        existing_idx = self.combo_model.findData(meta["id"])
        if existing_idx >= 0:
            self.combo_model.setCurrentIndex(existing_idx)
        else:
            self.combo_model.insertItem(0, meta["name"], meta["id"])
            self.combo_model.setCurrentIndex(0)
        self.combo_model.blockSignals(False)
        self._sync_empty_state()

    def selected_model_id(self) -> str:
        return str(self.combo_model.currentData() or "")

    def _rebuild_panel_slots(self, count: int) -> None:
        old_texts = [e.text() for e in self._panel_edits]
        while self.panel_prompt_lay.count():
            item = self.panel_prompt_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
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
            ed.setPlaceholderText(f"Scene, pose, expression & camera for panel {i + 1}…")
            ed.returnPressed.connect(self._on_generate_clicked)
            rl.addWidget(lbl)
            rl.addWidget(ed)
            self.panel_prompt_lay.addWidget(row_w)
            self._panel_edits.append(ed)
        self.panel_prompt_lay.addStretch(1)

        # Rebuild preview tiles
        while self.grid_lay.count():
            item = self.grid_lay.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._tiles.clear()
        cols = 2 if count <= 4 else 3
        for i in range(count):
            tile = PictureTile(i, placeholder=f"Panel {i + 1}")
            tile.clicked.connect(self._on_tile_clicked)
            tile.context_action.connect(self._on_tile_context)
            self.grid_lay.addWidget(tile, i // cols, i % cols)
            self._tiles.append(tile)
        self._selected_panel = 0
        if self._tiles:
            self._tiles[0].set_selected(True)

    def _on_panel_count_changed(self) -> None:
        n = int(self.combo_count.currentData() or 4)
        self._rebuild_panel_slots(n)

    def _show_story_presets_menu(self) -> None:
        menu = QMenu(self)
        for name, cfg in STORY_PRESETS:
            act = menu.addAction(name)
            act.triggered.connect(lambda _c=False, nm=name, c=cfg: self._apply_story_preset(nm, c))
        menu.exec(self.btn_presets.mapToGlobal(self.btn_presets.rect().bottomLeft()))

    def _apply_story_preset(self, name: str, cfg: dict[str, Any], silent: bool = False) -> None:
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
        for i, txt in enumerate(panels):
            if i < len(self._panel_edits):
                self._panel_edits[i].setText(str(txt))
        st = str(cfg.get("style", "concat_rope"))
        for i in range(self.combo_style.count()):
            if self.combo_style.itemData(i) == st:
                self.combo_style.setCurrentIndex(i)
                break
        if "consistency" in cfg:
            self.slider_cons.setValue(int(round(float(cfg["consistency"]) * 100)))
        if not silent:
            self.toast_requested.emit(f"Loaded preset: {name}")

    # ------------------------------------------------------------------
    # Reference Locking, Events & Exports
    # ------------------------------------------------------------------

    def set_reference_image(self, pil_img: Image.Image, label: str = "Locked character") -> None:
        self._ref_pil = pil_img.copy().convert("RGB")
        pix = pil_to_qpixmap(self._ref_pil).scaled(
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
        if path:
            self.set_reference_image(Image.open(path), Path(path).name)

    def _on_lock_selected_panel(self) -> None:
        if 0 <= self._selected_panel < len(self._final_pils):
            self.set_reference_image(self._final_pils[self._selected_panel], f"Panel {self._selected_panel + 1}")
            self.toast_requested.emit(f"Locked Panel {self._selected_panel + 1} as cross-page character reference")

    def _on_clear_ref(self) -> None:
        self._ref_pil = None
        self.lbl_ref_thumb.setPixmap(pil_to_qpixmap(Image.new("RGB", (1, 1), (11, 14, 24))))
        self.lbl_ref_thumb.setText("AUTO")
        self.lbl_ref_info.setText("Anchor: Panel 1 (self-anchored — lock any panel to carry character to Page 2+)")
        self.btn_clear_ref.setVisible(False)

    def _on_load_clicked(self) -> None:
        if self._busy:
            return
        mid = self.selected_model_id()
        if not mid:
            self._prompt_select_model("Select a local model folder or browse for a Cosmos checkpoint before loading.")
            return
        self.load_model_requested.emit(mid, "auto", None, None)

    def _on_generate_clicked(self) -> None:
        if self._busy:
            self.cancel_requested.emit()
            return
        if not self.selected_model_id() and getattr(self.engine, "pipe", None) is None:
            self._prompt_select_model("Add a model folder or browse for a local Cosmos checkpoint first, then click Load Model.")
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
            "reference_pil": self._ref_pil,
        }
        self._final_pils = []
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
        self.btn_load.setEnabled(not busy)
        self.btn_browse.setEnabled(not busy)
        self.btn_presets.setEnabled(not busy)

    def handle_comic_event(self, ev: dict[str, Any]) -> None:
        t = ev.get("type")
        if t == "step":
            imgs = ev.get("pil_images") or []
            step = ev.get("step", 0)
            tot = ev.get("total_steps", 0)
            stage = str(ev.get("stage", ""))
            is_live = stage != "final"
            prog = (float(step) / float(tot)) if (is_live and tot > 0) else 0.0
            self.lbl_status.setText(f"Step {step}/{tot} · {stage} · {ev.get('step_ms', 0)} ms")
            for i, tile in enumerate(self._tiles):
                if i < len(imgs):
                    tile.set_progress(prog)
                    tile.set_content(imgs[i], f"Panel {i + 1}", fast_scale=is_live, morph=False)
            if not is_live and imgs:
                self._final_pils = list(imgs)
                self.btn_save_page.setEnabled(True)
                self.btn_lock_sel.setEnabled(True)
                self.btn_to_vid.setEnabled(True)
                self.lbl_status.setText(f"Done — {len(imgs)} consistent panels ready! Click any panel to lock as Ref or animate in Video I2V.")

    def _on_tile_clicked(self, idx: int) -> None:
        self._selected_panel = idx
        for i, t in enumerate(self._tiles):
            t.set_selected(i == idx)

    def _on_tile_context(self, idx: int, action: str) -> None:
        self._on_tile_clicked(idx)
        if not (0 <= idx < len(self._final_pils)):
            return
        im = self._final_pils[idx]
        if action == "save":
            path, _ = QFileDialog.getSaveFileName(self, f"Save Panel {idx + 1}", f"panel_{idx + 1}.png", "PNG (*.png)")
            if path:
                im.save(path)
                self.toast_requested.emit(f"Saved {Path(path).name}")
        elif action == "use_i2i":
            self.set_reference_image(im, f"Panel {idx + 1}")
            self.toast_requested.emit(f"Locked Panel {idx + 1} as character reference")
        elif action == "to_video":
            self.send_frame_to_video_requested.emit(im, f"Comic Panel {idx + 1}")

    def _on_send_selected_to_video(self) -> None:
        if 0 <= self._selected_panel < len(self._final_pils):
            self.send_frame_to_video_requested.emit(
                self._final_pils[self._selected_panel],
                f"Comic Panel {self._selected_panel + 1}",
            )

    def _on_save_page(self) -> None:
        if not self._final_pils:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Composed Comic Page", "comic_page.png", "PNG (*.png)")
        if not path:
            return
        cols = 2 if len(self._final_pils) <= 4 else 3
        labels = [f"Panel {i + 1}" for i in range(len(self._final_pils))] if self.chk_labels.isChecked() else None
        page = compose_comic_page(self._final_pils, cols=cols, labels=labels)
        page.save(path)
        self.toast_requested.emit(f"Saved comic page: {Path(path).name}")
