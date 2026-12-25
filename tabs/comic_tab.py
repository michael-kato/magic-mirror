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

from native_runtime.consistent_char import compose_comic_page
from prompt_probe import get_family_presets

from .common import BaseWorkspaceTab, ModalityNoticeBar, PictureTile, is_video_model_meta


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
        self._panel_edits: list[QLineEdit] = []
        self._tiles: list[PictureTile] = []
        self._final_pils: list[Image.Image] = []
        self._ref_pil: Image.Image | None = None
        self._selected_panel = 0

        for m in list(self._local_assets.get("models") or []):
            self._preset_by_id[m["id"]] = m

        self._build_ui()
        self._refresh_negative_presets()
        self._apply_story_preset(STORY_PRESETS[1][0], STORY_PRESETS[1][1], silent=True)
        self._refresh_modality_notice()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(8)

        # 1) Compact Two-Row PromptBar
        top = QFrame()
        top.setObjectName("PromptBar")
        tl = QVBoxLayout(top)
        tl.setContentsMargins(10, 7, 10, 7)
        tl.setSpacing(6)

        # Row 1: Character + Style Prompt, Panel Count, Generate, Seed Lock, New Random, Inspector Toggle
        r1 = QHBoxLayout()
        r1.setSpacing(6)
        clbl = QLabel("Character")
        clbl.setObjectName("MutedText")
        self.edit_char = QLineEdit()
        self.edit_char.setPlaceholderText("Shared character appearance, outfit & art style kept identical across every panel…")
        self.edit_char.returnPressed.connect(self._on_generate_clicked)

        lbl_n = QLabel("Panels")
        lbl_n.setObjectName("MutedText")
        self.combo_count = QComboBox()
        for n in (2, 4, 6):
            self.combo_count.addItem(f"{n}", n)
        self.combo_count.setCurrentIndex(1)  # 4 panels default
        self.combo_count.setFixedWidth(52)
        self.combo_count.currentIndexChanged.connect(self._on_panel_count_changed)

        self.btn_gen = QPushButton("Generate Panels")
        self.btn_gen.setObjectName("PrimaryBtn")
        self.btn_gen.setMinimumWidth(124)
        self.btn_gen.clicked.connect(self._on_generate_clicked)

        self.btn_lock_seed = QPushButton("🔓 Seed")
        self.btn_lock_seed.setObjectName("ChipBtn")
        self.btn_lock_seed.setCheckable(True)
        self.btn_lock_seed.toggled.connect(self._on_lock_seed_toggled)

        self.btn_next_seed = QPushButton("New Random ↻")
        self.btn_next_seed.clicked.connect(self._on_next_seed)

        self.btn_inspector = QPushButton("⚙ Inspector")
        self.btn_inspector.setObjectName("SegBtn")
        self.btn_inspector.setCheckable(True)
        self.btn_inspector.setChecked(True)
        self.btn_inspector.setToolTip("Show or hide the right comic inspector")
        self.btn_inspector.toggled.connect(self._toggle_inspector)

        r1.addWidget(clbl)
        r1.addWidget(self.edit_char, 1)
        r1.addWidget(lbl_n)
        r1.addWidget(self.combo_count)
        r1.addWidget(self.btn_gen)
        r1.addWidget(self.btn_lock_seed)
        r1.addWidget(self.btn_next_seed)
        r1.addWidget(self.btn_inspector)
        tl.addLayout(r1)

        # Row 2: Negative Prompt (Avoid) + Negative Preset + Reference Image Controls + Presets
        r2 = QHBoxLayout()
        r2.setSpacing(6)
        neg_lbl = QLabel("Avoid")
        neg_lbl.setObjectName("MutedText")
        self.edit_neg = QLineEdit(get_family_presets("cosmos_image")["default_negative"])
        self._last_auto_neg = self.edit_neg.text()

        self.combo_neg_preset = QComboBox()
        self.combo_neg_preset.setFixedWidth(168)
        self.combo_neg_preset.currentIndexChanged.connect(self._on_neg_preset_selected)

        self.btn_pick_ref = QPushButton("Ref Image: Auto")
        self.btn_pick_ref.setObjectName("GhostBtn")
        self.btn_pick_ref.setToolTip("Pick a cross-page character reference image (default: self-anchored to Panel 1)")
        self.btn_pick_ref.clicked.connect(self._on_pick_ref)

        self.btn_lock_sel = QPushButton("📌 Lock Panel")
        self.btn_lock_sel.setObjectName("GhostBtn")
        self.btn_lock_sel.setEnabled(False)
        self.btn_lock_sel.setToolTip("Lock the selected generated panel as cross-page character reference")
        self.btn_lock_sel.clicked.connect(self._on_lock_selected_panel)

        self.btn_clear_ref = QPushButton("✕")
        self.btn_clear_ref.setObjectName("GhostBtn")
        self.btn_clear_ref.setFixedWidth(28)
        self.btn_clear_ref.setToolTip("Clear locked reference image")
        self.btn_clear_ref.setVisible(False)
        self.btn_clear_ref.clicked.connect(self._on_clear_ref)

        self.btn_presets = QPushButton("Presets ▾")
        self.btn_presets.setObjectName("PresetPill")
        self.btn_presets.clicked.connect(self._show_story_presets_menu)

        r2.addWidget(neg_lbl)
        r2.addWidget(self.edit_neg, 1)
        r2.addWidget(self.combo_neg_preset)
        r2.addWidget(self.btn_pick_ref)
        r2.addWidget(self.btn_lock_sel)
        r2.addWidget(self.btn_clear_ref)
        r2.addWidget(self.btn_presets)
        tl.addLayout(r2)
        root.addWidget(top)

        # Inline modality notice (hidden unless loaded model does not match Comic tab)
        self.modality_notice = ModalityNoticeBar()
        self.modality_notice.switch_requested.connect(self._on_switch_modality_model)
        root.addWidget(self.modality_notice)

        # 2) Main Split: Left = Per-Panel Prompts; Center = Live Multi-Panel Canvas; Right = Collapsible Inspector
        body = QHBoxLayout()
        body.setSpacing(8)

        left_card = QFrame()
        left_card.setObjectName("SectionCard")
        left_card.setFixedWidth(308)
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

        self.chk_labels = QCheckBox("Stamp panel labels on exported page")
        self.chk_labels.setChecked(False)
        ll.addWidget(self.chk_labels)

        exp_row = QHBoxLayout()
        exp_row.setSpacing(6)
        self.btn_save_page = QPushButton("Save Page PNG")
        self.btn_save_page.setObjectName("PrimaryBtn")
        self.btn_save_page.setEnabled(False)
        self.btn_save_page.clicked.connect(self._on_save_page)

        self.btn_to_vid = QPushButton("→ Video I2V")
        self.btn_to_vid.setObjectName("TealBtn")
        self.btn_to_vid.setEnabled(False)
        self.btn_to_vid.setToolTip("Send the selected consistent character panel directly to Video Generation (I2V)")
        self.btn_to_vid.clicked.connect(self._on_send_selected_to_video)

        exp_row.addWidget(self.btn_save_page, 1)
        exp_row.addWidget(self.btn_to_vid, 1)
        ll.addLayout(exp_row)

        self.lbl_status = QLabel("Load any native Cosmos Image checkpoint from the top bar and click Generate Panels.")
        self.lbl_status.setObjectName("CardSub")
        self.lbl_status.setWordWrap(True)
        ll.addWidget(self.lbl_status)

        body.addWidget(left_card)

        # Center: Multi-panel live canvas
        self.grid_host = QWidget()
        self.grid_lay = QGridLayout(self.grid_host)
        self.grid_lay.setContentsMargins(0, 0, 0, 0)
        self.grid_lay.setSpacing(8)
        body.addWidget(self.grid_host, 1)

        # Right: Collapsible Side Inspector (#SidePanel)
        self.side_panel = QFrame()
        self.side_panel.setObjectName("SidePanel")
        self.side_panel.setFixedWidth(268)
        sp_outer = QVBoxLayout(self.side_panel)
        sp_outer.setContentsMargins(12, 10, 12, 10)
        sp_outer.setSpacing(8)

        hdr = QHBoxLayout()
        lbl_insp = QLabel("INSPECTOR")
        lbl_insp.setObjectName("InspectorHeader")
        lbl_badge = QLabel("Comic")
        lbl_badge.setObjectName("InspectorBadge")
        hdr.addWidget(lbl_insp)
        hdr.addStretch(1)
        hdr.addWidget(lbl_badge)
        sp_outer.addLayout(hdr)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        insp_body = QWidget()
        il = QVBoxLayout(insp_body)
        il.setContentsMargins(0, 2, 4, 2)
        il.setSpacing(10)

        # Consistency Mode
        lbl_mode = QLabel("Mode")
        lbl_mode.setObjectName("MutedText")
        self.combo_style = QComboBox()
        self.combo_style.addItem("Crisp Comic (Shared KV)", "concat_rope")
        self.combo_style.addItem("Free Pose (Position-Free)", "blend")
        self.combo_style.setToolTip(
            "Crisp Comic: razor-sharp backgrounds + tight face/style match (best for 4-panel pages & turnarounds).\n"
            "Free Pose: zero spatial bias (best for extreme angles & cross-page locked reference images)."
        )
        il.addWidget(lbl_mode)
        il.addWidget(self.combo_style)

        # Consistency Strength
        cons_hdr = QHBoxLayout()
        lbl_c = QLabel("Consistency")
        lbl_c.setObjectName("MutedText")
        self.lbl_cons = QLabel("65%")
        self.lbl_cons.setObjectName("MonoValue")
        cons_hdr.addWidget(lbl_c)
        cons_hdr.addStretch(1)
        cons_hdr.addWidget(self.lbl_cons)
        self.slider_cons = QSlider(Qt.Orientation.Horizontal)
        self.slider_cons.setRange(0, 100)
        self.slider_cons.setValue(65)
        self.slider_cons.valueChanged.connect(lambda v: self.lbl_cons.setText(f"{v}%"))
        il.addLayout(cons_hdr)
        il.addWidget(self.slider_cons)

        # Panel Size
        lbl_res = QLabel("Panel Size")
        lbl_res.setObjectName("MutedText")
        self.combo_res = QComboBox()
        for w, h in ((512, 512), (640, 640), (640, 448), (448, 640), (768, 512), (512, 768)):
            self.combo_res.addItem(f"{w} × {h}", (w, h))
        il.addWidget(lbl_res)
        il.addWidget(self.combo_res)

        # Steps (canonical 6..40)
        steps_hdr = QHBoxLayout()
        lbl_st = QLabel("Steps")
        lbl_st.setObjectName("MutedText")
        self.lbl_steps_val = QLabel("16")
        self.lbl_steps_val.setObjectName("MonoValue")
        steps_hdr.addWidget(lbl_st)
        steps_hdr.addStretch(1)
        steps_hdr.addWidget(self.lbl_steps_val)
        self.slider_steps = QSlider(Qt.Orientation.Horizontal)
        self.slider_steps.setRange(6, 40)
        self.slider_steps.setValue(16)
        self.slider_steps.valueChanged.connect(lambda v: self.lbl_steps_val.setText(str(v)))
        il.addLayout(steps_hdr)
        il.addWidget(self.slider_steps)

        # CFG (canonical 1.0..12.0 in 0.5 increments)
        cfg_hdr = QHBoxLayout()
        lbl_cfg = QLabel("CFG")
        lbl_cfg.setObjectName("MutedText")
        self.lbl_cfg_val = QLabel("4.5")
        self.lbl_cfg_val.setObjectName("MonoValue")
        cfg_hdr.addWidget(lbl_cfg)
        cfg_hdr.addStretch(1)
        cfg_hdr.addWidget(self.lbl_cfg_val)
        self.slider_cfg = QSlider(Qt.Orientation.Horizontal)
        self.slider_cfg.setRange(2, 24)
        self.slider_cfg.setValue(9)
        self.slider_cfg.valueChanged.connect(lambda v: self.lbl_cfg_val.setText(f"{v * 0.5:.1f}"))
        il.addLayout(cfg_hdr)
        il.addWidget(self.slider_cfg)

        # Seed
        seed_row = QHBoxLayout()
        lbl_sd = QLabel("Seed")
        lbl_sd.setObjectName("MutedText")
        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(-1, 2147483647)
        self.spin_seed.setValue(-1)
        self.spin_seed.setSpecialValueText("Random")
        seed_row.addWidget(lbl_sd)
        seed_row.addWidget(self.spin_seed, 1)
        il.addLayout(seed_row)

        il.addStretch(1)
        scroll.setWidget(insp_body)
        sp_outer.addWidget(scroll, 1)
        body.addWidget(self.side_panel)

        root.addLayout(body, 1)
        self._rebuild_panel_slots(4)

    # ------------------------------------------------------------------
    # Model & Panel Slot Management
    # ------------------------------------------------------------------

    def _effective_model_id(self) -> str:
        """Return the loaded engine model_id to avoid unintended VRAM reloads; fallback to TopBar selection."""
        if getattr(self.engine, "pipe", None) is not None and getattr(self.engine, "model_id", None):
            return str(self.engine.model_id)
        return self._global_model_id

    def selected_model_id(self) -> str:
        return self._effective_model_id()

    def _best_comic_model(self) -> dict[str, Any] | None:
        for m in self._preset_by_id.values():
            if m.get("family") == "cosmos_image":
                return m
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
        fam = str(meta.get("family", "") or "")
        if is_video_model_meta(meta):
            target = self._best_comic_model()
            sw_id = str(target["id"]) if target else ""
            sw_lbl = f"Switch to {Path(str(target['name'])).stem[:24]}" if target else ""
            self.modality_notice.show_mismatch(
                loaded_mid,
                f"Active model “{meta.get('name', Path(loaded_mid).name)}” is a Video model. Switch to a Cosmos Image model for Comic panels.",
                switch_model_id=sw_id,
                switch_label=sw_lbl,
            )
        elif fam and fam != "cosmos_image":
            target = self._best_comic_model()
            if target and str(target.get("id")) != loaded_mid and target.get("family") == "cosmos_image":
                sw_id = str(target["id"])
                sw_lbl = f"Switch to {Path(str(target['name'])).stem[:24]}"
                self.modality_notice.show_mismatch(
                    loaded_mid,
                    f"Active model “{meta.get('name', Path(loaded_mid).name)}” is not a Cosmos Image model (recommended for consistent panels).",
                    switch_model_id=sw_id,
                    switch_label=sw_lbl,
                )
            else:
                self.modality_notice.clear_mismatch()
        else:
            self.modality_notice.clear_mismatch()

    def _on_switch_modality_model(self, target_mid: str) -> None:
        if not self._busy and target_mid:
            self.load_model_requested.emit(target_mid, "auto", None, None)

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
                    "family": str((status or {}).get("family") or getattr(self.engine, "family", "cosmos_image") or "cosmos_image"),
                }
        self._refresh_modality_notice()

    def on_model_selection_changed(self, model_id: str, meta: dict[str, Any]) -> None:
        self._global_model_id = model_id
        if model_id and meta:
            self._preset_by_id[model_id] = meta
        self._refresh_modality_notice()

    def export_model_settings(self) -> dict[str, Any]:
        w, h = self.combo_res.currentData() or (512, 512)
        return {
            "steps": int(self.slider_steps.value()),
            "cfg": float(self.slider_cfg.value() * 0.5),
            "width": int(w),
            "height": int(h),
            "consistency": float(self.slider_cons.value()) / 100.0,
            "style": str(self.combo_style.currentData() or "concat_rope"),
            "negative_prompt": self.edit_neg.text(),
        }

    def apply_model_settings(self, cfg: dict[str, Any]) -> None:
        if "steps" in cfg:
            st = max(6, min(40, int(cfg["steps"])))
            self.slider_steps.setValue(st)
            self.lbl_steps_val.setText(str(st))
        if "cfg" in cfg:
            cv = max(1.0, min(12.0, float(cfg["cfg"])))
            self.slider_cfg.setValue(int(round(cv * 2)))
            self.lbl_cfg_val.setText(f"{cv:.1f}")
        if "width" in cfg and "height" in cfg:
            w, h = int(cfg["width"]), int(cfg["height"])
            for i in range(self.combo_res.count()):
                if self.combo_res.itemData(i) == (w, h):
                    self.combo_res.setCurrentIndex(i)
                    break
        if "consistency" in cfg:
            self.slider_cons.setValue(max(0, min(100, int(round(float(cfg["consistency"]) * 100)))))
        if "style" in cfg:
            for i in range(self.combo_style.count()):
                if self.combo_style.itemData(i) == cfg["style"]:
                    self.combo_style.setCurrentIndex(i)
                    break
        if "negative_prompt" in cfg:
            self.edit_neg.setText(str(cfg["negative_prompt"]))

    def _refresh_negative_presets(self) -> None:
        fam_presets = get_family_presets("cosmos_image")
        self.combo_neg_preset.blockSignals(True)
        self.combo_neg_preset.clear()
        self.combo_neg_preset.addItem("Negative Presets…", None)
        for label, neg_txt in fam_presets.get("negative_presets") or []:
            self.combo_neg_preset.addItem(label, neg_txt)
        self.combo_neg_preset.blockSignals(False)

    def _on_neg_preset_selected(self, idx: int) -> None:
        txt = self.combo_neg_preset.itemData(idx)
        if txt:
            self.edit_neg.setText(str(txt))
            self._last_auto_neg = str(txt)
            self.toast_requested.emit(f"Applied negative preset: {self.combo_neg_preset.currentText()}")

    def _toggle_inspector(self, checked: bool) -> None:
        self.side_panel.setVisible(checked)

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
        short = label if len(label) <= 16 else (label[:13] + "…")
        self.btn_pick_ref.setText(f"Ref: {short}")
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
        self.btn_pick_ref.setText("Ref Image: Auto")
        self.btn_clear_ref.setVisible(False)

    def _on_lock_seed_toggled(self, checked: bool) -> None:
        if checked:
            sv = int(self.spin_seed.value())
            if sv < 0:
                sv = random.SystemRandom().randint(0, 2**31 - 1000)
                self.spin_seed.setValue(sv)
            self.btn_lock_seed.setText("🔒 Seed")
            self.toast_requested.emit(f"Locked comic seed {sv}")
        else:
            self.spin_seed.setValue(-1)
            self.btn_lock_seed.setText("🔓 Seed")

    def _on_next_seed(self) -> None:
        if self._busy:
            return
        self.btn_lock_seed.setChecked(False)
        self.spin_seed.setValue(-1)
        self._on_generate_clicked()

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
            "model_id": self._effective_model_id(),
            "character_prompt": char_txt,
            "panel_prompts": panel_prompts,
            "negative_prompt": self.edit_neg.text().strip(),
            "seeds": seeds,
            "width": int(w),
            "height": int(h),
            "steps": int(self.slider_steps.value()),
            "cfg": float(self.slider_cfg.value() * 0.5),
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
        self.btn_presets.setEnabled(not busy)
        self.btn_next_seed.setEnabled(not busy)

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
