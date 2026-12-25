"""
Model Viewer Tab — Full-Viewport 3D Embedding Word-Search Heatmap & Resolving Image-Snippet Explorer.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from brain3d import CAT_LABELS, Embedding3DCanvas, _friendly_layer_label
from model_atlas import EmbeddingAtlas, clear_snippet_cache
from reverse_lens import ConceptGalaxyLayout, HeadDictionaryEntry, ModelDictionaryResult
from xray import ConceptXRayResult

from .common import BaseWorkspaceTab, pil_to_qpixmap


class ModelViewerTab(BaseWorkspaceTab):
    """
    Explore the loaded diffusion model's text-embedding space and cross-attention weights in 3D:
      - Word-search heatmap (Combined Text + Weights / Text Embeddings / Weight Sensitivity)
      - Progressive 3D image-snippet billboards (Glimpse -> Crisp, disk-cached per model)
      - Search-Centered Local 3D Neighborhood & 3D Attention Layers views
      - 3D Space Probe: click empty space between words to preview blended embeddings
    """

    tab_id = "model_viewer"
    tab_title = "Model Viewer 3D"

    scan_requested = Signal()
    search_heatmap_requested = Signal(str, str)             # (query, heatmap_mode)
    resolve_snippets_requested = Signal(object, str, bool)  # (items_list, tier, is_background)
    send_to_image_requested = Signal(str)
    send_to_video_requested = Signal(str)
    erase_word_requested = Signal(str)
    carve_axis_requested = Signal(int, int, str, object)
    shrink_head_requested = Signal(int, int, float)
    restore_head_requested = Signal(int, int)
    toast_requested = Signal(str)

    def __init__(self, engine: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.engine = engine
        self._busy = False
        self._selected_info: dict[str, Any] | None = None
        self._atlas: EmbeddingAtlas | None = None
        self._dict_res: ModelDictionaryResult | None = None
        self._xray_res: ConceptXRayResult | None = None
        self._galaxy: ConceptGalaxyLayout | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(8)

        # 1) Top Viewer Control Bar
        bar = QFrame()
        bar.setObjectName("PromptBar")
        bl = QVBoxLayout(bar)
        bl.setContentsMargins(10, 7, 10, 7)
        bl.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(6)

        self.btn_mode_embed = QPushButton("Embedding Space")
        self.btn_mode_nbr = QPushButton("Neighborhood")
        self.btn_mode_layers = QPushButton("3D Layers")
        self._mode_grp = QButtonGroup(self)
        self._mode_grp.setExclusive(True)
        for b in (self.btn_mode_embed, self.btn_mode_nbr, self.btn_mode_layers):
            b.setObjectName("SegBtn")
            b.setCheckable(True)
            self._mode_grp.addButton(b)
        self.btn_mode_embed.setChecked(True)
        self.btn_mode_embed.clicked.connect(lambda: self._switch_mode("embedding"))
        self.btn_mode_nbr.clicked.connect(lambda: self._switch_mode("neighborhood"))
        self.btn_mode_layers.clicked.connect(lambda: self._switch_mode("layers"))

        self.edit_search = QLineEdit()
        self.edit_search.setObjectName("Search3D")
        self.edit_search.setPlaceholderText("Word search heatmap (e.g. ocean, volcano, neon, cyberpunk, watercolor)…")
        self.edit_search.textChanged.connect(self._on_search_typed)
        self.edit_search.returnPressed.connect(self._on_search_submit)

        self.btn_search = QPushButton("Heat Search")
        self.btn_search.setObjectName("PrimaryBtn")
        self.btn_search.clicked.connect(self._on_search_submit)

        self.combo_heat_mode = QComboBox()
        self.combo_heat_mode.addItem("Heat: Text + Weights", "combined")
        self.combo_heat_mode.addItem("Heat: Text Embeddings", "text")
        self.combo_heat_mode.addItem("Heat: Weight Energy", "weights")
        self.combo_heat_mode.setFixedWidth(164)
        self.combo_heat_mode.currentIndexChanged.connect(self._on_heat_mode_changed)

        self.btn_scan = QPushButton("Scan Model")
        self.btn_scan.setObjectName("TealBtn")
        self.btn_scan.setToolTip("Encode concept embeddings & measure denoiser weights for the loaded model")
        self.btn_scan.clicked.connect(self.scan_requested.emit)

        row1.addWidget(self.btn_mode_embed)
        row1.addWidget(self.btn_mode_nbr)
        row1.addWidget(self.btn_mode_layers)
        row1.addWidget(self.edit_search, 1)
        row1.addWidget(self.btn_search)
        row1.addWidget(self.combo_heat_mode)
        row1.addWidget(self.btn_scan)
        bl.addLayout(row1)

        # Row 2: Live 3D Image Snippet & Exploration controls
        row2 = QHBoxLayout()
        row2.setSpacing(10)

        self.btn_probe = QPushButton("◎ Probe Space")
        self.btn_probe.setObjectName("ChipBtn")
        self.btn_probe.setCheckable(True)
        self.btn_probe.setToolTip("Click empty 3D space between words to interpolate embeddings and preview what lives there")
        self.btn_probe.toggled.connect(self._on_probe_toggled)

        self.chk_auto_resolve = QCheckBox("Auto-Resolve Visible Cards")
        self.chk_auto_resolve.setChecked(False)
        self.chk_auto_resolve.setToolTip(
            "When enabled (and GPU headroom is healthy), automatically resolves visible heatmap nodes into 3D cards after orbiting"
        )

        self.btn_resolve_visible = QPushButton("Resolve Visible (4)")
        self.btn_resolve_visible.setObjectName("GhostBtn")
        self.btn_resolve_visible.setToolTip("Generate fast visual glimpses for the 4 hottest unresolved nodes currently in view")
        self.btn_resolve_visible.clicked.connect(lambda: self._request_resolve_visible(limit=4, is_background=False))

        self.chk_billboards = QCheckBox("3D Image Cards")
        self.chk_billboards.setChecked(True)
        self.chk_billboards.toggled.connect(self._on_billboards_toggled)

        self.chk_autorot = QCheckBox("Orbit")
        self.chk_autorot.setChecked(True)
        self.chk_autorot.toggled.connect(self._on_autorot_toggled)

        lbl_csz = QLabel("Card Size")
        lbl_csz.setObjectName("MutedText")
        self.slider_card_sz = QSlider(Qt.Orientation.Horizontal)
        self.slider_card_sz.setRange(60, 180)
        self.slider_card_sz.setValue(105)
        self.slider_card_sz.setFixedWidth(90)
        self.slider_card_sz.valueChanged.connect(self._on_card_size_changed)

        self.btn_reset_cam = QPushButton("↺ Reset View")
        self.btn_reset_cam.setObjectName("GhostBtn")
        self.btn_reset_cam.clicked.connect(lambda: self.canvas.reset_camera())

        self.lbl_atlas_stats = QLabel("Load a model and click Scan Model to map embeddings in 3D")
        self.lbl_atlas_stats.setObjectName("MutedText")

        row2.addWidget(self.btn_probe)
        row2.addWidget(self.chk_auto_resolve)
        row2.addWidget(self.btn_resolve_visible)
        row2.addWidget(self.chk_billboards)
        row2.addWidget(self.chk_autorot)
        row2.addWidget(lbl_csz)
        row2.addWidget(self.slider_card_sz)
        row2.addStretch(1)
        row2.addWidget(self.lbl_atlas_stats)
        row2.addWidget(self.btn_reset_cam)
        bl.addLayout(row2)
        root.addWidget(bar)

        # 2) Main Split: Giant 3D Viewport (left) + Live Snippet & Neighbor Inspector (right)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(7)

        canvas_frame = QFrame()
        canvas_frame.setObjectName("Canvas3DFrame")
        cf_lay = QVBoxLayout(canvas_frame)
        cf_lay.setContentsMargins(0, 0, 0, 0)
        cf_lay.setSpacing(0)

        self.canvas = Embedding3DCanvas()
        self.canvas.selection_changed.connect(self._on_selection_changed)
        self.canvas.hover_changed.connect(self._on_hover_changed)
        self.canvas.probe_dropped.connect(self._on_probe_dropped)
        self.canvas.viewport_settled.connect(self._on_viewport_settled)
        cf_lay.addWidget(self.canvas, 1)

        # Subtle bottom hint strip inside 3D frame
        hint_bar = QFrame()
        hint_bar.setObjectName("InspectorCard")
        hb = QHBoxLayout(hint_bar)
        hb.setContentsMargins(12, 5, 12, 5)
        self.lbl_hint = QLabel(
            "Drag: Orbit  ·  Right-Drag: Pan  ·  Wheel: Zoom  ·  Click: Inspect & Preview  ·  Shift+Click: Probe Space Between Words"
        )
        self.lbl_hint.setObjectName("CardSub")
        hb.addWidget(self.lbl_hint, 1)
        cf_lay.addWidget(hint_bar)

        # Right Inspector Panel
        side = QFrame()
        side.setObjectName("SidePanel")
        side.setMinimumWidth(290)
        side.setMaximumWidth(400)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(12, 10, 12, 10)
        sl.setSpacing(8)

        # Live Snippet Preview Box
        prev_hdr = QHBoxLayout()
        lbl_p = QLabel("Live Visual Snippet")
        lbl_p.setObjectName("SectionTitle")
        self.lbl_tier_badge = QLabel("No Preview")
        self.lbl_tier_badge.setObjectName("StatusPill")
        prev_hdr.addWidget(lbl_p)
        prev_hdr.addStretch(1)
        prev_hdr.addWidget(self.lbl_tier_badge)
        sl.addLayout(prev_hdr)

        self.lbl_preview = QLabel("Click any word or glowing node in 3D\nto resolve its image snippet here.")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(240, 240)
        self.lbl_preview.setMaximumHeight(270)
        self.lbl_preview.setStyleSheet(
            "background-color: #070a12; border: 1px solid #222b44; border-radius: 10px; color: #6c7a9c; font-size: 12px;"
        )
        sl.addWidget(self.lbl_preview)

        self.lbl_sel_title = QLabel("No node selected")
        self.lbl_sel_title.setObjectName("CardTitle")
        self.lbl_sel_title.setWordWrap(True)
        self.lbl_sel_sub = QLabel("Search a word above to ignite the 3D heatmap, or drag to explore.")
        self.lbl_sel_sub.setObjectName("CardSub")
        self.lbl_sel_sub.setWordWrap(True)
        sl.addWidget(self.lbl_sel_title)
        sl.addWidget(self.lbl_sel_sub)

        # Heat & Weight Energy meters
        meters = QHBoxLayout()
        meters.setSpacing(8)
        m1 = QVBoxLayout()
        m1.setSpacing(2)
        self.lbl_heat_m = QLabel("Search Heat: —")
        self.lbl_heat_m.setObjectName("MutedText")
        self.bar_heat = QProgressBar()
        self.bar_heat.setRange(0, 100)
        self.bar_heat.setValue(0)
        self.bar_heat.setTextVisible(False)
        m1.addWidget(self.lbl_heat_m)
        m1.addWidget(self.bar_heat)

        m2 = QVBoxLayout()
        m2.setSpacing(2)
        self.lbl_weight_m = QLabel("Weight Energy: —")
        self.lbl_weight_m.setObjectName("MutedText")
        self.bar_weight = QProgressBar()
        self.bar_weight.setRange(0, 100)
        self.bar_weight.setValue(0)
        self.bar_weight.setTextVisible(False)
        m2.addWidget(self.lbl_weight_m)
        m2.addWidget(self.bar_weight)
        meters.addLayout(m1, 1)
        meters.addLayout(m2, 1)
        sl.addLayout(meters)

        # Action buttons for selected node
        act1 = QHBoxLayout()
        act1.setSpacing(6)
        self.btn_resolve_one = QPushButton("Preview Glimpse")
        self.btn_resolve_one.setObjectName("TealBtn")
        self.btn_resolve_one.setEnabled(False)
        self.btn_resolve_one.clicked.connect(lambda: self._resolve_selected("glimpse"))

        self.btn_refine_crisp = QPushButton("Refine Crisp")
        self.btn_refine_crisp.setObjectName("PrimaryBtn")
        self.btn_refine_crisp.setEnabled(False)
        self.btn_refine_crisp.clicked.connect(lambda: self._resolve_selected("crisp"))
        act1.addWidget(self.btn_resolve_one, 1)
        act1.addWidget(self.btn_refine_crisp, 1)
        sl.addLayout(act1)

        act2 = QHBoxLayout()
        act2.setSpacing(6)
        self.btn_send_img = QPushButton("→ Image Gen")
        self.btn_send_img.setObjectName("GhostBtn")
        self.btn_send_img.setEnabled(False)
        self.btn_send_img.clicked.connect(self._on_send_image)

        self.btn_send_vid = QPushButton("→ Video Gen")
        self.btn_send_vid.setObjectName("GhostBtn")
        self.btn_send_vid.setEnabled(False)
        self.btn_send_vid.clicked.connect(self._on_send_video)

        self.btn_erase = QPushButton("Erase")
        self.btn_erase.setObjectName("EraseBtn")
        self.btn_erase.setEnabled(False)
        self.btn_erase.clicked.connect(self._on_erase_clicked)
        act2.addWidget(self.btn_send_img, 1)
        act2.addWidget(self.btn_send_vid, 1)
        act2.addWidget(self.btn_erase)
        sl.addLayout(act2)

        # Layer-head specific controls (visible only when a head orb is selected in 3D Layers)
        head_row = QHBoxLayout()
        head_row.setSpacing(6)
        self.btn_fade_head = QPushButton("Fade Head (20%)")
        self.btn_fade_head.setObjectName("GhostBtn")
        self.btn_fade_head.setVisible(False)
        self.btn_fade_head.clicked.connect(self._on_fade_head)
        self.btn_restore_head = QPushButton("Restore Head")
        self.btn_restore_head.setObjectName("GhostBtn")
        self.btn_restore_head.setVisible(False)
        self.btn_restore_head.clicked.connect(self._on_restore_head)
        head_row.addWidget(self.btn_fade_head, 1)
        head_row.addWidget(self.btn_restore_head, 1)
        sl.addLayout(head_row)

        # Top Heatmap Matches / Nearest Neighbors List
        nbr_hdr = QHBoxLayout()
        self.lbl_nbr_title = QLabel("Hottest Concepts in Model")
        self.lbl_nbr_title.setObjectName("SectionTitle")
        self.btn_clear_snips = QPushButton("Clear Cards")
        self.btn_clear_snips.setObjectName("GhostBtn")
        self.btn_clear_snips.setToolTip("Clear cached image snippets for the current model")
        self.btn_clear_snips.clicked.connect(self._on_clear_model_snippets)
        nbr_hdr.addWidget(self.lbl_nbr_title)
        nbr_hdr.addStretch(1)
        nbr_hdr.addWidget(self.btn_clear_snips)
        sl.addLayout(nbr_hdr)

        self.list_matches = QListWidget()
        self.list_matches.itemClicked.connect(self._on_match_clicked)
        sl.addWidget(self.list_matches, 1)

        splitter.addWidget(canvas_frame)
        splitter.addWidget(side)
        splitter.setSizes([1060, 340])
        root.addWidget(splitter, 1)

    # ------------------------------------------------------------------
    # Lifecycle & Public Hooks
    # ------------------------------------------------------------------

    def on_busy_changed(self, busy: bool, owner_tab_id: str | None = None) -> None:
        self._busy = busy
        self.canvas.is_generating = busy
        self.btn_scan.setEnabled(not busy)
        self.btn_search.setEnabled(not busy)
        self.btn_resolve_visible.setEnabled(not busy and self._atlas is not None)
        self.btn_clear_snips.setEnabled(not busy)
        self._update_selection_action_buttons()

    def _update_selection_action_buttons(self) -> None:
        info = self._selected_info
        if self._busy or info is None or info.get("is_demo"):
            self.btn_resolve_one.setEnabled(False)
            self.btn_refine_crisp.setEnabled(False)
            self.btn_erase.setEnabled(False)
            return
        has_model = getattr(self.engine, "pipe", None) is not None
        kind = info.get("kind")
        if kind == "word":
            erased = bool(info.get("erased", False))
            self.btn_resolve_one.setEnabled(has_model)
            self.btn_refine_crisp.setEnabled(has_model)
            self.btn_erase.setEnabled(not erased)
        elif kind == "probe":
            self.btn_resolve_one.setEnabled(has_model)
            self.btn_refine_crisp.setEnabled(has_model)
            self.btn_erase.setEnabled(False)
        elif kind == "head":
            has_prompt = bool(self._item_prompt(info))
            entry: HeadDictionaryEntry | None = info.get("entry")
            self.btn_resolve_one.setEnabled(has_model and has_prompt)
            self.btn_refine_crisp.setEnabled(has_model and has_prompt)
            self.btn_erase.setEnabled(bool(entry is not None and entry.axes))
        else:
            self.btn_resolve_one.setEnabled(False)
            self.btn_refine_crisp.setEnabled(False)
            self.btn_erase.setEnabled(False)

    def reset_scan_status(self, message: str | None = None) -> None:
        if message:
            self.lbl_atlas_stats.setText(message)
        elif self._atlas is not None:
            self.lbl_atlas_stats.setText(
                f"{len(self._atlas.words)} concepts · {len(self.canvas.snippets)} cards in 3D"
            )
        else:
            self.lbl_atlas_stats.setText("Load a model and click Scan Model to map embeddings in 3D")

    def stop_timers(self) -> None:
        self.canvas.stop_timers()

    def on_model_loaded(self, _status: dict[str, Any]) -> None:
        self._atlas = None
        self._dict_res = None
        self._xray_res = None
        self._galaxy = None
        self._selected_info = None
        self.canvas.clear_snippets()
        self.canvas.set_atlas(None)
        self.list_matches.clear()
        self.lbl_atlas_stats.setText("Model loaded — scanning 3D embedding space…")
        self._show_preview_image(None, "No Preview")

    def set_scan_results(
        self,
        atlas: EmbeddingAtlas | None,
        dict_res: ModelDictionaryResult | None,
        galaxy: ConceptGalaxyLayout | None,
        cached_snippets: dict[str, tuple[str, Image.Image]],
        head_scales: dict[tuple[int, int], float],
        erased_words: set[str],
    ) -> None:
        self._atlas = atlas
        self._dict_res = dict_res
        self._galaxy = galaxy
        self.canvas.clear_snippets()
        for k, (tier, im) in cached_snippets.items():
            self.canvas.set_snippet(k, tier, im)
        self.canvas.set_scene_data(dict_res, self._xray_res, galaxy, head_scales, erased_words, atlas=atlas)
        if atlas is not None:
            self.lbl_atlas_stats.setText(
                f"{len(atlas.words)} concepts · {len(cached_snippets)} cached cards · {len(dict_res.entries) if dict_res else 0} heads"
            )
            _, top = atlas.compute_heatmap(None, mode="weights")
            self._populate_matches(top, "Hottest Concepts by Weight Energy")
            self.btn_resolve_visible.setEnabled(not self._busy)
            if self.chk_auto_resolve.isChecked() and not self._busy:
                self._request_resolve_visible(limit=4, is_background=True)

    def set_heatmap_results(
        self,
        heat_res: dict[str, Any],
        xray_res: ConceptXRayResult | None,
        head_scales: dict[tuple[int, int], float],
        erased_words: set[str],
    ) -> None:
        self._xray_res = xray_res
        self.canvas.set_scene_data(self._dict_res, xray_res, self._galaxy, head_scales, erased_words, atlas=self._atlas)
        self.canvas.set_heatmap_query_result(heat_res)
        q = str(heat_res.get("query", "") or "")
        top = heat_res.get("top_matches") or []
        self._populate_matches(top, f"Heatmap Matches for “{q}”" if q else "Hottest Concepts")
        if q:
            self.canvas.focus_word(q)
            # Auto-switch to Neighborhood view if user is in Embedding Space & searched a term?
            # Keep user's view choice, or let them toggle Neighborhood cleanly!
            if self.chk_auto_resolve.isChecked() and not self._busy:
                self._request_resolve_visible(limit=4, is_background=True)

    def sync_sculpt_state(self, head_scales: dict[tuple[int, int], float], erased_words: set[str]) -> None:
        self.canvas.set_scene_data(self._dict_res, self._xray_res, self._galaxy, head_scales, erased_words, atlas=self._atlas)

    def clear_pending_resolving(self) -> None:
        if self.canvas.resolving_keys:
            self.canvas.resolving_keys.clear()
            self.canvas.update()
        if self.lbl_tier_badge.text() in ("Resolving…", "Refining…"):
            info = self._selected_info
            if info is None:
                self.lbl_tier_badge.setText("No Preview")
            elif info.get("is_demo"):
                self.lbl_tier_badge.setText("Demo")
            else:
                skey = self._item_snippet_key(info)
                snip = self.canvas.snippets.get(skey)
                if snip is not None:
                    self.lbl_tier_badge.setText("Crisp · cached" if snip[0] == "crisp" else "Glimpse · cached")
                else:
                    self.lbl_tier_badge.setText("Heatmap Only")

    def on_snippet_resolved(self, key: str, tier: str, pil_img: Image.Image, elapsed_ms: int) -> None:
        self.canvas.set_snippet(key, tier, pil_img)
        if self._atlas is not None:
            self.lbl_atlas_stats.setText(
                f"{len(self._atlas.words)} concepts · {len(self.canvas.snippets)} cards in 3D"
            )
        # Update right preview card immediately if this matches the selected item
        sel = self._selected_info
        if sel is not None:
            sel_key = self._item_snippet_key(sel)
            if sel_key == key.lower():
                sel["snippet_tier"] = tier
                sel["snippet_pil"] = pil_img
                badge = f"{'Crisp' if tier == 'crisp' else 'Glimpse'}" + (f" · {elapsed_ms} ms" if elapsed_ms > 0 else " · cached")
                self._show_preview_image(pil_img, badge)

    # ------------------------------------------------------------------
    # Internal Handlers
    # ------------------------------------------------------------------

    def _switch_mode(self, mode: str) -> None:
        self.canvas.set_view_mode(mode)
        if mode == "neighborhood" and self._atlas is not None and self.canvas.nbr_indices is None:
            # Build a neighborhood around currently selected word or hottest concept
            q = self.edit_search.text().strip()
            if not q and self._selected_info and self._selected_info.get("kind") == "word":
                q = str(self._selected_info.get("word", ""))
            if not q and self._atlas.words:
                q = self._atlas.words[int(self._atlas.weight_energy.argmax())]
            if q:
                self.search_heatmap_requested.emit(q, str(self.combo_heat_mode.currentData() or "combined"))

    def _on_search_typed(self, text: str) -> None:
        self.canvas.search_text = text.strip()
        self.canvas.update()

    def _on_search_submit(self) -> None:
        q = self.edit_search.text().strip()
        mode = str(self.combo_heat_mode.currentData() or "combined")
        if self._atlas is None and getattr(self.engine, "pipe", None) is None:
            self.toast_requested.emit("Load a model first to search its 3D embeddings")
            return
        self.search_heatmap_requested.emit(q, mode)

    def _on_heat_mode_changed(self) -> None:
        if self._atlas is None:
            return
        q = self.edit_search.text().strip() or self.canvas.active_query
        mode = str(self.combo_heat_mode.currentData() or "combined")
        self.search_heatmap_requested.emit(q, mode)

    def _on_probe_toggled(self, checked: bool) -> None:
        self.canvas.probe_mode = checked
        self.canvas.update()
        if checked:
            self.toast_requested.emit("Probe Mode ON — click empty 3D space between words to blend & preview")

    def _on_billboards_toggled(self, checked: bool) -> None:
        self.canvas.show_billboards = checked
        self.canvas.update()

    def _on_autorot_toggled(self, checked: bool) -> None:
        self.canvas.auto_rotate = checked

    def _on_card_size_changed(self, val: int) -> None:
        self.canvas.billboard_scale = val / 100.0
        self.canvas.update()

    def _on_viewport_settled(self) -> None:
        if not self.isVisible() or self._busy or self._atlas is None:
            return
        if self.chk_auto_resolve.isChecked() and self.canvas.view_mode != "layers":
            self._request_resolve_visible(limit=4, is_background=True)

    def _request_resolve_visible(self, limit: int = 4, is_background: bool = False) -> None:
        if self._busy or self._atlas is None or getattr(self.engine, "pipe", None) is None:
            return
        items = self.canvas.get_visible_unresolved_nodes(limit=limit, tier="glimpse")
        if not items:
            return
        for it in items:
            self.canvas.resolving_keys.add(str(it["key"]).lower())
        self.canvas.update()
        self.resolve_snippets_requested.emit(items, "glimpse", is_background)

    def _on_probe_dropped(self, probe: dict[str, Any]) -> None:
        recipe = probe.get("recipe") or []
        pkey = str(probe["key"]).lower()
        recipe_txt = " + ".join(f"{w} ({int(wt * 100)}%)" for w, wt in recipe)
        prompt_blend = ", ".join(w for w, _ in recipe[:3])
        info = {
            "kind": "probe",
            "key": ("probe", pkey),
            "probe_key": pkey,
            "pos3": probe["pos"],
            "recipe": recipe,
            "prompt": prompt_blend,
            "is_demo": False,
        }
        self._on_selection_changed(info)
        self.lbl_sel_title.setText("◎ 3D Space Probe")
        self.lbl_sel_sub.setText(f"Blended embeddings: {recipe_txt}")
        if not self._busy and getattr(self.engine, "pipe", None) is not None:
            self.canvas.resolving_keys.add(pkey)
            self.lbl_tier_badge.setText("Resolving…")
            self.canvas.update()
            self.resolve_snippets_requested.emit(
                [{"key": pkey, "prompt": prompt_blend, "blend": recipe}],
                "glimpse",
                False,
            )

    def _item_snippet_key(self, info: dict[str, Any]) -> str:
        kind = info.get("kind")
        if kind == "word":
            return str(info.get("word", "")).lower()
        if kind == "probe":
            return str(info.get("probe_key", "")).lower()
        if kind == "head":
            return f"head_{info.get('layer_idx', 0)}_{info.get('head_idx', 0)}"
        return ""

    def _item_prompt(self, info: dict[str, Any]) -> str:
        kind = info.get("kind")
        if kind == "word":
            return str(info.get("word", ""))
        if kind == "probe":
            recipe = info.get("recipe") or []
            return ", ".join(w for w, _ in recipe[:3])
        if kind == "head":
            return str(info.get("short_words", "") or "")
        return ""

    def _show_preview_image(self, pil_img: Image.Image | None, badge: str) -> None:
        self.lbl_tier_badge.setText(badge)
        if pil_img is None:
            self.lbl_preview.setPixmap(QPixmap())
            self.lbl_preview.setText("Click any word or glowing node in 3D\nto resolve its image snippet here.")
            return
        pix = pil_to_qpixmap(pil_img).scaled(
            246, 246, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.lbl_preview.setText("")
        self.lbl_preview.setPixmap(pix)

    def _on_hover_changed(self, info: dict[str, Any] | None) -> None:
        # While hovering a card that already has a cached snippet, show instant zero-cost preview if nothing selected
        if self._selected_info is not None or info is None:
            return
        k = self._item_snippet_key(info)
        snip = self.canvas.snippets.get(k)
        if snip is not None:
            self._show_preview_image(snip[2], f"{'Crisp' if snip[0] == 'crisp' else 'Glimpse'} (hover)")
            self.lbl_sel_title.setText(f"“{info.get('word', '')}”" if info.get("kind") == "word" else "Hovered node")

    def _on_selection_changed(self, info: dict[str, Any] | None) -> None:
        self._selected_info = info
        self.btn_fade_head.setVisible(False)
        self.btn_restore_head.setVisible(False)

        if info is None:
            self.lbl_sel_title.setText("No node selected")
            self.lbl_sel_sub.setText("Search a word to ignite the 3D heatmap, or click any node to inspect & preview.")
            self.bar_heat.setValue(0)
            self.bar_weight.setValue(0)
            self.lbl_heat_m.setText("Search Heat: —")
            self.lbl_weight_m.setText("Weight Energy: —")
            for b in (self.btn_resolve_one, self.btn_refine_crisp, self.btn_send_img, self.btn_send_vid, self.btn_erase):
                b.setEnabled(False)
            self._show_preview_image(None, "No Preview")
            return

        if info.get("is_demo"):
            self.lbl_sel_title.setText(f"Preview: “{info.get('word', 'node')}”")
            self.lbl_sel_sub.setText("Load a model and click Scan Model to map real weights & resolve image snippets.")
            for b in (self.btn_resolve_one, self.btn_refine_crisp, self.btn_send_img, self.btn_send_vid, self.btn_erase):
                b.setEnabled(False)
            self._show_preview_image(None, "Demo")
            return

        has_model = getattr(self.engine, "pipe", None) is not None
        skey = self._item_snippet_key(info)
        snip = self.canvas.snippets.get(skey)
        if snip is not None:
            self._show_preview_image(snip[2], "Crisp · cached" if snip[0] == "crisp" else "Glimpse · cached")
        else:
            self._show_preview_image(None, "Resolving…" if skey in self.canvas.resolving_keys else "Heatmap Only")

        kind = info["kind"]
        if kind == "word":
            word = str(info["word"])
            cat = CAT_LABELS.get(info.get("category", "other"), "Concept")
            heat = float(info.get("heat", 0.0))
            we = float(info.get("weight_energy", 0.0))
            erased = bool(info.get("erased", False))
            self.lbl_sel_title.setText(f"“{word}”  ·  {cat}")
            self.lbl_sel_sub.setText(
                "Carved out of model weights." if erased else "Click Refine Crisp to sharpen this 3D snippet, or send straight to Image/Video Gen."
            )
            self.bar_heat.setValue(int(round(heat * 100)))
            self.bar_weight.setValue(int(round(we * 100)))
            self.lbl_heat_m.setText(f"Search Heat: {int(round(heat * 100))}%")
            self.lbl_weight_m.setText(f"Weight Energy: {int(round(we * 100))}%")
            self.btn_resolve_one.setEnabled(has_model and not self._busy)
            self.btn_refine_crisp.setEnabled(has_model and not self._busy)
            self.btn_send_img.setEnabled(True)
            self.btn_send_vid.setEnabled(True)
            self.btn_erase.setEnabled(not erased and not self._busy)
            # Auto-resolve clicked node immediately if not cached yet!
            if snip is None and has_model and not self._busy and skey not in self.canvas.resolving_keys:
                self.canvas.resolving_keys.add(skey)
                self.lbl_tier_badge.setText("Resolving…")
                self.canvas.update()
                self.resolve_snippets_requested.emit([{"key": skey, "prompt": word, "blend": None}], "glimpse", False)

        elif kind == "probe":
            recipe = info.get("recipe") or []
            recipe_txt = " + ".join(f"{w} {int(wt * 100)}%" for w, wt in recipe)
            self.lbl_sel_title.setText("◎ 3D Space Probe")
            self.lbl_sel_sub.setText(f"Interpolated point: {recipe_txt}")
            self.bar_heat.setValue(100)
            self.bar_weight.setValue(80)
            self.lbl_heat_m.setText("Probe Blend: Active")
            self.lbl_weight_m.setText(f"Donors: {len(recipe)} words")
            self.btn_resolve_one.setEnabled(has_model and not self._busy)
            self.btn_refine_crisp.setEnabled(has_model and not self._busy)
            self.btn_send_img.setEnabled(True)
            self.btn_send_vid.setEnabled(True)
            self.btn_erase.setEnabled(False)

        elif kind == "head":
            entry: HeadDictionaryEntry | None = info.get("entry")
            li, hi = int(info["layer_idx"]), int(info["head_idx"])
            total_l = int(info.get("total_layers", 1))
            scale_val = float(info.get("scale", 1.0))
            heat = float(info.get("heat", 0.0))
            friendly = _friendly_layer_label(li, total_l)
            if entry is not None and entry.axes:
                pos = ", ".join(w for w, _ in entry.axes[0].pos_words[:4])
                neg = ", ".join(w for w, _ in entry.axes[0].neg_words[:3])
                self.lbl_sel_title.setText(f"Head #{hi + 1}: {pos}")
                self.lbl_sel_sub.setText(f"{friendly}\nOpposite of: {neg}  ·  Strength: {int(scale_val * 100)}%")
                self.btn_erase.setEnabled(not self._busy)
            else:
                self.lbl_sel_title.setText(f"Layer {li + 1} · Head #{hi + 1}")
                self.lbl_sel_sub.setText(f"{friendly}  ·  Strength: {int(scale_val * 100)}%")
                self.btn_erase.setEnabled(False)
            self.bar_heat.setValue(int(round(heat * 100)))
            self.bar_weight.setValue(int(round(scale_val * 100)))
            self.lbl_heat_m.setText(f"X-Ray Heat: {int(round(heat * 100))}%")
            self.lbl_weight_m.setText(f"Head Strength: {int(round(scale_val * 100))}%")
            self.btn_resolve_one.setEnabled(has_model and not self._busy and bool(self._item_prompt(info)))
            self.btn_refine_crisp.setEnabled(has_model and not self._busy and bool(self._item_prompt(info)))
            self.btn_send_img.setEnabled(bool(self._item_prompt(info)))
            self.btn_send_vid.setEnabled(bool(self._item_prompt(info)))
            self.btn_fade_head.setVisible(scale_val > 0.25)
            self.btn_restore_head.setVisible(scale_val < 0.99)

    def _resolve_selected(self, tier: str) -> None:
        info = self._selected_info
        if not info or info.get("is_demo") or self._busy:
            return
        skey = self._item_snippet_key(info)
        prompt = self._item_prompt(info)
        if not skey or not prompt:
            return
        blend = info.get("recipe") if info.get("kind") == "probe" else None
        self.canvas.resolving_keys.add(skey)
        self.lbl_tier_badge.setText("Refining…" if tier == "crisp" else "Resolving…")
        self.canvas.update()
        self.resolve_snippets_requested.emit([{"key": skey, "prompt": prompt, "blend": blend}], tier, False)

    def _on_send_image(self) -> None:
        if self._selected_info:
            p = self._item_prompt(self._selected_info)
            if p:
                self.send_to_image_requested.emit(p)

    def _on_send_video(self) -> None:
        if self._selected_info:
            p = self._item_prompt(self._selected_info)
            if p:
                self.send_to_video_requested.emit(p)

    def _on_erase_clicked(self) -> None:
        info = self._selected_info
        if not info or info.get("is_demo"):
            return
        if info["kind"] == "word":
            self.erase_word_requested.emit(str(info["word"]))
        elif info["kind"] == "head":
            entry: HeadDictionaryEntry | None = info.get("entry")
            if entry is not None and entry.axes:
                ax = entry.axes[0]
                lbl = ", ".join(w for w, _ in ax.pos_words[:3])
                self.carve_axis_requested.emit(entry.layer_idx, entry.head_idx, lbl, ax.vector.tolist())

    def _on_fade_head(self) -> None:
        info = self._selected_info
        if not info or info.get("kind") != "head":
            return
        li, hi = int(info["layer_idx"]), int(info["head_idx"])
        self.shrink_head_requested.emit(li, hi, 0.20)
        info["scale"] = 0.20
        self._on_selection_changed(info)

    def _on_restore_head(self) -> None:
        info = self._selected_info
        if not info or info.get("kind") != "head":
            return
        li, hi = int(info["layer_idx"]), int(info["head_idx"])
        self.restore_head_requested.emit(li, hi)
        info["scale"] = 1.0
        self._on_selection_changed(info)

    def _populate_matches(self, matches: list[tuple[int, str, float]], title: str) -> None:
        self.lbl_nbr_title.setText(title)
        self.list_matches.clear()
        for _idx, word, score in matches[:28]:
            has_card = "🖼 " if word.lower() in self.canvas.snippets else "● "
            item = QListWidgetItem(f"{has_card}{word}   ({int(round(score * 100))}%)")
            item.setData(Qt.ItemDataRole.UserRole, word)
            self.list_matches.addItem(item)

    def _on_match_clicked(self, item: QListWidgetItem) -> None:
        word = item.data(Qt.ItemDataRole.UserRole)
        if not word:
            return
        self.canvas.focus_word(str(word))

    def _on_clear_model_snippets(self) -> None:
        mid = str(getattr(self.engine, "model_id", "") or "")
        n = clear_snippet_cache(mid if mid else None)
        self.canvas.clear_snippets()
        self._show_preview_image(None, "Cleared")
        self.toast_requested.emit(f"Cleared {n} cached 3D image snippets")
