"""UI builders and sub-view handlers for ModelViewerTab (3D Atlas, 2D Brain X-Ray, Model Dictionary)."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from brain3d import Embedding3DCanvas

from .widgets import InfernoLegendBar, XRayHeatmapWidget


# ------------------------------------------------------------------
# 3D Atlas Page Builders
# ------------------------------------------------------------------


def build_subview_switcher_bar(tab: Any) -> QFrame:
    """Build the top-level sub-view switcher bar (3D Atlas / 2D Brain X-Ray / Model Dictionary)."""
    sv_bar = QFrame()
    sv_bar.setObjectName("PromptBar")
    sv_lay = QHBoxLayout(sv_bar)
    sv_lay.setContentsMargins(10, 6, 10, 6)
    sv_lay.setSpacing(6)

    lbl_view = QLabel("View")
    lbl_view.setObjectName("MutedText")
    tab.btn_sub_3d = QPushButton("3D Atlas")
    tab.btn_sub_xray = QPushButton("2D Brain X-Ray")
    tab.btn_sub_dict = QPushButton("Model Dictionary")
    tab._subview_grp = QButtonGroup(tab)
    tab._subview_grp.setExclusive(True)
    for idx, b in enumerate((tab.btn_sub_3d, tab.btn_sub_xray, tab.btn_sub_dict)):
        b.setObjectName("SegBtn")
        b.setCheckable(True)
        tab._subview_grp.addButton(b, idx)
    tab.btn_sub_3d.setChecked(True)
    tab._subview_grp.idClicked.connect(tab._switch_subview)

    sv_lay.addWidget(lbl_view)
    sv_lay.addWidget(tab.btn_sub_3d)
    sv_lay.addWidget(tab.btn_sub_xray)
    sv_lay.addWidget(tab.btn_sub_dict)
    sv_lay.addStretch(1)
    return sv_bar


def build_3d_control_bar(tab: Any) -> QFrame:
    """Build the 3D Atlas control bar with mode toggles, search heatmap, and snippet controls."""
    bar = QFrame()
    bar.setObjectName("PromptBar")
    bl = QVBoxLayout(bar)
    bl.setContentsMargins(10, 7, 10, 7)
    bl.setSpacing(6)

    row1 = QHBoxLayout()
    row1.setSpacing(6)

    tab.btn_mode_embed = QPushButton("Embedding Space")
    tab.btn_mode_nbr = QPushButton("Neighborhood")
    tab.btn_mode_layers = QPushButton("3D Layers")
    tab._mode_grp = QButtonGroup(tab)
    tab._mode_grp.setExclusive(True)
    for b in (tab.btn_mode_embed, tab.btn_mode_nbr, tab.btn_mode_layers):
        b.setObjectName("SegBtn")
        b.setCheckable(True)
        tab._mode_grp.addButton(b)
    tab.btn_mode_embed.setChecked(True)
    tab.btn_mode_embed.clicked.connect(lambda: tab._switch_mode("embedding"))
    tab.btn_mode_nbr.clicked.connect(lambda: tab._switch_mode("neighborhood"))
    tab.btn_mode_layers.clicked.connect(lambda: tab._switch_mode("layers"))

    tab.edit_search = QLineEdit()
    tab.edit_search.setObjectName("Search3D")
    tab.edit_search.setPlaceholderText("Word search heatmap (e.g. ocean, volcano, neon, cyberpunk, watercolor)…")
    tab.edit_search.textChanged.connect(tab._on_search_typed)
    tab.edit_search.returnPressed.connect(tab._on_search_submit)

    tab.btn_search = QPushButton("Heat Search")
    tab.btn_search.setObjectName("PrimaryBtn")
    tab.btn_search.clicked.connect(tab._on_search_submit)

    tab.combo_heat_mode = QComboBox()
    tab.combo_heat_mode.addItem("Heat: Text + Weights", "combined")
    tab.combo_heat_mode.addItem("Heat: Text Embeddings", "text")
    tab.combo_heat_mode.addItem("Heat: Weight Energy", "weights")
    tab.combo_heat_mode.setFixedWidth(164)
    tab.combo_heat_mode.currentIndexChanged.connect(tab._on_heat_mode_changed)

    tab.btn_scan = QPushButton("Scan Model")
    tab.btn_scan.setObjectName("TealBtn")
    tab.btn_scan.setToolTip("Encode concept embeddings & measure denoiser weights for the loaded model")
    tab.btn_scan.clicked.connect(tab.scan_requested.emit)

    row1.addWidget(tab.btn_mode_embed)
    row1.addWidget(tab.btn_mode_nbr)
    row1.addWidget(tab.btn_mode_layers)
    row1.addWidget(tab.edit_search, 1)
    row1.addWidget(tab.btn_search)
    row1.addWidget(tab.combo_heat_mode)
    row1.addWidget(tab.btn_scan)
    bl.addLayout(row1)

    row2 = QHBoxLayout()
    row2.setSpacing(10)

    tab.btn_probe = QPushButton("◎ Probe Space")
    tab.btn_probe.setObjectName("ChipBtn")
    tab.btn_probe.setCheckable(True)
    tab.btn_probe.setToolTip("Click empty 3D space between words to interpolate embeddings and preview what lives there")
    tab.btn_probe.toggled.connect(tab._on_probe_toggled)

    tab.chk_auto_resolve = QCheckBox("Auto-Resolve Visible Cards")
    tab.chk_auto_resolve.setChecked(False)
    tab.chk_auto_resolve.setToolTip(
        "When enabled (and GPU headroom is healthy), automatically resolves visible heatmap nodes into 3D cards after orbiting"
    )

    tab.btn_resolve_visible = QPushButton("Resolve Visible (4)")
    tab.btn_resolve_visible.setObjectName("GhostBtn")
    tab.btn_resolve_visible.setToolTip("Generate fast visual glimpses for the 4 hottest unresolved nodes currently in view")
    tab.btn_resolve_visible.clicked.connect(lambda: tab._request_resolve_visible(limit=4, is_background=False))

    tab.chk_billboards = QCheckBox("3D Image Cards")
    tab.chk_billboards.setChecked(True)
    tab.chk_billboards.toggled.connect(tab._on_billboards_toggled)

    tab.chk_autorot = QCheckBox("Orbit")
    tab.chk_autorot.setChecked(True)
    tab.chk_autorot.toggled.connect(tab._on_autorot_toggled)

    lbl_csz = QLabel("Card Size")
    lbl_csz.setObjectName("MutedText")
    tab.slider_card_sz = QSlider(Qt.Orientation.Horizontal)
    tab.slider_card_sz.setRange(60, 180)
    tab.slider_card_sz.setValue(105)
    tab.slider_card_sz.setFixedWidth(90)
    tab.slider_card_sz.valueChanged.connect(tab._on_card_size_changed)

    tab.btn_reset_cam = QPushButton("↺ Reset View")
    tab.btn_reset_cam.setObjectName("GhostBtn")
    tab.btn_reset_cam.clicked.connect(lambda: tab.canvas.reset_camera())

    tab.lbl_atlas_stats = QLabel("Load a model and click Scan Model to map embeddings in 3D")
    tab.lbl_atlas_stats.setObjectName("MutedText")

    row2.addWidget(tab.btn_probe)
    row2.addWidget(tab.chk_auto_resolve)
    row2.addWidget(tab.btn_resolve_visible)
    row2.addWidget(tab.chk_billboards)
    row2.addWidget(tab.chk_autorot)
    row2.addWidget(lbl_csz)
    row2.addWidget(tab.slider_card_sz)
    row2.addStretch(1)
    row2.addWidget(tab.lbl_atlas_stats)
    row2.addWidget(tab.btn_reset_cam)
    bl.addLayout(row2)
    return bar


def _build_inspector_actions(tab: Any, sl: QVBoxLayout) -> None:
    act1 = QHBoxLayout()
    act1.setSpacing(6)
    tab.btn_resolve_one = QPushButton("Preview Glimpse")
    tab.btn_resolve_one.setObjectName("TealBtn")
    tab.btn_resolve_one.setEnabled(False)
    tab.btn_resolve_one.clicked.connect(lambda: tab._resolve_selected("glimpse"))

    tab.btn_refine_crisp = QPushButton("Refine Crisp")
    tab.btn_refine_crisp.setObjectName("PrimaryBtn")
    tab.btn_refine_crisp.setEnabled(False)
    tab.btn_refine_crisp.clicked.connect(lambda: tab._resolve_selected("crisp"))
    act1.addWidget(tab.btn_resolve_one, 1)
    act1.addWidget(tab.btn_refine_crisp, 1)
    sl.addLayout(act1)

    act2 = QHBoxLayout()
    act2.setSpacing(6)
    tab.btn_send_img = QPushButton("→ Image Gen")
    tab.btn_send_img.setObjectName("GhostBtn")
    tab.btn_send_img.setEnabled(False)
    tab.btn_send_img.clicked.connect(tab._on_send_image)

    tab.btn_send_vid = QPushButton("→ Video Gen")
    tab.btn_send_vid.setObjectName("GhostBtn")
    tab.btn_send_vid.setEnabled(False)
    tab.btn_send_vid.clicked.connect(tab._on_send_video)

    tab.btn_erase = QPushButton("Erase")
    tab.btn_erase.setObjectName("EraseBtn")
    tab.btn_erase.setEnabled(False)
    tab.btn_erase.clicked.connect(tab._on_erase_clicked)
    act2.addWidget(tab.btn_send_img, 1)
    act2.addWidget(tab.btn_send_vid, 1)
    act2.addWidget(tab.btn_erase)
    sl.addLayout(act2)

    head_row = QHBoxLayout()
    head_row.setSpacing(6)
    tab.btn_fade_head = QPushButton("Fade Head (20%)")
    tab.btn_fade_head.setObjectName("GhostBtn")
    tab.btn_fade_head.setVisible(False)
    tab.btn_fade_head.clicked.connect(tab._on_fade_head)
    tab.btn_restore_head = QPushButton("Restore Head")
    tab.btn_restore_head.setObjectName("GhostBtn")
    tab.btn_restore_head.setVisible(False)
    tab.btn_restore_head.clicked.connect(tab._on_restore_head)
    head_row.addWidget(tab.btn_fade_head, 1)
    head_row.addWidget(tab.btn_restore_head, 1)
    sl.addLayout(head_row)


def build_3d_inspector_panel(tab: Any) -> QFrame:
    """Build the right-hand live snippet preview, meters, actions, and hottest matches list."""
    side = QFrame()
    side.setObjectName("SidePanel")
    side.setMinimumWidth(290)
    side.setMaximumWidth(400)
    sl = QVBoxLayout(side)
    sl.setContentsMargins(12, 10, 12, 10)
    sl.setSpacing(8)

    prev_hdr = QHBoxLayout()
    lbl_p = QLabel("Live Visual Snippet")
    lbl_p.setObjectName("SectionTitle")
    tab.lbl_tier_badge = QLabel("No Preview")
    tab.lbl_tier_badge.setObjectName("StatusPill")
    prev_hdr.addWidget(lbl_p)
    prev_hdr.addStretch(1)
    prev_hdr.addWidget(tab.lbl_tier_badge)
    sl.addLayout(prev_hdr)

    tab.lbl_preview = QLabel("Click any word or glowing node in 3D\nto resolve its image snippet here.")
    tab.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
    tab.lbl_preview.setMinimumSize(240, 240)
    tab.lbl_preview.setMaximumHeight(270)
    tab.lbl_preview.setStyleSheet(
        "background-color: #070a12; border: 1px solid #222b44; border-radius: 10px; color: #6c7a9c; font-size: 12px;"
    )
    sl.addWidget(tab.lbl_preview)

    tab.lbl_sel_title = QLabel("No node selected")
    tab.lbl_sel_title.setObjectName("CardTitle")
    tab.lbl_sel_title.setWordWrap(True)
    tab.lbl_sel_sub = QLabel("Search a word above to ignite the 3D heatmap, or drag to explore.")
    tab.lbl_sel_sub.setObjectName("CardSub")
    tab.lbl_sel_sub.setWordWrap(True)
    sl.addWidget(tab.lbl_sel_title)
    sl.addWidget(tab.lbl_sel_sub)

    meters = QHBoxLayout()
    meters.setSpacing(8)
    m1 = QVBoxLayout()
    m1.setSpacing(2)
    tab.lbl_heat_m = QLabel("Search Heat: —")
    tab.lbl_heat_m.setObjectName("MutedText")
    tab.bar_heat = QProgressBar()
    tab.bar_heat.setRange(0, 100)
    tab.bar_heat.setValue(0)
    tab.bar_heat.setTextVisible(False)
    m1.addWidget(tab.lbl_heat_m)
    m1.addWidget(tab.bar_heat)

    m2 = QVBoxLayout()
    m2.setSpacing(2)
    tab.lbl_weight_m = QLabel("Weight Energy: —")
    tab.lbl_weight_m.setObjectName("MutedText")
    tab.bar_weight = QProgressBar()
    tab.bar_weight.setRange(0, 100)
    tab.bar_weight.setValue(0)
    tab.bar_weight.setTextVisible(False)
    m2.addWidget(tab.lbl_weight_m)
    m2.addWidget(tab.bar_weight)
    meters.addLayout(m1, 1)
    meters.addLayout(m2, 1)
    sl.addLayout(meters)

    _build_inspector_actions(tab, sl)

    nbr_hdr = QHBoxLayout()
    tab.lbl_nbr_title = QLabel("Hottest Concepts in Model")
    tab.lbl_nbr_title.setObjectName("SectionTitle")
    tab.btn_clear_snips = QPushButton("Clear Cards")
    tab.btn_clear_snips.setObjectName("GhostBtn")
    tab.btn_clear_snips.setToolTip("Clear cached image snippets for the current model")
    tab.btn_clear_snips.clicked.connect(tab._on_clear_model_snippets)
    nbr_hdr.addWidget(tab.lbl_nbr_title)
    nbr_hdr.addStretch(1)
    nbr_hdr.addWidget(tab.btn_clear_snips)
    sl.addLayout(nbr_hdr)

    tab.list_matches = QListWidget()
    tab.list_matches.itemClicked.connect(tab._on_match_clicked)
    sl.addWidget(tab.list_matches, 1)
    return side


def build_3d_atlas_page(tab: Any) -> QWidget:
    """Build Page 0: 3D Atlas control bar, 3D viewport canvas, and side inspector."""
    page_3d = QWidget()
    p3d_lay = QVBoxLayout(page_3d)
    p3d_lay.setContentsMargins(0, 0, 0, 0)
    p3d_lay.setSpacing(8)
    p3d_lay.addWidget(build_3d_control_bar(tab))

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.setHandleWidth(7)

    canvas_frame = QFrame()
    canvas_frame.setObjectName("Canvas3DFrame")
    cf_lay = QVBoxLayout(canvas_frame)
    cf_lay.setContentsMargins(0, 0, 0, 0)
    cf_lay.setSpacing(0)

    tab.canvas = Embedding3DCanvas()
    tab.canvas.selection_changed.connect(tab._on_selection_changed)
    tab.canvas.hover_changed.connect(tab._on_hover_changed)
    tab.canvas.probe_dropped.connect(tab._on_probe_dropped)
    tab.canvas.viewport_settled.connect(tab._on_viewport_settled)
    cf_lay.addWidget(tab.canvas, 1)

    hint_bar = QFrame()
    hint_bar.setObjectName("InspectorCard")
    hb = QHBoxLayout(hint_bar)
    hb.setContentsMargins(12, 5, 12, 5)
    tab.lbl_hint = QLabel(
        "Drag: Orbit  ·  Right-Drag: Pan  ·  Wheel: Zoom  ·  Click: Inspect & Preview  ·  Shift+Click: Probe Space Between Words"
    )
    tab.lbl_hint.setObjectName("CardSub")
    hb.addWidget(tab.lbl_hint, 1)
    cf_lay.addWidget(hint_bar)

    splitter.addWidget(canvas_frame)
    splitter.addWidget(build_3d_inspector_panel(tab))
    splitter.setSizes([1060, 340])
    p3d_lay.addWidget(splitter, 1)
    return page_3d


# ------------------------------------------------------------------
# 2D Brain X-Ray & Model Dictionary Sub-View Builders
# ------------------------------------------------------------------


def _build_xray_sculpt_panel(tab: Any) -> QFrame:
    right_panel = QFrame()
    right_panel.setObjectName("SidePanel")
    right_panel.setMinimumWidth(300)
    right_panel.setMaximumWidth(420)
    rl = QVBoxLayout(right_panel)
    rl.setContentsMargins(12, 10, 12, 10)
    rl.setSpacing(8)

    sculpt_box = QGroupBox("Strictly-Negative Region Sculptor")
    sb = QVBoxLayout(sculpt_box)
    sb.setSpacing(6)

    row_brush = QHBoxLayout()
    tab.lbl_brush_scale = QLabel("Brush Target Scale: 0.20")
    tab.slider_brush_scale = QSlider(Qt.Orientation.Horizontal)
    tab.slider_brush_scale.setRange(0, 100)
    tab.slider_brush_scale.setValue(20)
    tab.slider_brush_scale.valueChanged.connect(tab._on_brush_scale_changed)
    row_brush.addWidget(tab.lbl_brush_scale)
    row_brush.addWidget(tab.slider_brush_scale, 1)
    sb.addLayout(row_brush)

    row_mode = QHBoxLayout()
    tab.combo_dampen_mode = QComboBox()
    tab.combo_dampen_mode.addItem("Smooth to Neighbors", "neighbors")
    tab.combo_dampen_mode.addItem("Zero", "zero")
    tab.combo_dampen_mode.currentIndexChanged.connect(tab._on_dampen_settings_changed)

    tab.chk_dampen_enabled = QCheckBox("Region Dampening")
    tab.chk_dampen_enabled.setChecked(True)
    tab.chk_dampen_enabled.toggled.connect(tab._on_dampen_settings_changed)

    row_mode.addWidget(tab.combo_dampen_mode, 1)
    row_mode.addWidget(tab.chk_dampen_enabled)
    sb.addLayout(row_mode)

    row_auto = QHBoxLayout()
    tab.spin_auto_pct = QSpinBox()
    tab.spin_auto_pct.setRange(5, 50)
    tab.spin_auto_pct.setValue(12)
    tab.spin_auto_pct.setPrefix("Top ")
    tab.spin_auto_pct.setSuffix("%")
    tab.spin_auto_pct.setFixedWidth(84)

    tab.btn_auto_shrink = QPushButton("Auto-Shrink Top %")
    tab.btn_auto_shrink.setObjectName("TealBtn")
    tab.btn_auto_shrink.clicked.connect(tab._on_auto_shrink_clicked)

    tab.btn_reset_regions = QPushButton("Reset All")
    tab.btn_reset_regions.setObjectName("GhostBtn")
    tab.btn_reset_regions.clicked.connect(tab._on_reset_regions_clicked)

    row_auto.addWidget(tab.spin_auto_pct)
    row_auto.addWidget(tab.btn_auto_shrink, 1)
    row_auto.addWidget(tab.btn_reset_regions)
    sb.addLayout(row_auto)

    tab.lbl_shrunk_summary = QLabel("0 head(s) shrunk")
    tab.lbl_shrunk_summary.setObjectName("MutedText")
    sb.addWidget(tab.lbl_shrunk_summary)
    rl.addWidget(sculpt_box)

    lbl_top = QLabel("Top 6 Hottest Regions (click to shrink)")
    lbl_top.setObjectName("SectionTitle")
    rl.addWidget(lbl_top)

    tab.list_top_regions = QListWidget()
    tab.list_top_regions.itemClicked.connect(tab._on_top_region_clicked)
    rl.addWidget(tab.list_top_regions, 1)
    return right_panel


def build_subview_xray(tab: Any) -> QWidget:
    """Build the 2D Brain X-Ray attention-head heatmap & strictly-negative region sculptor."""
    page = QWidget()
    lay = QVBoxLayout(page)
    lay.setContentsMargins(4, 4, 4, 4)
    lay.setSpacing(8)

    top_card = QFrame()
    top_card.setObjectName("SectionCard")
    form = QGridLayout(top_card)
    form.setContentsMargins(12, 10, 12, 10)
    form.setSpacing(6)

    tab.edit_xray_word = QLineEdit()
    tab.edit_xray_word.setPlaceholderText("Concept to search (e.g. watermark, green, hat)")
    tab.edit_xray_word.returnPressed.connect(tab._on_scan_xray_clicked)

    tab.edit_xray_base = QLineEdit()
    tab.edit_xray_base.setPlaceholderText("Baseline word (blank = neutral/empty)")

    tab.btn_xray_scan = QPushButton("Scan X-Ray")
    tab.btn_xray_scan.setObjectName("PrimaryBtn")
    tab.btn_xray_scan.clicked.connect(tab._on_scan_xray_clicked)

    form.addWidget(QLabel("Concept"), 0, 0)
    form.addWidget(tab.edit_xray_word, 0, 1)
    form.addWidget(tab.btn_xray_scan, 0, 2)
    form.addWidget(QLabel("Baseline"), 1, 0)
    form.addWidget(tab.edit_xray_base, 1, 1, 1, 2)
    lay.addWidget(top_card)

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.setHandleWidth(7)

    left_frame = QFrame()
    left_frame.setObjectName("SectionCard")
    ll = QVBoxLayout(left_frame)
    ll.setContentsMargins(10, 8, 10, 8)
    ll.setSpacing(6)

    leg_row = QHBoxLayout()
    leg_row.setSpacing(6)
    l_low = QLabel("0.0")
    l_low.setObjectName("MutedText")
    l_hi = QLabel("1.0")
    l_hi.setObjectName("MutedText")
    l_hint = QLabel("L-drag: Shrink · R-drag: Restore")
    l_hint.setObjectName("MutedText")
    leg_row.addWidget(l_low)
    leg_row.addWidget(InfernoLegendBar(), 1)
    leg_row.addWidget(l_hi)
    leg_row.addWidget(l_hint)
    ll.addLayout(leg_row)

    tab.xray_scroll = QScrollArea()
    tab.xray_scroll.setWidgetResizable(True)
    tab.xray_scroll.setFrameShape(QFrame.Shape.NoFrame)
    tab.xray_heatmap = XRayHeatmapWidget()
    tab.xray_heatmap.cell_sculpted.connect(tab._on_heatmap_cell_sculpted)
    tab.xray_scroll.setWidget(tab.xray_heatmap)
    ll.addWidget(tab.xray_scroll, 1)

    splitter.addWidget(left_frame)
    splitter.addWidget(_build_xray_sculpt_panel(tab))
    splitter.setSizes([860, 440])
    lay.addWidget(splitter, 1)
    return page


def build_subview_model_dictionary(tab: Any) -> QWidget:
    """Build the Reverse Model Dictionary (SVD of cross-attention K/V mapped back to words)."""
    page = QWidget()
    lay = QVBoxLayout(page)
    lay.setContentsMargins(4, 4, 4, 4)
    lay.setSpacing(8)

    hdr_card = QFrame()
    hdr_card.setObjectName("SectionCard")
    hl = QVBoxLayout(hdr_card)
    hl.setContentsMargins(12, 10, 12, 10)
    hl.setSpacing(6)

    intro = QLabel(
        "Reverse-maps internal attention weights (SVD of K/V) back into the model's own words — "
        "no prompt needed. Carve out unwanted axes or shrink heads progressively."
    )
    intro.setObjectName("MutedText")
    intro.setWordWrap(True)
    hl.addWidget(intro)

    top_row = QHBoxLayout()
    top_row.setSpacing(6)
    tab.combo_dict_mode = QComboBox()
    tab.combo_dict_mode.addItem("Concept Atlas (Text Space)", "concept_atlas")
    tab.combo_dict_mode.addItem("Native Token Vocab (Raw Tokens)", "raw_vocab")

    tab.btn_dict_decode = QPushButton("Decode Model")
    tab.btn_dict_decode.setObjectName("PrimaryBtn")
    tab.btn_dict_decode.clicked.connect(tab._on_decode_dict_clicked)

    tab.edit_dict_filter = QLineEdit()
    tab.edit_dict_filter.setPlaceholderText("Filter heads or words (e.g. text, green, B12, watermark)...")
    tab.edit_dict_filter.textChanged.connect(tab._refresh_dict_list)

    top_row.addWidget(tab.combo_dict_mode)
    top_row.addWidget(tab.btn_dict_decode)
    top_row.addWidget(tab.edit_dict_filter, 1)
    hl.addLayout(top_row)

    tab.lbl_dict_meta = QLabel("Not decoded yet — load a model and click Decode Model.")
    tab.lbl_dict_meta.setObjectName("MutedText")
    hl.addWidget(tab.lbl_dict_meta)
    lay.addWidget(hdr_card)

    splitter = QSplitter(Qt.Orientation.Horizontal)
    splitter.setHandleWidth(7)

    tab.list_dict_heads = QListWidget()
    tab.list_dict_heads.setMinimumWidth(340)
    tab.list_dict_heads.currentRowChanged.connect(tab._on_dict_head_selected)

    detail_box = QGroupBox("Selected Head — Top 3 Weight Axes")
    d_lay = QVBoxLayout(detail_box)
    d_lay.setSpacing(8)

    hdr_row = QHBoxLayout()
    tab.lbl_dict_selected = QLabel("Select a head on the left to inspect & carve its SVD axes.")
    tab.lbl_dict_selected.setWordWrap(True)
    tab.btn_dict_shrink_head = QPushButton("Shrink Head")
    tab.btn_dict_shrink_head.setObjectName("GhostBtn")
    tab.btn_dict_shrink_head.setEnabled(False)
    tab.btn_dict_shrink_head.clicked.connect(tab._on_dict_shrink_head_clicked)
    hdr_row.addWidget(tab.lbl_dict_selected, 1)
    hdr_row.addWidget(tab.btn_dict_shrink_head)
    d_lay.addLayout(hdr_row)

    tab._dict_axis_widgets = []
    for ai in range(3):
        card = QFrame()
        card.setObjectName("MetaCard")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(10, 8, 10, 8)
        cl.setSpacing(5)

        lbl_ax = QLabel(f"Axis {ai + 1}: —")
        lbl_ax.setWordWrap(True)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        btn_raw = QPushButton("Carve Raw Axis (-)")
        btn_raw.setObjectName("TealBtn")
        btn_raw.setEnabled(False)
        btn_raw.clicked.connect(lambda _c=False, idx=ai: tab._on_dict_carve_axis(idx))
        btn_words = QPushButton("Carve +Pole Words (-)")
        btn_words.setObjectName("GhostBtn")
        btn_words.setEnabled(False)
        btn_words.clicked.connect(lambda _c=False, idx=ai: tab._on_dict_carve_words(idx))
        btn_row.addWidget(btn_raw, 1)
        btn_row.addWidget(btn_words, 1)

        cl.addWidget(lbl_ax)
        cl.addLayout(btn_row)
        d_lay.addWidget(card)
        tab._dict_axis_widgets.append(
            {"card": card, "label": lbl_ax, "btn_raw": btn_raw, "btn_words": btn_words}
        )
    d_lay.addStretch(1)

    splitter.addWidget(tab.list_dict_heads)
    splitter.addWidget(detail_box)
    splitter.setSizes([520, 680])
    lay.addWidget(splitter, 1)
    return page


def build_model_viewer_ui(tab: Any) -> None:
    """Assemble the ModelViewerTab sub-view switcher and stacked pages."""
    root = QVBoxLayout(tab)
    root.setContentsMargins(4, 4, 4, 4)
    root.setSpacing(8)
    root.addWidget(build_subview_switcher_bar(tab))

    tab.subview_stack = QStackedWidget()
    tab.subview_stack.addWidget(build_3d_atlas_page(tab))
    tab.subview_stack.addWidget(tab._build_subview_xray())
    tab.subview_stack.addWidget(tab._build_subview_model_dictionary())
    root.addWidget(tab.subview_stack, 1)


# ------------------------------------------------------------------
# 2D Brain X-Ray Handlers
# ------------------------------------------------------------------


def on_scan_xray_clicked(tab: Any) -> None:
    if tab._busy:
        return
    word = tab.edit_xray_word.text().strip()
    if not word:
        tab.toast_requested.emit("Enter a concept word to X-Ray scan")
        tab.edit_xray_word.setFocus()
        return
    if getattr(tab.engine, "pipe", None) is None:
        tab.toast_requested.emit("Load a model first before X-Ray scanning")
        return
    tab.scan_xray_2d_requested.emit(word, tab.edit_xray_base.text().strip())


def on_brush_scale_changed(tab: Any, val: int) -> None:
    scale = val / 100.0
    tab.lbl_brush_scale.setText(f"Brush Target Scale: {scale:.2f}")
    tab.xray_heatmap.set_brush_scale(scale)


def on_heatmap_cell_sculpted(tab: Any, layer_idx: int, head_idx: int, scale: float) -> None:
    if scale >= 0.999:
        tab.restore_head_requested.emit(layer_idx, head_idx)
    else:
        tab.shrink_head_requested.emit(layer_idx, head_idx, scale)


def on_dampen_settings_changed(tab: Any) -> None:
    sc = tab.engine.sculptor
    sc.dampen_mode = str(tab.combo_dampen_mode.currentData() or "neighbors")
    sc.dampen_enabled = tab.chk_dampen_enabled.isChecked()
    tab._update_shrunk_summary()
    tab.sculpt_changed.emit()


def on_auto_shrink_clicked(tab: Any) -> None:
    if tab._xray_res is None:
        tab.toast_requested.emit("Run Scan X-Ray first to find hot concept heads")
        return
    sc = tab.engine.sculptor
    pct = float(tab.spin_auto_pct.value())
    target = tab.slider_brush_scale.value() / 100.0
    count = sc.auto_shrink_hot_regions(tab._xray_res, top_percent=pct, target_scale=target)
    if getattr(tab.engine, "pipe", None) is not None and not sc._handles:
        sc.attach(tab.engine.pipe)
    tab.sculpt_changed.emit()
    tab.toast_requested.emit(f"Auto-shrunk top {count} hot heads to scale {target:.2f}")


def on_reset_regions_clicked(tab: Any) -> None:
    tab.engine.sculptor.reset_head_scales()
    tab.sculpt_changed.emit()
    tab.toast_requested.emit("Reset all X-Ray region scales back to 1.00")


def update_shrunk_summary(tab: Any) -> None:
    sc = tab.engine.sculptor
    n = len(sc.head_scales)
    state = "active" if sc.dampen_enabled else "paused"
    mode = "Smooth→Neighbors" if sc.dampen_mode == "neighbors" else "Zero"
    tab.lbl_shrunk_summary.setText(f"{n} head(s) shrunk ({mode}, {state})")


def refresh_top_regions_list(tab: Any) -> None:
    tab.list_top_regions.clear()
    if tab._xray_res is None:
        return
    sc = tab.engine.sculptor
    for reg in tab._xray_res.top_regions[:6]:
        li = int(reg["layer_idx"])
        hi = int(reg["head_idx"])
        score = float(reg["score"])
        scale = float(sc.head_scales.get((li, hi), 1.0))
        txt = f"{reg['layer_name']} · H{hi}  |  score {score:.2f}  |  scale {scale:.2f}"
        item = QListWidgetItem(txt)
        item.setData(Qt.ItemDataRole.UserRole, (li, hi))
        tab.list_top_regions.addItem(item)


def on_top_region_clicked(tab: Any, item: QListWidgetItem) -> None:
    data = item.data(Qt.ItemDataRole.UserRole)
    if not isinstance(data, tuple):
        return
    li, hi = data
    target = tab.slider_brush_scale.value() / 100.0
    tab._on_heatmap_cell_sculpted(li, hi, target)


# ------------------------------------------------------------------
# Reverse Model Dictionary Handlers
# ------------------------------------------------------------------


def on_decode_dict_clicked(tab: Any) -> None:
    if tab._busy:
        return
    if getattr(tab.engine, "pipe", None) is None:
        tab.toast_requested.emit("Load a model first before decoding its dictionary")
        return
    mode = str(tab.combo_dict_mode.currentData() or "concept_atlas")
    tab.decode_dictionary_requested.emit(mode)


def refresh_dict_list(tab: Any) -> None:
    tab.list_dict_heads.clear()
    tab._filtered_dict_entries = []
    if tab._dict_res is None:
        return
    q = tab.edit_dict_filter.text().strip().lower()
    for entry in tab._dict_res.entries:
        summary = entry.summary_label()
        haystack = f"{entry.layer_name} H{entry.head_idx} {summary}".lower()
        if q:
            axis_words = " ".join(
                w for ax in entry.axes for w, _ in (ax.pos_words + ax.neg_words)
            ).lower()
            if q not in haystack and q not in axis_words:
                continue
        tab._filtered_dict_entries.append(entry)
        item = QListWidgetItem(
            f"{entry.layer_name} · H{entry.head_idx}  |  E={entry.total_energy:.2f}\n  {summary}"
        )
        tab.list_dict_heads.addItem(item)
    if tab._filtered_dict_entries:
        tab.list_dict_heads.setCurrentRow(0)
    else:
        tab._selected_dict_entry = None
        tab.lbl_dict_selected.setText("No matching heads.")
        tab.btn_dict_shrink_head.setEnabled(False)
        for aw in tab._dict_axis_widgets:
            aw["label"].setText("—")
            aw["btn_raw"].setEnabled(False)
            aw["btn_words"].setEnabled(False)


def on_dict_head_selected(tab: Any, row: int) -> None:
    if row < 0 or row >= len(tab._filtered_dict_entries):
        tab._selected_dict_entry = None
        tab.btn_dict_shrink_head.setEnabled(False)
        return
    entry = tab._filtered_dict_entries[row]
    tab._selected_dict_entry = entry
    sc = tab.engine.sculptor
    cur_scale = float(sc.head_scales.get((entry.layer_idx, entry.head_idx), 1.0))
    tab.lbl_dict_selected.setText(
        f"<b>{entry.layer_name} · H{entry.head_idx}</b>  (energy {entry.total_energy:.2f}, scale {cur_scale:.2f})"
    )
    tab.btn_dict_shrink_head.setEnabled(True)
    for ai, aw in enumerate(tab._dict_axis_widgets):
        if ai < len(entry.axes):
            ax = entry.axes[ai]
            pos_s = ", ".join(f"{w} ({s:.2f})" for w, s in ax.pos_words[:4])
            neg_s = ", ".join(f"{w} ({s:.2f})" for w, s in ax.neg_words[:4])
            aw["label"].setText(
                f"<b>Axis {ai + 1}</b> ({ax.energy_fraction * 100:.1f}% energy)<br>"
                f"<span style='color:#ffbe6b'>+</span> {pos_s}<br>"
                f"<span style='color:#7fd4ff'>−</span> {neg_s}"
            )
            aw["btn_raw"].setEnabled(True)
            aw["btn_words"].setEnabled(bool(ax.pos_words))
        else:
            aw["label"].setText(f"Axis {ai + 1}: —")
            aw["btn_raw"].setEnabled(False)
            aw["btn_words"].setEnabled(False)


def on_dict_carve_axis(tab: Any, axis_idx: int) -> None:
    entry = tab._selected_dict_entry
    if entry is None or axis_idx >= len(entry.axes) or tab._busy:
        return
    ax = entry.axes[axis_idx]
    top_words = ", ".join(w for w, _ in ax.pos_words[:3])
    lbl = f"Axis {entry.layer_name}·H{entry.head_idx} [{top_words}]"
    tab.carve_axis_requested.emit(entry.layer_idx, entry.head_idx, lbl, ax.vector.tolist())


def on_dict_carve_words(tab: Any, axis_idx: int) -> None:
    entry = tab._selected_dict_entry
    if entry is None or axis_idx >= len(entry.axes) or tab._busy:
        return
    ax = entry.axes[axis_idx]
    words = ", ".join(w for w, _ in ax.pos_words[:3])
    if words:
        tab.erase_word_requested.emit(words)


def on_dict_shrink_head_clicked(tab: Any) -> None:
    entry = tab._selected_dict_entry
    if entry is None:
        return
    target = tab.slider_brush_scale.value() / 100.0
    tab.shrink_head_requested.emit(entry.layer_idx, entry.head_idx, target)
    tab.toast_requested.emit(f"Shrunk {entry.layer_name} · H{entry.head_idx} to scale {target:.2f}")
