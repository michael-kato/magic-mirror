"""
Model Viewer Tab — Full-Viewport 3D Embedding Word-Search Heatmap & Resolving Image-Snippet Explorer.
"""
from __future__ import annotations

from typing import Any

from PIL import Image
from PySide6.QtCore import SIGNAL, QEvent, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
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
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from backend_contracts import resolve_weight_inspection_capability
from brain3d import CAT_LABELS, Embedding3DCanvas, friendly_layer_label
from hosted_backend import is_hosted_status
from model_atlas import EmbeddingAtlas, clear_snippet_cache
from native_runtime.nano_flow import is_builtin_model_id
from reverse_lens import ConceptGalaxyLayout, HeadDictionaryEntry, ModelDictionaryResult
from xray import ConceptXRayResult, NegativeLoRASculptor

from .common import BaseWorkspaceTab, get_shared_ui_task_runner, pil_to_qpixmap
from .widgets import EmptyStateOverlay, InfernoLegendBar, XRayHeatmapWidget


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
    clear_snippets_requested = Signal(str)                  # (model_key)
    scan_xray_2d_requested = Signal(str, str)               # (concept_word, baseline_word)
    decode_dictionary_requested = Signal(str)               # (mode: 'concept_atlas' | 'raw_vocab')
    send_to_image_requested = Signal(str)
    send_to_video_requested = Signal(str)
    erase_word_requested = Signal(str)
    carve_axis_requested = Signal(int, int, str, object)
    shrink_head_requested = Signal(int, int, float)
    restore_head_requested = Signal(int, int)
    sculpt_heads_requested = Signal(object)
    dampen_settings_changed = Signal(str, bool)
    auto_shrink_requested = Signal(object, float, float)
    reset_regions_requested = Signal()
    sculpt_changed = Signal()
    toast_requested = Signal(str)

    _HOSTED_INSPECT_TOOLTIP = (
        "Model inspection requires a local model and cannot run on a remote hosted model — "
        "download a local model via '⬇ Get Models'."
    )

    def __init__(self, engine: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.engine = engine
        self._busy = False
        self._is_hosted = False
        self._is_builtin = False
        self._supports_weight_inspection = True
        self._weight_inspection_reason = ""
        self._selected_info: dict[str, Any] | None = None
        self._atlas: EmbeddingAtlas | None = None
        self._dict_res: ModelDictionaryResult | None = None
        self._xray_res: ConceptXRayResult | None = None
        self._galaxy: ConceptGalaxyLayout | None = None
        self._filtered_dict_entries: list[HeadDictionaryEntry] = []
        self._selected_dict_entry: HeadDictionaryEntry | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(8)

        # 0) Top-level Sub-View Switcher (3D Atlas / 2D Brain X-Ray / Model Dictionary)
        sv_bar = QFrame()
        sv_bar.setObjectName("PromptBar")
        sv_lay = QHBoxLayout(sv_bar)
        sv_lay.setContentsMargins(10, 6, 10, 6)
        sv_lay.setSpacing(6)

        lbl_view = QLabel("View")
        lbl_view.setObjectName("MutedText")
        self.btn_sub_3d = QPushButton("3D Atlas")
        self.btn_sub_3d.setAccessibleName("Switch to 3D Atlas view")
        self.btn_sub_xray = QPushButton("2D Brain X-Ray")
        self.btn_sub_xray.setAccessibleName("Switch to 2D Brain X-Ray view")
        self.btn_sub_dict = QPushButton("Model Dictionary")
        self.btn_sub_dict.setAccessibleName("Switch to Model Dictionary view")
        lbl_view.setBuddy(self.btn_sub_3d)
        self._subview_grp = QButtonGroup(self)
        self._subview_grp.setExclusive(True)
        for idx, b in enumerate((self.btn_sub_3d, self.btn_sub_xray, self.btn_sub_dict)):
            b.setObjectName("SegBtn")
            b.setCheckable(True)
            self._subview_grp.addButton(b, idx)
        self.btn_sub_3d.setChecked(True)
        self._subview_grp.idClicked.connect(self._switch_subview)

        sv_lay.addWidget(lbl_view)
        sv_lay.addWidget(self.btn_sub_3d)
        sv_lay.addWidget(self.btn_sub_xray)
        sv_lay.addWidget(self.btn_sub_dict)
        sv_lay.addStretch(1)
        root.addWidget(sv_bar)

        self.subview_stack = QStackedWidget()

        # Page 0: 3D Atlas View (existing 3D control bar + 3D viewport & inspector)
        page_3d = QWidget()
        p3d_lay = QVBoxLayout(page_3d)
        p3d_lay.setContentsMargins(0, 0, 0, 0)
        p3d_lay.setSpacing(8)

        # 1) Top Viewer Control Bar
        bar = QFrame()
        bar.setObjectName("PromptBar")
        bl = QVBoxLayout(bar)
        bl.setContentsMargins(10, 7, 10, 7)
        bl.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(6)

        self.btn_mode_embed = QPushButton("Embedding Space")
        self.btn_mode_embed.setAccessibleName("Show 3D embedding space mode")
        self.btn_mode_nbr = QPushButton("Neighborhood")
        self.btn_mode_nbr.setAccessibleName("Show search-centered neighborhood mode")
        self.btn_mode_layers = QPushButton("3D Layers")
        self.btn_mode_layers.setAccessibleName("Show 3D attention layers mode")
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
        self.edit_search.setAccessibleName("Word search heatmap query")
        self.edit_search.setPlaceholderText("Word search heatmap (e.g. ocean, volcano, neon, cyberpunk, watercolor)…")
        self.edit_search.textChanged.connect(self._on_search_typed)
        self.edit_search.returnPressed.connect(self._on_search_submit)

        self.btn_search = QPushButton("Heat Search")
        self.btn_search.setObjectName("PrimaryBtn")
        self.btn_search.setAccessibleName("Run heatmap word search")
        self.btn_search.clicked.connect(self._on_search_submit)

        self.combo_heat_mode = QComboBox()
        self.combo_heat_mode.setAccessibleName("Heatmap scoring mode")
        self.combo_heat_mode.addItem("Heat: Text + Weights", "combined")
        self.combo_heat_mode.addItem("Heat: Text Embeddings", "text")
        self.combo_heat_mode.addItem("Heat: Weight Energy", "weights")
        self.combo_heat_mode.setFixedWidth(164)
        self.combo_heat_mode.currentIndexChanged.connect(self._on_heat_mode_changed)

        self.btn_scan = QPushButton("Scan Model")
        self.btn_scan.setObjectName("TealBtn")
        self.btn_scan.setAccessibleName("Scan loaded model embeddings and weights")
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
        self.btn_probe.setAccessibleName("Toggle 3D embedding space probe mode")
        self.btn_probe.setCheckable(True)
        self.btn_probe.setToolTip("Click empty 3D space between words to interpolate embeddings and preview what lives there")
        self.btn_probe.toggled.connect(self._on_probe_toggled)

        self.chk_auto_resolve = QCheckBox("Auto-Resolve Visible Cards")
        self.chk_auto_resolve.setAccessibleName("Auto-resolve visible 3D image cards")
        self.chk_auto_resolve.setChecked(False)
        self.chk_auto_resolve.setToolTip(
            "When enabled (and GPU headroom is healthy), automatically resolves visible heatmap nodes into 3D cards after orbiting"
        )
        self.chk_auto_resolve.toggled.connect(self._on_auto_resolve_toggled)

        self.btn_resolve_visible = QPushButton("Resolve Visible (4)")
        self.btn_resolve_visible.setObjectName("GhostBtn")
        self.btn_resolve_visible.setAccessibleName("Resolve 4 hottest visible nodes")
        self.btn_resolve_visible.setToolTip("Generate fast visual glimpses for the 4 hottest unresolved nodes currently in view")
        self.btn_resolve_visible.clicked.connect(lambda: self._request_resolve_visible(limit=4, is_background=False))

        self.chk_billboards = QCheckBox("3D Image Cards")
        self.chk_billboards.setAccessibleName("Show 3D image cards")
        self.chk_billboards.setChecked(True)
        self.chk_billboards.toggled.connect(self._on_billboards_toggled)

        self.chk_autorot = QCheckBox("Orbit")
        self.chk_autorot.setAccessibleName("Auto-orbit 3D camera")
        self.chk_autorot.setChecked(True)
        self.chk_autorot.toggled.connect(self._on_autorot_toggled)

        lbl_csz = QLabel("Card Size")
        lbl_csz.setObjectName("MutedText")
        self.slider_card_sz = QSlider(Qt.Orientation.Horizontal)
        self.slider_card_sz.setAccessibleName("3D image card size")
        self.slider_card_sz.setRange(60, 180)
        self.slider_card_sz.setValue(105)
        self.slider_card_sz.setFixedWidth(90)
        self.slider_card_sz.valueChanged.connect(self._on_card_size_changed)
        lbl_csz.setBuddy(self.slider_card_sz)

        self.btn_reset_cam = QPushButton("↺ Reset View")
        self.btn_reset_cam.setObjectName("GhostBtn")
        self.btn_reset_cam.setAccessibleName("Reset 3D camera view")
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
        p3d_lay.addWidget(bar)

        # 2) Main Split: Giant 3D Viewport (left) + Live Snippet & Neighbor Inspector (right)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(7)

        self.canvas_frame = QFrame()
        self.canvas_frame.setObjectName("Canvas3DFrame")
        cf_lay = QVBoxLayout(self.canvas_frame)
        cf_lay.setContentsMargins(0, 0, 0, 0)
        cf_lay.setSpacing(0)

        self.canvas = Embedding3DCanvas()
        self.canvas.selection_changed.connect(self._on_selection_changed)
        self.canvas.hover_changed.connect(self._on_hover_changed)
        self.canvas.probe_dropped.connect(self._on_probe_dropped)
        self.canvas.viewport_settled.connect(self._on_viewport_settled)
        self.canvas.installEventFilter(self)
        cf_lay.addWidget(self.canvas, 1)

        # Compact floating top-center Demo Preview pill mounted directly over the 3D canvas.
        # Only its compact rounded rect receives pointer events; outside clicks pass straight to canvas.
        self.demo_pill = QFrame(self.canvas)
        self.demo_pill.setObjectName("DemoPreviewPill")
        dp_lay = QHBoxLayout(self.demo_pill)
        dp_lay.setContentsMargins(12, 6, 8, 6)
        dp_lay.setSpacing(10)

        self.lbl_demo_badge = QLabel("DEMO PREVIEW")
        self.lbl_demo_badge.setObjectName("DemoBadge")
        self.lbl_demo_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.lbl_demo_text = QLabel("Showing sample concepts — scan a model to map real weights")
        self.lbl_demo_text.setObjectName("DemoPillText")
        self.lbl_demo_text.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

        self.btn_demo_scan = QPushButton("Scan Model")
        self.btn_demo_scan.setObjectName("DemoPillActionBtn")
        self.btn_demo_scan.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_demo_scan.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_demo_scan.clicked.connect(self.scan_requested.emit)

        dp_lay.addWidget(self.lbl_demo_badge)
        dp_lay.addWidget(self.lbl_demo_text)
        dp_lay.addWidget(self.btn_demo_scan)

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
        self.lbl_tier_badge = QLabel("Demo Preview")
        self.lbl_tier_badge.setObjectName("StatusPill")
        prev_hdr.addWidget(lbl_p)
        prev_hdr.addStretch(1)
        prev_hdr.addWidget(self.lbl_tier_badge)
        sl.addLayout(prev_hdr)

        self.lbl_preview = QLabel(
            "Demo Preview Active — Click Scan Model to map real embeddings and resolve live 3D snippets."
        )
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setWordWrap(True)
        self.lbl_preview.setMinimumSize(240, 240)
        self.lbl_preview.setMaximumHeight(270)
        self.lbl_preview.setStyleSheet(
            "background-color: #070a12; border: 1px solid #222b44; border-radius: 10px; color: #6c7a9c; font-size: 12px; padding: 12px;"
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
        self.btn_resolve_one.setAccessibleName("Preview glimpse for selected node")
        self.btn_resolve_one.setEnabled(False)
        self.btn_resolve_one.clicked.connect(lambda: self._resolve_selected("glimpse"))

        self.btn_refine_crisp = QPushButton("Refine Crisp")
        self.btn_refine_crisp.setObjectName("PrimaryBtn")
        self.btn_refine_crisp.setAccessibleName("Refine crisp snippet for selected node")
        self.btn_refine_crisp.setEnabled(False)
        self.btn_refine_crisp.clicked.connect(lambda: self._resolve_selected("crisp"))
        act1.addWidget(self.btn_resolve_one, 1)
        act1.addWidget(self.btn_refine_crisp, 1)
        sl.addLayout(act1)

        act2 = QHBoxLayout()
        act2.setSpacing(6)
        self.btn_send_img = QPushButton("→ Image Gen")
        self.btn_send_img.setObjectName("GhostBtn")
        self.btn_send_img.setAccessibleName("Send selected concept to Image Gen")
        self.btn_send_img.setEnabled(False)
        self.btn_send_img.clicked.connect(self._on_send_image)

        self.btn_send_vid = QPushButton("→ Video Gen")
        self.btn_send_vid.setObjectName("GhostBtn")
        self.btn_send_vid.setAccessibleName("Send selected concept to Video Gen")
        self.btn_send_vid.setEnabled(False)
        self.btn_send_vid.clicked.connect(self._on_send_video)

        self.btn_erase = QPushButton("Erase")
        self.btn_erase.setObjectName("EraseBtn")
        self.btn_erase.setAccessibleName("Erase selected concept from model")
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
        self.btn_fade_head.setAccessibleName("Fade selected attention head by 20 percent")
        self.btn_fade_head.setVisible(False)
        self.btn_fade_head.clicked.connect(self._on_fade_head)
        self.btn_restore_head = QPushButton("Restore Head")
        self.btn_restore_head.setObjectName("GhostBtn")
        self.btn_restore_head.setAccessibleName("Restore selected attention head")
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
        self.btn_clear_snips.setAccessibleName("Clear cached 3D image snippet cards")
        self.btn_clear_snips.setToolTip("Clear cached image snippets for the current model")
        self.btn_clear_snips.clicked.connect(self._on_clear_model_snippets)
        nbr_hdr.addWidget(self.lbl_nbr_title)
        nbr_hdr.addStretch(1)
        nbr_hdr.addWidget(self.btn_clear_snips)
        sl.addLayout(nbr_hdr)

        self.list_matches = QListWidget()
        self.list_matches.setAccessibleName("Hottest concepts and nearest neighbors list")
        self.lbl_nbr_title.setBuddy(self.list_matches)
        self.list_matches.itemClicked.connect(self._on_match_clicked)
        sl.addWidget(self.list_matches, 1)

        splitter.addWidget(self.canvas_frame)
        splitter.addWidget(side)
        splitter.setSizes([1060, 340])
        p3d_lay.addWidget(splitter, 1)

        self.subview_stack.addWidget(page_3d)
        self.subview_stack.addWidget(self._build_subview_xray())
        self.subview_stack.addWidget(self._build_subview_model_dictionary())
        root.addWidget(self.subview_stack, 1)
        self._sync_demo_state()
        self._sync_empty_overlays()

        tab_chain = (
            self.btn_sub_3d,
            self.btn_sub_xray,
            self.btn_sub_dict,
            self.btn_mode_embed,
            self.btn_mode_nbr,
            self.btn_mode_layers,
            self.edit_search,
            self.btn_search,
            self.combo_heat_mode,
            self.btn_scan,
            self.btn_probe,
            self.chk_auto_resolve,
            self.btn_resolve_visible,
            self.chk_billboards,
            self.chk_autorot,
            self.slider_card_sz,
            self.btn_reset_cam,
            self.btn_resolve_one,
            self.btn_refine_crisp,
            self.btn_send_img,
            self.btn_send_vid,
            self.btn_erase,
            self.btn_fade_head,
            self.btn_restore_head,
            self.btn_clear_snips,
            self.list_matches,
        )
        for first, second in zip(tab_chain, tab_chain[1:], strict=False):
            self.setTabOrder(first, second)

    def _switch_subview(self, idx: int) -> None:
        if 0 <= idx < self.subview_stack.count():
            self.subview_stack.setCurrentIndex(idx)

    def _build_subview_xray(self) -> QWidget:
        """Ported 2D Brain X-Ray attention-head heatmap & strictly-negative region sculptor."""
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(8)

        top_card = QFrame()
        top_card.setObjectName("SectionCard")
        form = QGridLayout(top_card)
        form.setContentsMargins(12, 10, 12, 10)
        form.setSpacing(6)

        self.edit_xray_word = QLineEdit()
        self.edit_xray_word.setAccessibleName("X-Ray concept search word")
        self.edit_xray_word.setPlaceholderText("Concept to search (e.g. watermark, green, hat)")
        self.edit_xray_word.returnPressed.connect(self._on_scan_xray_clicked)

        self.edit_xray_base = QLineEdit()
        self.edit_xray_base.setAccessibleName("X-Ray baseline comparison word")
        self.edit_xray_base.setPlaceholderText("Baseline word (blank = neutral/empty)")

        self.btn_xray_scan = QPushButton("Scan X-Ray")
        self.btn_xray_scan.setObjectName("PrimaryBtn")
        self.btn_xray_scan.setAccessibleName("Scan 2D Brain X-Ray heatmap")
        self.btn_xray_scan.clicked.connect(self._on_scan_xray_clicked)

        lbl_concept = QLabel("Concept")
        lbl_concept.setBuddy(self.edit_xray_word)
        lbl_baseline = QLabel("Baseline")
        lbl_baseline.setBuddy(self.edit_xray_base)

        form.addWidget(lbl_concept, 0, 0)
        form.addWidget(self.edit_xray_word, 0, 1)
        form.addWidget(self.btn_xray_scan, 0, 2)
        form.addWidget(lbl_baseline, 1, 0)
        form.addWidget(self.edit_xray_base, 1, 1, 1, 2)
        lay.addWidget(top_card)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(7)

        # Left: Inferno legend + scrollable 2D heatmap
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

        self.xray_view_stack = QStackedWidget()
        self.xray_empty_overlay = EmptyStateOverlay(
            badge="READY TO SCAN",
            title="2D Brain X-Ray",
            body="Enter a concept word above and scan cross-attention heads to visualize where the concept lives across every layer.",
            action_text="Scan X-Ray",
            hint="Left-click/drag shrinks hot heads (strictly negative) · Right-click/drag restores heads to 1.00.",
            action_object_name="PrimaryBtn",
        )
        self.xray_empty_overlay.action_clicked.connect(self._on_scan_xray_clicked)

        self.xray_scroll = QScrollArea()
        self.xray_scroll.setWidgetResizable(True)
        self.xray_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.xray_heatmap = XRayHeatmapWidget()
        self.xray_heatmap.cells_sculpted.connect(self._on_heatmap_cells_sculpted)
        self.xray_scroll.setWidget(self.xray_heatmap)

        self.xray_view_stack.addWidget(self.xray_empty_overlay)
        self.xray_view_stack.addWidget(self.xray_scroll)
        self.xray_view_stack.setCurrentWidget(self.xray_empty_overlay)
        ll.addWidget(self.xray_view_stack, 1)

        # Right: Strictly-Negative Region Sculptor + Top 6 Hottest Regions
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
        self.lbl_brush_scale = QLabel("Brush Target Scale: 0.20")
        self.slider_brush_scale = QSlider(Qt.Orientation.Horizontal)
        self.slider_brush_scale.setAccessibleName("X-Ray brush target scale")
        self.slider_brush_scale.setRange(0, 100)
        self.slider_brush_scale.setValue(20)
        self.slider_brush_scale.valueChanged.connect(self._on_brush_scale_changed)
        self.lbl_brush_scale.setBuddy(self.slider_brush_scale)
        row_brush.addWidget(self.lbl_brush_scale)
        row_brush.addWidget(self.slider_brush_scale, 1)
        sb.addLayout(row_brush)

        row_mode = QHBoxLayout()
        self.combo_dampen_mode = QComboBox()
        self.combo_dampen_mode.setAccessibleName("Region dampening mode")
        self.combo_dampen_mode.addItem("Smooth to Neighbors", "neighbors")
        self.combo_dampen_mode.addItem("Zero", "zero")
        self.combo_dampen_mode.currentIndexChanged.connect(self._on_dampen_settings_changed)

        self.chk_dampen_enabled = QCheckBox("Region Dampening")
        self.chk_dampen_enabled.setAccessibleName("Enable region dampening")
        self.chk_dampen_enabled.setChecked(True)
        self.chk_dampen_enabled.toggled.connect(self._on_dampen_settings_changed)

        row_mode.addWidget(self.combo_dampen_mode, 1)
        row_mode.addWidget(self.chk_dampen_enabled)
        sb.addLayout(row_mode)

        row_auto = QHBoxLayout()
        self.spin_auto_pct = QSpinBox()
        self.spin_auto_pct.setAccessibleName("Auto-shrink top percentage")
        self.spin_auto_pct.setRange(5, 50)
        self.spin_auto_pct.setValue(12)
        self.spin_auto_pct.setPrefix("Top ")
        self.spin_auto_pct.setSuffix("%")
        self.spin_auto_pct.setFixedWidth(84)

        self.btn_auto_shrink = QPushButton("Auto-Shrink Top %")
        self.btn_auto_shrink.setObjectName("TealBtn")
        self.btn_auto_shrink.setAccessibleName("Auto-shrink top percentage of regions")
        self.btn_auto_shrink.clicked.connect(self._on_auto_shrink_clicked)

        self.btn_reset_regions = QPushButton("Reset All")
        self.btn_reset_regions.setObjectName("GhostBtn")
        self.btn_reset_regions.setAccessibleName("Reset all sculpted regions")
        self.btn_reset_regions.clicked.connect(self._on_reset_regions_clicked)

        row_auto.addWidget(self.spin_auto_pct)
        row_auto.addWidget(self.btn_auto_shrink, 1)
        row_auto.addWidget(self.btn_reset_regions)
        sb.addLayout(row_auto)

        self.lbl_shrunk_summary = QLabel("0 head(s) shrunk")
        self.lbl_shrunk_summary.setObjectName("MutedText")
        sb.addWidget(self.lbl_shrunk_summary)
        rl.addWidget(sculpt_box)

        lbl_top = QLabel("Top 6 Hottest Regions (click to shrink)")
        lbl_top.setObjectName("SectionTitle")
        rl.addWidget(lbl_top)

        self.list_top_regions = QListWidget()
        self.list_top_regions.setAccessibleName("Top 6 hottest X-Ray regions list")
        lbl_top.setBuddy(self.list_top_regions)
        self.list_top_regions.itemClicked.connect(self._on_top_region_clicked)
        rl.addWidget(self.list_top_regions, 1)

        right_panel.setMinimumWidth(300)
        right_panel.setMaximumWidth(420)
        splitter.addWidget(left_frame)
        splitter.addWidget(right_panel)
        splitter.setSizes([860, 440])
        lay.addWidget(splitter, 1)
        xray_chain = (
            self.edit_xray_word,
            self.btn_xray_scan,
            self.edit_xray_base,
            self.slider_brush_scale,
            self.combo_dampen_mode,
            self.chk_dampen_enabled,
            self.spin_auto_pct,
            self.btn_auto_shrink,
            self.btn_reset_regions,
            self.list_top_regions,
        )
        for first, second in zip(xray_chain, xray_chain[1:], strict=False):
            page.setTabOrder(first, second)
        return page

    def _build_subview_model_dictionary(self) -> QWidget:
        """Ported Reverse Model Dictionary (SVD of cross-attention K/V mapped back to words)."""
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
        self.combo_dict_mode = QComboBox()
        self.combo_dict_mode.setAccessibleName("Model dictionary decoding mode")
        self.combo_dict_mode.addItem("Concept Atlas (Text Space)", "concept_atlas")
        self.combo_dict_mode.addItem("Native Token Vocab (Raw Tokens)", "raw_vocab")

        self.btn_dict_decode = QPushButton("Decode Model")
        self.btn_dict_decode.setObjectName("PrimaryBtn")
        self.btn_dict_decode.setAccessibleName("Decode model attention weight dictionary")
        self.btn_dict_decode.clicked.connect(self._on_decode_dict_clicked)

        self.edit_dict_filter = QLineEdit()
        self.edit_dict_filter.setAccessibleName("Filter dictionary heads or words")
        self.edit_dict_filter.setPlaceholderText("Filter heads or words (e.g. text, green, B12, watermark)...")
        self.edit_dict_filter.textChanged.connect(self._refresh_dict_list)

        top_row.addWidget(self.combo_dict_mode)
        top_row.addWidget(self.btn_dict_decode)
        top_row.addWidget(self.edit_dict_filter, 1)
        hl.addLayout(top_row)

        self.lbl_dict_meta = QLabel("Not decoded yet — load a model and click Decode Model.")
        self.lbl_dict_meta.setObjectName("MutedText")
        hl.addWidget(self.lbl_dict_meta)
        lay.addWidget(hdr_card)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(7)

        self.dict_list_stack = QStackedWidget()
        self.dict_list_stack.setMinimumWidth(340)
        self.dict_empty_overlay = EmptyStateOverlay(
            badge="NOT DECODED",
            title="Model Dictionary",
            body="Reverse-map cross-attention K/V weights (SVD) into the model's own vocabulary — no prompt required.",
            action_text="Decode Model",
            hint="Carve unwanted axes or shrink individual attention heads after decoding.",
            action_object_name="PrimaryBtn",
        )
        self.dict_empty_overlay.action_clicked.connect(self._on_decode_dict_clicked)

        self.list_dict_heads = QListWidget()
        self.list_dict_heads.setAccessibleName("Decoded attention heads list")
        self.list_dict_heads.setMinimumWidth(340)
        self.list_dict_heads.currentRowChanged.connect(self._on_dict_head_selected)

        self.dict_list_stack.addWidget(self.dict_empty_overlay)
        self.dict_list_stack.addWidget(self.list_dict_heads)
        self.dict_list_stack.setCurrentWidget(self.dict_empty_overlay)

        detail_box = QGroupBox("Selected Head — Top 3 Weight Axes")
        d_lay = QVBoxLayout(detail_box)
        d_lay.setSpacing(8)

        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(6)
        self.lbl_dict_selected = QLabel("Select a head on the left to inspect & carve its SVD axes.")
        self.lbl_dict_selected.setWordWrap(True)
        lbl_dict_scale = QLabel("Scale")
        lbl_dict_scale.setObjectName("MutedText")
        self.spin_dict_scale = QDoubleSpinBox()
        self.spin_dict_scale.setAccessibleName("Model dictionary head shrink target scale")
        self.spin_dict_scale.setRange(0.0, 1.0)
        self.spin_dict_scale.setSingleStep(0.05)
        self.spin_dict_scale.setDecimals(2)
        self.spin_dict_scale.setValue(0.20)
        self.spin_dict_scale.setFixedWidth(74)
        self.spin_dict_scale.setToolTip(
            "Target attention-head scale applied when clicking Shrink Head (0.00 = muted, 1.00 = full)"
        )
        lbl_dict_scale.setBuddy(self.spin_dict_scale)
        self.btn_dict_shrink_head = QPushButton("Shrink Head")
        self.btn_dict_shrink_head.setObjectName("GhostBtn")
        self.btn_dict_shrink_head.setAccessibleName("Shrink selected dictionary head")
        self.btn_dict_shrink_head.setEnabled(False)
        self.btn_dict_shrink_head.clicked.connect(self._on_dict_shrink_head_clicked)
        hdr_row.addWidget(self.lbl_dict_selected, 1)
        hdr_row.addWidget(lbl_dict_scale)
        hdr_row.addWidget(self.spin_dict_scale)
        hdr_row.addWidget(self.btn_dict_shrink_head)
        d_lay.addLayout(hdr_row)

        self._dict_axis_widgets: list[dict[str, Any]] = []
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
            btn_raw.clicked.connect(lambda _c=False, idx=ai: self._on_dict_carve_axis(idx))
            btn_words = QPushButton("Carve +Pole Words (-)")
            btn_words.setObjectName("GhostBtn")
            btn_words.setEnabled(False)
            btn_words.clicked.connect(lambda _c=False, idx=ai: self._on_dict_carve_words(idx))
            btn_row.addWidget(btn_raw, 1)
            btn_row.addWidget(btn_words, 1)

            cl.addWidget(lbl_ax)
            cl.addLayout(btn_row)
            d_lay.addWidget(card)
            self._dict_axis_widgets.append(
                {"card": card, "label": lbl_ax, "btn_raw": btn_raw, "btn_words": btn_words}
            )
        d_lay.addStretch(1)

        splitter.addWidget(self.dict_list_stack)
        splitter.addWidget(detail_box)
        splitter.setSizes([520, 680])
        lay.addWidget(splitter, 1)
        return page

    # ------------------------------------------------------------------
    # Lifecycle & Public Hooks
    # ------------------------------------------------------------------

    def on_activated(self) -> None:
        super().on_activated()
        self.canvas.resume_timers()

    def on_deactivated(self) -> None:
        super().on_deactivated()
        self.canvas.pause_timers()

    def stop_timers(self) -> None:
        self.canvas.pause_timers()

    def on_shutdown(self) -> None:
        self.stop_timers()
        super().on_shutdown()

    def _sync_action_button_states(self) -> None:
        busy = self._busy
        blocked = busy or (not self._supports_weight_inspection)
        has_model = getattr(self.engine, "pipe", None) is not None and self._supports_weight_inspection
        info = self._selected_info

        if info is None or info.get("is_demo"):
            for b in (
                self.btn_resolve_one,
                self.btn_refine_crisp,
                self.btn_send_img,
                self.btn_send_vid,
                self.btn_erase,
            ):
                b.setEnabled(False)
            self.btn_fade_head.setVisible(False)
            self.btn_fade_head.setEnabled(False)
            self.btn_restore_head.setVisible(False)
            self.btn_restore_head.setEnabled(False)
        else:
            kind = info.get("kind")
            if kind == "word":
                erased = bool(info.get("erased", False))
                self.btn_resolve_one.setEnabled(has_model and not blocked)
                self.btn_refine_crisp.setEnabled(has_model and not blocked)
                self.btn_send_img.setEnabled(True)
                self.btn_send_vid.setEnabled(True)
                self.btn_erase.setEnabled(not blocked and not erased)
                self.btn_fade_head.setVisible(False)
                self.btn_fade_head.setEnabled(False)
                self.btn_restore_head.setVisible(False)
                self.btn_restore_head.setEnabled(False)
            elif kind == "probe":
                self.btn_resolve_one.setEnabled(has_model and not blocked)
                self.btn_refine_crisp.setEnabled(has_model and not blocked)
                self.btn_send_img.setEnabled(True)
                self.btn_send_vid.setEnabled(True)
                self.btn_erase.setEnabled(False)
                self.btn_fade_head.setVisible(False)
                self.btn_fade_head.setEnabled(False)
                self.btn_restore_head.setVisible(False)
                self.btn_restore_head.setEnabled(False)
            elif kind == "head":
                entry: HeadDictionaryEntry | None = info.get("entry")
                scale_val = float(info.get("scale", 1.0))
                has_prompt = bool(self._item_prompt(info))
                self.btn_resolve_one.setEnabled(has_model and not blocked and has_prompt)
                self.btn_refine_crisp.setEnabled(has_model and not blocked and has_prompt)
                self.btn_send_img.setEnabled(has_prompt)
                self.btn_send_vid.setEnabled(has_prompt)
                self.btn_erase.setEnabled(not blocked and entry is not None and bool(entry.axes))
                can_fade = scale_val > 0.25
                can_restore = scale_val < 0.99
                self.btn_fade_head.setVisible(can_fade)
                self.btn_fade_head.setEnabled(not blocked and can_fade)
                self.btn_restore_head.setVisible(can_restore)
                self.btn_restore_head.setEnabled(not blocked and can_restore)
            else:
                for b in (
                    self.btn_resolve_one,
                    self.btn_refine_crisp,
                    self.btn_send_img,
                    self.btn_send_vid,
                    self.btn_erase,
                ):
                    b.setEnabled(False)
                self.btn_fade_head.setVisible(False)
                self.btn_fade_head.setEnabled(False)
                self.btn_restore_head.setVisible(False)
                self.btn_restore_head.setEnabled(False)

        dict_entry = self._selected_dict_entry
        if dict_entry is None:
            self.btn_dict_shrink_head.setEnabled(False)
            for aw in self._dict_axis_widgets:
                aw["btn_raw"].setEnabled(False)
                aw["btn_words"].setEnabled(False)
        else:
            self.btn_dict_shrink_head.setEnabled(not blocked)
            for ai, aw in enumerate(self._dict_axis_widgets):
                if ai < len(dict_entry.axes):
                    ax = dict_entry.axes[ai]
                    aw["btn_raw"].setEnabled(not blocked)
                    aw["btn_words"].setEnabled(not blocked and bool(ax.pos_words))
                else:
                    aw["btn_raw"].setEnabled(False)
                    aw["btn_words"].setEnabled(False)

    def eventFilter(self, watched: Any, event: Any) -> bool:
        if watched is self.canvas and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._position_demo_pill()
        return super().eventFilter(watched, event)

    def _is_active_3d_mode_demo(self) -> bool:
        mode = getattr(self.canvas, "view_mode", "embedding")
        if mode == "layers":
            return self._dict_res is None and self._xray_res is None
        return self._atlas is None and self._galaxy is None

    def _position_demo_pill(self) -> None:
        if not hasattr(self, "demo_pill") or not hasattr(self, "canvas"):
            return
        avail_w = max(240, self.canvas.width() - 28)
        self.demo_pill.setMaximumWidth(avail_w)
        self.demo_pill.adjustSize()
        pill_w = min(self.demo_pill.sizeHint().width(), avail_w)
        pill_h = max(self.demo_pill.sizeHint().height(), self.demo_pill.minimumSizeHint().height())
        self.demo_pill.resize(pill_w, pill_h)
        x = max(14, (self.canvas.width() - pill_w) // 2)
        self.demo_pill.move(x, 14)

    def _sync_demo_state(self) -> None:
        is_demo = self._is_active_3d_mode_demo()
        mode = getattr(self.canvas, "view_mode", "embedding")
        if mode == "layers":
            self.lbl_demo_text.setText("Showing sample layers — scan a model to map real weights")
        else:
            self.lbl_demo_text.setText("Showing sample concepts — scan a model to map real weights")
        self.demo_pill.setVisible(is_demo)
        if is_demo:
            self._position_demo_pill()
            self.demo_pill.raise_()

        if self._selected_info is None or self._selected_info.get("is_demo"):
            self._show_preview_image(None, "Demo Preview" if is_demo else "No Preview")

    def _sync_empty_overlays(self) -> None:
        if hasattr(self, "xray_view_stack"):
            self.xray_view_stack.setCurrentWidget(
                self.xray_empty_overlay if self._xray_res is None else self.xray_scroll
            )
        if hasattr(self, "dict_list_stack"):
            self.dict_list_stack.setCurrentWidget(
                self.dict_empty_overlay if self._dict_res is None else self.list_dict_heads
            )

    def _sync_inspection_controls(self) -> None:
        can_inspect = (not self._busy) and self._supports_weight_inspection
        subview_controls = (
            self.edit_search,
            self.combo_heat_mode,
            self.edit_xray_word,
            self.edit_xray_base,
            self.xray_heatmap,
            self.slider_brush_scale,
            self.combo_dampen_mode,
            self.chk_dampen_enabled,
            self.spin_auto_pct,
            self.btn_auto_shrink,
            self.btn_reset_regions,
            self.list_top_regions,
            self.combo_dict_mode,
            self.edit_dict_filter,
            self.list_dict_heads,
            self.spin_dict_scale,
        )
        self.btn_scan.setEnabled(can_inspect)
        self.btn_demo_scan.setEnabled(can_inspect)
        self.btn_search.setEnabled(can_inspect)
        self.btn_xray_scan.setEnabled(can_inspect)
        self.btn_dict_decode.setEnabled(can_inspect)
        self.xray_empty_overlay.set_action_enabled(can_inspect)
        self.dict_empty_overlay.set_action_enabled(can_inspect)
        self.btn_resolve_visible.setEnabled(can_inspect and self._atlas is not None)
        self.btn_probe.setEnabled(can_inspect)
        self.chk_auto_resolve.setEnabled(can_inspect)
        for ctrl in subview_controls:
            ctrl.setEnabled(can_inspect)

        if not self._supports_weight_inspection:
            tip = self._weight_inspection_reason or self._HOSTED_INSPECT_TOOLTIP
            self.btn_scan.setToolTip(tip)
            self.btn_demo_scan.setToolTip(tip)
            self.btn_search.setToolTip(tip)
            self.btn_xray_scan.setToolTip(tip)
            self.btn_dict_decode.setToolTip(tip)
            self.btn_resolve_visible.setToolTip(tip)
            self.btn_probe.setToolTip(tip)
            self.chk_auto_resolve.setToolTip(tip)
            for ctrl in subview_controls:
                ctrl.setToolTip(tip)
        else:
            self.btn_scan.setToolTip("Encode concept embeddings & measure denoiser weights for the loaded model")
            self.btn_demo_scan.setToolTip("Encode concept embeddings & measure denoiser weights for the loaded model")
            self.btn_search.setToolTip("")
            self.btn_xray_scan.setToolTip("")
            self.btn_dict_decode.setToolTip("")
            self.btn_resolve_visible.setToolTip(
                "Generate fast visual glimpses for the 4 hottest unresolved nodes currently in view"
            )
            self.btn_probe.setToolTip(
                "Click empty 3D space between words to interpolate embeddings and preview what lives there"
            )
            self.chk_auto_resolve.setToolTip(
                "When enabled (and GPU headroom is healthy), automatically resolves visible heatmap nodes into 3D cards after orbiting"
            )
            for ctrl in subview_controls:
                ctrl.setToolTip("")
            self.spin_dict_scale.setToolTip(
                "Target attention-head scale applied when clicking Shrink Head (0.00 = muted, 1.00 = full)"
            )

    def on_busy_changed(self, busy: bool) -> None:
        self._busy = busy
        self.canvas.set_generating(busy)
        self._sync_inspection_controls()
        self._sync_action_button_states()

    def trigger_primary_action(self) -> bool:
        """Dispatch Ctrl+Enter to the primary action of the active Model Viewer sub-view."""
        if self._busy or self._is_hosted:
            return True
        idx = self.subview_stack.currentIndex()
        if idx == 1:
            self._on_scan_xray_clicked()
        elif idx == 2:
            self._on_decode_dict_clicked()
        else:
            self._on_search_submit()
        return True

    def _sculptor_snapshot(self) -> dict[str, Any]:
        sc = getattr(self.engine, "sculptor", None)
        if sc is None:
            return {"head_scales": {}, "dampen_mode": "neighbors", "dampen_enabled": True}
        if isinstance(sc, NegativeLoRASculptor):
            return sc.get_snapshot()
        return {
            "head_scales": dict(getattr(sc, "head_scales", {}) or {}),
            "dampen_mode": str(getattr(sc, "dampen_mode", "neighbors")),
            "dampen_enabled": bool(getattr(sc, "dampen_enabled", True)),
        }

    def _sculptor_head_scales(self) -> dict[tuple[int, int], float]:
        sc = getattr(self.engine, "sculptor", None)
        if sc is None:
            return {}
        if isinstance(sc, NegativeLoRASculptor):
            return sc.get_head_scales()
        return dict(getattr(sc, "head_scales", {}) or {})

    def _clear_inspection_state(self) -> None:
        self._atlas = None
        self._dict_res = None
        self._xray_res = None
        self._galaxy = None
        self._selected_info = None
        self._filtered_dict_entries = []
        self._selected_dict_entry = None
        head_scales = self._sculptor_head_scales()
        self.canvas.clear_snippets()
        self.canvas.set_atlas(None)
        self.canvas.set_scene_data(None, None, None, head_scales, set(), atlas=None)
        self.list_matches.clear()
        self.xray_heatmap.set_data(None, head_scales)
        self.list_top_regions.clear()
        self.list_dict_heads.clear()
    def on_model_loaded(self, status: dict[str, Any]) -> None:
        pipe = getattr(self.engine, "pipe", None)
        caps = status.get("capabilities") or {}
        mid = str(status.get("model_id") or "")
        self._is_hosted = is_hosted_status(status) or bool(getattr(pipe, "is_hosted", False))
        self._is_builtin = (
            bool(caps.get("is_builtin", False))
            or is_builtin_model_id(mid)
            or bool(getattr(pipe, "is_builtin", False))
        )
        self._supports_weight_inspection, self._weight_inspection_reason = resolve_weight_inspection_capability(
            status,
            pipe=pipe,
            model_id=mid,
        )
        self._clear_inspection_state()
        if not self._supports_weight_inspection:
            if self.btn_probe.isChecked():
                self.btn_probe.setChecked(False)
            if self.chk_auto_resolve.isChecked():
                self.chk_auto_resolve.setChecked(False)
            if self._is_hosted:
                self.lbl_dict_meta.setText(
                    "Free Hosted model active — download a local model via '⬇ Get Models' to decode weights."
                )
                self.lbl_atlas_stats.setText(
                    "Hosted model — local model required (Get Models)"
                )
            elif self._is_builtin:
                self.lbl_dict_meta.setText(
                    "Built-in NanoFlow CPU active — download a local PyTorch model via '⬇ Get Models' to decode weights."
                )
                self.lbl_atlas_stats.setText(
                    "NanoFlow CPU — local PyTorch model required"
                )
            else:
                self.lbl_dict_meta.setText(
                    self._weight_inspection_reason
                    or "Weight inspection unavailable — download a local PyTorch model via '⬇ Get Models'."
                )
                self.lbl_atlas_stats.setText(
                    "Weight inspection unavailable — local PyTorch model required (Get Models)"
                )
        else:
            self.lbl_dict_meta.setText("Not decoded yet — click Decode Model or Scan Model.")
            self.lbl_atlas_stats.setText("Model loaded — scanning 3D embedding space…")
        self._sync_inspection_controls()
        self._sync_action_button_states()
        self._sync_empty_overlays()
        self._sync_demo_state()

    def on_model_unloaded(self, status: dict[str, Any] | None = None) -> None:
        self._is_hosted = False
        self._clear_inspection_state()
        self.lbl_dict_meta.setText("Not decoded yet — click Decode Model or Scan Model.")
        self.lbl_atlas_stats.setText("Load a model and click Scan Model to map embeddings in 3D")
        self._sync_inspection_controls()
        self._sync_action_button_states()
        self._sync_empty_overlays()
        self._sync_demo_state()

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
        if dict_res is not None:
            self.set_dictionary_result(dict_res)
        if atlas is not None:
            self.lbl_atlas_stats.setText(
                f"{len(atlas.words)} concepts · {len(cached_snippets)} cached cards · {len(dict_res.entries) if dict_res else 0} heads"
            )
            _, top = atlas.compute_heatmap(None, mode="weights")
            self._populate_matches(top, "Hottest Concepts by Weight Energy")
            self.btn_resolve_visible.setEnabled((not self._busy) and (not self._is_hosted))
            if self.chk_auto_resolve.isChecked() and not self._busy and not self._is_hosted:
                self._request_resolve_visible(limit=4, is_background=True)
        self._sync_demo_state()

    def on_scan_3d_error(self, reason: str = "") -> None:
        """Replace stuck scanning status copy with an actionable failure label."""
        if self._is_hosted:
            self.lbl_atlas_stats.setText("Hosted model — local model required (Get Models)")
            return
        detail = str(reason or "").strip()
        if detail and detail.lower() != "3d model scan failed":
            self.lbl_atlas_stats.setText(f"3D scan failed ({detail[:48]}) — click Scan Model to retry.")
        else:
            self.lbl_atlas_stats.setText("3D scan failed — click Scan Model to retry.")
        self._sync_inspection_controls()
        self._sync_demo_state()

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
        if xray_res is not None:
            self.set_xray_2d_result(xray_res)
        q = str(heat_res.get("query", "") or "")
        top = heat_res.get("top_matches") or []
        self._populate_matches(top, f"Heatmap Matches for “{q}”" if q else "Hottest Concepts")
        if q:
            self.canvas.focus_word(q)
            if self.chk_auto_resolve.isChecked() and not self._busy:
                self._request_resolve_visible(limit=4, is_background=True)
        self._sync_demo_state()

    def set_xray_2d_result(self, res: ConceptXRayResult) -> None:
        self._xray_res = res
        head_scales = self._sculptor_head_scales()
        self.xray_heatmap.set_data(res, head_scales)
        if self.canvas.xray_res is not res:
            self.canvas.set_scene_data(
                self._dict_res,
                res,
                self._galaxy,
                head_scales,
                self.canvas.erased_words,
                atlas=self._atlas,
            )
        self._refresh_top_regions_list()
        self._update_shrunk_summary()
        self._sync_empty_overlays()
        self._sync_demo_state()

    def set_dictionary_result(self, res: ModelDictionaryResult) -> None:
        self._dict_res = res
        mode_lbl = "Concept Atlas" if res.mode == "concept_atlas" else "Native Vocab"
        self.lbl_dict_meta.setText(
            f"{mode_lbl} · {res.vocab_size:,} words · {len(res.entries)} heads · dim {res.text_dim}"
        )
        if self.canvas.dict_res is not res:
            self.canvas.set_scene_data(
                res,
                self._xray_res,
                self._galaxy,
                self._sculptor_head_scales(),
                self.canvas.erased_words,
                atlas=self._atlas,
            )
        self._refresh_dict_list()
        self._sync_empty_overlays()
        self._sync_demo_state()

    def sync_sculpt_state(self, head_scales: dict[tuple[int, int], float], erased_words: set[str]) -> None:
        snap = self._sculptor_snapshot()
        self.canvas.set_scene_data(self._dict_res, self._xray_res, self._galaxy, head_scales, erased_words, atlas=self._atlas)
        self.xray_heatmap.head_scales = head_scales
        self.xray_heatmap.update()
        idx = self.combo_dampen_mode.findData(snap["dampen_mode"])
        if idx >= 0 and self.combo_dampen_mode.currentIndex() != idx:
            self.combo_dampen_mode.blockSignals(True)
            self.combo_dampen_mode.setCurrentIndex(idx)
            self.combo_dampen_mode.blockSignals(False)
        dampen_enabled = bool(snap["dampen_enabled"])
        if self.chk_dampen_enabled.isChecked() != dampen_enabled:
            self.chk_dampen_enabled.blockSignals(True)
            self.chk_dampen_enabled.setChecked(dampen_enabled)
            self.chk_dampen_enabled.blockSignals(False)
        self._update_shrunk_summary()
        self._refresh_top_regions_list()
        info = self._selected_info
        if info is not None and not info.get("is_demo"):
            kind = info.get("kind")
            if kind == "word":
                word = str(info.get("word", "") or "")
                erased = self.canvas._is_word_erased(word)
                info["erased"] = erased
                self.lbl_sel_sub.setText(
                    "Carved out of model weights."
                    if erased
                    else "Click Refine Crisp to sharpen this 3D snippet, or send straight to Image/Video Gen."
                )
            elif kind == "head":
                li = int(info["layer_idx"])
                hi = int(info["head_idx"])
                scale_val = float(head_scales.get((li, hi), 1.0))
                info["scale"] = scale_val
                total_l = int(info.get("total_layers", 1))
                friendly = friendly_layer_label(li, total_l)
                entry = info.get("entry")
                if entry is not None and entry.axes:
                    neg = ", ".join(w for w, _ in entry.axes[0].neg_words[:3])
                    self.lbl_sel_sub.setText(f"{friendly}\nOpposite of: {neg}  ·  Strength: {int(scale_val * 100)}%")
                else:
                    self.lbl_sel_sub.setText(f"{friendly}  ·  Strength: {int(scale_val * 100)}%")
                self.bar_weight.setValue(int(round(scale_val * 100)))
                self.lbl_weight_m.setText(f"Head Strength: {int(round(scale_val * 100))}%")
        if self._selected_dict_entry is not None:
            self._on_dict_head_selected(self.list_dict_heads.currentRow())
        self._sync_action_button_states()

    def clear_pending_resolving(self) -> None:
        self.canvas.clear_resolving_keys()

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
        self._sync_demo_state()
        if mode == "neighborhood" and self._atlas is not None and self.canvas.nbr_indices is None and not self._busy:
            # Build a neighborhood around currently selected word or hottest concept
            q = self.edit_search.text().strip()
            if not q and self._selected_info and self._selected_info.get("kind") == "word":
                q = str(self._selected_info.get("word", ""))
            if not q and self._atlas.words:
                q = self._atlas.words[int(self._atlas.weight_energy.argmax())]
            if q:
                self.search_heatmap_requested.emit(q, str(self.combo_heat_mode.currentData() or "combined"))

    def _on_search_typed(self, text: str) -> None:
        self.canvas.set_search_text(text)

    def focus_search(self) -> bool:
        self.edit_search.setFocus()
        self.edit_search.selectAll()
        return True

    def _on_search_submit(self) -> None:
        if self._busy or self._is_hosted:
            return
        q = self.edit_search.text().strip()
        mode = str(self.combo_heat_mode.currentData() or "combined")
        self.search_heatmap_requested.emit(q, mode)

    def _on_heat_mode_changed(self) -> None:
        if self._busy or self._is_hosted:
            return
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
        self.canvas.set_auto_rotate(checked)

    def _on_card_size_changed(self, val: int) -> None:
        self.canvas.billboard_scale = val / 100.0
        self.canvas.update()

    def _on_auto_resolve_toggled(self, checked: bool) -> None:
        if checked and not self._busy and self._atlas is not None and self.canvas.view_mode != "layers":
            self._request_resolve_visible(limit=4, is_background=True)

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
        self.canvas.mark_resolving([str(it["key"]) for it in items])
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
            self.canvas.mark_resolving(pkey, update=False)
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
        is_demo_badge = badge == "Demo Preview"
        if self.lbl_tier_badge.property("demo") != is_demo_badge:
            self.lbl_tier_badge.setProperty("demo", is_demo_badge)
            self.lbl_tier_badge.style().unpolish(self.lbl_tier_badge)
            self.lbl_tier_badge.style().polish(self.lbl_tier_badge)
        if pil_img is None:
            self.lbl_preview.setPixmap(QPixmap())
            if is_demo_badge:
                self.lbl_preview.setText(
                    "Demo Preview Active — Click Scan Model to map real embeddings and resolve live 3D snippets."
                )
            else:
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

        if info is None:
            self.lbl_sel_title.setText("No node selected")
            self.lbl_sel_sub.setText("Search a word to ignite the 3D heatmap, or click any node to inspect & preview.")
            self.bar_heat.setValue(0)
            self.bar_weight.setValue(0)
            self.lbl_heat_m.setText("Search Heat: —")
            self.lbl_weight_m.setText("Weight Energy: —")
            self._sync_action_button_states()
            self._show_preview_image(None, "Demo Preview" if self._is_active_3d_mode_demo() else "No Preview")
            return

        if info.get("is_demo"):
            self.lbl_sel_title.setText(f"Preview: “{info.get('word', 'node')}”")
            self.lbl_sel_sub.setText("Load a model and click Scan Model to map real weights & resolve image snippets.")
            self._sync_action_button_states()
            self._show_preview_image(None, "Demo Preview")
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
            self._sync_action_button_states()
            # Auto-resolve clicked node immediately if not cached yet!
            if snip is None and has_model and not self._busy and skey not in self.canvas.resolving_keys:
                self.canvas.mark_resolving(skey)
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
            self._sync_action_button_states()

        elif kind == "head":
            entry: HeadDictionaryEntry | None = info.get("entry")
            li, hi = int(info["layer_idx"]), int(info["head_idx"])
            total_l = int(info.get("total_layers", 1))
            scale_val = float(info.get("scale", 1.0))
            heat = float(info.get("heat", 0.0))
            friendly = friendly_layer_label(li, total_l)
            if entry is not None and entry.axes:
                pos = ", ".join(w for w, _ in entry.axes[0].pos_words[:4])
                neg = ", ".join(w for w, _ in entry.axes[0].neg_words[:3])
                self.lbl_sel_title.setText(f"Head #{hi + 1}: {pos}")
                self.lbl_sel_sub.setText(f"{friendly}\nOpposite of: {neg}  ·  Strength: {int(scale_val * 100)}%")
            else:
                self.lbl_sel_title.setText(f"Layer {li + 1} · Head #{hi + 1}")
                self.lbl_sel_sub.setText(f"{friendly}  ·  Strength: {int(scale_val * 100)}%")
            self.bar_heat.setValue(int(round(heat * 100)))
            self.bar_weight.setValue(int(round(scale_val * 100)))
            self.lbl_heat_m.setText(f"X-Ray Heat: {int(round(heat * 100))}%")
            self.lbl_weight_m.setText(f"Head Strength: {int(round(scale_val * 100))}%")
            self._sync_action_button_states()

    def _resolve_selected(self, tier: str) -> None:
        info = self._selected_info
        if not info or info.get("is_demo") or self._busy:
            return
        skey = self._item_snippet_key(info)
        prompt = self._item_prompt(info)
        if not skey or not prompt:
            return
        blend = info.get("recipe") if info.get("kind") == "probe" else None
        self.lbl_tier_badge.setText("Refining…" if tier == "crisp" else "Resolving…")
        self.canvas.mark_resolving(skey)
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
        if self._busy:
            return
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
        if self._busy:
            return
        info = self._selected_info
        if not info or info.get("kind") != "head":
            return
        li, hi = int(info["layer_idx"]), int(info["head_idx"])
        self.shrink_head_requested.emit(li, hi, 0.20)
        info["scale"] = 0.20
        self._on_selection_changed(info)

    def _on_restore_head(self) -> None:
        if self._busy:
            return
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

    def on_snippets_cleared(self, count: int, error: str = "") -> None:
        self.btn_clear_snips.setEnabled(True)
        if error:
            self._show_preview_image(None, "Demo Preview" if self._is_active_3d_mode_demo() else "No Preview")
            self.toast_requested.emit(f"Failed to clear cached 3D image snippets: {error}")
        else:
            self._show_preview_image(None, "Demo Preview" if self._is_active_3d_mode_demo() else "Cleared")
            self.toast_requested.emit(f"Cleared {count} cached 3D image snippets")

    def _on_clear_model_snippets(self) -> None:
        mid = str(getattr(self.engine, "model_id", "") or "")
        self.btn_clear_snips.setEnabled(False)
        self.canvas.clear_snippets()
        self._show_preview_image(None, "Clearing…")

        if self.receivers(SIGNAL("clear_snippets_requested(QString)")) > 0:
            self.clear_snippets_requested.emit(mid)
            return

        get_shared_ui_task_runner().submit(
            lambda: clear_snippet_cache(mid if mid else None),
            owner=self,
            key="clear_snippets",
            on_success=lambda n: self.on_snippets_cleared(n),
            on_error=lambda exc: self.on_snippets_cleared(0, str(exc)),
        )

    # ------------------------------------------------------------------
    # 2D Brain X-Ray Handlers
    # ------------------------------------------------------------------

    def _on_scan_xray_clicked(self) -> None:
        if self._busy or self._is_hosted:
            return
        word = self.edit_xray_word.text().strip()
        if not word:
            self.toast_requested.emit("Enter a concept word to X-Ray scan")
            self.edit_xray_word.setFocus()
            return
        self.scan_xray_2d_requested.emit(word, self.edit_xray_base.text().strip())

    def _on_brush_scale_changed(self, val: int) -> None:
        scale = val / 100.0
        self.lbl_brush_scale.setText(f"Brush Target Scale: {scale:.2f}")
        self.xray_heatmap.set_brush_scale(scale)

    def _on_heatmap_cell_sculpted(self, layer_idx: int, head_idx: int, scale: float) -> None:
        if self._busy or self._is_hosted:
            return
        if scale >= 0.999:
            self.restore_head_requested.emit(layer_idx, head_idx)
        else:
            self.shrink_head_requested.emit(layer_idx, head_idx, scale)

    def _on_heatmap_cells_sculpted(self, updates: list[tuple[int, int, float]]) -> None:
        if self._busy or not updates:
            return
        self.sculpt_heads_requested.emit(list(updates))

    def _on_dampen_settings_changed(self) -> None:
        if self._busy or self._is_hosted:
            return
        mode = str(self.combo_dampen_mode.currentData() or "neighbors")
        enabled = bool(self.chk_dampen_enabled.isChecked())
        self.dampen_settings_changed.emit(mode, enabled)

    def _on_auto_shrink_clicked(self) -> None:
        if self._busy or self._is_hosted:
            return
        if self._xray_res is None:
            self.toast_requested.emit("Run Scan X-Ray first to find hot concept heads")
            return
        pct = float(self.spin_auto_pct.value())
        target = max(0.0, min(1.0, self.slider_brush_scale.value() / 100.0))
        self.auto_shrink_requested.emit(self._xray_res, pct, target)

    def _on_reset_regions_clicked(self) -> None:
        if self._busy or self._is_hosted:
            return
        self.reset_regions_requested.emit()

    def _update_shrunk_summary(self) -> None:
        snap = self._sculptor_snapshot()
        n = len(snap["head_scales"])
        state = "active" if snap["dampen_enabled"] else "paused"
        mode = "Smooth→Neighbors" if snap["dampen_mode"] == "neighbors" else "Zero"
        self.lbl_shrunk_summary.setText(f"{n} head(s) shrunk ({mode}, {state})")

    def _refresh_top_regions_list(self) -> None:
        self.list_top_regions.clear()
        if self._xray_res is None:
            return
        head_scales = self._sculptor_head_scales()
        for reg in self._xray_res.top_regions[:6]:
            li = int(reg["layer_idx"])
            hi = int(reg["head_idx"])
            score = float(reg["score"])
            scale = float(head_scales.get((li, hi), 1.0))
            txt = f"{reg['layer_name']} · H{hi}  |  score {score:.2f}  |  scale {scale:.2f}"
            item = QListWidgetItem(txt)
            item.setData(Qt.ItemDataRole.UserRole, (li, hi))
            self.list_top_regions.addItem(item)

    def _on_top_region_clicked(self, item: QListWidgetItem) -> None:
        if self._busy or self._is_hosted:
            return
        data = item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(data, tuple):
            return
        li, hi = data
        target = self.slider_brush_scale.value() / 100.0
        self._on_heatmap_cell_sculpted(li, hi, target)

    # ------------------------------------------------------------------
    # Reverse Model Dictionary Handlers
    # ------------------------------------------------------------------

    def _on_decode_dict_clicked(self) -> None:
        if self._busy or self._is_hosted:
            return
        mode = str(self.combo_dict_mode.currentData() or "concept_atlas")
        self.decode_dictionary_requested.emit(mode)

    def _refresh_dict_list(self) -> None:
        self.list_dict_heads.clear()
        self._filtered_dict_entries = []
        if self._dict_res is None:
            return
        q = self.edit_dict_filter.text().strip().lower()
        for entry in self._dict_res.entries:
            summary = entry.summary_label()
            haystack = f"{entry.layer_name} H{entry.head_idx} {summary}".lower()
            if q:
                axis_words = " ".join(
                    w for ax in entry.axes for w, _ in (ax.pos_words + ax.neg_words)
                ).lower()
                if q not in haystack and q not in axis_words:
                    continue
            self._filtered_dict_entries.append(entry)
            item = QListWidgetItem(
                f"{entry.layer_name} · H{entry.head_idx}  |  E={entry.total_energy:.2f}\n  {summary}"
            )
            self.list_dict_heads.addItem(item)
        if self._filtered_dict_entries:
            self.list_dict_heads.setCurrentRow(0)
        else:
            self._selected_dict_entry = None
            self.lbl_dict_selected.setText("No matching heads.")
            for aw in self._dict_axis_widgets:
                aw["label"].setText("—")
            self._sync_action_button_states()

    def _on_dict_head_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._filtered_dict_entries):
            self._selected_dict_entry = None
            self._sync_action_button_states()
            return
        entry = self._filtered_dict_entries[row]
        self._selected_dict_entry = entry
        head_scales = self._sculptor_head_scales()
        cur_scale = float(head_scales.get((entry.layer_idx, entry.head_idx), 1.0))
        self.lbl_dict_selected.setText(
            f"<b>{entry.layer_name} · H{entry.head_idx}</b>  (energy {entry.total_energy:.2f}, scale {cur_scale:.2f})"
        )
        for ai, aw in enumerate(self._dict_axis_widgets):
            if ai < len(entry.axes):
                ax = entry.axes[ai]
                pos_s = ", ".join(f"{w} ({s:.2f})" for w, s in ax.pos_words[:4])
                neg_s = ", ".join(f"{w} ({s:.2f})" for w, s in ax.neg_words[:4])
                aw["label"].setText(
                    f"<b>Axis {ai + 1}</b> ({ax.energy_fraction * 100:.1f}% energy)<br>"
                    f"<span style='color:#ffbe6b'>+</span> {pos_s}<br>"
                    f"<span style='color:#7fd4ff'>−</span> {neg_s}"
                )
            else:
                aw["label"].setText(f"Axis {ai + 1}: —")
        self._sync_action_button_states()

    def _on_dict_carve_axis(self, axis_idx: int) -> None:
        entry = self._selected_dict_entry
        if entry is None or axis_idx >= len(entry.axes) or self._busy or self._is_hosted:
            return
        ax = entry.axes[axis_idx]
        top_words = ", ".join(w for w, _ in ax.pos_words[:3])
        lbl = f"Axis {entry.layer_name}·H{entry.head_idx} [{top_words}]"
        self.carve_axis_requested.emit(entry.layer_idx, entry.head_idx, lbl, ax.vector.tolist())

    def _on_dict_carve_words(self, axis_idx: int) -> None:
        entry = self._selected_dict_entry
        if entry is None or axis_idx >= len(entry.axes) or self._busy or self._is_hosted:
            return
        ax = entry.axes[axis_idx]
        words = ", ".join(w for w, _ in ax.pos_words[:3])
        if words:
            self.erase_word_requested.emit(words)

    def _on_dict_shrink_head_clicked(self) -> None:
        entry = self._selected_dict_entry
        if entry is None or self._busy or self._is_hosted:
            return
        target = float(self.spin_dict_scale.value())
        self.shrink_head_requested.emit(entry.layer_idx, entry.head_idx, target)
        self.toast_requested.emit(f"Shrunk {entry.layer_name} · H{entry.head_idx} to scale {target:.2f}")
