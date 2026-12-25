"""Video Generation Tab — Dedicated temporal diffusion studio (Cosmos-Predict2, Wan 2.x, I2V/T2V)."""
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

from engine import MODEL_PRESETS
from error_recovery import map_exception_to_recovery
from native_runtime.backend import classify_local_model
from prompt_probe import get_family_presets

from .common import (
    BaseWorkspaceTab,
    PictureTile,
    is_video_model_meta,
    open_file_with_memory,
    pil_to_qpixmap,
    safe_open_image,
    save_file_with_memory,
)
from .model_insights import ModelInsightsDrawer


class VideoGenTab(BaseWorkspaceTab):
    """Spacious dedicated Video Generation & I2V temporal streaming workspace."""

    tab_id = "video_gen"
    tab_title = "Video Generation"

    load_model_requested = Signal(str, str, object, object, bool)  # (model_id, offload, te, vae, allow_online)
    generate_requested = Signal(object)                          # req_kwargs dict
    cancel_requested = Signal()
    export_video_requested = Signal(str, int, str, int)          # (run_id, tile_idx, path, fps)
    grab_from_image_requested = Signal()
    probe_model_requested = Signal()
    toast_requested = Signal(str)

    def __init__(
        self,
        engine: Any,
        local_assets: dict[str, Any],
        model_settings: dict[str, dict[str, Any]],
        save_settings_cb: Any,
        parent: QWidget | None = None,
        *,
        prefs: Any = None,
        schedule_save_cb: Any = None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self._local_assets = local_assets
        self._assets_loaded: bool = bool(
            local_assets.get("models") or local_assets.get("text_encoders") or local_assets.get("vaes")
        )
        self._manual_models: dict[str, dict[str, Any]] = {}
        self._model_settings = model_settings
        self._save_settings_cb = save_settings_cb
        self._prefs = prefs
        self._schedule_save_cb = schedule_save_cb
        self._preset_by_id: dict[str, dict[str, Any]] = {}
        self._last_auto_neg: str = ""

        self._busy = False
        self._active_run_id = ""
        self._active_seeds: list[int] = []
        self._history: list[dict[str, Any]] = []
        self._step_idx = -1
        self._input_pil: Image.Image | None = None

        self._vid_timer = QTimer(self)
        self._vid_timer.timeout.connect(self._on_vid_tick)
        self._vid_frame_idx = 0
        self._vid_playing = False
        self._resume_vid_on_activate = False
        self._frame_pixmap_cache: OrderedDict[tuple[int, int], QPixmap] = OrderedDict()
        self._max_frame_pixmap_cache = 64

        self._replay_timer = QTimer(self)
        self._replay_timer.setInterval(200)
        self._replay_timer.timeout.connect(self._on_replay_tick)

        self._build_ui()
        self._restore_toggle_preferences()
        self._populate_models()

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
        self.combo_model.setMinimumWidth(240)
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)

        self.edit_custom_model = QLineEdit()
        self.edit_custom_model.setPlaceholderText("owner/repo-id (e.g. Wan-AI/Wan2.2-TI2V-5B-Diffusers)")
        self.edit_custom_model.setVisible(False)
        self.edit_custom_model.setMinimumWidth(200)

        self.chk_online_presets = QCheckBox("Online Presets")
        self.chk_online_presets.setChecked(False)
        self.chk_online_presets.setToolTip(
            "Enable HuggingFace model presets and custom repo IDs (disabled by default to keep local-only privacy)"
        )
        self.chk_online_presets.toggled.connect(self._on_online_presets_toggled)

        self.btn_load = QPushButton("Load Video Model")
        self.btn_load.setObjectName("TealBtn")
        self.btn_load.clicked.connect(self._on_load_clicked)
        self.btn_browse = QPushButton("Browse…")
        self.btn_browse.setObjectName("GhostBtn")
        self.btn_browse.clicked.connect(self._on_browse_model)
        self.btn_motion_presets = QPushButton("Motion Presets ▾")
        self.btn_motion_presets.setObjectName("PresetPill")
        self.btn_motion_presets.setToolTip("Apply realistic character motion prompt + optimal video sampling defaults")
        self.btn_motion_presets.clicked.connect(self._show_motion_presets_menu)
        self.btn_more = QPushButton("Video Settings ▾")
        self.btn_more.setObjectName("GhostBtn")
        self.btn_more.setCheckable(True)
        self.btn_more.toggled.connect(self._toggle_drawer)

        self.btn_insights = QPushButton("Model Insights")
        self.btn_insights.setObjectName("TealBtn")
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
        self.edit_prompt.setPlaceholderText("Describe the motion & scene (e.g. camera pans across a bioluminescent reef, gentle waves)…")
        self.edit_prompt.returnPressed.connect(self._on_generate_clicked)

        self.btn_gen = QPushButton("Generate Video")
        self.btn_gen.setObjectName("PrimaryBtn")
        self.btn_gen.setMinimumWidth(124)
        self.btn_gen.clicked.connect(self._on_generate_clicked)

        self.btn_lock_seed = QPushButton("🔓 Seed")
        self.btn_lock_seed.setObjectName("ChipBtn")
        self.btn_lock_seed.setCheckable(True)
        self.btn_lock_seed.toggled.connect(self._on_lock_seed_toggled)

        self.btn_next = QPushButton("New Random ↻")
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
        self.spin_frames.setRange(5, 81)
        self.spin_frames.setSingleStep(4)
        self.spin_frames.setValue(25)
        self.spin_frames.setFixedWidth(64)

        lbl_fps = QLabel("FPS")
        lbl_fps.setObjectName("MutedText")
        self.spin_fps = QSpinBox()
        self.spin_fps.setRange(6, 30)
        self.spin_fps.setValue(16)
        self.spin_fps.setFixedWidth(58)

        lbl_res = QLabel("Resolution")
        lbl_res.setObjectName("MutedText")
        self.combo_res = QComboBox()
        for w, h in ((1280, 704), (832, 480), (960, 544), (1024, 576), (704, 480), (704, 416), (640, 384), (512, 512), (480, 640), (384, 640)):
            self.combo_res.addItem(f"{w} × {h}", (w, h))
        self.combo_res.setCurrentIndex(1)  # default 832 × 480
        self.combo_res.setToolTip(
            "Wan 2.2 TI2V-5B works natively at 832×480, 704×480, and 1280×704 (32px stride); "
            "Cosmos 720p needs >=832×480 (13–17f) or 1024×576 (9f)."
        )
        self.combo_res.setFixedWidth(116)

        lbl_st = QLabel("Steps")
        lbl_st.setObjectName("MutedText")
        self.spin_steps = QSpinBox()
        self.spin_steps.setRange(1, 60)
        self.spin_steps.setValue(24)
        self.spin_steps.setFixedWidth(60)

        lbl_cfg = QLabel("CFG")
        lbl_cfg.setObjectName("MutedText")
        self.spin_cfg = QDoubleSpinBox()
        self.spin_cfg.setRange(0.0, 15.0)
        self.spin_cfg.setSingleStep(0.5)
        self.spin_cfg.setValue(6.5)
        self.spin_cfg.setFixedWidth(66)

        self.chk_half_step = QCheckBox("½-Step")
        self.chk_half_step.setChecked(True)
        self.chk_half_step.setToolTip(
            "Lossless live preview: shows the positive-pass preview halfway through each full CFG step."
        )
        self.chk_teacache = QCheckBox("LiteCa Cache (Exp)")
        self.chk_teacache.setChecked(False)
        self.chk_teacache.setToolTip(
            "Experimental opt-in speed cache (OFF by default for maximum quality & motion fidelity). "
            "Low-rank AdaLN gate caching + online TTC (~160 MB cache VRAM)."
        )

        self.btn_save_model_cfg = QPushButton("Save for Model")
        self.btn_save_model_cfg.setObjectName("GhostBtn")
        self.btn_save_model_cfg.clicked.connect(self._on_save_for_model_clicked)
        self.btn_load_model_cfg = QPushButton("Load Saved")
        self.btn_load_model_cfg.setObjectName("GhostBtn")
        self.btn_load_model_cfg.clicked.connect(self._on_load_saved_model_cfg_clicked)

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
        vrow.addWidget(self.chk_teacache)
        vrow.addStretch(1)
        vrow.addWidget(self.btn_save_model_cfg)
        vrow.addWidget(self.btn_load_model_cfg)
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
        self.btn_pick_i2v.clicked.connect(self._on_pick_start_frame)

        self.btn_grab_img = QPushButton("Grab from Image Tab")
        self.btn_grab_img.setObjectName("GhostBtn")
        self.btn_grab_img.clicked.connect(self.grab_from_image_requested.emit)

        self.btn_clear_i2v = QPushButton("Clear")
        self.btn_clear_i2v.setObjectName("GhostBtn")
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

        self.insights_drawer = ModelInsightsDrawer()
        self.insights_drawer.setVisible(False)
        self.insights_drawer.probe_model_requested.connect(self.probe_model_requested.emit)
        self.insights_drawer.apply_negative_requested.connect(self._on_apply_insight_negative)
        self.insights_drawer.append_prompt_requested.connect(self._on_append_insight_prompt)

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
        self.btn_vid_play.clicked.connect(self._toggle_vid_play)

        self.slider_vid = QSlider(Qt.Orientation.Horizontal)
        self.slider_vid.setRange(0, 0)
        self.slider_vid.valueChanged.connect(self._on_vid_scrub)

        self.lbl_vid = QLabel("Frame 0/0")
        self.lbl_vid.setObjectName("MutedText")
        self.lbl_vid.setFixedWidth(82)

        self.btn_mp4 = QPushButton("Save MP4")
        self.btn_mp4.setObjectName("PrimaryBtn")
        self.btn_mp4.clicked.connect(lambda: self._export_video("mp4"))

        self.btn_gif = QPushButton("Save GIF")
        self.btn_gif.setObjectName("GhostBtn")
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
        self.btn_replay.clicked.connect(self._toggle_replay)
        self.slider_step = QSlider(Qt.Orientation.Horizontal)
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
        self.spin_seed.setRange(-1, 2147483647)
        self.spin_seed.setValue(-1)
        self.spin_seed.setSpecialValueText("Random")

        self.edit_neg = QLineEdit()
        self.edit_neg.setPlaceholderText("Negative prompt (auto-seeded per model family)")

        self.combo_neg_preset = QComboBox()
        self.combo_neg_preset.setFixedWidth(210)
        self.combo_neg_preset.currentIndexChanged.connect(self._on_neg_preset_selected)

        self.combo_te = QComboBox()
        self.combo_te.addItem("Auto (match video model)", None)
        for enc in self._local_assets.get("text_encoders") or []:
            self.combo_te.addItem(enc["name"], enc["path"])

        self.combo_vae = QComboBox()
        self.combo_vae.addItem("Auto (match video model)", None)
        for v in self._local_assets.get("vaes") or []:
            self.combo_vae.addItem(v["name"], v["path"])

        self.combo_liteca_mode = QComboBox()
        self.combo_liteca_mode.addItem("LiteCa Balanced (K=2)", "balanced")
        self.combo_liteca_mode.addItem("LiteCa Fast (K=2, 2× skip)", "fast")
        self.combo_liteca_mode.setToolTip("Select LiteCa caching aggressiveness when LiteCa Cache is enabled.")

        dl.addWidget(QLabel("Seed"), 0, 0)
        dl.addWidget(self.spin_seed, 0, 1)
        dl.addWidget(QLabel("Avoid"), 0, 2)
        dl.addWidget(self.edit_neg, 0, 3, 1, 2)
        dl.addWidget(self.combo_neg_preset, 0, 5)
        dl.addWidget(QLabel("Text Encoder"), 1, 0)
        dl.addWidget(self.combo_te, 1, 1, 1, 2)
        dl.addWidget(QLabel("VAE"), 1, 3)
        dl.addWidget(self.combo_vae, 1, 4, 1, 2)
        dl.addWidget(QLabel("LiteCa Mode"), 2, 0)
        dl.addWidget(self.combo_liteca_mode, 2, 1, 1, 2)
        root.addWidget(self.drawer)

    # ------------------------------------------------------------------
    # Public Helpers & Lifecycle
    # ------------------------------------------------------------------

    def set_local_assets(self, local_assets: dict[str, Any]) -> None:
        prev_mid = self.selected_model_id()
        prev_te = self.combo_te.currentData()
        prev_vae = self.combo_vae.currentData()
        self._local_assets = local_assets
        self._assets_loaded = True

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
        other_models = [m for m in all_m if not is_video_model_meta(m)]
        for m in manual_extra + vid_models + other_models:
            prefix = "" if (is_video_model_meta(m) or m["id"] in self._manual_models) else "[Other] "
            self.combo_model.addItem(f"{prefix}{m['name']}", m["id"])
            self._preset_by_id[m["id"]] = m
        if self.chk_online_presets.isChecked():
            if self.combo_model.count() > 0:
                self.combo_model.insertSeparator(self.combo_model.count())
            hf_vid = [p for p in MODEL_PRESETS if is_video_model_meta(p)]
            hf_other = [p for p in MODEL_PRESETS if not is_video_model_meta(p)]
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
        if restored:
            self._refresh_model_cfg_buttons()
        else:
            self._on_model_changed()

    def _restore_toggle_preferences(self) -> None:
        if self._prefs is None:
            return
        toggles = getattr(self._prefs, "toggles", None)
        if isinstance(toggles, dict):
            online = bool(toggles.get("video_online_presets", False))
            self.chk_online_presets.blockSignals(True)
            self.chk_online_presets.setChecked(online)
            self.chk_online_presets.blockSignals(False)

    def _on_online_presets_toggled(self, checked: bool) -> None:
        if not checked:
            self.edit_custom_model.setVisible(False)
        if self._prefs is not None and isinstance(getattr(self._prefs, "toggles", None), dict):
            self._prefs.toggles["video_online_presets"] = bool(checked)
            if callable(self._schedule_save_cb):
                self._schedule_save_cb()
        self._populate_models()

    def selected_model_id(self) -> str:
        data = str(self.combo_model.currentData() or "")
        if data == "__custom__":
            return self.edit_custom_model.text().strip()
        return data

    def allow_online_download(self) -> bool:
        if not self.chk_online_presets.isChecked():
            return False
        data = str(self.combo_model.currentData() or "")
        if data == "__custom__":
            return True
        return any(p["id"] == data for p in MODEL_PRESETS)

    def set_prompt(self, text: str) -> None:
        self.edit_prompt.setText(text)
        self.edit_prompt.setFocus()

    def append_prompt(self, suffix: str) -> None:
        cur = self.edit_prompt.text().strip()
        self.edit_prompt.setText(f"{cur}, {suffix}" if cur else suffix)

    def set_negative_prompt(self, text: str) -> None:
        self.edit_neg.setText(text)
        self._last_auto_neg = text

    def set_start_frame(self, pil_img: Image.Image, label: str = "Image Tab frame") -> None:
        self._input_pil = pil_img.copy().convert("RGB")
        pix = pil_to_qpixmap(self._input_pil).scaled(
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
        for b in (self.btn_load, self.btn_browse, self.btn_next, self.btn_mp4, self.btn_gif):
            b.setEnabled(not busy)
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
        if t == "run_start":
            self._stop_replay()
            self._stop_vid()
            self._frame_pixmap_cache.clear()
            self._active_run_id = ev["run_id"]
            self._active_seeds = [int(s) for s in (ev.get("seeds") or [])]
            self._history = []
            self._step_idx = -1
        elif t == "step":
            self._history.append(ev)
            self.slider_step.blockSignals(True)
            self.slider_step.setRange(0, len(self._history) - 1)
            self.slider_step.setValue(len(self._history) - 1)
            self.slider_step.blockSignals(False)
            self._render_step(len(self._history) - 1)
            if not self._vid_playing and ev.get("pil_videos") and ev["pil_videos"][0] and len(ev["pil_videos"][0]) > 1:
                self._start_vid_play()
        elif t == "run_complete":
            if self._history:
                vids = self._history[-1].get("pil_videos") or []
                if vids and len(vids[0]) > 1:
                    self._start_vid_play()

    def stop_timers(self) -> None:
        self._stop_vid()
        self._stop_replay()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _apply_settings_dict(self, cfg_dict: dict[str, Any]) -> None:
        frames = max(5, min(81, int(cfg_dict.get("frames", cfg_dict.get("default_frames", 25)))))
        fps = max(6, min(30, int(cfg_dict.get("fps", cfg_dict.get("default_fps", 16)))))
        steps = max(1, min(60, int(cfg_dict.get("steps", cfg_dict.get("default_steps", 24)))))
        cfg = max(0.0, min(15.0, float(cfg_dict.get("cfg", cfg_dict.get("default_cfg", 6.5)))))
        dw = int(cfg_dict.get("width", cfg_dict.get("default_width", 640)))
        dh = int(cfg_dict.get("height", cfg_dict.get("default_height", 384)))

        self.spin_frames.setValue(frames)
        self.spin_fps.setValue(fps)
        self.spin_steps.setValue(steps)
        self.spin_cfg.setValue(cfg)
        if "teacache" in cfg_dict:
            self.chk_teacache.setChecked(bool(cfg_dict["teacache"]))
        elif "default_teacache" in cfg_dict:
            self.chk_teacache.setChecked(bool(cfg_dict["default_teacache"]))
        if "half_step_cfg" in cfg_dict:
            self.chk_half_step.setChecked(bool(cfg_dict["half_step_cfg"]))
        for i in range(self.combo_res.count()):
            if self.combo_res.itemData(i) == (dw, dh):
                self.combo_res.setCurrentIndex(i)
                break
        if "negative_prompt" in cfg_dict:
            self.edit_neg.setText(str(cfg_dict["negative_prompt"]))
        if "liteca_mode" in cfg_dict:
            for i in range(self.combo_liteca_mode.count()):
                if self.combo_liteca_mode.itemData(i) == cfg_dict["liteca_mode"]:
                    self.combo_liteca_mode.setCurrentIndex(i)
                    break
        if "text_encoder_path" in cfg_dict:
            idx = self.combo_te.findData(cfg_dict["text_encoder_path"])
            if idx >= 0:
                self.combo_te.setCurrentIndex(idx)
        if "vae_path" in cfg_dict:
            idx = self.combo_vae.findData(cfg_dict["vae_path"])
            if idx >= 0:
                self.combo_vae.setCurrentIndex(idx)

    def _on_save_for_model_clicked(self) -> None:
        mid = self.selected_model_id()
        if not mid:
            return
        w, h = self.combo_res.currentData() or (832, 480)
        self._model_settings[mid] = {
            "frames": int(self.spin_frames.value()),
            "fps": int(self.spin_fps.value()),
            "steps": int(self.spin_steps.value()),
            "cfg": float(self.spin_cfg.value()),
            "width": int(w),
            "height": int(h),
            "teacache": bool(self.chk_teacache.isChecked()),
            "half_step_cfg": bool(self.chk_half_step.isChecked()),
            "negative_prompt": self.edit_neg.text(),
            "text_encoder_path": self.combo_te.currentData(),
            "vae_path": self.combo_vae.currentData(),
            "liteca_mode": str(self.combo_liteca_mode.currentData() or "balanced"),
        }
        res = self._save_settings_cb()
        if hasattr(res, "ok") and not res.ok:
            info = map_exception_to_recovery(
                getattr(res, "exception", None) or getattr(res, "error", "") or "Failed to save workspace preferences",
                operation="save_preferences",
            )
            self.recovery_requested.emit(info, self._on_save_for_model_clicked)
            return
        self._refresh_model_cfg_buttons()
        self.toast_requested.emit(f"Saved settings for {Path(mid).name}")

    def _on_load_saved_model_cfg_clicked(self) -> None:
        mid = self.selected_model_id()
        if mid in self._model_settings:
            self._apply_settings_dict(self._model_settings[mid])
            self.toast_requested.emit(f"Loaded saved settings for {Path(mid).name}")

    def _refresh_model_cfg_buttons(self) -> None:
        has_saved = self.selected_model_id() in self._model_settings
        self.btn_load_model_cfg.setEnabled(has_saved)
        self.btn_load_model_cfg.setText("Load Saved" if has_saved else "No Saved")

    def _on_model_changed(self) -> None:
        is_custom = str(self.combo_model.currentData() or "") == "__custom__"
        self.edit_custom_model.setVisible(is_custom and self.chk_online_presets.isChecked())
        self._refresh_model_cfg_buttons()
        mid = self.selected_model_id()
        preset = self._preset_by_id.get(mid) or {}
        family = str(preset.get("family", "cosmos_video"))
        fam_presets = get_family_presets(family)
        if mid in self._model_settings:
            self._apply_settings_dict(self._model_settings[mid])
        elif preset:
            self._apply_settings_dict(preset)

        # Refresh negative preset dropdown for this model family
        self.combo_neg_preset.blockSignals(True)
        self.combo_neg_preset.clear()
        self.combo_neg_preset.addItem("Negative Presets…", None)
        for label, neg_txt in fam_presets.get("negative_presets") or []:
            self.combo_neg_preset.addItem(label, neg_txt)
        self.combo_neg_preset.blockSignals(False)

        # Auto-seed recommended negative prompt if blank or previously auto-populated (and not explicitly saved)
        has_saved_neg = mid in self._model_settings and "negative_prompt" in self._model_settings[mid]
        cur_neg = self.edit_neg.text().strip()
        rec_neg = str(preset.get("default_negative_prompt") or fam_presets.get("default_negative") or "")
        if not has_saved_neg and rec_neg and (not cur_neg or cur_neg == self._last_auto_neg):
            self.edit_neg.setText(rec_neg)
            self._last_auto_neg = rec_neg

    def _on_neg_preset_selected(self, idx: int) -> None:
        txt = self.combo_neg_preset.itemData(idx)
        if txt:
            self.edit_neg.setText(str(txt))
            self._last_auto_neg = str(txt)
            self.toast_requested.emit(f"Applied negative preset: {self.combo_neg_preset.currentText()}")

    def _show_motion_presets_menu(self) -> None:
        mid = self.selected_model_id()
        family = str((self._preset_by_id.get(mid) or {}).get("family", "cosmos_video"))
        fam_presets = get_family_presets(family)
        m_list = fam_presets.get("motion_presets") or get_family_presets("cosmos_video")["motion_presets"]
        menu = QMenu(self)
        for label, cfg in m_list:
            act = menu.addAction(label)
            act.triggered.connect(lambda _c=False, name=label, c=cfg: self._apply_motion_preset(name, c))
        menu.exec(self.btn_motion_presets.mapToGlobal(self.btn_motion_presets.rect().bottomLeft()))

    def _apply_motion_preset(self, name: str, cfg: dict[str, Any]) -> None:
        if cfg.get("prompt"):
            self.edit_prompt.setText(str(cfg["prompt"]))
        if cfg.get("negative"):
            self.edit_neg.setText(str(cfg["negative"]))
            self._last_auto_neg = str(cfg["negative"])
        if "frames" in cfg:
            self.spin_frames.setValue(int(cfg["frames"]))
        if "fps" in cfg:
            self.spin_fps.setValue(int(cfg["fps"]))
        if "steps" in cfg:
            self.spin_steps.setValue(int(cfg["steps"]))
        if "cfg" in cfg:
            self.spin_cfg.setValue(float(cfg["cfg"]))
        if "teacache" in cfg:
            self.chk_teacache.setChecked(bool(cfg["teacache"]))
        self.toast_requested.emit(f"Motion preset: {name.split('(')[0].strip()}")

    def _on_browse_model(self) -> None:
        models_dir = Path.home() / "models"
        path = open_file_with_memory(
            self,
            "Choose Video Model",
            "Models (*.safetensors *.gguf *.ckpt)",
            self._prefs,
            "model_browse",
            save_cb=self._schedule_save_cb,
            default_dir=models_dir,
        )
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
        meta = classify_local_model(Path(path), text_encoder_files=te_files, vae_files=vae_files)
        self._manual_models[meta["id"]] = meta
        self._preset_by_id[meta["id"]] = meta
        existing = self.combo_model.findData(meta["id"])
        if existing >= 0:
            self.combo_model.setCurrentIndex(existing)
        else:
            self.combo_model.insertItem(0, meta["name"], meta["id"])
            self.combo_model.setCurrentIndex(0)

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
        if not self.edit_prompt.text().strip() and self._input_pil is None:
            self.edit_prompt.setFocus()
            return
        w, h = self.combo_res.currentData() or (640, 384)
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
            "seed": int(self.spin_seed.value()),
            "preview_decoder": "latent_rgb",
            "preview_stage": "x0",
            "scheduler": "res_multistep",
            "model_id": self.selected_model_id(),
            "text_encoder_path": self.combo_te.currentData(),
            "vae_path": self.combo_vae.currentData(),
            "input_image_pil": self._input_pil,
            "capture_spatial_attn": False,
            "half_step_cfg": bool(self.chk_half_step.isChecked()),
            "teacache": bool(self.chk_teacache.isChecked()),
            "liteca_mode": str(self.combo_liteca_mode.currentData() or "balanced"),
            "crisp_stages": True,
        }
        self.generate_requested.emit(kw)

    def _on_lock_seed_toggled(self, checked: bool) -> None:
        if checked:
            sv = int(self.spin_seed.value())
            if sv < 0:
                sv = self._active_seeds[0] if self._active_seeds else random.SystemRandom().randint(0, 2**31 - 1)
                self.spin_seed.setValue(sv)
            self.btn_lock_seed.setText("🔒 Seed")
            self.toast_requested.emit(f"Locked video seed {sv}")
        else:
            self.spin_seed.setValue(-1)
            self.btn_lock_seed.setText("🔓 Seed")

    def _on_next_seed(self) -> None:
        if self._busy:
            return
        self.btn_lock_seed.setChecked(False)
        self.spin_seed.setValue(-1)
        self._on_generate_clicked()

    def _on_pick_start_frame(self) -> None:
        path = open_file_with_memory(
            self,
            "Pick Video Start Frame",
            "Images (*.png *.jpg *.jpeg *.webp)",
            self._prefs,
            "input_image",
            save_cb=self._schedule_save_cb,
        )
        if not path:
            return
        img, err = safe_open_image(path, convert_rgb=True)
        if err is not None or img is None:
            if err is not None:
                self.recovery_requested.emit(err, self._on_pick_start_frame)
            return
        self.set_start_frame(img, Path(path).name)

    def _on_clear_start_frame(self) -> None:
        self._input_pil = None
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
        self.insights_drawer.set_probe_report(report)

    def _on_apply_insight_negative(self, neg_text: str) -> None:
        self.set_negative_prompt(neg_text)
        self.toast_requested.emit("Applied recommended negative prompt")

    def _on_append_insight_prompt(self, text: str) -> None:
        self.append_prompt(text)
        self.toast_requested.emit("Appended insight tags to prompt")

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
            fi = min(self._vid_frame_idx, max(0, n_f - 1))
            self.lbl_vid.setText(f"Frame {fi + 1}/{n_f}")
            key = (idx, fi)
            pix = self._frame_pixmap_cache.get(key)
            if pix is None:
                pix = pil_to_qpixmap(frames[fi])
                self._cache_frame_pixmap(key, pix)
            else:
                self._frame_pixmap_cache.move_to_end(key)
            self.tile.set_progress(prog)
            self.tile.set_pixmap(pix, f"Frame {fi + 1}/{n_f}", fast_scale=is_live, morph=False)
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

    def _cache_frame_pixmap(self, key: tuple[int, int], pix: QPixmap) -> None:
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

    def _on_vid_scrub(self, fi: int) -> None:
        self._vid_frame_idx = fi
        self._render_step(self._step_idx)

    def _on_vid_tick(self) -> None:
        if self._step_idx < 0 or self._step_idx >= len(self._history):
            return
        vids = self._history[self._step_idx].get("pil_videos") or []
        if not vids or not vids[0]:
            return
        self._vid_frame_idx = (self._vid_frame_idx + 1) % len(vids[0])
        self.slider_vid.blockSignals(True)
        self.slider_vid.setValue(self._vid_frame_idx)
        self.slider_vid.blockSignals(False)
        self._render_step(self._step_idx)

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

    def _export_video(self, fmt: str) -> None:
        if not self._active_run_id:
            self.toast_requested.emit("Generate a video clip first before exporting")
            return
        path = save_file_with_memory(
            self,
            f"Save {fmt.upper()}",
            f"magic_mirror.{fmt}",
            f"{fmt.upper()} (*.{fmt})",
            self._prefs,
            "export_video",
            save_cb=self._schedule_save_cb,
        )
        if path:
            self.export_video_requested.emit(self._active_run_id, 0, path, int(self.spin_fps.value()))
