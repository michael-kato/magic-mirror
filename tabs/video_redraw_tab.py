"""Video Redraw Tab — Redraw every N-th frame of an input video via image diffusion and re-mux original audio."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from engine import CATALOG_MODEL_PRESETS
from engine_core.video_redraw import (
    VideoMetadata,
    compute_sampled_frame_indices,
    probe_video_metadata,
)
from hosted_backend import HOSTED_MODEL_PRESETS, is_hosted_model_id

from .common import (
    BaseWorkspaceTab,
    PictureTile,
    WorkspaceTabId,
    get_shared_ui_task_runner,
    is_video_model_meta,
    pil_to_qpixmap,
)
from .export_service import (
    CATEGORY_VIDEOS,
    ExportNameSpec,
    build_export_path,
    get_export_dir,
    set_export_dir,
)
from .settings_store import AppSettingsStore, coerce_tab_settings_args

_VIDEO_FILE_FILTER = "Video Files (*.mp4 *.mov *.mkv *.webm *.avi *.m4v);;All Files (*)"


class VideoRedrawTab(BaseWorkspaceTab):
    """Workspace tab for redrawing every N-th frame of a video with an image diffusion model."""

    tab_id = WorkspaceTabId.VIDEO_REDRAW
    tab_title = "Video Redraw"

    load_model_requested = Signal(str, str, object, object, bool)  # (model_id, offload, te, vae, allow_online)
    redraw_requested = Signal(object)                              # req_kwargs dict
    cancel_requested = Signal()
    export_redrawn_requested = Signal(str, str, bool)              # (run_id, out_path, keep_audio)
    toast_requested = Signal(str)

    _RESOLUTION_OPTIONS: tuple[tuple[str, tuple[int, int]], ...] = (
        ("Match Input (Auto)", (0, 0)),
        ("512 × 512", (512, 512)),
        ("640 × 384", (640, 384)),
        ("768 × 448", (768, 448)),
        ("768 × 512", (768, 512)),
        ("768 × 768", (768, 768)),
        ("512 × 768", (512, 768)),
        ("1024 × 576", (1024, 576)),
        ("1024 × 1024", (1024, 1024)),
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
        self._settings_store: AppSettingsStore = resolved_store
        self._manual_models: dict[str, dict[str, Any]] = {}
        self._preset_by_id: dict[str, dict[str, Any]] = {}

        self._busy = False
        self._running = False
        self._input_video_path: str = ""
        self._video_meta: VideoMetadata | None = None
        self._active_run_id: str = ""
        self._source_frames: list[Image.Image] = []
        self._redrawn_frames: list[Image.Image] = []
        self._source_indices: list[int] = []
        self._effective_fps: float = 6.0
        self._play_index: int = 0
        self._playing: bool = False
        self._resume_on_activate: bool = False

        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._on_playback_tick)

        self._build_ui()
        self._populate_models()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(8)

        # 1) Top Controls Bar
        pbar = QFrame()
        pbar.setObjectName("PromptBar")
        p_outer = QVBoxLayout(pbar)
        p_outer.setContentsMargins(10, 7, 10, 7)
        p_outer.setSpacing(7)

        # Row A: Image Diffusion Model Selector
        mrow = QHBoxLayout()
        mrow.setSpacing(8)
        lbl_model = QLabel("Image Model")
        lbl_model.setObjectName("MutedText")
        self.combo_model = QComboBox()
        self.combo_model.setAccessibleName("Image diffusion model selector for video redraw")
        self.combo_model.setMinimumWidth(240)
        lbl_model.setBuddy(self.combo_model)

        self.chk_online_presets = QCheckBox("Online Presets")
        self.chk_online_presets.setAccessibleName("Show online image model presets")
        self.chk_online_presets.setChecked(False)
        self.chk_online_presets.toggled.connect(self._populate_models)

        self.btn_load = QPushButton("Load Image Model")
        self.btn_load.setObjectName("TealBtn")
        self.btn_load.setAccessibleName("Load selected image diffusion model")
        self.btn_load.clicked.connect(self._on_load_clicked)

        self.btn_browse_model = QPushButton("Browse…")
        self.btn_browse_model.setObjectName("GhostBtn")
        self.btn_browse_model.setAccessibleName("Browse local image model file")
        self.btn_browse_model.clicked.connect(self._on_browse_model)

        mrow.addWidget(lbl_model)
        mrow.addWidget(self.combo_model, 1)
        mrow.addWidget(self.chk_online_presets)
        mrow.addWidget(self.btn_load)
        mrow.addWidget(self.btn_browse_model)
        p_outer.addLayout(mrow)

        # Row B: Input Video Picker + Metadata Summary
        vsrc_row = QHBoxLayout()
        vsrc_row.setSpacing(8)
        lbl_video = QLabel("Input Video")
        lbl_video.setObjectName("MutedText")
        self.btn_pick_video = QPushButton("Pick Input Video…")
        self.btn_pick_video.setObjectName("TealBtn")
        self.btn_pick_video.setAccessibleName("Pick input video file to redraw")
        self.btn_pick_video.clicked.connect(self._on_pick_video)
        lbl_video.setBuddy(self.btn_pick_video)

        self.lbl_video_info = QLabel("No input video selected — choose an MP4, MOV, MKV, or WebM clip")
        self.lbl_video_info.setObjectName("MutedText")
        self.lbl_video_info.setWordWrap(False)

        self.lbl_sample_estimate = QLabel("")
        self.lbl_sample_estimate.setObjectName("MutedText")

        vsrc_row.addWidget(lbl_video)
        vsrc_row.addWidget(self.btn_pick_video)
        vsrc_row.addWidget(self.lbl_video_info, 1)
        vsrc_row.addWidget(self.lbl_sample_estimate)
        p_outer.addLayout(vsrc_row)

        # Row C: Prompt + Primary Redraw Button + Export Button
        prow = QHBoxLayout()
        prow.setSpacing(8)
        self.edit_prompt = QLineEdit()
        self.edit_prompt.setAccessibleName("Video redraw prompt")
        self.edit_prompt.setPlaceholderText(
            "Describe the target style or look (e.g. vibrant watercolor anime, painterly brushstrokes, studio lighting)…"
        )
        self.edit_prompt.returnPressed.connect(self._on_redraw_clicked)

        self.btn_redraw = QPushButton("Redraw Video")
        self.btn_redraw.setObjectName("PrimaryBtn")
        self.btn_redraw.setAccessibleName("Start redrawing video frames")
        self.btn_redraw.setMinimumWidth(132)
        self.btn_redraw.clicked.connect(self._on_redraw_clicked)

        self.btn_export = QPushButton("Export Video (+ Audio)…")
        self.btn_export.setObjectName("TealBtn")
        self.btn_export.setAccessibleName("Export redrawn video with original audio")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._on_export_clicked)

        prow.addWidget(self.edit_prompt, 1)
        prow.addWidget(self.btn_redraw)
        prow.addWidget(self.btn_export)
        p_outer.addLayout(prow)

        # Row D: Negative Prompt
        nrow = QHBoxLayout()
        nrow.setSpacing(8)
        lbl_neg = QLabel("Negative")
        lbl_neg.setObjectName("MutedText")
        self.edit_neg = QLineEdit()
        self.edit_neg.setAccessibleName("Negative prompt for video redraw")
        self.edit_neg.setPlaceholderText("Optional negative prompt (e.g. blurry, watermark, flicker, artifacts)…")
        lbl_neg.setBuddy(self.edit_neg)
        nrow.addWidget(lbl_neg)
        nrow.addWidget(self.edit_neg, 1)
        p_outer.addLayout(nrow)

        # Row E: Frame Stride (Every N Frames), Strength, Steps, CFG, Resolution, Max Frames, Seed, Audio
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(10)

        lbl_stride = QLabel("Every N Frames")
        lbl_stride.setObjectName("MutedText")
        self.spin_stride = QSpinBox()
        self.spin_stride.setAccessibleName("Redraw every N frames")
        self.spin_stride.setRange(1, 120)
        self.spin_stride.setValue(4)
        self.spin_stride.setFixedWidth(64)
        self.spin_stride.setToolTip(
            "Sample and redraw 1 frame every N frames. Output holds each redrawn frame for N frames so audio stays in sync."
        )
        self.spin_stride.valueChanged.connect(self._update_sample_estimate)
        lbl_stride.setBuddy(self.spin_stride)

        lbl_strength = QLabel("Strength")
        lbl_strength.setObjectName("MutedText")
        self.spin_strength = QDoubleSpinBox()
        self.spin_strength.setAccessibleName("Img2img denoise strength")
        self.spin_strength.setRange(0.05, 1.00)
        self.spin_strength.setSingleStep(0.05)
        self.spin_strength.setValue(0.55)
        self.spin_strength.setFixedWidth(68)
        self.spin_strength.setToolTip("Lower values stay closer to the original frame; higher values restyle more heavily.")
        lbl_strength.setBuddy(self.spin_strength)

        lbl_steps = QLabel("Steps")
        lbl_steps.setObjectName("MutedText")
        self.spin_steps = QSpinBox()
        self.spin_steps.setAccessibleName("Diffusion steps per frame")
        self.spin_steps.setRange(1, 80)
        self.spin_steps.setValue(16)
        self.spin_steps.setFixedWidth(60)
        lbl_steps.setBuddy(self.spin_steps)

        lbl_cfg = QLabel("CFG")
        lbl_cfg.setObjectName("MutedText")
        self.spin_cfg = QDoubleSpinBox()
        self.spin_cfg.setAccessibleName("Guidance scale CFG")
        self.spin_cfg.setRange(0.0, 20.0)
        self.spin_cfg.setSingleStep(0.5)
        self.spin_cfg.setValue(7.5)
        self.spin_cfg.setFixedWidth(64)
        lbl_cfg.setBuddy(self.spin_cfg)

        lbl_res = QLabel("Size")
        lbl_res.setObjectName("MutedText")
        self.combo_res = QComboBox()
        self.combo_res.setAccessibleName("Redraw output resolution")
        for label_text, dims in self._RESOLUTION_OPTIONS:
            self.combo_res.addItem(label_text, dims)
        self.combo_res.setFixedWidth(136)
        lbl_res.setBuddy(self.combo_res)

        lbl_max = QLabel("Max Frames")
        lbl_max.setObjectName("MutedText")
        self.spin_max_frames = QSpinBox()
        self.spin_max_frames.setAccessibleName("Maximum redrawn frames limit")
        self.spin_max_frames.setRange(0, 2000)
        self.spin_max_frames.setSpecialValueText("All")
        self.spin_max_frames.setValue(0)
        self.spin_max_frames.setFixedWidth(68)
        self.spin_max_frames.setToolTip("Limit the number of redrawn frames (0 = redraw the entire video).")
        self.spin_max_frames.valueChanged.connect(self._update_sample_estimate)
        lbl_max.setBuddy(self.spin_max_frames)

        lbl_seed = QLabel("Seed")
        lbl_seed.setObjectName("MutedText")
        self.spin_seed = QSpinBox()
        self.spin_seed.setAccessibleName("Base random seed")
        self.spin_seed.setRange(-1, 2147483647)
        self.spin_seed.setSpecialValueText("Random")
        self.spin_seed.setValue(-1)
        self.spin_seed.setFixedWidth(84)
        lbl_seed.setBuddy(self.spin_seed)

        self.chk_lock_seed = QCheckBox("Lock Seed")
        self.chk_lock_seed.setAccessibleName("Use the same seed for every redrawn frame")
        self.chk_lock_seed.setChecked(True)
        self.chk_lock_seed.setToolTip("Reuse the same seed across all frames for better visual consistency.")

        self.chk_keep_audio = QCheckBox("Keep Audio")
        self.chk_keep_audio.setAccessibleName("Keep original video audio track in output")
        self.chk_keep_audio.setChecked(True)
        self.chk_keep_audio.setToolTip("Mux the original input video's audio track into the exported MP4.")

        ctrl_row.addWidget(lbl_stride)
        ctrl_row.addWidget(self.spin_stride)
        ctrl_row.addWidget(lbl_strength)
        ctrl_row.addWidget(self.spin_strength)
        ctrl_row.addWidget(lbl_steps)
        ctrl_row.addWidget(self.spin_steps)
        ctrl_row.addWidget(lbl_cfg)
        ctrl_row.addWidget(self.spin_cfg)
        ctrl_row.addWidget(lbl_res)
        ctrl_row.addWidget(self.combo_res)
        ctrl_row.addWidget(lbl_max)
        ctrl_row.addWidget(self.spin_max_frames)
        ctrl_row.addWidget(lbl_seed)
        ctrl_row.addWidget(self.spin_seed)
        ctrl_row.addWidget(self.chk_lock_seed)
        ctrl_row.addWidget(self.chk_keep_audio)
        ctrl_row.addStretch(1)
        p_outer.addLayout(ctrl_row)

        root.addWidget(pbar)

        # 2) Side-by-Side Original vs Redrawn Preview Splitter
        self.preview_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.preview_splitter.setHandleWidth(6)

        self.tile_source = PictureTile(0, placeholder="Original video frame preview")
        self.tile_source.set_header("Original Frame", "")

        self.tile_redrawn = PictureTile(1, placeholder="Redrawn frame will stream live here")
        self.tile_redrawn.set_header("Redrawn Frame", "")

        self.preview_splitter.addWidget(self.tile_source)
        self.preview_splitter.addWidget(self.tile_redrawn)
        self.preview_splitter.setStretchFactor(0, 1)
        self.preview_splitter.setStretchFactor(1, 1)
        root.addWidget(self.preview_splitter, 1)

        # 3) Bottom Progress + Playback Scrubber Bar
        bottom = QFrame()
        bottom.setObjectName("PromptBar")
        brow = QHBoxLayout(bottom)
        brow.setContentsMargins(10, 6, 10, 6)
        brow.setSpacing(10)

        self.btn_play = QPushButton("▶ Play")
        self.btn_play.setObjectName("GhostBtn")
        self.btn_play.setAccessibleName("Play or pause redrawn frame loop")
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self._toggle_playback)

        self.slider_frame = QSlider(Qt.Orientation.Horizontal)
        self.slider_frame.setAccessibleName("Scrub redrawn frames")
        self.slider_frame.setRange(0, 0)
        self.slider_frame.setEnabled(False)
        self.slider_frame.valueChanged.connect(self._on_slider_changed)

        self.lbl_frame_counter = QLabel("Frame 0 / 0")
        self.lbl_frame_counter.setObjectName("MutedText")
        self.lbl_frame_counter.setMinimumWidth(120)

        self.progress_bar = QProgressBar()
        self.progress_bar.setAccessibleName("Video redraw progress")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(180)
        self.progress_bar.setFormat("%v / %m")
        self.progress_bar.setVisible(False)

        self.lbl_status = QLabel("Pick an input video and an image diffusion model to begin.")
        self.lbl_status.setObjectName("MutedText")

        brow.addWidget(self.btn_play)
        brow.addWidget(self.slider_frame, 1)
        brow.addWidget(self.lbl_frame_counter)
        brow.addWidget(self.progress_bar)
        brow.addWidget(self.lbl_status)
        root.addWidget(bottom)

    # ------------------------------------------------------------------
    # Model List Population
    # ------------------------------------------------------------------

    def _populate_models(self) -> None:
        current_id = self.combo_model.currentData()
        self.combo_model.blockSignals(True)
        self.combo_model.clear()
        self._preset_by_id.clear()

        local_models = list(self._local_assets.get("models") or [])
        for item in local_models:
            if is_video_model_meta(item):
                continue
            model_id = str(item.get("id") or item.get("path") or "").strip()
            if not model_id:
                continue
            name = str(item.get("name") or Path(model_id).name)
            self._preset_by_id[model_id] = item
            self.combo_model.addItem(f"[Local] {name}", model_id)

        for model_id, meta in self._manual_models.items():
            if model_id not in self._preset_by_id:
                self._preset_by_id[model_id] = meta
                self.combo_model.addItem(f"[Local] {meta.get('name') or Path(model_id).name}", model_id)

        if self.chk_online_presets.isChecked():
            for preset in CATALOG_MODEL_PRESETS:
                if is_video_model_meta(preset):
                    continue
                model_id = str(preset.get("id") or "").strip()
                if not model_id or model_id in self._preset_by_id:
                    continue
                self._preset_by_id[model_id] = preset
                self.combo_model.addItem(str(preset.get("name") or model_id), model_id)

            for preset in HOSTED_MODEL_PRESETS:
                model_id = str(preset.get("id") or "").strip()
                if not model_id or model_id in self._preset_by_id:
                    continue
                self._preset_by_id[model_id] = preset
                self.combo_model.addItem(f"[Hosted] {preset.get('name') or model_id}", model_id)

        if self.combo_model.count() == 0:
            self.combo_model.addItem("No local image models found (enable Online Presets or Browse…)", "")

        if current_id:
            idx = self.combo_model.findData(current_id)
            if idx >= 0:
                self.combo_model.setCurrentIndex(idx)

        self.combo_model.blockSignals(False)

    # ------------------------------------------------------------------
    # BaseWorkspaceTab Lifecycle Hooks
    # ------------------------------------------------------------------

    def set_local_assets(self, assets: dict[str, Any]) -> None:
        self._local_assets = assets
        self._populate_models()

    def on_local_assets_loaded(self, assets: dict[str, Any]) -> None:
        self.set_local_assets(assets)

    def on_model_loaded(self, status: dict[str, Any]) -> None:
        model_id = str(status.get("model_id") or "").strip()
        caps = status.get("capabilities") or {}
        if not model_id or bool(caps.get("is_video")):
            return
        idx = self.combo_model.findData(model_id)
        if idx >= 0:
            self.combo_model.setCurrentIndex(idx)
        elif not is_hosted_model_id(model_id):
            self._manual_models[model_id] = {"id": model_id, "name": Path(model_id).name, "modality": "image"}
            self._populate_models()
            idx = self.combo_model.findData(model_id)
            if idx >= 0:
                self.combo_model.setCurrentIndex(idx)

    def on_busy_changed(self, busy: bool) -> None:
        self._busy = busy
        if not busy:
            self._running = False
        self.btn_load.setEnabled(not busy)
        self.btn_browse_model.setEnabled(not busy)
        self.btn_pick_video.setEnabled(not busy)
        self.btn_export.setEnabled((not busy) and bool(self._redrawn_frames) and bool(self._active_run_id))
        if self._running:
            self.btn_redraw.setText("Cancel Redraw")
            self.btn_redraw.setEnabled(True)
        else:
            self.btn_redraw.setText("Redraw Video")
            self.btn_redraw.setEnabled(not busy)

    def on_tab_activated(self) -> None:
        if self._resume_on_activate and self._redrawn_frames:
            self._resume_on_activate = False
            self._start_playback()

    def on_tab_deactivated(self) -> None:
        if self._playing:
            self._resume_on_activate = True
            self._stop_playback()

    def trigger_primary_action(self) -> None:
        self._on_redraw_clicked()

    # ------------------------------------------------------------------
    # User Actions
    # ------------------------------------------------------------------

    def _on_load_clicked(self) -> None:
        model_id = str(self.combo_model.currentData() or "").strip()
        if not model_id:
            self.toast_requested.emit("Select an image diffusion model or click Browse… first.")
            return
        allow_online = bool(self.chk_online_presets.isChecked())
        self.load_model_requested.emit(model_id, "auto", None, None, allow_online)

    def _on_browse_model(self) -> None:
        start_dir = str(Path.home())
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Local Image Diffusion Model",
            start_dir,
            "Model Files (*.safetensors *.gguf *.ckpt *.pt);;All Files (*)",
        )
        if not file_path:
            return
        self._manual_models[file_path] = {
            "id": file_path,
            "name": Path(file_path).name,
            "modality": "image",
        }
        self._populate_models()
        idx = self.combo_model.findData(file_path)
        if idx >= 0:
            self.combo_model.setCurrentIndex(idx)

    def _on_pick_video(self) -> None:
        start_dir = str(get_export_dir(CATEGORY_VIDEOS))
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Input Video to Redraw",
            start_dir,
            _VIDEO_FILE_FILTER,
        )
        if not file_path:
            return
        self.set_input_video(file_path)

    def set_input_video(self, file_path: str) -> None:
        """Set the input video path and probe its metadata asynchronously."""
        clean_path = str(file_path or "").strip()
        if not clean_path:
            return
        self._input_video_path = clean_path
        self._video_meta = None
        self.lbl_video_info.setText(f"{Path(clean_path).name} — inspecting video…")
        self.lbl_sample_estimate.setText("")

        runner = get_shared_ui_task_runner()
        runner.submit(
            "video_redraw_probe",
            lambda p=clean_path: probe_video_metadata(p),
            on_success=self._on_video_probed,
            on_error=self._on_video_probe_error,
            owner=self,
        )

    def _on_video_probed(self, meta: VideoMetadata) -> None:
        if meta.path != self._input_video_path:
            return
        self._video_meta = meta
        audio_badge = "Audio ✓" if meta.has_audio else "No Audio"
        name = Path(meta.path).name
        self.lbl_video_info.setText(
            f"{name}  ·  {meta.width}×{meta.height}  ·  {meta.fps:.2f} fps  ·  "
            f"{meta.frame_count} frames  ·  {meta.duration_sec:.1f}s  ·  {audio_badge}"
        )
        self._update_sample_estimate()

    def _on_video_probe_error(self, exc: Exception) -> None:
        self.lbl_video_info.setText(f"Could not inspect video: {exc}")
        self.lbl_sample_estimate.setText("")

    def _update_sample_estimate(self) -> None:
        meta = self._video_meta
        if meta is None or meta.frame_count <= 0:
            self.lbl_sample_estimate.setText("")
            return
        stride = int(self.spin_stride.value())
        max_frames = int(self.spin_max_frames.value())
        indices = compute_sampled_frame_indices(meta.frame_count, stride, max_frames=max_frames)
        eff_fps = max(0.1, meta.fps / float(max(1, stride)))
        self.lbl_sample_estimate.setText(f"→ {len(indices)} frames @ {eff_fps:.2f} eff. fps")

    def _on_redraw_clicked(self) -> None:
        if self._running:
            self.cancel_requested.emit()
            self.lbl_status.setText("Cancelling after current step…")
            return

        if not self._input_video_path or not Path(self._input_video_path).is_file():
            self.toast_requested.emit("Pick an input video file first.")
            return

        selected_model = str(self.combo_model.currentData() or "").strip()
        loaded_model = str(getattr(self.engine, "model_id", "") or "").strip()
        loaded_is_video = bool((getattr(self.engine, "capabilities", {}) or {}).get("is_video"))
        target_model: str | None = selected_model or None
        if not target_model and loaded_model and not loaded_is_video:
            target_model = loaded_model
        if not target_model:
            self.toast_requested.emit("Load or select an image diffusion model first.")
            return

        self._stop_playback()
        self._source_frames.clear()
        self._redrawn_frames.clear()
        self._source_indices.clear()
        self._play_index = 0
        self.slider_frame.setRange(0, 0)
        self.slider_frame.setEnabled(False)
        self.btn_play.setEnabled(False)
        self.btn_export.setEnabled(False)

        run_id = f"redraw_{uuid.uuid4().hex[:8]}"
        self._active_run_id = run_id
        self._running = True

        res_dims = self.combo_res.currentData() or (0, 0)
        req_w, req_h = int(res_dims[0]), int(res_dims[1])

        req_kwargs: dict[str, Any] = {
            "run_id": run_id,
            "input_video_path": self._input_video_path,
            "output_video_path": None,
            "frame_stride": int(self.spin_stride.value()),
            "max_frames": int(self.spin_max_frames.value()),
            "keep_audio": bool(self.chk_keep_audio.isChecked()),
            "lock_seed": bool(self.chk_lock_seed.isChecked()),
            "prompt": self.edit_prompt.text().strip(),
            "negative_prompt": self.edit_neg.text().strip(),
            "strength": float(self.spin_strength.value()),
            "steps": int(self.spin_steps.value()),
            "guidance_scale": float(self.spin_cfg.value()),
            "width": req_w,
            "height": req_h,
            "seed": int(self.spin_seed.value()),
            "model_id": target_model,
            "allow_online": bool(self.chk_online_presets.isChecked()),
        }
        self.redraw_requested.emit(req_kwargs)

    def _on_export_clicked(self) -> None:
        if not self._active_run_id or not self._redrawn_frames:
            self.toast_requested.emit("Run Video Redraw first to generate frames to export.")
            return

        source_stem = Path(self._input_video_path).stem if self._input_video_path else "video"
        stride = int(self.spin_stride.value())
        spec = ExportNameSpec(
            slug_source=source_stem,
            ext="mp4",
            prefix="redraw",
            suffix=f"every{stride}f",
            seed=(int(self.spin_seed.value()) if int(self.spin_seed.value()) >= 0 else None),
        )
        default_path = build_export_path(CATEGORY_VIDEOS, spec=spec)
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Redrawn Video",
            default_path,
            "MP4 Video (*.mp4);;GIF Animation (*.gif)",
        )
        if not out_path:
            return
        set_export_dir(CATEGORY_VIDEOS, out_path)
        self.export_redrawn_requested.emit(
            self._active_run_id,
            out_path,
            bool(self.chk_keep_audio.isChecked()),
        )

    # ------------------------------------------------------------------
    # Streaming Event Handler
    # ------------------------------------------------------------------

    def handle_redraw_event(self, ev: dict[str, Any]) -> None:
        """Update live side-by-side previews, progress bar, and playback buffer from worker events."""
        ev_type = str(ev.get("type") or "")

        if ev_type == "status":
            msg = str(ev.get("message") or "")
            if msg:
                self.lbl_status.setText(msg)
            return

        if ev_type == "redraw_start":
            total = max(1, int(ev.get("total_frames") or 1))
            self._effective_fps = float(ev.get("effective_fps") or 6.0)
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(0)
            self.progress_bar.setVisible(True)
            width = int(ev.get("width") or 0)
            height = int(ev.get("height") or 0)
            self.lbl_status.setText(
                f"Redrawing {total} frames at {width}×{height} (every {ev.get('frame_stride', 1)} frames)…"
            )
            return

        if ev_type == "redraw_frame_start":
            idx = int(ev.get("frame_index") or 0)
            src_idx = int(ev.get("source_frame_index") or 0)
            total = int(ev.get("total_frames") or 1)
            src_img = ev.get("source_image")
            if isinstance(src_img, Image.Image):
                self.tile_source.set_pixmap(pil_to_qpixmap(src_img))
            self.tile_source.set_header(f"Original Frame #{src_idx}", f"{idx + 1} / {total}")
            self.tile_redrawn.set_header(f"Redrawing Frame {idx + 1} / {total}", f"seed {ev.get('seed', '')}")
            self.lbl_status.setText(f"Redrawing frame {idx + 1} / {total} (source #{src_idx})…")
            return

        if ev_type == "redraw_step":
            idx = int(ev.get("frame_index") or 0)
            total = int(ev.get("total_frames") or 1)
            step = int(ev.get("step") or 0)
            total_steps = int(ev.get("total_steps") or 1)
            preview = ev.get("image")
            if isinstance(preview, Image.Image):
                self.tile_redrawn.set_pixmap(pil_to_qpixmap(preview))
            self.tile_redrawn.set_header(f"Redrawing Frame {idx + 1} / {total}", f"step {step}/{total_steps}")
            return

        if ev_type == "redraw_frame_done":
            idx = int(ev.get("frame_index") or 0)
            src_idx = int(ev.get("source_frame_index") or 0)
            total = int(ev.get("total_frames") or 1)
            src_img = ev.get("source_image")
            redrawn_img = ev.get("redrawn_image")
            if isinstance(src_img, Image.Image):
                self._source_frames.append(src_img)
            if isinstance(redrawn_img, Image.Image):
                self._redrawn_frames.append(redrawn_img)
                self.tile_redrawn.set_pixmap(pil_to_qpixmap(redrawn_img))
            self._source_indices.append(src_idx)

            done_count = len(self._redrawn_frames)
            self.progress_bar.setValue(done_count)
            self.slider_frame.blockSignals(True)
            self.slider_frame.setRange(0, max(0, done_count - 1))
            self.slider_frame.setValue(max(0, done_count - 1))
            self.slider_frame.blockSignals(False)
            self.lbl_frame_counter.setText(f"Frame {done_count} / {total} (src #{src_idx})")
            self.tile_redrawn.set_header(f"Redrawn Frame {idx + 1} / {total}", f"{ev.get('elapsed_ms', 0)} ms")
            return

        if ev_type == "redraw_done":
            self._running = False
            self.progress_bar.setVisible(False)
            count = len(self._redrawn_frames)
            cancelled = bool(ev.get("cancelled"))
            has_frames = count > 0
            self.slider_frame.setEnabled(has_frames)
            self.btn_play.setEnabled(count > 1)
            self.btn_export.setEnabled(has_frames)

            if cancelled:
                self.lbl_status.setText(
                    f"Cancelled — {count} redrawn frames kept and ready to preview or export."
                    if has_frames
                    else "Video redraw cancelled."
                )
            elif has_frames:
                audio_note = "with original audio" if (ev.get("has_audio") and ev.get("keep_audio")) else "video only"
                self.lbl_status.setText(
                    f"Done — {count} frames redrawn ({self._effective_fps:.2f} eff. fps). Ready to export MP4 ({audio_note})."
                )
                self.toast_requested.emit(f"Video Redraw complete — {count} frames ready to export.")
                if count > 1:
                    self._start_playback()
            return

    # ------------------------------------------------------------------
    # Playback Loop
    # ------------------------------------------------------------------

    def _show_frame_at(self, idx: int) -> None:
        if not self._redrawn_frames:
            return
        clamped = max(0, min(len(self._redrawn_frames) - 1, int(idx)))
        self._play_index = clamped
        if clamped < len(self._source_frames):
            self.tile_source.set_pixmap(pil_to_qpixmap(self._source_frames[clamped]))
        self.tile_redrawn.set_pixmap(pil_to_qpixmap(self._redrawn_frames[clamped]))
        src_num = self._source_indices[clamped] if clamped < len(self._source_indices) else clamped
        total = len(self._redrawn_frames)
        self.tile_source.set_header(f"Original Frame #{src_num}", f"{clamped + 1} / {total}")
        self.tile_redrawn.set_header(f"Redrawn Frame {clamped + 1} / {total}", f"{self._effective_fps:.2f} eff. fps")
        self.lbl_frame_counter.setText(f"Frame {clamped + 1} / {total} (src #{src_num})")

    def _on_slider_changed(self, value: int) -> None:
        self._show_frame_at(value)

    def _toggle_playback(self) -> None:
        if self._playing:
            self._stop_playback()
        else:
            self._start_playback()

    def _start_playback(self) -> None:
        if len(self._redrawn_frames) <= 1:
            return
        self._playing = True
        self.btn_play.setText("⏸ Pause")
        interval_ms = max(33, int(round(1000.0 / max(0.5, self._effective_fps))))
        self._play_timer.start(interval_ms)

    def _stop_playback(self) -> None:
        self._playing = False
        self._play_timer.stop()
        self.btn_play.setText("▶ Play")

    def _on_playback_tick(self) -> None:
        if not self._redrawn_frames:
            self._stop_playback()
            return
        next_idx = (self._play_index + 1) % len(self._redrawn_frames)
        self.slider_frame.blockSignals(True)
        self.slider_frame.setValue(next_idx)
        self.slider_frame.blockSignals(False)
        self._show_frame_at(next_idx)
