"""Video Generation Tab — Dedicated temporal diffusion studio (Cosmos-Predict2, Wan 2.x, I2V/T2V)."""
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
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from prompt_probe import get_family_presets

from .common import BaseGenerationTab, PictureTile, is_video_model_meta, pil_to_qpixmap


class VideoGenTab(BaseGenerationTab):
    """Spacious dedicated Video Generation & I2V temporal streaming workspace."""

    tab_id = "video_gen"
    tab_title = "Video Generation"

    generate_requested = Signal(object)                       # req_kwargs dict
    export_video_requested = Signal(str, int, str, int)       # (run_id, tile_idx, path, fps)
    grab_from_image_requested = Signal()

    _gen_idle_label = "Generate Video"
    _browse_dialog_title = "Choose Video Model"
    _lock_seed_toast_prefix = "Locked video seed"
    _replay_interval_ms = 200
    _replay_idle_label = "▶ Replay Steps"

    def __init__(
        self,
        engine: Any,
        local_assets: dict[str, Any],
        model_settings: dict[str, dict[str, Any]],
        save_settings_cb: Any,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(engine, local_assets, model_settings, save_settings_cb, parent)
        self._active_run_id = ""
        self._input_pil: Image.Image | None = None

        self._vid_timer = QTimer(self)
        self._vid_timer.timeout.connect(self._on_vid_tick)
        self._vid_frame_idx = 0
        self._vid_playing = False

        self._build_ui()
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
        self.combo_model.setMinimumWidth(280)
        self.combo_model.currentIndexChanged.connect(self._on_model_changed)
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

        mrow.addWidget(mlbl)
        mrow.addWidget(self.combo_model, 1)
        mrow.addWidget(self.btn_load)
        mrow.addWidget(self.btn_browse)
        mrow.addWidget(self.btn_motion_presets)
        mrow.addWidget(self.btn_more)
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
        self.spin_frames.setRange(5, 37)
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
        for w, h in ((640, 384), (512, 512), (704, 416), (480, 640), (384, 640)):
            self.combo_res.addItem(f"{w} × {h}", (w, h))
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

        self.combo_cfg_cutoff = QComboBox()
        self.combo_cfg_cutoff.addItem("CFG: Always", 1.0)
        self.combo_cfg_cutoff.addItem("CFG: First 50%", 0.50)
        self.combo_cfg_cutoff.addItem("CFG: First 35%", 0.35)
        self.combo_cfg_cutoff.setCurrentIndex(0)
        self.combo_cfg_cutoff.setFixedWidth(122)

        self.chk_half_step = QCheckBox("½-Step")
        self.chk_half_step.setChecked(True)
        self.chk_teacache = QCheckBox("Fast Cache")
        self.chk_teacache.setChecked(False)
        self.chk_teacache.setToolTip("Off by default for realistic motion (skips middle DiT blocks on alternating steps when enabled)")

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
        vrow.addWidget(self.combo_cfg_cutoff)
        vrow.addWidget(self.chk_half_step)
        vrow.addWidget(self.chk_teacache)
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

        # 2) Full-Canvas Video Preview Tile
        self.tile = PictureTile(0, placeholder="Your live video frames will stream & loop here")
        root.addWidget(self.tile, 1)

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
        self.btn_replay.clicked.connect(self.toggle_replay)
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

        dl.addWidget(QLabel("Seed"), 0, 0)
        dl.addWidget(self.spin_seed, 0, 1)
        dl.addWidget(QLabel("Avoid"), 0, 2)
        dl.addWidget(self.edit_neg, 0, 3, 1, 2)
        dl.addWidget(self.combo_neg_preset, 0, 5)
        dl.addWidget(QLabel("Text Encoder"), 1, 0)
        dl.addWidget(self.combo_te, 1, 1, 1, 2)
        dl.addWidget(QLabel("VAE"), 1, 3)
        dl.addWidget(self.combo_vae, 1, 4, 1, 2)
        root.addWidget(self.drawer)

    # ------------------------------------------------------------------
    # Public Helpers & Lifecycle
    # ------------------------------------------------------------------

    def _ordered_models(self, models: list[dict[str, Any]]) -> list[dict[str, Any]]:
        vid_models = [m for m in models if is_video_model_meta(m)]
        other_models = [m for m in models if not is_video_model_meta(m)]
        return vid_models + other_models

    def _format_model_label(self, meta: dict[str, Any]) -> str:
        prefix = "" if is_video_model_meta(meta) else "[Other] "
        return f"{prefix}{meta['name']}"

    def _after_models_populated(self) -> None:
        self._on_model_changed()

    def set_start_frame(self, pil_img: Image.Image, label: str = "Image Tab frame") -> None:
        self._input_pil = pil_img.copy().convert("RGB")
        pix = pil_to_qpixmap(self._input_pil).scaled(
            44, 28, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.lbl_i2v_thumb.setText("")
        self.lbl_i2v_thumb.setPixmap(pix)
        self.lbl_i2v_info.setText(f"Start Frame (I2V): {label}")
        self.btn_clear_i2v.setVisible(True)

    def _busy_disabled_widgets(self) -> tuple[QWidget, ...]:
        return (self.btn_load, self.btn_browse, self.btn_next, self.btn_mp4, self.btn_gif)

    def handle_stream_event(self, ev: dict[str, Any]) -> None:
        t = ev.get("type")
        if t == "run_start":
            self._stop_replay()
            self._stop_vid()
            self._active_run_id = ev["run_id"]
            self._active_seeds = [int(s) for s in (ev.get("seeds") or [])]
            self._history = []
            self._step_idx = -1
        elif t == "step":
            self._record_stream_step(ev)
            if not self._vid_playing and ev.get("pil_videos") and ev["pil_videos"][0] and len(ev["pil_videos"][0]) > 1:
                self._start_vid_play()
        elif t == "run_complete":
            if self._history:
                vids = self._history[-1].get("pil_videos") or []
                if vids and len(vids[0]) > 1:
                    self._start_vid_play()

    def stop_timers(self) -> None:
        self._stop_vid()
        super().stop_timers()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _on_model_changed(self) -> None:
        mid = self.selected_model_id()
        preset = self._preset_by_id.get(mid) or {}
        if preset:
            self.spin_frames.setValue(int(preset.get("default_frames", 25)))
            self.spin_fps.setValue(int(preset.get("default_fps", 16)))
            self.spin_steps.setValue(int(preset.get("default_steps", 24)))
            self.spin_cfg.setValue(float(preset.get("default_cfg", 6.5)))
            if "default_cfg_cutoff" in preset:
                cc = float(preset["default_cfg_cutoff"])
                for i in range(self.combo_cfg_cutoff.count()):
                    if abs(float(self.combo_cfg_cutoff.itemData(i)) - cc) < 0.05:
                        self.combo_cfg_cutoff.setCurrentIndex(i)
                        break
            if "default_teacache" in preset:
                self.chk_teacache.setChecked(bool(preset["default_teacache"]))
            dw = int(preset.get("default_width", 640))
            dh = int(preset.get("default_height", 384))
            for i in range(self.combo_res.count()):
                if self.combo_res.itemData(i) == (dw, dh):
                    self.combo_res.setCurrentIndex(i)
                    break

        self._refresh_negative_presets(preset, default_family="cosmos_video")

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
        if "cfg_cutoff" in cfg:
            cc = float(cfg["cfg_cutoff"])
            for i in range(self.combo_cfg_cutoff.count()):
                if abs(float(self.combo_cfg_cutoff.itemData(i)) - cc) < 0.05:
                    self.combo_cfg_cutoff.setCurrentIndex(i)
                    break
        if "teacache" in cfg:
            self.chk_teacache.setChecked(bool(cfg["teacache"]))
        self.toast_requested.emit(f"Motion preset: {name.split('(')[0].strip()}")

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
            "emit_pil": True,
            "capture_spatial_attn": False,
            "progressive": False,
            "cfg_cutoff": float(self.combo_cfg_cutoff.currentData() or 1.0),
            "half_step_cfg": bool(self.chk_half_step.isChecked()),
            "teacache": bool(self.chk_teacache.isChecked()),
            "crisp_stages": True,
        }
        self.generate_requested.emit(kw)

    def _on_next_seed(self) -> None:
        if self._busy:
            return
        self.btn_lock_seed.setChecked(False)
        self.spin_seed.setValue(-1)
        self._on_generate_clicked()

    def _on_pick_start_frame(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Pick Video Start Frame", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if path:
            self.set_start_frame(Image.open(path), Path(path).name)

    def _on_clear_start_frame(self) -> None:
        self._input_pil = None
        self.lbl_i2v_thumb.setPixmap(pil_to_qpixmap(Image.new("RGB", (1, 1), (11, 14, 24))))
        self.lbl_i2v_thumb.setText("T2V")
        self.lbl_i2v_info.setText("Start Frame (I2V): None — pure Text-to-Video")
        self.btn_clear_i2v.setVisible(False)

    def _toggle_drawer(self, checked: bool) -> None:
        self.drawer.setVisible(checked)
        self.btn_more.setText("Video Settings ▴" if checked else "Video Settings ▾")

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
            self.tile.set_progress(prog)
            self.tile.set_content(frames[fi], f"Frame {fi + 1}/{n_f}", fast_scale=is_live, morph=False)
        else:
            imgs = rec.get("pil_images") or []
            if imgs:
                self.tile.set_progress(prog)
                self.tile.set_content(imgs[0], "", fast_scale=is_live, morph=False)

    def _toggle_vid_play(self) -> None:
        if self._vid_playing:
            self._stop_vid()
        else:
            self._start_vid_play()

    def _start_vid_play(self) -> None:
        self._vid_playing = True
        self.btn_vid_play.setText("⏸ Pause")
        self._vid_timer.start(max(20, int(1000 / max(1, int(self.spin_fps.value())))))

    def _stop_vid(self) -> None:
        self._vid_playing = False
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

    def _export_video(self, fmt: str) -> None:
        if not self._active_run_id:
            self.toast_requested.emit("Generate a video clip first before exporting")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, f"Save {fmt.upper()}", f"magic_mirror.{fmt}", f"{fmt.upper()} (*.{fmt})"
        )
        if path:
            self.export_video_requested.emit(self._active_run_id, 0, path, int(self.spin_fps.value()))
