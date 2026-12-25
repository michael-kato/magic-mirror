"""Video Generation Tab — Dedicated temporal diffusion studio (Cosmos-Predict2, Wan 2.x, I2V/T2V)."""
from __future__ import annotations

import random
import uuid
from pathlib import Path
from typing import Any

from PIL import Image
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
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

from prompt_probe import get_family_presets

from .common import BaseWorkspaceTab, ModalityNoticeBar, PictureTile, is_video_model_meta


class VideoGenTab(BaseWorkspaceTab):
    """Spacious dedicated Video Generation & I2V temporal streaming workspace."""

    tab_id = "video_gen"
    tab_title = "Video Generation"

    load_model_requested = Signal(str, str, object, object)   # (model_id, offload, te, vae)
    generate_requested = Signal(object)                       # req_kwargs dict
    cancel_requested = Signal()
    export_video_requested = Signal(str, int, str, int)       # (run_id, tile_idx, path, fps)
    grab_from_image_requested = Signal()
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
        self._active_run_id = ""
        self._active_seeds: list[int] = []
        self._history: list[dict[str, Any]] = []
        self._step_idx = -1
        self._input_pil: Image.Image | None = None

        self._vid_timer = QTimer(self)
        self._vid_timer.timeout.connect(self._on_vid_tick)
        self._vid_frame_idx = 0
        self._vid_playing = False

        self._replay_timer = QTimer(self)
        self._replay_timer.setInterval(200)
        self._replay_timer.timeout.connect(self._on_replay_tick)

        for m in list(self._local_assets.get("models") or []):
            self._preset_by_id[m["id"]] = m

        self._build_ui()
        self._refresh_negative_presets(self._active_model_meta())
        self._refresh_modality_notice()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(8)

        # 1) Compact Two-Row PromptBar
        pbar = QFrame()
        pbar.setObjectName("PromptBar")
        p_outer = QVBoxLayout(pbar)
        p_outer.setContentsMargins(10, 7, 10, 7)
        p_outer.setSpacing(6)

        # Row 1: Motion Prompt + Generate + Seed + New Random + Inspector Toggle
        row1 = QHBoxLayout()
        row1.setSpacing(6)
        self.edit_prompt = QLineEdit()
        self.edit_prompt.setPlaceholderText("Describe the motion & scene (e.g. camera pans across a bioluminescent reef, gentle waves)…")
        self.edit_prompt.returnPressed.connect(self._on_generate_clicked)

        self.btn_gen = QPushButton("Generate Video")
        self.btn_gen.setObjectName("PrimaryBtn")
        self.btn_gen.setMinimumWidth(118)
        self.btn_gen.clicked.connect(self._on_generate_clicked)

        self.btn_lock_seed = QPushButton("🔓 Seed")
        self.btn_lock_seed.setObjectName("ChipBtn")
        self.btn_lock_seed.setCheckable(True)
        self.btn_lock_seed.toggled.connect(self._on_lock_seed_toggled)

        self.btn_next = QPushButton("New Random ↻")
        self.btn_next.clicked.connect(self._on_next_seed)

        self.btn_inspector = QPushButton("⚙ Inspector")
        self.btn_inspector.setObjectName("SegBtn")
        self.btn_inspector.setCheckable(True)
        self.btn_inspector.setChecked(True)
        self.btn_inspector.setToolTip("Show or hide the right video inspector")
        self.btn_inspector.toggled.connect(self._toggle_inspector)

        row1.addWidget(self.edit_prompt, 1)
        row1.addWidget(self.btn_gen)
        row1.addWidget(self.btn_lock_seed)
        row1.addWidget(self.btn_next)
        row1.addWidget(self.btn_inspector)
        p_outer.addLayout(row1)

        # Row 2: Negative Prompt (Avoid) + Negative Preset + Start Frame (I2V) + Presets
        row2 = QHBoxLayout()
        row2.setSpacing(6)
        neg_lbl = QLabel("Avoid")
        neg_lbl.setObjectName("MutedText")
        self.edit_neg = QLineEdit()
        self.edit_neg.setPlaceholderText("Negative prompt (auto-seeded per video model family)")

        self.combo_neg_preset = QComboBox()
        self.combo_neg_preset.setFixedWidth(168)
        self.combo_neg_preset.currentIndexChanged.connect(self._on_neg_preset_selected)

        self.btn_pick_i2v = QPushButton("Start Frame: None")
        self.btn_pick_i2v.setObjectName("GhostBtn")
        self.btn_pick_i2v.setToolTip("Pick an Image-to-Video (I2V) start frame")
        self.btn_pick_i2v.clicked.connect(self._on_pick_start_frame)

        self.btn_grab_img = QPushButton("Grab Image")
        self.btn_grab_img.setObjectName("GhostBtn")
        self.btn_grab_img.setToolTip("Grab the latest image from Image Generation tab as I2V start frame")
        self.btn_grab_img.clicked.connect(self.grab_from_image_requested.emit)

        self.btn_clear_i2v = QPushButton("✕")
        self.btn_clear_i2v.setObjectName("GhostBtn")
        self.btn_clear_i2v.setFixedWidth(28)
        self.btn_clear_i2v.setToolTip("Clear start frame (return to pure Text-to-Video)")
        self.btn_clear_i2v.setVisible(False)
        self.btn_clear_i2v.clicked.connect(self._on_clear_start_frame)

        self.btn_motion_presets = QPushButton("Presets ▾")
        self.btn_motion_presets.setObjectName("PresetPill")
        self.btn_motion_presets.setToolTip("Apply realistic character motion prompt + optimal video sampling defaults")
        self.btn_motion_presets.clicked.connect(self._show_motion_presets_menu)

        row2.addWidget(neg_lbl)
        row2.addWidget(self.edit_neg, 1)
        row2.addWidget(self.combo_neg_preset)
        row2.addWidget(self.btn_pick_i2v)
        row2.addWidget(self.btn_grab_img)
        row2.addWidget(self.btn_clear_i2v)
        row2.addWidget(self.btn_motion_presets)
        p_outer.addLayout(row2)

        root.addWidget(pbar)

        # Inline modality notice (hidden unless loaded model is not a Video model)
        self.modality_notice = ModalityNoticeBar()
        self.modality_notice.switch_requested.connect(self._on_switch_modality_model)
        root.addWidget(self.modality_notice)

        # 2) Main Studio Split: Left = Video Preview + Transport; Right = Collapsible Side Inspector
        body = QHBoxLayout()
        body.setSpacing(8)

        canvas_col = QVBoxLayout()
        canvas_col.setSpacing(6)

        self.tile = PictureTile(0, placeholder="Your live video frames will stream & loop here")
        canvas_col.addWidget(self.tile, 1)

        # Dedicated Video Transport & Export Bar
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
        canvas_col.addWidget(tbar)

        # Step Replay Scrubber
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
        self.lbl_step.setMinimumWidth(140)
        self.lbl_step.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        sr.addWidget(self.btn_replay)
        sr.addWidget(self.slider_step, 1)
        sr.addWidget(self.lbl_step)
        canvas_col.addLayout(sr)

        body.addLayout(canvas_col, 1)

        # 3) Collapsible Right Side Inspector (#SidePanel)
        self.side_panel = QFrame()
        self.side_panel.setObjectName("SidePanel")
        self.side_panel.setFixedWidth(308)
        sp_outer = QVBoxLayout(self.side_panel)
        sp_outer.setContentsMargins(12, 10, 12, 10)
        sp_outer.setSpacing(8)

        hdr = QHBoxLayout()
        lbl_insp = QLabel("INSPECTOR")
        lbl_insp.setObjectName("InspectorHeader")
        lbl_badge = QLabel("Video")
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

        # Frames & FPS
        ff_row = QHBoxLayout()
        ff_row.setSpacing(8)
        lbl_fr = QLabel("Frames")
        lbl_fr.setObjectName("MutedText")
        self.spin_frames = QSpinBox()
        self.spin_frames.setRange(5, 37)
        self.spin_frames.setSingleStep(4)
        self.spin_frames.setValue(25)

        lbl_fps = QLabel("FPS")
        lbl_fps.setObjectName("MutedText")
        self.spin_fps = QSpinBox()
        self.spin_fps.setRange(6, 30)
        self.spin_fps.setValue(16)

        ff_row.addWidget(lbl_fr)
        ff_row.addWidget(self.spin_frames, 1)
        ff_row.addWidget(lbl_fps)
        ff_row.addWidget(self.spin_fps, 1)
        il.addLayout(ff_row)

        # Resolution
        lbl_res = QLabel("Resolution")
        lbl_res.setObjectName("MutedText")
        self.combo_res = QComboBox()
        for w, h in ((640, 384), (512, 512), (704, 416), (480, 640), (384, 640)):
            self.combo_res.addItem(f"{w} × {h}", (w, h))
        il.addWidget(lbl_res)
        il.addWidget(self.combo_res)

        # Steps (canonical 1..60)
        steps_hdr = QHBoxLayout()
        lbl_st = QLabel("Steps")
        lbl_st.setObjectName("MutedText")
        self.lbl_steps_val = QLabel("24")
        self.lbl_steps_val.setObjectName("MonoValue")
        steps_hdr.addWidget(lbl_st)
        steps_hdr.addStretch(1)
        steps_hdr.addWidget(self.lbl_steps_val)
        self.slider_steps = QSlider(Qt.Orientation.Horizontal)
        self.slider_steps.setRange(1, 60)
        self.slider_steps.setValue(24)
        self.slider_steps.valueChanged.connect(lambda v: self.lbl_steps_val.setText(str(v)))
        il.addLayout(steps_hdr)
        il.addWidget(self.slider_steps)

        # CFG (canonical 0.0..15.0 in 0.5 increments)
        cfg_hdr = QHBoxLayout()
        lbl_cfg = QLabel("CFG")
        lbl_cfg.setObjectName("MutedText")
        self.lbl_cfg_val = QLabel("6.5")
        self.lbl_cfg_val.setObjectName("MonoValue")
        cfg_hdr.addWidget(lbl_cfg)
        cfg_hdr.addStretch(1)
        cfg_hdr.addWidget(self.lbl_cfg_val)
        self.slider_cfg = QSlider(Qt.Orientation.Horizontal)
        self.slider_cfg.setRange(0, 30)
        self.slider_cfg.setValue(13)
        self.slider_cfg.valueChanged.connect(lambda v: self.lbl_cfg_val.setText(f"{v * 0.5:.1f}"))
        il.addLayout(cfg_hdr)
        il.addWidget(self.slider_cfg)

        # Seed
        seed_row = QHBoxLayout()
        lbl_seed = QLabel("Seed")
        lbl_seed.setObjectName("MutedText")
        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(-1, 2147483647)
        self.spin_seed.setValue(-1)
        self.spin_seed.setSpecialValueText("Random")
        seed_row.addWidget(lbl_seed)
        seed_row.addWidget(self.spin_seed, 1)
        il.addLayout(seed_row)

        # Text Encoder & VAE
        lbl_te = QLabel("Text Encoder")
        lbl_te.setObjectName("MutedText")
        self.combo_te = QComboBox()
        self.combo_te.addItem("Auto (match video model)", None)
        for enc in self._local_assets.get("text_encoders") or []:
            self.combo_te.addItem(enc["name"], enc["path"])
        il.addWidget(lbl_te)
        il.addWidget(self.combo_te)

        lbl_vae = QLabel("VAE")
        lbl_vae.setObjectName("MutedText")
        self.combo_vae = QComboBox()
        self.combo_vae.addItem("Auto (match video model)", None)
        for v in self._local_assets.get("vaes") or []:
            self.combo_vae.addItem(v["name"], v["path"])
        il.addWidget(lbl_vae)
        il.addWidget(self.combo_vae)

        for cb in (self.combo_res, self.combo_te, self.combo_vae):
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(10)

        il.addStretch(1)

        # Collapsed Speed & Streaming Accordion
        self.btn_speed_section = QPushButton("Speed && Streaming (Full Quality) ▾")
        self.btn_speed_section.setObjectName("AccordionBtn")
        self.btn_speed_section.setCheckable(True)
        self.btn_speed_section.setChecked(False)
        self.btn_speed_section.toggled.connect(self._toggle_speed_section)
        il.addWidget(self.btn_speed_section)

        self.speed_section_body = QWidget()
        self.speed_section_body.setVisible(False)
        sbl = QVBoxLayout(self.speed_section_body)
        sbl.setContentsMargins(4, 4, 4, 4)
        sbl.setSpacing(6)

        ecfg_row = QHBoxLayout()
        lbl_ecfg = QLabel("Early CFG")
        lbl_ecfg.setObjectName("MutedText")
        self.combo_cfg_cutoff = QComboBox()
        self.combo_cfg_cutoff.addItem("Always", 1.0)
        self.combo_cfg_cutoff.addItem("First 50%", 0.50)
        self.combo_cfg_cutoff.addItem("First 35%", 0.35)
        self.combo_cfg_cutoff.setCurrentIndex(0)
        ecfg_row.addWidget(lbl_ecfg)
        ecfg_row.addWidget(self.combo_cfg_cutoff, 1)

        self.chk_half_step = QCheckBox("½-Step CFG")
        self.chk_half_step.setChecked(False)
        self.chk_teacache = QCheckBox("Fast Cache")
        self.chk_teacache.setChecked(False)
        self.chk_teacache.setToolTip("Off by default for realistic motion (skips middle DiT blocks on alternating steps when enabled)")

        sbl.addLayout(ecfg_row)
        sbl.addWidget(self.chk_half_step)
        sbl.addWidget(self.chk_teacache)
        il.addWidget(self.speed_section_body)

        scroll.setWidget(insp_body)
        sp_outer.addWidget(scroll, 1)
        body.addWidget(self.side_panel)

        root.addLayout(body, 1)

    # ------------------------------------------------------------------
    # Public Helpers & Lifecycle
    # ------------------------------------------------------------------

    def _effective_model_id(self) -> str:
        """Return the loaded engine model_id to avoid unintended VRAM reloads; fallback to TopBar selection."""
        if getattr(self.engine, "pipe", None) is not None and getattr(self.engine, "model_id", None):
            return str(self.engine.model_id)
        return self._global_model_id

    def selected_model_id(self) -> str:
        return self._effective_model_id()

    def _active_model_meta(self) -> dict[str, Any]:
        mid = self._effective_model_id()
        if mid and mid in self._preset_by_id:
            return self._preset_by_id[mid]
        if mid:
            return {"id": mid, "name": Path(mid).name, "family": str(getattr(self.engine, "family", "cosmos_video") or "cosmos_video")}
        return {}

    def _best_video_model(self) -> dict[str, Any] | None:
        for m in self._preset_by_id.values():
            if is_video_model_meta(m):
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
        if not is_video_model_meta(meta):
            target = self._best_video_model()
            sw_id = str(target["id"]) if target else ""
            sw_lbl = f"Switch to {Path(str(target['name'])).stem[:24]}" if target else ""
            self.modality_notice.show_mismatch(
                loaded_mid,
                f"Active model “{meta.get('name', Path(loaded_mid).name)}” is an Image model. Switch to a Video model for temporal generation.",
                switch_model_id=sw_id,
                switch_label=sw_lbl,
            )
        else:
            self.modality_notice.clear_mismatch()

    def _on_switch_modality_model(self, target_mid: str) -> None:
        if not self._busy and target_mid:
            self.load_model_requested.emit(target_mid, "auto", self.combo_te.currentData(), self.combo_vae.currentData())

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
                    "family": str((status or {}).get("family") or getattr(self.engine, "family", "cosmos_video") or "cosmos_video"),
                }
        meta = self._active_model_meta()
        if is_video_model_meta(meta):
            self._apply_video_preset_defaults(meta)
        self._refresh_negative_presets(meta)
        self._refresh_modality_notice()

    def on_model_selection_changed(self, model_id: str, meta: dict[str, Any]) -> None:
        self._global_model_id = model_id
        if model_id and meta:
            self._preset_by_id[model_id] = meta
        if getattr(self.engine, "pipe", None) is None:
            if is_video_model_meta(meta):
                self._apply_video_preset_defaults(meta)
            self._refresh_negative_presets(meta)
        self._refresh_modality_notice()

    def get_loader_overrides(self) -> tuple[Any, Any]:
        return (self.combo_te.currentData(), self.combo_vae.currentData())

    def export_model_settings(self) -> dict[str, Any]:
        w, h = self.combo_res.currentData() or (640, 384)
        return {
            "frames": int(self.spin_frames.value()),
            "fps": int(self.spin_fps.value()),
            "steps": int(self.slider_steps.value()),
            "cfg": float(self.slider_cfg.value() * 0.5),
            "width": int(w),
            "height": int(h),
            "negative_prompt": self.edit_neg.text(),
            "cfg_cutoff": float(self.combo_cfg_cutoff.currentData() if self.combo_cfg_cutoff.currentData() is not None else 1.0),
            "half_step_cfg": bool(self.chk_half_step.isChecked()),
            "teacache": bool(self.chk_teacache.isChecked()),
            "text_encoder_path": self.combo_te.currentData(),
            "vae_path": self.combo_vae.currentData(),
        }

    def apply_model_settings(self, cfg: dict[str, Any]) -> None:
        if "frames" in cfg:
            self.spin_frames.setValue(int(cfg["frames"]))
        if "fps" in cfg:
            self.spin_fps.setValue(int(cfg["fps"]))
        if "steps" in cfg:
            st = max(1, min(60, int(cfg["steps"])))
            self.slider_steps.setValue(st)
            self.lbl_steps_val.setText(str(st))
        if "cfg" in cfg:
            cv = max(0.0, min(15.0, float(cfg["cfg"])))
            self.slider_cfg.setValue(int(round(cv * 2)))
            self.lbl_cfg_val.setText(f"{cv:.1f}")
        if "width" in cfg and "height" in cfg:
            w, h = int(cfg["width"]), int(cfg["height"])
            for i in range(self.combo_res.count()):
                if self.combo_res.itemData(i) == (w, h):
                    self.combo_res.setCurrentIndex(i)
                    break
        if "negative_prompt" in cfg:
            self.edit_neg.setText(str(cfg["negative_prompt"]))
        if "cfg_cutoff" in cfg:
            cc = float(cfg["cfg_cutoff"])
            for i in range(self.combo_cfg_cutoff.count()):
                if abs(float(self.combo_cfg_cutoff.itemData(i)) - cc) < 0.05:
                    self.combo_cfg_cutoff.setCurrentIndex(i)
                    break
        if "half_step_cfg" in cfg:
            self.chk_half_step.setChecked(bool(cfg["half_step_cfg"]))
        if "teacache" in cfg:
            self.chk_teacache.setChecked(bool(cfg["teacache"]))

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
        short = label if len(label) <= 18 else (label[:15] + "…")
        self.btn_pick_i2v.setText(f"Start Frame: {short}")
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
        for b in (self.btn_next, self.btn_mp4, self.btn_gif):
            b.setEnabled(not busy)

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

    def _toggle_inspector(self, checked: bool) -> None:
        self.side_panel.setVisible(checked)

    def _toggle_speed_section(self, checked: bool) -> None:
        self.speed_section_body.setVisible(checked)
        arrow = "▴" if checked else "▾"
        self.btn_speed_section.setText(f"Speed && Streaming (Full Quality) {arrow}")

    def _apply_video_preset_defaults(self, preset: dict[str, Any]) -> None:
        if not preset:
            return
        self.spin_frames.setValue(int(preset.get("default_frames", 25)))
        self.spin_fps.setValue(int(preset.get("default_fps", 16)))
        st = max(1, min(60, int(preset.get("default_steps", 24))))
        self.slider_steps.setValue(st)
        self.lbl_steps_val.setText(str(st))
        cv = max(0.0, min(15.0, float(preset.get("default_cfg", 6.5))))
        self.slider_cfg.setValue(int(round(cv * 2)))
        self.lbl_cfg_val.setText(f"{cv:.1f}")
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

    def _refresh_negative_presets(self, preset: dict[str, Any]) -> None:
        family = str((preset or {}).get("family", "cosmos_video"))
        if not is_video_model_meta(preset or {}):
            family = "cosmos_video"
        fam_presets = get_family_presets(family)

        self.combo_neg_preset.blockSignals(True)
        self.combo_neg_preset.clear()
        self.combo_neg_preset.addItem("Negative Presets…", None)
        for label, neg_txt in fam_presets.get("negative_presets") or []:
            self.combo_neg_preset.addItem(label, neg_txt)
        self.combo_neg_preset.blockSignals(False)

        cur_neg = self.edit_neg.text().strip()
        rec_neg = str((preset or {}).get("default_negative_prompt") or fam_presets.get("default_negative") or "")
        if rec_neg and (not cur_neg or cur_neg == self._last_auto_neg):
            self.edit_neg.setText(rec_neg)
            self._last_auto_neg = rec_neg

    def _on_neg_preset_selected(self, idx: int) -> None:
        txt = self.combo_neg_preset.itemData(idx)
        if txt:
            self.edit_neg.setText(str(txt))
            self._last_auto_neg = str(txt)
            self.toast_requested.emit(f"Applied negative preset: {self.combo_neg_preset.currentText()}")

    def _show_motion_presets_menu(self) -> None:
        meta = self._active_model_meta()
        family = str(meta.get("family", "cosmos_video")) if is_video_model_meta(meta) else "cosmos_video"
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
            st = max(1, min(60, int(cfg["steps"])))
            self.slider_steps.setValue(st)
            self.lbl_steps_val.setText(str(st))
        if "cfg" in cfg:
            cv = max(0.0, min(15.0, float(cfg["cfg"])))
            self.slider_cfg.setValue(int(round(cv * 2)))
            self.lbl_cfg_val.setText(f"{cv:.1f}")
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
            "steps": int(self.slider_steps.value()),
            "guidance_scale": float(self.slider_cfg.value() * 0.5),
            "width": int(w),
            "height": int(h),
            "num_frames": int(self.spin_frames.value()),
            "fps": int(self.spin_fps.value()),
            "seed": int(self.spin_seed.value()),
            "preview_decoder": "latent_rgb",
            "preview_stage": "x0",
            "scheduler": "res_multistep",
            "model_id": self._effective_model_id(),
            "text_encoder_path": self.combo_te.currentData(),
            "vae_path": self.combo_vae.currentData(),
            "input_image_pil": self._input_pil,
            "emit_pil": True,
            "capture_spatial_attn": False,
            "progressive": False,
            "cfg_cutoff": float(self.combo_cfg_cutoff.currentData() if self.combo_cfg_cutoff.currentData() is not None else 1.0),
            "half_step_cfg": bool(self.chk_half_step.isChecked()),
            "teacache": bool(self.chk_teacache.isChecked()),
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
        path, _ = QFileDialog.getOpenFileName(self, "Pick Video Start Frame", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if path:
            self.set_start_frame(Image.open(path), Path(path).name)

    def _on_clear_start_frame(self) -> None:
        self._input_pil = None
        self.btn_pick_i2v.setText("Start Frame: None")
        self.btn_clear_i2v.setVisible(False)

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
        path, _ = QFileDialog.getSaveFileName(
            self, f"Save {fmt.upper()}", f"magic_mirror.{fmt}", f"{fmt.upper()} (*.{fmt})"
        )
        if path:
            self.export_video_requested.emit(self._active_run_id, 0, path, int(self.spin_fps.value()))
