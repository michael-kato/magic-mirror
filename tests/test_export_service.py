"""Tests for shared export service, PNG metadata round-trips, batch grid export, and report actions."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
import types
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image


def _install_optional_ml_stubs() -> None:
    if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
        torch_stub = types.ModuleType("torch")
        torch_stub.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            set_per_process_memory_fraction=lambda *_a, **_kw: None,
            empty_cache=lambda: None,
        )
        torch_stub.backends = types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
            cudnn=types.SimpleNamespace(allow_tf32=False, benchmark=False),
        )
        torch_stub.version = types.SimpleNamespace(hip=None)
        torch_stub.__version__ = "0.0-stub"
        torch_stub.set_float32_matmul_precision = lambda *_a, **_kw: None
        torch_stub.no_grad = lambda: (lambda fn: fn)
        torch_stub.inference_mode = lambda: (lambda fn: fn)
        torch_stub.Tensor = object
        torch_stub.dtype = object
        torch_stub.float16 = "float16"
        torch_stub.bfloat16 = "bfloat16"
        torch_stub.float32 = "float32"
        torch_stub.device = lambda d="cpu": d

        class _NNStub(types.ModuleType):
            def __getattr__(self, name: str) -> Any:
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                return object

        nn_stub = _NNStub("torch.nn")
        f_stub = types.ModuleType("torch.nn.functional")
        nn_stub.functional = f_stub
        torch_stub.nn = nn_stub
        sys.modules["torch"] = torch_stub
        sys.modules["torch.nn"] = nn_stub
        sys.modules["torch.nn.functional"] = f_stub

    class _AnyAttrModule(types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return object

    for mod_name in ("diffusers", "transformers", "accelerate", "huggingface_hub"):
        if mod_name not in sys.modules and importlib.util.find_spec(mod_name) is None:
            sys.modules[mod_name] = _AnyAttrModule(mod_name)

    if getattr(sys.modules.get("torch"), "__version__", "") == "0.0-stub" or (
        "safetensors" not in sys.modules
        and importlib.util.find_spec("safetensors") is None
    ):
        st_stub = _AnyAttrModule("safetensors")
        st_torch_stub = _AnyAttrModule("safetensors.torch")
        st_torch_stub.load_file = lambda *_a, **_kw: {}
        st_torch_stub.save_file = lambda *_a, **_kw: None
        st_stub.torch = st_torch_stub
        sys.modules["safetensors"] = st_stub
        sys.modules["safetensors.torch"] = st_torch_stub


_install_optional_ml_stubs()

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QFileDialog

from error_recovery import RecoveryInfo
from model_forensics import CheckpointForensics
from tabs import export_service
from tabs.common import safe_save_image


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> QSettings:
    ini_path = tmp_path / "export_settings.ini"
    qs = QSettings(str(ini_path), QSettings.Format.IniFormat)
    monkeypatch.setattr(export_service, "_get_settings", lambda settings=None: settings or qs)
    return qs


def _drain_ui_tasks(app: QApplication, timeout_s: float = 5.0) -> None:
    from PySide6.QtCore import QEventLoop
    from tabs.common import get_shared_ui_task_runner

    runner = get_shared_ui_task_runner()
    deadline = time.monotonic() + timeout_s
    while runner.active_count() > 0:
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for async UI task")
        app.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents, 10)
    app.processEvents()


def _make_mock_engine(pipe: Any = None) -> MagicMock:
    eng = MagicMock()
    eng.pipe = pipe
    eng.model_id = "sdxl-turbo-fp16.safetensors"
    eng.device = "cpu"
    eng.list_local_assets.return_value = {"models": [], "text_encoders": [], "vaes": []}
    eng.get_status.return_value = {
        "model_id": eng.model_id,
        "family": "sdxl",
        "capabilities": {"arch": "sdxl"},
        "vram_used_gb": 2.0,
        "vram_total_gb": 16.0,
    }
    eng.sculptor = MagicMock()
    eng.sculptor.rules = []
    eng.sculptor.head_scales = {}
    eng.sculptor.global_lora_scale = 1.0
    return eng


# ---------------------------------------------------------------------------
# 1. Slug sanitization, timestamped filenames, and QSettings directory memory
# ---------------------------------------------------------------------------


def test_sanitize_slug_ascii_and_cap() -> None:
    slug = export_service.sanitize_slug("Café Neon!! / Cyberpunk City: Rainy Night 2099 with Flying Cars & Lasers")
    assert slug.isascii()
    assert re.fullmatch(r"[a-z0-9_-]+", slug)
    assert len(slug) <= 40
    assert slug.startswith("cafe_neon_cyberpunk_city")
    assert export_service.sanitize_slug("   !!!   ", fallback="fallback_name") == "fallback_name"


def test_build_export_filename_format() -> None:
    ts = datetime(2026, 5, 14, 9, 8, 7)
    name = export_service.build_export_filename(
        "Neon Samurai Portrait",
        ".PNG",
        seed=4242,
        suffix="tile2",
        timestamp=ts,
    )
    assert name == "neon_samurai_portrait_tile2_seed4242_20260514_090807.png"


def test_export_dir_persistence_and_missing_fallback(tmp_path: Path, isolated_settings: QSettings) -> None:
    img_dir = tmp_path / "exports" / "images"
    vid_dir = tmp_path / "exports" / "videos"
    img_dir.mkdir(parents=True)
    vid_dir.mkdir(parents=True)

    export_service.set_export_dir(export_service.CATEGORY_IMAGES, img_dir / "sample.png")
    export_service.set_export_dir(export_service.CATEGORY_VIDEOS, vid_dir)

    assert export_service.get_export_dir(export_service.CATEGORY_IMAGES) == img_dir
    assert export_service.get_export_dir(export_service.CATEGORY_VIDEOS) == vid_dir

    # Deleting the remembered folder falls back cleanly to home/cwd
    img_dir.rmdir()
    fallback = export_service.get_export_dir(export_service.CATEGORY_IMAGES)
    assert fallback.is_dir()
    assert fallback in (Path.home(), Path.cwd())


# ---------------------------------------------------------------------------
# 2. PNG metadata round-trip via safe_save_image
# ---------------------------------------------------------------------------


def test_safe_save_image_png_metadata_round_trip(tmp_path: Path) -> None:
    img = Image.new("RGB", (64, 48), (12, 34, 56))
    meta = {
        "prompt": "cinematic neon alley",
        "negative_prompt": "blurry, watermark",
        "seed": 1337,
        "steps": 24,
        "guidance_scale": 5.5,
        "scheduler": "euler",
        "width": 64,
        "height": 48,
        "model_id": "sdxl-turbo.safetensors",
    }
    out_png = tmp_path / "with_meta.png"
    assert safe_save_image(img, out_png, metadata=meta) is None

    with Image.open(out_png) as loaded:
        assert "parameters" in loaded.info
        assert "magic_mirror_metadata" in loaded.info
        params = loaded.info["parameters"]
        assert "cinematic neon alley" in params
        assert "Negative prompt: blurry, watermark" in params
        assert "Seed: 1337" in params
        assert "Steps: 24" in params
        assert "Size: 64x48" in params
        parsed = json.loads(loaded.info["magic_mirror_metadata"])
        assert parsed["prompt"] == "cinematic neon alley"
        assert parsed["seed"] == 1337
        assert parsed["model_id"] == "sdxl-turbo.safetensors"

    # Backwards compatibility: no metadata argument
    plain_png = tmp_path / "plain.png"
    assert safe_save_image(img, plain_png) is None
    with Image.open(plain_png) as loaded_plain:
        assert "magic_mirror_metadata" not in loaded_plain.info


# ---------------------------------------------------------------------------
# 3. ImageGenTab single save + Save All batch export
# ---------------------------------------------------------------------------


def test_image_tab_save_png_metadata_and_remembered_dir(
    qapp: QApplication, tmp_path: Path, isolated_settings: QSettings
) -> None:
    from tabs.image_tab import ImageGenTab

    eng = _make_mock_engine()
    tab = ImageGenTab(eng, {"models": [], "text_encoders": [], "vaes": []})
    tab.edit_prompt.setText("Glowing forest temple")
    tab.edit_neg.setText("lowres")
    tab.spin_steps.setValue(20)
    tab.spin_cfg.setValue(6.0)
    tab._active_seeds = [777, 888]
    tab._history = [{"pil_images": [Image.new("RGB", (32, 32), (10, 20, 30)), Image.new("RGB", (32, 32), (40, 50, 60))]}]
    tab._step_idx = 0
    tab._selected_tile = 1

    save_dir = tmp_path / "img_out"
    save_dir.mkdir()
    target = save_dir / "saved_tile.png"

    captured_defaults: list[str] = []

    def _fake_save_dialog(_parent, _title, default_path, _flt):
        captured_defaults.append(default_path)
        return str(target), "PNG Image (*.png)"

    with patch.object(QFileDialog, "getSaveFileName", side_effect=_fake_save_dialog):
        tab.save_png()
    _drain_ui_tasks(qapp)

    assert target.is_file()
    assert "glowing_forest_temple" in Path(captured_defaults[0]).name
    assert "seed888" in Path(captured_defaults[0]).name
    assert re.search(r"_\d{8}_\d{6}\.png$", captured_defaults[0])
    assert export_service.get_export_dir(export_service.CATEGORY_IMAGES) == save_dir

    with Image.open(target) as loaded:
        parsed = json.loads(loaded.info["magic_mirror_metadata"])
        assert parsed["prompt"] == "Glowing forest temple"
        assert parsed["negative_prompt"] == "lowres"
        assert parsed["seed"] == 888
        assert parsed["steps"] == 20
        assert parsed["guidance_scale"] == 6.0
        assert parsed["width"] == 32 and parsed["height"] == 32
        assert parsed["model_id"] == "sdxl-turbo-fp16.safetensors"


def test_image_tab_save_all_batch_and_partial_failure_recovery(
    qapp: QApplication, tmp_path: Path, isolated_settings: QSettings
) -> None:
    from tabs.image_tab import ImageGenTab

    eng = _make_mock_engine()
    tab = ImageGenTab(eng, {"models": [], "text_encoders": [], "vaes": []})
    tab.edit_prompt.setText("Cyberpunk skyline")
    tab._active_seeds = [101, 202, 303]
    tab._history = [
        {
            "pil_images": [
                Image.new("RGB", (24, 24), (10, 0, 0)),
                Image.new("RGB", (24, 24), (0, 10, 0)),
                Image.new("RGB", (24, 24), (0, 0, 10)),
            ]
        }
    ]
    tab._step_idx = 0

    toasts: list[str] = []
    recoveries: list[RecoveryInfo] = []
    tab.toast_requested.connect(lambda m: toasts.append(m))
    tab.recovery_requested.connect(lambda info, _cb: recoveries.append(info))

    batch_dir = tmp_path / "batch_out"
    batch_dir.mkdir()
    with patch.object(QFileDialog, "getExistingDirectory", return_value=str(batch_dir)):
        tab.btn_save_all.click()
    _drain_ui_tasks(qapp)

    saved_files = sorted(batch_dir.glob("*.png"))
    assert len(saved_files) == 3
    assert any("Saved 3 tiles" in t for t in toasts)
    assert not recoveries

    found_seeds: set[int] = set()
    for p in saved_files:
        with Image.open(p) as loaded:
            parsed = json.loads(loaded.info["magic_mirror_metadata"])
            found_seeds.add(parsed["seed"])
            assert f"seed{parsed['seed']}" in p.name
    assert found_seeds == {101, 202, 303}

    # Partial failure: second tile save returns a RecoveryInfo
    fake_err = RecoveryInfo(
        category="file_write",
        title="Write failed",
        guidance="Choose another folder",
        details="disk full",
        retry_label="Choose Another Path",
    )
    real_save = safe_save_image
    call_count = {"n": 0}

    def _flaky_save(im, path, metadata=None):
        call_count["n"] += 1
        if call_count["n"] == 2:
            return fake_err
        return real_save(im, path, metadata=metadata)

    batch_dir2 = tmp_path / "batch_partial"
    batch_dir2.mkdir()
    with (
        patch.object(QFileDialog, "getExistingDirectory", return_value=str(batch_dir2)),
        patch("tabs.image_tab.safe_save_image", side_effect=_flaky_save),
    ):
        tab.save_all_pngs()
    _drain_ui_tasks(qapp)

    assert len(recoveries) == 1
    assert recoveries[0].category == "file_write"


# ---------------------------------------------------------------------------
# 4. ComicTab, VideoGenTab, SculptTab export paths & metadata
# ---------------------------------------------------------------------------


def test_comic_tab_panel_and_page_metadata_and_paths(
    qapp: QApplication, tmp_path: Path, isolated_settings: QSettings
) -> None:
    from tabs.comic_tab import ComicTab

    eng = _make_mock_engine()
    tab = ComicTab(eng, {"models": []})
    tab.edit_char.setText("Silver haired detective")
    tab._panel_edits[0].setText("rainy alley closeup")
    tab._panel_edits[1].setText("rooftop chase")
    tab._last_seeds = [500, 601]
    tab._final_pils = [Image.new("RGB", (32, 32), (10, 20, 30)), Image.new("RGB", (32, 32), (30, 20, 10))]

    comic_dir = tmp_path / "comics"
    comic_dir.mkdir()
    panel_out = comic_dir / "p1.png"
    page_out = comic_dir / "page.png"

    defaults: list[str] = []

    def _capture_save(target: Path):
        def _fn(_p, _t, default_path, _f):
            defaults.append(default_path)
            return str(target), "PNG (*.png)"
        return _fn

    with patch.object(QFileDialog, "getSaveFileName", side_effect=_capture_save(panel_out)):
        tab._save_panel(0)
    _drain_ui_tasks(qapp)

    assert panel_out.is_file()
    assert "panel1" in Path(defaults[0]).name
    assert "seed500" in Path(defaults[0]).name
    with Image.open(panel_out) as im:
        parsed = json.loads(im.info["magic_mirror_metadata"])
        assert parsed["character_prompt"] == "Silver haired detective"
        assert parsed["panel_prompt"] == "rainy alley closeup"
        assert parsed["panel_layout"] == "panel 1 of 2"
        assert parsed["seed"] == 500

    with patch.object(QFileDialog, "getSaveFileName", side_effect=_capture_save(page_out)):
        tab._on_save_page()
    _drain_ui_tasks(qapp)

    assert page_out.is_file()
    assert Path(defaults[1]).parent == comic_dir
    assert "page" in Path(defaults[1]).name
    with Image.open(page_out) as im:
        parsed = json.loads(im.info["magic_mirror_metadata"])
        assert parsed["character_prompt"] == "Silver haired detective"
        assert "1x2 (2 panels)" in parsed["panel_layout"]
        assert parsed["seeds"] == [500, 601]


def test_video_and_sculpt_tabs_propose_timestamped_paths_in_remembered_dirs(
    qapp: QApplication, tmp_path: Path, isolated_settings: QSettings
) -> None:
    from tabs.sculpt_tab import SculptTab
    from tabs.video_tab import VideoGenTab

    eng = _make_mock_engine()

    # VideoGenTab
    vdir = tmp_path / "vid_out"
    vdir.mkdir()
    export_service.set_export_dir(export_service.CATEGORY_VIDEOS, vdir)
    vid_tab = VideoGenTab(eng, {"models": [], "text_encoders": [], "vaes": []})
    vid_tab._active_run_id = "run123"
    vid_tab._active_seeds = [9001]
    vid_tab.edit_prompt.setText("Ocean waves at sunset")

    exported_vid: list[tuple[str, int, str, int]] = []
    vid_tab.export_video_requested.connect(lambda r, ti, p, fps: exported_vid.append((r, ti, p, fps)))

    vid_defaults: list[str] = []

    def _vid_dlg(_p, _t, default_path, _f):
        vid_defaults.append(default_path)
        return str(vdir / "clip.mp4"), "MP4 (*.mp4)"

    with patch.object(QFileDialog, "getSaveFileName", side_effect=_vid_dlg):
        vid_tab._export_video("mp4")

    assert Path(vid_defaults[0]).parent == vdir
    assert "ocean_waves_at_sunset" in Path(vid_defaults[0]).name
    assert "seed9001" in Path(vid_defaults[0]).name
    assert re.search(r"_\d{8}_\d{6}\.mp4$", vid_defaults[0])
    assert len(exported_vid) == 1

    # SculptTab
    eng.pipe = object()
    eng.sculptor.head_scales = {(0, 0): 0.5}
    ldir = tmp_path / "lora_out"
    ldir.mkdir()
    export_service.set_export_dir(export_service.CATEGORY_LORAS, ldir)
    sculpt_tab = SculptTab(eng)
    saved_loras: list[str] = []
    sculpt_tab.save_lora_requested.connect(lambda p: saved_loras.append(p))

    lora_defaults: list[str] = []

    def _lora_dlg(_p, _t, default_path, _f):
        lora_defaults.append(default_path)
        return str(ldir / "neg.safetensors"), "SafeTensors (*.safetensors)"

    with patch.object(QFileDialog, "getSaveFileName", side_effect=_lora_dlg):
        sculpt_tab._on_save_clicked()

    assert Path(lora_defaults[0]).parent == ldir
    assert "sdxl-turbo-fp16" in Path(lora_defaults[0]).name
    assert re.search(r"_\d{8}_\d{6}\.safetensors$", lora_defaults[0])
    assert saved_loras == [str(ldir / "neg.safetensors")]


def test_sculpt_tab_export_filename_uses_rule_erase_and_label_fallback(
    qapp: QApplication, tmp_path: Path, isolated_settings: QSettings
) -> None:
    from tabs.sculpt_tab import SculptTab
    from xray import SuppressionRule

    ldir = tmp_path / "lora_rules"
    ldir.mkdir()
    export_service.set_export_dir(export_service.CATEGORY_LORAS, ldir)

    eng = _make_mock_engine(pipe=object())
    eng.sculptor.lora_weights = {}
    eng.sculptor.rules = [SuppressionRule(erase="watermark", label="watermark")]
    sculpt_tab = SculptTab(eng)

    captured_defaults: list[str] = []

    def _capture_save(_p, _t, default_path, _f):
        captured_defaults.append(default_path)
        return str(ldir / "out.safetensors"), "SafeTensors (*.safetensors)"

    with patch.object(QFileDialog, "getSaveFileName", side_effect=_capture_save):
        sculpt_tab._on_save_clicked()

    assert Path(captured_defaults[0]).parent == ldir
    assert "watermark" in Path(captured_defaults[0]).name

    # Carved-axis rule has empty erase and falls back to label
    eng.sculptor.rules = [
        SuppressionRule(erase="", axis_vector=[1.0, 0.0], label="Axis B1"),
    ]
    with patch.object(QFileDialog, "getSaveFileName", side_effect=_capture_save):
        sculpt_tab._on_save_clicked()

    assert Path(captured_defaults[1]).parent == ldir
    assert "axis_b1" in Path(captured_defaults[1]).name


def test_sculpt_tab_load_dialog_uses_and_updates_remembered_lora_dir(
    qapp: QApplication, tmp_path: Path, isolated_settings: QSettings
) -> None:
    from tabs.sculpt_tab import SculptTab
    from xray import SuppressionRule

    ldir1 = tmp_path / "loras_one"
    ldir2 = tmp_path / "loras_two"
    ldir1.mkdir()
    ldir2.mkdir()
    export_service.set_export_dir(export_service.CATEGORY_LORAS, ldir1)

    eng = _make_mock_engine(pipe=object())
    eng.sculptor.rules = [SuppressionRule(erase="watermark", label="watermark")]
    sculpt_tab = SculptTab(eng)

    loaded_paths: list[str] = []
    sculpt_tab.load_lora_requested.connect(loaded_paths.append)

    captured_start_dirs: list[str] = []
    chosen_file = ldir2 / "saved_neg.safetensors"

    def _fake_open(_p, _t, start_dir, _f):
        captured_start_dirs.append(start_dir)
        return str(chosen_file), "SafeTensors (*.safetensors)"

    with patch.object(QFileDialog, "getOpenFileName", side_effect=_fake_open):
        sculpt_tab._on_load_clicked()

    assert captured_start_dirs == [str(ldir1)]
    assert loaded_paths == [str(chosen_file)]
    assert export_service.get_export_dir(export_service.CATEGORY_LORAS) == ldir2

    # Subsequent export opens in the updated remembered directory
    captured_save_defaults: list[str] = []

    def _fake_save(_p, _t, default_path, _f):
        captured_save_defaults.append(default_path)
        return "", ""

    with patch.object(QFileDialog, "getSaveFileName", side_effect=_fake_save):
        sculpt_tab._on_save_clicked()

    assert Path(captured_save_defaults[0]).parent == ldir2


# ---------------------------------------------------------------------------
# 5. SystemGuardDialog copy feedback & ModelInsightsDrawer report actions
# ---------------------------------------------------------------------------


def test_system_guard_dialog_copy_json_feedback_and_reset(qapp: QApplication) -> None:
    from resource_guard import ResourceGuard
    from tabs.guard_dialog import SystemGuardDialog

    eng = _make_mock_engine()
    guard = ResourceGuard()
    dlg = SystemGuardDialog(eng, guard)

    assert dlg.btn_copy_json.text() == "Copy JSON"
    dlg.btn_copy_json.click()
    assert dlg.btn_copy_json.text() == "Copied"
    assert dlg._copy_reset_timer.isActive()
    assert dlg._copy_reset_timer.interval() == 1500
    assert "sdxl-turbo-fp16.safetensors" in QApplication.clipboard().text()

    # Simulate timer expiry
    dlg._copy_reset_timer.stop()
    dlg._copy_reset_timer.timeout.emit()
    assert dlg.btn_copy_json.text() == "Copy JSON"


def test_model_insights_drawer_copy_and_export_report(
    qapp: QApplication, tmp_path: Path, isolated_settings: QSettings
) -> None:
    from tabs.model_insights import ModelInsightsDrawer

    drawer = ModelInsightsDrawer()
    # Initially disabled when txt_report is empty
    assert not drawer.btn_copy_report.isEnabled()
    assert not drawer.btn_export_report.isEnabled()

    # Enabled after set_probe_report
    probe_report = types.SimpleNamespace(
        model_id="flux-dev.safetensors",
        forensics=None,
        top_positive=[],
        summary_text="Probe Summary: Cross-attention alignment strong.",
        recommended_negative="blurry",
        recommended_combo=["cinematic lighting"],
    )
    drawer.set_probe_report(probe_report)
    assert drawer.btn_copy_report.isEnabled()
    assert drawer.btn_export_report.isEnabled()

    # Copy Report gives 1500 ms Copied confirmation
    drawer.btn_copy_report.click()
    assert drawer.btn_copy_report.text() == "Copied"
    assert drawer._copy_reset_timer.isActive()
    assert drawer._copy_reset_timer.interval() == 1500
    assert "Probe Summary" in QApplication.clipboard().text()
    drawer._copy_reset_timer.stop()
    drawer._copy_reset_timer.timeout.emit()
    assert drawer.btn_copy_report.text() == "Copy Report"

    # Also works after set_forensics_report
    forensics = CheckpointForensics(
        path="/tmp/my_ckpt.safetensors",
        filename="my_ckpt.safetensors",
        size_gb=6.4,
        arch="sdxl",
        family="sdxl",
        sub_variant="base",
        prediction_type="epsilon",
        num_blocks=32,
        hidden_dim=1280,
    )
    drawer.set_forensics_report(forensics)
    assert drawer.btn_copy_report.isEnabled()
    assert drawer.btn_export_report.isEnabled()

    # Export Report writes .txt file and remembers directory
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir()
    rep_file = rep_dir / "forensics.txt"
    toasts: list[str] = []
    recoveries: list[RecoveryInfo] = []
    drawer.toast_requested.connect(lambda m: toasts.append(m))
    drawer.recovery_requested.connect(lambda info, _cb: recoveries.append(info))

    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(rep_file), "Text Report (*.txt)")):
        drawer.btn_export_report.click()
    _drain_ui_tasks(qapp)

    assert rep_file.is_file()
    assert "my_ckpt.safetensors" in rep_file.read_text(encoding="utf-8")
    assert export_service.get_export_dir(export_service.CATEGORY_REPORTS) == rep_dir
    assert any("Saved report" in t for t in toasts)
    assert not recoveries

    # Export Report error routes through recovery_requested
    bad_path = tmp_path / "missing_dir" / "fail.txt"
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(bad_path), "Text Report (*.txt)")):
        drawer._on_export_report()
    _drain_ui_tasks(qapp)
    assert len(recoveries) == 1


# ---------------------------------------------------------------------------
# 6. Video frame PNG export, Image tab deactivation, and 1-panel comic layout
# ---------------------------------------------------------------------------


def test_video_tab_save_frame_png_metadata_and_remembered_dir(
    qapp: QApplication, tmp_path: Path, isolated_settings: QSettings
) -> None:
    from tabs.video_tab import VideoGenTab

    eng = _make_mock_engine()
    start_dir = tmp_path / "vid_start"
    new_dir = tmp_path / "vid_saved"
    start_dir.mkdir()
    new_dir.mkdir()
    export_service.set_export_dir(export_service.CATEGORY_VIDEOS, start_dir)

    tab = VideoGenTab(eng, {"models": [], "text_encoders": [], "vaes": []})
    tab.edit_prompt.setText("Golden desert dunes at dusk")
    tab.edit_neg.setText("flicker, blur")
    tab.spin_steps.setValue(18)
    tab.spin_cfg.setValue(4.5)
    tab.spin_frames.setValue(16)
    tab.spin_fps.setValue(12)
    tab._active_seeds = [9001]
    tab._history = [
        {
            "pil_videos": [
                [
                    Image.new("RGB", (40, 24), (10, 20, 30)),
                    Image.new("RGB", (40, 24), (40, 50, 60)),
                ]
            ]
        }
    ]
    tab._step_idx = 0
    tab._vid_frame_idx = 1

    target = new_dir / "saved_frame.png"
    captured_defaults: list[str] = []

    def _fake_save(_p, _t, default_path, _f):
        captured_defaults.append(default_path)
        return str(target), "PNG Image (*.png)"

    with patch.object(QFileDialog, "getSaveFileName", side_effect=_fake_save):
        tab.save_frame_png()
    _drain_ui_tasks(qapp)

    assert target.is_file()
    assert Path(captured_defaults[0]).parent == start_dir
    assert "golden_desert_dunes_at_dusk" in Path(captured_defaults[0]).name
    assert "frame2" in Path(captured_defaults[0]).name
    assert "seed9001" in Path(captured_defaults[0]).name
    assert re.search(r"_\d{8}_\d{6}\.png$", captured_defaults[0])
    assert export_service.get_export_dir(export_service.CATEGORY_VIDEOS) == new_dir

    with Image.open(target) as loaded:
        assert "parameters" in loaded.info
        parsed = json.loads(loaded.info["magic_mirror_metadata"])
        assert parsed["prompt"] == "Golden desert dunes at dusk"
        assert parsed["negative_prompt"] == "flicker, blur"
        assert parsed["seed"] == 9001
        assert parsed["steps"] == 18
        assert parsed["guidance_scale"] == 4.5
        assert parsed["width"] == 40 and parsed["height"] == 24
        assert parsed["model_id"] == "sdxl-turbo-fp16.safetensors"
        assert parsed["frame_index"] == 2
        assert parsed["num_frames"] == 16
        assert parsed["fps"] == 12

    # Edge case: empty _active_seeds and negative spin_seed omits seed
    tab._active_seeds = []
    tab.spin_seed.setValue(-1)
    no_seed_target = new_dir / "no_seed_frame.png"

    def _fake_save_no_seed(_p, _t, default_path, _f):
        captured_defaults.append(default_path)
        return str(no_seed_target), "PNG Image (*.png)"

    with patch.object(QFileDialog, "getSaveFileName", side_effect=_fake_save_no_seed):
        tab.save_frame_png()
    _drain_ui_tasks(qapp)

    assert no_seed_target.is_file()
    assert Path(captured_defaults[1]).parent == new_dir
    assert "seed" not in Path(captured_defaults[1]).name
    with Image.open(no_seed_target) as loaded_no_seed:
        parsed_no_seed = json.loads(loaded_no_seed.info["magic_mirror_metadata"])
        assert "seed" not in parsed_no_seed


def test_image_tab_on_deactivated_stops_timers_and_prevents_cross_tab_cancel(
    qapp: QApplication,
) -> None:
    from tabs.image_tab import ImageGenTab

    eng = _make_mock_engine()
    tab = ImageGenTab(eng, {"models": [], "text_encoders": [], "vaes": []})
    tab.edit_prompt.setText("Aurora over snowy mountains")
    tab.btn_live_mode.setChecked(True)
    tab._history = [
        {"pil_images": [Image.new("RGB", (16, 16), (1, 2, 3))]},
        {"pil_images": [Image.new("RGB", (16, 16), (4, 5, 6))]},
    ]
    tab._step_idx = 0

    cancels: list[bool] = []
    generates: list[dict[str, Any]] = []
    tab.cancel_requested.connect(lambda: cancels.append(True))
    tab.generate_requested.connect(generates.append)

    tab._live_timer.start()
    tab._replay_timer.start()
    tab.btn_replay.setText("⏸ Pause")
    tab._pending_live_regen = True
    tab._busy = True

    tab.on_deactivated()

    assert not tab._tab_active
    assert not tab._live_timer.isActive()
    assert not tab._replay_timer.isActive()
    assert tab.btn_replay.text() == "▶ Replay"
    assert not tab._pending_live_regen

    # Triggering live regen while deactivated and busy must not cancel another tab's job
    tab._trigger_live_regen()
    assert cancels == []
    assert not tab._pending_live_regen

    # Transitioning idle while deactivated must not start generation even if flag was set
    tab._pending_live_regen = True
    tab.on_busy_changed(False)
    assert generates == []

    # Triggering live regen while deactivated and idle must not start generation
    tab._trigger_live_regen()
    assert generates == []

    # Re-activating restores Live Mode behavior
    tab.on_activated()
    assert tab._tab_active
    tab._trigger_live_regen()
    assert len(generates) == 1


def test_comic_tab_single_panel_page_metadata_clamps_columns(
    qapp: QApplication, tmp_path: Path, isolated_settings: QSettings
) -> None:
    from tabs.comic_tab import ComicTab

    eng = _make_mock_engine()
    tab = ComicTab(eng, {"models": []})
    tab.edit_char.setText("Clockwork owl courier")
    tab._panel_edits[0].setText("landing on a lantern post")
    tab._last_seeds = [1234]
    tab._final_pils = [Image.new("RGB", (32, 32), (20, 30, 40))]

    page_out = tmp_path / "single_panel_page.png"
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(page_out), "PNG (*.png)")):
        tab._on_save_page()
    _drain_ui_tasks(qapp)

    assert page_out.is_file()
    with Image.open(page_out) as im:
        parsed = json.loads(im.info["magic_mirror_metadata"])
        assert parsed["panel_count"] == 1
        assert parsed["panel_layout"] == "1x1 (1 panels)"

    # Edge case: empty _final_pils still clamps panel_count >= 1
    tab._final_pils = []
    meta_empty = tab._build_comic_metadata(None, cols=2)
    assert meta_empty["panel_count"] >= 1

