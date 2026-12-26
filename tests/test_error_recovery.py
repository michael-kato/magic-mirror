"""Tests for inline recovery banner, action guards, and in-memory diagnostics."""
from __future__ import annotations

import importlib.util
import os
import stat
import sys
import time
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image


# Allow running tests in lightweight environments without torch/diffusers installed.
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

    if "diffusers" not in sys.modules and importlib.util.find_spec("diffusers") is None:
        sys.modules["diffusers"] = _AnyAttrModule("diffusers")

    if "transformers" not in sys.modules and importlib.util.find_spec("transformers") is None:
        sys.modules["transformers"] = _AnyAttrModule("transformers")

    if "safetensors" not in sys.modules and importlib.util.find_spec("safetensors") is None:
        st_mod = types.ModuleType("safetensors")
        st_torch = types.ModuleType("safetensors.torch")
        st_torch.load_file = lambda *_a, **_kw: {}
        st_torch.save_file = lambda *_a, **_kw: None
        st_mod.torch = st_torch
        sys.modules["safetensors"] = st_mod
        sys.modules["safetensors.torch"] = st_torch


_install_optional_ml_stubs()

from PySide6.QtCore import qCritical
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

import logging_utils
from error_recovery import RecoveryInfo, map_exception_to_recovery
from tabs.common import (
    MAGIC_MIRROR_STYLE,
    TILE_ACTIONS,
    TILE_ACTION_COMPARE,
    TILE_ACTION_COPY,
    TILE_ACTION_INPUT,
    TILE_ACTION_SAVE,
    TILE_ACTION_SEND_VIDEO,
    RecoveryBanner,
    get_shared_ui_task_runner,
    safe_open_image,
    safe_save_image,
)


def _drain_ui_tasks(app: QApplication, timeout_s: float = 5.0) -> None:
    from PySide6.QtCore import QEventLoop

    runner = get_shared_ui_task_runner()
    deadline = time.monotonic() + timeout_s
    while runner.active_count() > 0:
        if time.monotonic() >= deadline:
            raise AssertionError("Timed out waiting for async UI task")
        app.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents, 10)
    app.processEvents()


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


@pytest.fixture(autouse=True)
def clean_diagnostics() -> Any:
    logging_utils.clear_diagnostic_entries()
    logging_utils.register_ui_error_callback(None)
    yield
    logging_utils.register_ui_error_callback(None)
    logging_utils.clear_diagnostic_entries()


# ---------------------------------------------------------------------------
# 1. Error Mapper & Sanitization
# ---------------------------------------------------------------------------


def test_map_vram_oom() -> None:
    info = map_exception_to_recovery(
        RuntimeError("CUDA out of memory. Tried to allocate 2.50 GiB"),
        operation="generate",
    )
    assert info.category == "vram"
    assert "GPU memory" in info.title
    assert "768" in info.guidance or "resolution" in info.guidance.lower()
    assert info.retry_label == "Retry"


def test_map_missing_model() -> None:
    info = map_exception_to_recovery(RuntimeError("Load a model first."), operation="rebuild_lora")
    assert info.category == "model_missing"
    assert "model" in info.title.lower()
    assert "Image" in info.guidance or "Video" in info.guidance


def test_map_corrupt_image_and_permission_error() -> None:
    read_info = map_exception_to_recovery(
        OSError("cannot identify image file '/home/alice/secret/bad.png'"),
        operation="open_image",
    )
    assert read_info.category == "file_read"
    assert read_info.retry_label == "Choose Another Path"
    assert "/home/alice" not in read_info.details
    assert "~/secret/bad.png" in read_info.details

    perm_info = map_exception_to_recovery(
        PermissionError("[Errno 13] Permission denied: '/Users/bob/readonly/out.png'"),
        operation="save_image",
    )
    assert perm_info.category == "permission"
    assert perm_info.retry_label == "Choose Another Path"
    assert "/Users/bob" not in perm_info.details


def test_sanitize_strips_prompts_and_home_paths() -> None:
    home = str(Path.home())
    raw = f"Failed at {home}/models/foo.safetensors with prompt='my secret prompt text' negative_prompt=\"bad\""
    cleaned = logging_utils.sanitize_message(raw, extra_redactions=["my secret prompt text"])
    assert home not in cleaned
    assert "my secret prompt text" not in cleaned
    assert "<redacted>" in cleaned


# ---------------------------------------------------------------------------
# 2. In-Memory Ring Buffer & Hooks (Zero Disk Files)
# ---------------------------------------------------------------------------


def test_in_memory_ring_buffer_bounded_and_zero_disk_writes(tmp_path: Path) -> None:
    before_files = set(tmp_path.iterdir())
    for i in range(130):
        logging_utils.record_diagnostic("test", "ValueError", f"err {i} /home/user/file_{i}.png")
    entries = logging_utils.get_diagnostic_entries()
    assert len(entries) == logging_utils._MAX_DIAGNOSTIC_ENTRIES
    assert entries[-1]["message"].startswith("err 129 ~/file_129.png")
    assert set(tmp_path.iterdir()) == before_files


def test_excepthook_records_in_memory() -> None:
    received: list[tuple[str, str]] = []
    logging_utils.register_ui_error_callback(lambda cat, msg: received.append((cat, msg)))

    logging_utils._concise_excepthook(RuntimeError, RuntimeError("boom at /home/alice/x.png"), None)
    entries = logging_utils.get_diagnostic_entries()
    assert len(entries) == 1
    assert entries[0]["category"] == "RuntimeError"
    assert "/home/alice" not in entries[0]["message"]
    assert received == [("RuntimeError", "boom at ~/x.png")]


def test_qt_critical_handler_captures_in_memory_without_signal_reentrancy(qapp: QApplication) -> None:
    received: list[tuple[str, str]] = []
    logging_utils.register_ui_error_callback(lambda cat, msg: received.append((cat, msg)))
    logging_utils.install_qt_log_handler()

    qCritical("Critical Qt failure at /home/tester/img.png")
    qapp.processEvents()

    entries = logging_utils.get_diagnostic_entries()
    assert any(e["source"] == "qt" and e["level"] == "critical" for e in entries)
    assert all("/home/tester" not in e["message"] for e in entries)
    assert received == []


# ---------------------------------------------------------------------------
# 3. Guarded File Helpers & RecoveryBanner Widget
# ---------------------------------------------------------------------------


def test_safe_open_and_save_image(tmp_path: Path) -> None:
    # Corrupt image
    bad_file = tmp_path / "corrupt.png"
    bad_file.write_bytes(b"not a real png file")
    img, err = safe_open_image(bad_file)
    assert img is None
    assert err is not None
    assert err.category == "file_read"
    assert err.retry_label == "Choose Another Path"

    # Valid save & open
    good_file = tmp_path / "ok.png"
    sample = Image.new("RGB", (32, 32), (20, 40, 80))
    assert safe_save_image(sample, good_file) is None
    opened, err2 = safe_open_image(good_file)
    assert err2 is None
    assert opened is not None
    assert opened.size == (32, 32)

    # Unwritable directory (POSIX permission bits do not block writes on Windows NTFS)
    ro_dir = tmp_path / "readonly"
    ro_dir.mkdir()
    ro_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        err3 = safe_save_image(sample, ro_dir / "blocked.png")
        if sys.platform != "win32" and hasattr(os, "geteuid") and os.geteuid() != 0:
            assert err3 is not None
            assert err3.retry_label == "Choose Another Path"
    finally:
        ro_dir.chmod(stat.S_IRWXU)


def test_recovery_banner_compact_and_interactive(qapp: QApplication) -> None:
    banner = RecoveryBanner()
    banner.resize(1160, 44)
    banner.show()
    retried: list[bool] = []
    dismissed: list[bool] = []
    help_tabs: list[int] = []

    banner.dismissed.connect(lambda: dismissed.append(True))
    banner.help_clicked.connect(lambda t: help_tabs.append(t))

    info = map_exception_to_recovery(RuntimeError("CUDA out of memory"), operation="generate")
    banner.show_recovery(info, retry_cb=lambda: retried.append(True))
    qapp.processEvents()

    assert banner.isVisible()
    assert banner.height() <= 44
    assert banner.btn_retry.isVisible()
    assert banner.btn_copy.isVisible()
    assert banner.btn_help.isVisible()
    assert banner.btn_dismiss.isVisible()

    banner.btn_help.click()
    assert help_tabs == [info.help_tab]

    banner.btn_retry.click()
    assert retried == [True]
    assert not banner.isVisible()
    assert dismissed == [True]


# ---------------------------------------------------------------------------
# 4. Tab Action Guards: ComicTab, ImageGenTab, VideoGenTab, SculptTab
# ---------------------------------------------------------------------------


def _make_mock_engine(pipe: Any = None) -> MagicMock:
    eng = MagicMock()
    eng.pipe = pipe
    eng.model_id = "sdxl-turbo-fp16.safetensors" if pipe is not None else ""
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


def test_comic_tab_implements_all_five_picture_tile_actions(qapp: QApplication, tmp_path: Path) -> None:
    from tabs.comic_tab import ComicTab

    eng = _make_mock_engine()
    tab = ComicTab(eng, {"models": []})
    img = Image.new("RGB", (64, 64), (100, 150, 200))
    tab._final_pils = [img, img.copy()]

    toasts: list[str] = []
    sent_video: list[tuple[Any, str]] = []
    compared: list[str] = []
    tab.toast_requested.connect(lambda m: toasts.append(m))
    tab.send_frame_to_video_requested.connect(lambda im, lbl: sent_video.append((im, lbl)))
    tab.compare_panel_requested.connect(lambda p: compared.append(p))

    out_png = tmp_path / "panel1.png"
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(out_png), "PNG (*.png)")):
        tab._on_tile_context(0, TILE_ACTION_SAVE)
    _drain_ui_tasks(qapp)
    assert out_png.is_file()

    tab._on_tile_context(0, TILE_ACTION_COPY)
    assert not QApplication.clipboard().pixmap().isNull()

    tab._on_tile_context(0, TILE_ACTION_INPUT)
    assert tab._ref_pil is not None

    tab._on_tile_context(0, TILE_ACTION_SEND_VIDEO)
    assert len(sent_video) == 1
    assert sent_video[0][1] == "Comic Panel 1"

    tab._on_tile_context(0, TILE_ACTION_COMPARE)
    assert len(compared) == 1

    # All 5 canonical actions produced feedback
    assert len(toasts) == 5
    assert set(TILE_ACTIONS) == {"save", "copy", "input", "send_video", "compare"}


def test_tab_file_errors_emit_recovery_instead_of_silent_failure(qapp: QApplication, tmp_path: Path) -> None:
    from tabs.comic_tab import ComicTab
    from tabs.image_tab import ImageGenTab
    from tabs.video_tab import VideoGenTab

    eng = _make_mock_engine()
    bad_img = tmp_path / "bad.png"
    bad_img.write_bytes(b"corrupt")

    # ImageGenTab open & save errors
    img_tab = ImageGenTab(eng, {"models": [], "text_encoders": [], "vaes": []})
    img_errors: list[RecoveryInfo] = []
    img_tab.recovery_requested.connect(lambda info, _cb: img_errors.append(info))
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(bad_img), "")):
        img_tab._on_pick_input_image()
    _drain_ui_tasks(qapp)
    assert len(img_errors) == 1 and img_errors[0].category == "file_read"

    img_tab._history = [{"pil_images": [Image.new("RGB", (16, 16), (0, 0, 0))]}]
    img_tab._step_idx = 0
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(tmp_path / "no_dir" / "x.png"), "")):
        img_tab.save_png()
    _drain_ui_tasks(qapp)
    assert len(img_errors) == 2

    # VideoGenTab open error
    vid_tab = VideoGenTab(eng, {"models": [], "text_encoders": [], "vaes": []})
    vid_errors: list[RecoveryInfo] = []
    vid_tab.recovery_requested.connect(lambda info, _cb: vid_errors.append(info))
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(bad_img), "")):
        vid_tab._on_pick_start_frame()
    _drain_ui_tasks(qapp)
    assert len(vid_errors) == 1 and vid_errors[0].category == "file_read"

    # ComicTab open & save errors
    comic_tab = ComicTab(eng, {"models": []})
    comic_errors: list[RecoveryInfo] = []
    comic_tab.recovery_requested.connect(lambda info, _cb: comic_errors.append(info))
    with patch.object(QFileDialog, "getOpenFileName", return_value=(str(bad_img), "")):
        comic_tab._on_pick_ref()
    _drain_ui_tasks(qapp)
    assert len(comic_errors) == 1 and comic_errors[0].category == "file_read"

    comic_tab._final_pils = [Image.new("RGB", (16, 16), (0, 0, 0))]
    with patch.object(QFileDialog, "getSaveFileName", return_value=(str(tmp_path / "no_dir" / "page.png"), "")):
        comic_tab._on_save_page()
    _drain_ui_tasks(qapp)
    assert len(comic_errors) == 2


def test_sculpt_tab_requires_loaded_model(qapp: QApplication) -> None:
    from tabs.sculpt_tab import SculptTab

    eng = _make_mock_engine(pipe=None)
    tab = SculptTab(eng)
    recoveries: list[RecoveryInfo] = []
    rebuilds: list[bool] = []
    tab.recovery_requested.connect(lambda info, _cb: recoveries.append(info))
    tab.rebuild_requested.connect(lambda: rebuilds.append(True))

    tab.edit_erase.setText("watermark")
    tab.btn_add.click()
    tab.btn_rebuild.click()

    assert len(rebuilds) == 0
    assert len(recoveries) == 2
    assert all(r.category == "model_missing" for r in recoveries)
    assert "Load a model" in tab.btn_rebuild.toolTip()


# ---------------------------------------------------------------------------
# 5. MirrorWorker (All 12 Slots) & MagicMirrorWindow End-to-End Wiring
# ---------------------------------------------------------------------------


def test_all_12_mirror_worker_slots_emit_recovery_info(qapp: QApplication) -> None:
    import app_worker
    import magic_mirror

    eng = _make_mock_engine(pipe=object())
    eng.load_model.side_effect = RuntimeError("CUDA out of memory")
    eng.generate_stream.side_effect = RuntimeError("CUDA out of memory")
    eng.sculptor.rebuild_negative_lora.side_effect = RuntimeError("size mismatch")
    eng.sculptor.save_lora.side_effect = PermissionError("Permission denied")
    eng.sculptor.load_lora.side_effect = RuntimeError("invalid header safetensors")
    eng.export_video.side_effect = RuntimeError("ffmpeg failed")
    eng.generate_comic.side_effect = RuntimeError("CUDA out of memory")

    guard = MagicMock()
    worker = magic_mirror.MirrorWorker(eng, guard)
    emitted: list[RecoveryInfo] = []
    worker.error.connect(lambda info: emitted.append(info))

    worker.load_model("m.safetensors", "auto", None, None)
    worker.generate("image_gen", {"prompt": "test"})
    worker.compare_ab({"prompt": "test"})

    with patch.object(app_worker, "build_or_load_embedding_atlas", side_effect=RuntimeError("scan boom")):
        worker.scan_3d()

    worker.active_atlas = MagicMock()
    with patch.object(app_worker, "query_embedding_atlas", side_effect=RuntimeError("heat boom")):
        worker.search_heatmap("cat", "concept")

    with patch.object(worker.resolver, "resolve_items", side_effect=RuntimeError("snippet boom")):
        worker.resolve_snippets([{"key": "k"}], "fast")

    worker.rebuild_lora()
    worker.save_lora("/readonly/x.safetensors", "m")
    worker.load_lora("/missing/x.safetensors")
    worker.export_video("run1", 0, "/tmp/out.mp4", 16)

    worker.generate_comic({"panel_prompts": ["a"], "seeds": [1]})
    assert eng.generate_comic.call_count == 1
    assert eng.generate_comic.call_args.args == ({"panel_prompts": ["a"], "seeds": [1]},)

    with patch.object(app_worker, "scan_concept_xray", side_effect=RuntimeError("xray boom")):
        worker.scan_xray_2d("cat", "")

    with patch.object(app_worker, "decode_model_dictionary", side_effect=RuntimeError("dict boom")):
        worker.decode_dictionary("concept_atlas")

    with patch.object(app_worker, "probe_model_text_activations", side_effect=RuntimeError("probe boom")):
        worker.probe_activations()

    assert len(emitted) == 14
    assert all(isinstance(item, RecoveryInfo) for item in emitted)
    ops = [item.operation for item in emitted]
    assert ops == [
        "load_model",
        "generate",
        "compare_ab",
        "scan_3d",
        "search_heatmap",
        "resolve_snippets",
        "rebuild_lora",
        "save_lora",
        "load_lora",
        "export_video",
        "generate_comic",
        "scan_xray_2d",
        "decode_dictionary",
        "probe_activations",
    ]


def test_main_window_recovery_banner_retry_copy_and_no_modal(qapp: QApplication) -> None:
    import magic_mirror

    eng = _make_mock_engine(pipe=None)
    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
        patch.object(QMessageBox, "warning") as mock_warning,
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            win.show()
            qapp.processEvents()

            # 1) SculptTab rebuild with no model loaded shows inline banner, not silent return
            win._start_rebuild_lora()
            assert win.recovery_banner.isVisible()
            assert win.recovery_banner.current_info is not None
            assert win.recovery_banner.current_info.category == "model_missing"
            mock_warning.assert_not_called()

            # 2) Simulate image generation failure -> user adjusts prompt/settings -> clicks Retry
            dispatched: list[dict[str, Any]] = []
            win.sig_generate.disconnect()
            win.sig_generate.connect(lambda _tab, kw: dispatched.append(kw))
            def _allow_preflight(action: str, *, params: magic_mirror.PreflightParams | None = None) -> Any:
                assert isinstance(action, str)
                assert isinstance(params, magic_mirror.PreflightParams)
                return types.SimpleNamespace(allowed=True, reason="", suggestion="")

            win.guard.check_preflight = _allow_preflight

            win.image_tab.edit_prompt.setText("secret neon alley prompt")
            win.image_tab.spin_steps.setValue(24)
            win.image_tab.trigger_generate()
            assert not win.recovery_banner.isVisible()  # Auto-dismissed on new operation
            assert len(dispatched) == 1
            assert dispatched[0]["steps"] == 24

            # Simulate worker error + busy done
            win._on_error(map_exception_to_recovery(RuntimeError("CUDA out of memory"), operation="generate"))
            win._on_busy_done()
            assert win.recovery_banner.isVisible()
            assert "GPU memory" in win.recovery_banner.lbl_title.text()
            mock_warning.assert_not_called()

            # Copy Details strips user prompt
            win.recovery_banner.btn_copy.click()
            copied = QApplication.clipboard().text()
            assert "secret neon alley prompt" not in copied
            assert "GPU memory" in copied

            # User adjusts steps and clicks Retry -> re-dispatches with updated settings
            win.image_tab.spin_steps.setValue(12)
            win.recovery_banner.btn_retry.click()
            assert not win.recovery_banner.isVisible()
            assert len(dispatched) == 2
            assert dispatched[1]["steps"] == 12

            # 3) Stream error routes to inline banner
            win._on_stream_ev("image_gen", {"type": "error", "message": "CUDA out of memory"})
            assert win.recovery_banner.isVisible()
            mock_warning.assert_not_called()

            # 4) Unexpected UI exception records in memory and shows inline banner
            win.recovery_banner.dismiss()
            logging_utils._concise_excepthook(RuntimeError, RuntimeError("unexpected slot boom"), None)
            qapp.processEvents()
            assert win.recovery_banner.isVisible()
            assert any(e["category"] == "RuntimeError" for e in logging_utils.get_diagnostic_entries())
            mock_warning.assert_not_called()
        finally:
            win.close()


def test_main_window_recovery_banner_retry_preserves_allow_online(qapp: QApplication) -> None:
    import magic_mirror

    eng = _make_mock_engine(pipe=None)
    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            win.show()
            qapp.processEvents()

            loaded_calls: list[tuple[str, str, Any, Any, bool]] = []
            win.sig_load.disconnect()
            win.sig_load.connect(
                lambda mid, offload, te, vae, allow_online: loaded_calls.append(
                    (mid, offload, te, vae, bool(allow_online))
                )
            )
            win.guard.check_preflight = lambda *_a, **_kw: types.SimpleNamespace(allowed=True, reason="", suggestion="")

            # 1) Failed online HuggingFace preset load -> Retry preserves allow_online=True
            win._start_load_model("stabilityai/sdxl-turbo", "auto", None, None, allow_online=True)
            assert len(loaded_calls) == 1
            assert loaded_calls[0] == ("stabilityai/sdxl-turbo", "auto", None, None, True)

            win._on_error(map_exception_to_recovery(RuntimeError("Connection reset by peer"), operation="load_model"))
            win._on_busy_done()
            assert win.recovery_banner.isVisible()

            win.recovery_banner.btn_retry.click()
            assert len(loaded_calls) == 2
            assert loaded_calls[1] == ("stabilityai/sdxl-turbo", "auto", None, None, True)

            # Finish retry cycle before testing local offline load
            win._on_busy_done()

            # 2) Failed local offline model load -> Retry keeps allow_online=False
            win._start_load_model("/local/models/cosmos.safetensors", "auto", None, None, allow_online=False)
            assert len(loaded_calls) == 3
            assert loaded_calls[2] == ("/local/models/cosmos.safetensors", "auto", None, None, False)

            win._on_error(map_exception_to_recovery(RuntimeError("Failed to read checkpoint"), operation="load_model"))
            win._on_busy_done()
            assert win.recovery_banner.isVisible()

            win.recovery_banner.btn_retry.click()
            assert len(loaded_calls) == 4
            assert loaded_calls[3] == ("/local/models/cosmos.safetensors", "auto", None, None, False)
        finally:
            win.close()


def test_network_offline_guidance_reflects_cpu_hub_and_hosted() -> None:
    info = map_exception_to_recovery(
        RuntimeError("Cannot reach HuggingFace with local_files_only=True"),
        operation="load_model",
    )
    assert info.category == "network_offline"
    lower = info.guidance.lower()
    assert "offline-only" not in lower
    assert "local checkpoint" in lower
    assert "built-in nanoflow cpu" in lower
    assert "model hub" in lower
    assert "get models" in lower
    assert "hosted cloud" in lower


def test_help_guide_html_refreshed_and_copy_cli_resets(qapp: QApplication) -> None:
    import help_guide

    personal_checkpoints = (
        "CyberAnima",
        "CakePop",
        "Anima-Gem",
        "Krea2_RealismYogi",
        "prefect_illustrious_v8.fp16",
    )
    for name in personal_checkpoints:
        assert name not in help_guide.MODEL_CHEAT_SHEET_HTML
        assert name not in help_guide.PROMPT_BLUEPRINTS_HTML

    assert "ComfyUI/models" not in help_guide.INSPECTION_TOOLS_HTML
    for html in (
        help_guide.INSPECTION_TOOLS_HTML,
        help_guide.MODEL_CHEAT_SHEET_HTML,
        help_guide.PROMPT_BLUEPRINTS_HTML,
    ):
        assert "Built-in NanoFlow CPU" in html
        assert "Hosted Cloud" in html
        assert "Model Hub" in html

    dlg = help_guide.HelpAboutDialog()
    try:
        assert dlg.btn_copy_cli.text() == "Copy model_forensics.py CLI Command"
        assert dlg._copy_cli_reset_timer.parent() is dlg

        dlg.btn_copy_cli.click()
        assert QApplication.clipboard().text() == help_guide.CLI_FORENSICS_CMD
        assert dlg.btn_copy_cli.text() == "✓ Copied CLI Command!"
        assert dlg._copy_cli_reset_timer.isActive()
        assert dlg._copy_cli_reset_timer.interval() == 2000

        # Simulate timer expiry -> restores default label
        dlg._copy_cli_reset_timer.stop()
        dlg._copy_cli_reset_timer.timeout.emit()
        assert dlg.btn_copy_cli.text() == "Copy model_forensics.py CLI Command"

        # Closing dialog cancels any pending label reset safely
        dlg.btn_copy_cli.click()
        assert dlg._copy_cli_reset_timer.isActive()
        dlg.accept()
        assert not dlg._copy_cli_reset_timer.isActive()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_tab_recovery_requested_routes_hosted_unsupported_and_preserves_override(
    qapp: QApplication,
) -> None:
    import magic_mirror
    from magic_mirror import WorkspaceTabId

    eng = _make_mock_engine(pipe=None)
    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            win.show()
            qapp.processEvents()

            hosted_info = map_exception_to_recovery(
                RuntimeError("This feature cannot run on a remote hosted model."),
                operation="scan_3d",
            )
            assert hosted_info.category == "hosted_unsupported"

            # 1) retry_cb=None defaults to switching to Image Generation
            win.switch_to_tab(WorkspaceTabId.VIDEO_GEN)
            assert win.tabs.currentWidget() is win.video_tab
            win._on_tab_recovery_requested(hosted_info, None)
            assert win.recovery_banner.isVisible()
            assert win.recovery_banner.btn_retry.text() == "Open Image Tab"
            win.recovery_banner.btn_retry.click()
            assert win.tabs.currentWidget() is win.image_tab

            # 2) Explicit callable retry_cb takes precedence over default routing
            override_calls: list[str] = []
            win.switch_to_tab(WorkspaceTabId.VIDEO_GEN)
            win._on_tab_recovery_requested(hosted_info, lambda: override_calls.append("custom"))
            win.recovery_banner.btn_retry.click()
            assert override_calls == ["custom"]
            assert win.tabs.currentWidget() is win.video_tab
        finally:
            win.close()

