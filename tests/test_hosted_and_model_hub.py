"""Unit and headless Qt regression tests for free hosted models, local Diffusers discovery, and Model Hub."""
from __future__ import annotations

import io
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

import engine
import hosted_backend
import magic_mirror
import model_hub
from engine import DiffusionEngine, GenerateRequest
from error_recovery import map_exception_to_recovery
from native_runtime import backend as native_backend
from tabs.common import MAGIC_MIRROR_STYLE
from tabs.model_hub_dialog import ModelHubDialog


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(MAGIC_MIRROR_STYLE)
    return app


def _png_bytes(color: tuple[int, int, int] = (40, 120, 200), size: tuple[int, int] = (64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        content: bytes = b"",
        json_data: Any = None,
        headers: dict[str, str] | None = None,
        url: str = "https://example.com/file.safetensors",
    ) -> None:
        self.status_code = status_code
        self.content = content
        self._json = json_data
        self.headers = headers or {}
        self.url = url
        self.text = content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        if self._json is not None:
            return self._json
        return json.loads(self.content.decode("utf-8"))

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int = 8192):
        for i in range(0, len(self.content), chunk_size):
            yield self.content[i : i + chunk_size]

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


# ---------------------------------------------------------------------------
# 1. Free Hosted Backend & DiffusionEngine Integration
# ---------------------------------------------------------------------------


def test_hosted_model_requires_allow_online_and_uses_zero_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    with pytest.raises(ValueError, match="External/remote model loading is disabled"):
        eng.load_model("hosted:pollinations:flux", allow_online=False)

    st = eng.load_model("hosted:pollinations:flux", allow_online=True)
    assert st["model_id"] == "hosted:pollinations:flux"
    assert st["family"] == "hosted"
    assert st["active_offload"] == "hosted"
    assert st["capabilities"]["is_hosted"] is True
    assert st["capabilities"]["provider"] == "pollinations"
    assert isinstance(eng.pipe, hosted_backend.HostedPipelineFacade)


def test_pollinations_hosted_stream_single_and_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    seen_urls: list[str] = []

    def fake_get(url: str, **_kwargs: Any) -> _FakeResponse:
        seen_urls.append(url)
        return _FakeResponse(status_code=200, content=_png_bytes((10, 180, 150), (64, 64)))

    monkeypatch.setattr(hosted_backend.requests, "get", fake_get)

    events: list[dict[str, Any]] = []
    req = GenerateRequest(
        run_id="hosted-grid",
        prompt="bioluminescent jellyfish",
        grid=2,
        width=512,
        height=512,
        seed=42,
        model_id="hosted:pollinations:flux",
    )
    eng.generate_stream(req, events.append)

    assert len(seen_urls) == 4
    assert all("image.pollinations.ai/prompt/" in u and "model=flux" in u and "nologo=true" in u for u in seen_urls)
    assert any(e.get("type") == "run_start" and e.get("grid") == 2 for e in events)
    final_steps = [e for e in events if e.get("type") == "step" and e.get("stage") == "final"]
    assert len(final_steps) == 1
    assert len(final_steps[0]["pil_images"]) == 4
    assert all(isinstance(im, Image.Image) for im in final_steps[0]["pil_images"])
    assert any(e.get("type") == "run_complete" for e in events)
    assert eng.generating is False


def test_aihorde_hosted_stream_anonymous_key_and_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    posted_headers: list[dict[str, str]] = []
    posted_payloads: list[dict[str, Any]] = []
    check_calls = 0

    def fake_post(url: str, json: dict[str, Any], headers: dict[str, str], **_kwargs: Any) -> _FakeResponse:
        assert url.endswith("/generate/async")
        posted_headers.append(headers)
        posted_payloads.append(json)
        return _FakeResponse(status_code=202, json_data={"id": "job-123"})

    def fake_get(url: str, **_kwargs: Any) -> _FakeResponse:
        nonlocal check_calls
        if url.endswith("/generate/check/job-123"):
            check_calls += 1
            if check_calls == 1:
                return _FakeResponse(status_code=200, json_data={"done": False, "queue_position": 2, "wait_time": 8})
            return _FakeResponse(status_code=200, json_data={"done": True, "queue_position": 0, "wait_time": 0})
        if url.endswith("/generate/status/job-123"):
            return _FakeResponse(
                status_code=200,
                json_data={"done": True, "generations": [{"img": "https://cdn.aihorde.net/out.png"}]},
            )
        if url == "https://cdn.aihorde.net/out.png":
            return _FakeResponse(status_code=200, content=_png_bytes((200, 90, 40), (64, 64)))
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(hosted_backend.requests, "post", fake_post)
    monkeypatch.setattr(hosted_backend.requests, "get", fake_get)
    monkeypatch.setattr(hosted_backend.time, "sleep", lambda _s: None)

    events: list[dict[str, Any]] = []
    req = GenerateRequest(
        run_id="horde-1",
        prompt="neon rain alley",
        negative_prompt="blurry",
        grid=1,
        steps=20,
        guidance_scale=6.5,
        width=512,
        height=512,
        seed=7,
        model_id="hosted:aihorde:auto",
    )
    eng.generate_stream(req, events.append)

    assert posted_headers[0]["apikey"] == "0000000000"
    assert posted_payloads[0]["prompt"] == "neon rain alley ### blurry"
    assert check_calls == 2
    assert any(e.get("type") == "status" and "queue #2" in e.get("message", "") for e in events)
    assert any(e.get("type") == "run_complete" for e in events)


def test_pollinations_rate_limit_maps_to_hosted_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        hosted_backend.requests,
        "get",
        lambda *_a, **_kw: _FakeResponse(status_code=429, content=b"Too Many Requests"),
    )
    with pytest.raises(RuntimeError) as exc_info:
        hosted_backend._generate_pollinations_tile("cat", model="flux", width=512, height=512, seed=1)

    rec = map_exception_to_recovery(exc_info.value, operation="generate")
    assert rec.category == "hosted_unavailable"
    assert "Get Models" in rec.guidance


# ---------------------------------------------------------------------------
# 2. Model Hub URL Normalization, Anonymous Downloads & Diffusers Discovery
# ---------------------------------------------------------------------------


def test_normalize_download_targets() -> None:
    t1 = model_hub.normalize_download_target("stabilityai/sd-turbo")
    assert t1.kind == "hf_repo"
    assert t1.source == "stabilityai/sd-turbo"
    assert t1.suggested_name == "sd-turbo"
    assert t1.host == "Hugging Face"

    t2 = model_hub.normalize_download_target(
        "https://huggingface.co/stabilityai/sdxl-turbo/blob/main/sd_xl_turbo_1.0_fp16.safetensors"
    )
    assert t2.kind == "file_url"
    assert t2.source == "https://huggingface.co/stabilityai/sdxl-turbo/resolve/main/sd_xl_turbo_1.0_fp16.safetensors"
    assert t2.suggested_name == "sd_xl_turbo_1.0_fp16.safetensors"

    t3 = model_hub.normalize_download_target(
        "https://modelscope.ai/models/Wan-AI/Wan2.2",
        filename="wan2.2.safetensors",
    )
    assert t3.kind == "file_url"
    assert t3.source == "https://modelscope.cn/models/Wan-AI/Wan2.2/resolve/master/wan2.2.safetensors"
    assert t3.host == "ModelScope"

    t4 = model_hub.normalize_download_target("https://openmodeldb.info/models/4x-ultrasharp.pth")
    assert t4.kind == "file_url"
    assert t4.host == "OpenModelDB"
    assert t4.suggested_name == "4x-ultrasharp.pth"

    for bad in ("", "file:///etc/passwd", "ftp://example.com/a.safetensors", "not a url"):
        with pytest.raises(ValueError):
            model_hub.normalize_download_target(bad)


def test_download_file_url_atomic_and_cancel_cleanup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    payload = b"SAFE_TENSORS_PAYLOAD" * 64
    monkeypatch.setattr(
        model_hub.requests,
        "get",
        lambda *_a, **_kw: _FakeResponse(
            status_code=200,
            content=payload,
            headers={
                "Content-Length": str(len(payload)),
                "Content-Disposition": 'attachment; filename="../sneaky/demo.safetensors"',
            },
        ),
    )

    progress_events: list[tuple[int, int, str]] = []
    saved = model_hub.download_file_url(
        "https://civitai.com/api/download/models/12345",
        tmp_path,
        progress_cb=lambda d, t, m: progress_events.append((d, t, m)),
    )
    assert saved == tmp_path / "demo.safetensors"
    assert saved.read_bytes() == payload
    assert not (tmp_path / ".demo.safetensors.part").exists()
    assert progress_events[-1][0] == len(payload)

    # Cancel mid-stream removes partial file cleanly
    cancel_ev = threading.Event()
    cancel_ev.set()
    with pytest.raises(model_hub.DownloadCancelledError):
        model_hub.download_file_url(
            "https://civitai.com/api/download/models/12345",
            tmp_path,
            filename="aborted.safetensors",
            cancel_event=cancel_ev,
        )
    assert not (tmp_path / "aborted.safetensors").exists()
    assert not (tmp_path / ".aborted.safetensors.part").exists()

    # HTML webpage response is rejected instead of saving corrupt file
    monkeypatch.setattr(
        model_hub.requests,
        "get",
        lambda *_a, **_kw: _FakeResponse(
            status_code=200,
            content=b"<html>login</html>",
            headers={"Content-Type": "text/html; charset=utf-8"},
        ),
    )
    with pytest.raises(RuntimeError, match="webpage"):
        model_hub.download_file_url("https://example.com/page", tmp_path, filename="bad.safetensors")


def test_download_hf_repo_restores_offline_env_and_discoverable_offline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    observed_tokens: list[Any] = []
    observed_offline: list[str | None] = []

    class _FakeHfApi:
        def __init__(self, token: Any = None) -> None:
            observed_tokens.append(token)

        def model_info(self, repo_id: str, files_metadata: bool = True, token: Any = None) -> Any:
            observed_tokens.append(token)
            observed_offline.append(os.environ.get("HF_HUB_OFFLINE"))
            return SimpleNamespace(
                siblings=[
                    SimpleNamespace(rfilename="model_index.json", size=64),
                    SimpleNamespace(rfilename="unet/diffusion_pytorch_model.safetensors", size=32),
                    SimpleNamespace(rfilename="unet/diffusion_pytorch_model.fp16.safetensors", size=16),
                    SimpleNamespace(rfilename="unet/diffusion_pytorch_model.bin", size=32),
                ]
            )

    downloaded_files: list[str] = []

    def fake_get(url: str, **_kwargs: Any) -> _FakeResponse:
        downloaded_files.append(url)
        if url.endswith("model_index.json"):
            body = json.dumps({"_class_name": "StableDiffusionPipeline"}).encode("utf-8")
        else:
            body = b"weights"
        return _FakeResponse(status_code=200, content=body, headers={"Content-Length": str(len(body))})

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)
    monkeypatch.setattr(model_hub.requests, "get", fake_get)

    saved_dir = model_hub.download_hf_repo("stabilityai/sd-turbo", tmp_path)
    assert saved_dir == tmp_path / "sd-turbo"
    assert (saved_dir / "model_index.json").is_file()
    assert (saved_dir / "unet" / "diffusion_pytorch_model.safetensors").is_file()
    # Skipped redundant .fp16.safetensors and .bin duplicates
    assert not (saved_dir / "unet" / "diffusion_pytorch_model.fp16.safetensors").exists()
    assert not (saved_dir / "unet" / "diffusion_pytorch_model.bin").exists()
    assert observed_tokens == [False, False]
    assert observed_offline == ["0"]
    assert os.environ.get("HF_HUB_OFFLINE") == "1"

    # Now verify discover_local_models picks up the downloaded Diffusers directory offline!
    monkeypatch.setattr(native_backend, "LOCAL_MODEL_DIRS", [tmp_path])
    monkeypatch.setattr(native_backend, "LOCAL_TEXT_ENCODER_DIRS", [])
    monkeypatch.setattr(native_backend, "LOCAL_VAE_DIRS", [])
    assets = native_backend.discover_local_models()
    ids = [m["id"] for m in assets["models"]]
    assert str(saved_dir) in ids
    found = next(m for m in assets["models"] if m["id"] == str(saved_dir))
    assert found["local_kind"] == "diffusers_dir"
    assert found["modality"] == "image"
    assert "[Local Diffusers]" in found["name"]


# ---------------------------------------------------------------------------
# 3. Headless Qt UI Integration (No Local Models Banner, Local-First Priority, ModelHubDialog)
# ---------------------------------------------------------------------------


def test_image_tab_empty_local_fallback_and_local_first_priority(qapp: QApplication) -> None:
    eng = MagicMock()
    eng.list_local_assets.return_value = {"models": [], "text_encoders": [], "vaes": []}

    from tabs.image_tab import ImageGenTab

    tab = ImageGenTab(eng, {"models": [], "text_encoders": [], "vaes": []})
    try:
        tab.show()
        qapp.processEvents()
        # Before discovery completes, banner stays hidden
        assert tab.no_local_banner.isVisible() is False

        # Discovery completes with ZERO local models -> banner appears & Built-in NanoFlow CPU is default above Hosted!
        tab.set_local_assets({"models": [], "text_encoders": [], "vaes": []})
        qapp.processEvents()
        assert tab.no_local_banner.isVisible() is True
        assert tab.selected_model_id() == "builtin:nanoflow"
        assert tab.allow_online_download() is False
        # Free Hosted remains selectable right below Built-in NanoFlow
        assert tab.select_model_by_id("hosted:pollinations:flux") is True
        assert tab.allow_online_download() is True

        # Dismiss button hides banner
        tab.btn_banner_dismiss.click()
        qapp.processEvents()
        assert tab.no_local_banner.isVisible() is False

        # Fresh tab: when local models ARE discovered, local model takes priority over hosted
        tab2 = ImageGenTab(eng, {"models": [], "text_encoders": [], "vaes": []})
        try:
            tab2.show()
            tab2.set_local_assets(
                {
                    "models": [
                        {
                            "id": "/models/local_demo.safetensors",
                            "name": "[Native Cosmos] local_demo",
                            "family": "cosmos_image",
                            "modality": "image",
                        }
                    ],
                    "text_encoders": [],
                    "vaes": [],
                }
            )
            qapp.processEvents()
            assert tab2.no_local_banner.isVisible() is False
            assert tab2.selected_model_id() == "/models/local_demo.safetensors"
            assert tab2.allow_online_download() is False
            # Hosted models are still selectable in dropdown
            assert tab2.select_model_by_id("hosted:aihorde:auto") is True
            assert tab2.allow_online_download() is True
        finally:
            tab2.close()
    finally:
        tab.close()


def test_model_hub_dialog_tabs_filter_preview_and_hosted_shortcut(qapp: QApplication) -> None:
    dlg = ModelHubDialog()
    try:
        dlg.show()
        qapp.processEvents()
        assert dlg.tabs.count() == 3

        # Filter quick-download catalog to video only
        dlg._set_catalog_filter("video")
        qapp.processEvents()
        # URL tab live normalization preview
        dlg.edit_url_input.setText("https://huggingface.co/stabilityai/sdxl-turbo/blob/main/sd_xl_turbo_1.0_fp16.safetensors")
        qapp.processEvents()
        assert "Hugging Face" in dlg.lbl_url_preview.text()
        assert "sd_xl_turbo_1.0_fp16.safetensors" in dlg.lbl_url_preview.text()

        # Clicking Use Free Hosted Model emits signal with hosted model ID
        requested: list[str] = []
        dlg.use_hosted_requested.connect(requested.append)
        dlg.btn_try_hosted.click()
        qapp.processEvents()
        assert requested == ["hosted:pollinations:flux"]
    finally:
        dlg.close()


def test_window_hosted_skips_vram_preflight_and_blocks_weight_scan(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
        patch.object(eng, "list_local_assets", return_value={"models": [], "text_encoders": [], "vaes": []}),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            assert hasattr(win, "btn_get_models")
            # Fail preflight if called — hosted load/generate must bypass local VRAM preflight
            preflight_calls: list[str] = []
            win._preflight_or_notify = lambda action, **_kw: (preflight_calls.append(action), False)[1]  # type: ignore[method-assign]

            emitted_loads: list[tuple[Any, ...]] = []
            win.sig_load.disconnect()
            win.sig_load.connect(lambda *args: emitted_loads.append(args))

            win._start_load_model("hosted:pollinations:flux", "auto", None, None, False)
            assert preflight_calls == []
            assert win._pending_auto_scan is False
            assert len(emitted_loads) == 1
            assert emitted_loads[0][4] is True  # allow_online forced True for explicit hosted selection
            win._set_busy(False)

            # Worker raises friendly guidance if user attempts 3D weight scan on hosted model
            eng.load_model("hosted:pollinations:flux", allow_online=True)
            with pytest.raises(RuntimeError, match="Get Models"):
                win._worker._require_local_pipe("3D Model Viewer")
        finally:
            win.close()


def test_normalize_rejects_bare_modelscope_and_html_urls() -> None:
    # Bare ModelScope repository URLs without filename must raise a clear ValueError
    for url in (
        "https://modelscope.ai/models/owner/repo",
        "https://modelscope.cn/models/Wan-AI/Wan2.2",
        "https://modelscope.ai/models/owner/repo/files",
    ):
        with pytest.raises(ValueError, match=r"ModelScope.*(/resolve/|file path)"):
            model_hub.normalize_download_target(url)

    # Direct ModelScope /resolve/ link still works without filename
    resolved = model_hub.normalize_download_target(
        "https://modelscope.ai/models/owner/repo/resolve/master/weights/demo.safetensors"
    )
    assert resolved.kind == "file_url"
    assert resolved.host == "ModelScope"
    assert resolved.suggested_name == "demo.safetensors"

    # Generic HTML webpage URLs must be rejected
    for webpage_url in (
        "https://example.com/",
        "https://example.com/models/index.html",
        "https://example.com/models/page.htm",
        "https://example.com/models/dir/",
        "https://civitai.com/models/12345/my-checkpoint",
        "https://tensor.art/models/99999",
        "https://github.com/owner/repo",
        "https://github.com/owner/repo/blob/main/model.safetensors",
        "https://huggingface.co/models",
    ):
        with pytest.raises(ValueError):
            model_hub.normalize_download_target(webpage_url)

    # Legitimate direct download URLs remain accepted
    civitai_dl = model_hub.normalize_download_target("https://civitai.com/api/download/models/12345")
    assert civitai_dl.kind == "file_url"
    assert civitai_dl.host == "Civitai"

    gh_dl = model_hub.normalize_download_target(
        "https://github.com/owner/repo/releases/download/v1.0/demo.safetensors"
    )
    assert gh_dl.kind == "file_url"
    assert gh_dl.suggested_name == "demo.safetensors"


def test_model_hub_tab2_warns_and_blocks_bare_modelscope_url(qapp: QApplication) -> None:
    dlg = ModelHubDialog(initial_tab=ModelHubDialog.TAB_URL_DOWNLOAD)
    try:
        dlg.show()
        qapp.processEvents()

        dlg.edit_url_input.setText("https://modelscope.ai/models/owner/repo")
        dlg.edit_url_filename.setText("")
        qapp.processEvents()
        assert dlg.lbl_url_preview.text().startswith("⚠")
        assert "ModelScope" in dlg.lbl_url_preview.text()
        assert dlg.btn_url_download.isEnabled() is False

        # Filling in the optional filename resolves the warning and re-enables download
        dlg.edit_url_filename.setText("model.safetensors")
        qapp.processEvents()
        assert dlg.lbl_url_preview.text().startswith("✓")
        assert "ModelScope" in dlg.lbl_url_preview.text()
        assert dlg.btn_url_download.isEnabled() is True
    finally:
        dlg.close()


@pytest.mark.parametrize("close_mode", ["accept", "reject", "use_hosted", "close_event"])
def test_model_hub_dialog_close_detaches_slow_cancelling_thread(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    close_mode: str,
) -> None:
    import time
    from tabs import model_hub_dialog as mhd

    started = threading.Event()
    release = threading.Event()
    cancelled_seen = threading.Event()

    def slow_download(
        target: model_hub.DownloadTarget,
        dest_dir: Path,
        *,
        allow_patterns: list[str] | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Any = None,
    ) -> Path:
        started.set()
        if cancel_event is not None:
            # Wait until released (simulating slow remote I/O ignoring cancel briefly)
            release.wait(timeout=5.0)
            if cancel_event.is_set():
                cancelled_seen.set()
                raise model_hub.DownloadCancelledError("cancelled")
        return dest_dir / "done.safetensors"

    monkeypatch.setattr(mhd, "execute_download", slow_download)
    monkeypatch.setattr(native_backend, "_MODEL_ROOTS_PATH", tmp_path / "model_roots.json")
    monkeypatch.setattr(native_backend, "_BASE_ROOTS", list(native_backend._BASE_ROOTS))
    monkeypatch.setattr(native_backend, "LOCAL_MODEL_DIRS", list(native_backend.LOCAL_MODEL_DIRS))
    monkeypatch.setattr(native_backend, "LOCAL_TEXT_ENCODER_DIRS", list(native_backend.LOCAL_TEXT_ENCODER_DIRS))
    monkeypatch.setattr(native_backend, "LOCAL_VAE_DIRS", list(native_backend.LOCAL_VAE_DIRS))

    dlg = ModelHubDialog()
    dlg._dest_root = tmp_path / "models"
    dlg.show()
    qapp.processEvents()

    target = model_hub.DownloadTarget(
        kind="file_url",
        source="https://example.com/demo.safetensors",
        suggested_name="demo.safetensors",
        host="Direct URL",
    )
    dlg._launch_download(target, tmp_path / "models")
    assert started.wait(timeout=2.0)
    worker_thread = dlg._dl_thread
    assert worker_thread is not None
    assert worker_thread.isRunning()

    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *_a, **_kw: QMessageBox.StandardButton.Yes))

    t0 = time.monotonic()
    if close_mode == "accept":
        dlg.btn_close.click()
    elif close_mode == "reject":
        dlg.reject()
    elif close_mode == "use_hosted":
        dlg.btn_try_hosted.click()
    else:
        dlg.close()
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    qapp.processEvents()

    # Must not hang long beyond the 500 ms bounded wait and must detach running thread
    assert elapsed_ms < 1200.0
    assert dlg._dl_thread is None
    assert worker_thread.parent() is None
    assert worker_thread in mhd._DETACHED_DOWNLOAD_THREADS

    # Deleting the dialog while the detached thread is still running must not abort Qt
    dlg.deleteLater()
    qapp.processEvents()

    # Release the slow thread and verify clean exit + cleanup from detached set
    release.set()
    assert worker_thread.wait(2000)
    assert cancelled_seen.is_set()
    qapp.processEvents()
    assert worker_thread not in mhd._DETACHED_DOWNLOAD_THREADS


def test_custom_model_root_registration_persistence_labels_and_discovery(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from PySide6.QtWidgets import QFileDialog

    roots_json = tmp_path / "model_roots.json"
    custom_root = tmp_path / "external_drive_models"
    custom_root.mkdir(parents=True)

    # Isolate global lists while preserving in-place mutation verification
    base_roots = [native_backend._USER_MODELS_ROOT, native_backend._APP_DIR / "models"]
    model_dirs = list(base_roots)
    te_dirs: list[Path] = []
    vae_dirs: list[Path] = []
    monkeypatch.setattr(native_backend, "_MODEL_ROOTS_PATH", roots_json)
    monkeypatch.setattr(native_backend, "_BASE_ROOTS", base_roots)
    monkeypatch.setattr(native_backend, "LOCAL_MODEL_DIRS", model_dirs)
    monkeypatch.setattr(native_backend, "LOCAL_TEXT_ENCODER_DIRS", te_dirs)
    monkeypatch.setattr(native_backend, "LOCAL_VAE_DIRS", vae_dirs)
    monkeypatch.setattr(native_backend, "_ARCH_CACHE_PATH", tmp_path / "arch_cache.json")
    native_backend._reset_arch_cache_memory()

    dlg = ModelHubDialog()
    try:
        dlg.show()
        qapp.processEvents()
        assert dlg.combo_url_subdir.itemText(0).startswith("~/models")

        monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *_a, **_kw: str(custom_root)))
        dlg._on_pick_dest_dir()
        qapp.processEvents()

        # Tab 2 labels, header subtitle, and Sites tab note updated dynamically to custom_root
        assert str(custom_root) in dlg.combo_url_subdir.itemText(0)
        assert f"{custom_root}/checkpoints" in dlg.combo_url_subdir.itemText(1)
        assert "~/models" not in dlg.combo_url_subdir.itemText(0)
        assert str(custom_root) in dlg.lbl_header_sub.text()
        assert "~/models" not in dlg.lbl_header_sub.text()
        assert str(custom_root) in dlg.lbl_sites_note.text()
        assert "~/models" not in dlg.lbl_sites_note.text()

        # In-place list updates preserved list identity
        assert native_backend.LOCAL_MODEL_DIRS is model_dirs
        assert native_backend.LOCAL_TEXT_ENCODER_DIRS is te_dirs
        assert native_backend.LOCAL_VAE_DIRS is vae_dirs
        assert custom_root.resolve() in [p.resolve() for p in model_dirs]
        assert (custom_root / "checkpoints").resolve() in [p.resolve() for p in model_dirs]
        assert (custom_root / "text_encoders").resolve() in [p.resolve() for p in te_dirs]
        assert (custom_root / "vae").resolve() in [p.resolve() for p in vae_dirs]

        # Persisted to model_roots.json and deduplicated on repeat registration
        native_backend.register_model_root(custom_root)
        saved_roots = json.loads(roots_json.read_text(encoding="utf-8"))
        assert saved_roots == [str(custom_root.resolve())]
        assert custom_root.resolve() in [p.resolve() for p in native_backend._extra_model_roots()]

        # Create a Diffusers model + flat TE/VAE inside custom_root and verify discovery
        diff_dir = custom_root / "sd-turbo-custom"
        diff_dir.mkdir()
        (diff_dir / "model_index.json").write_text(
            json.dumps({"_class_name": "StableDiffusionPipeline"}),
            encoding="utf-8",
        )
        (custom_root / "umt5_xxl_fp8_e4m3fn_scaled.safetensors").write_bytes(b"te")
        (custom_root / "wan2.2_vae.safetensors").write_bytes(b"vae")

        assets = native_backend.discover_local_models()
        model_ids = [m["id"] for m in assets["models"]]
        assert str(diff_dir.resolve()) in [str(Path(mid).resolve()) for mid in model_ids]
        # Flat TE and VAE in custom_root must be classified as TE/VAE, not models
        assert "umt5_xxl_fp8_e4m3fn_scaled.safetensors" in [te["name"] for te in assets["text_encoders"]]
        assert "wan2.2_vae.safetensors" in [v["name"] for v in assets["vaes"]]
        assert not any("umt5" in mid.lower() or "vae" in mid.lower() for mid in model_ids)
    finally:
        dlg.close()


def test_on_local_assets_ready_selects_video_and_comic_tabs_and_shows_toast(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
        patch.object(eng, "list_local_assets", return_value={"models": [], "text_encoders": [], "vaes": []}),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            toasts: list[str] = []
            win._show_toast = lambda msg, *_a, **_kw: toasts.append(msg)  # type: ignore[method-assign]

            vid_id = "/custom/Wan2.2-TI2V-5B-Diffusers"
            img_id = "/custom/sd-turbo"
            assets = {
                "models": [
                    {
                        "id": vid_id,
                        "name": "[Local Diffusers] Wan2.2-TI2V-5B-Diffusers",
                        "family": "wan22_video",
                        "modality": "video",
                        "input_kind": "video",
                    },
                    {
                        "id": img_id,
                        "name": "[Local Diffusers] sd-turbo",
                        "family": "sd",
                        "modality": "image",
                        "input_kind": "text",
                    },
                ],
                "text_encoders": [],
                "vaes": [],
            }

            # 1) Newly downloaded video model selects video_tab and shows Model ready toast
            win._pending_select_model_path = vid_id
            win._on_local_assets_ready(assets)
            assert win.video_tab.selected_model_id() == vid_id
            assert toasts == ["Model ready: Wan2.2-TI2V-5B-Diffusers"]

            # 2) Newly downloaded image model selects both image_tab and comic_tab and shows toast
            toasts.clear()
            win._pending_select_model_path = img_id
            win._on_local_assets_ready(assets)
            assert win.image_tab.selected_model_id() == img_id
            assert win.comic_tab.selected_model_id() == img_id
            assert toasts == ["Model ready: sd-turbo"]
        finally:
            win.close()


def test_worker_local_only_slots_and_compare_reject_hosted_facade(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    monkeypatch.setattr(
        hosted_backend.requests,
        "get",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Unexpected remote GET")),
    )
    monkeypatch.setattr(
        hosted_backend.requests,
        "post",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Unexpected remote POST")),
    )

    eng = DiffusionEngine()
    eng.load_model("hosted:pollinations:flux", allow_online=True)
    worker = magic_mirror.MirrorWorker(eng, MagicMock())
    emitted: list[Any] = []
    worker.error.connect(emitted.append)

    worker.resolve_snippets([{"key": "k", "prompt": "cat"}], "fast")
    worker.load_lora("/tmp/fake.safetensors")
    worker.generate_comic({"panel_prompts": ["p1"], "seeds": [1]})
    worker.scan_xray_2d("cat", "")
    worker.decode_dictionary("concept_atlas")
    worker.scan_3d()
    worker.compare_ab({"prompt": "neon owl", "width": 512, "height": 512})

    assert len(emitted) == 7
    assert [r.operation for r in emitted] == [
        "resolve_snippets",
        "load_lora",
        "generate_comic",
        "scan_xray_2d",
        "decode_dictionary",
        "scan_3d",
        "compare_ab",
    ]
    for rec in emitted:
        assert rec.category == "hosted_unsupported"
        assert "Get Models" in rec.guidance


def test_hosted_video_generation_and_compare_rejected_cleanly(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    monkeypatch.setattr(
        hosted_backend.requests,
        "get",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Unexpected remote GET")),
    )

    eng = DiffusionEngine()
    eng.load_model("hosted:pollinations:flux", allow_online=True)

    # 1) Engine rejects video generation when HostedPipelineFacade is active
    events: list[dict[str, Any]] = []
    eng.generate_stream(
        GenerateRequest(
            run_id="vid-hosted",
            prompt="ocean waves",
            num_frames=17,
            fps=16,
            is_video=True,
            width=128,
            height=192,
        ),
        events.append,
    )
    assert not any(ev.get("type") == "run_start" for ev in events)
    err_evs = [ev for ev in events if ev.get("type") == "error"]
    assert len(err_evs) == 1
    assert "local video model" in err_evs[0]["message"].lower()
    assert eng.generating is False

    # 2) Window rejects hosted video generation and hosted A/B compare without local preflight
    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
        patch.object(eng, "list_local_assets", return_value={"models": [], "text_encoders": [], "vaes": []}),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            preflight_calls: list[str] = []
            win._preflight_or_notify = lambda action, **_kw: (preflight_calls.append(action), False)[1]  # type: ignore[method-assign]

            gen_dispatched: list[tuple[Any, ...]] = []
            win.sig_generate.disconnect()
            win.sig_generate.connect(lambda *a: gen_dispatched.append(a))

            cmp_dispatched: list[Any] = []
            win.sig_compare.disconnect()
            win.sig_compare.connect(cmp_dispatched.append)

            win._start_generate("video_gen", {"prompt": "ocean waves", "model_id": "", "num_frames": 17})
            assert gen_dispatched == []
            assert preflight_calls == []
            assert not win.recovery_banner.isHidden()
            assert win.recovery_banner.current_info is not None
            assert win.recovery_banner.current_info.category == "hosted_unsupported"

            win._dismiss_recovery_banner()
            win._start_compare({"prompt": "neon owl", "model_id": "hosted:pollinations:flux", "width": 512, "height": 512})
            assert cmp_dispatched == []
            assert preflight_calls == []
            assert not win.recovery_banner.isHidden()
            assert win.recovery_banner.current_info is not None
            assert win.recovery_banner.current_info.category == "hosted_unsupported"
        finally:
            win.close()


def test_device_switch_keeps_active_hosted_model_loaded(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_detect(requested: str | None = None):
        if requested == "cpu":
            return ("cpu", engine.torch.float32, False, "CPU")
        return ("cuda", engine.torch.bfloat16, True, "Mock Radeon GPU")

    monkeypatch.setattr(engine, "_detect_device", fake_detect)
    eng = DiffusionEngine()
    st_load = eng.load_model("hosted:pollinations:flux", allow_online=True)
    hosted_pipe = eng.pipe
    assert isinstance(hosted_pipe, hosted_backend.HostedPipelineFacade)
    assert st_load["device"] == "cuda"

    # Engine-level switch GPU -> CPU keeps HostedPipelineFacade loaded
    st_cpu = eng.set_device("cpu")
    assert st_cpu["device"] == "cpu"
    assert eng.pipe is hosted_pipe
    assert eng.model_id == "hosted:pollinations:flux"
    assert st_cpu["active_offload"] == "hosted"
    assert st_cpu["capabilities"]["is_hosted"] is True

    # Engine-level switch CPU -> GPU keeps HostedPipelineFacade loaded
    st_gpu = eng.set_device("auto")
    assert st_gpu["device"] == "cuda"
    assert eng.pipe is hosted_pipe
    assert eng.model_id == "hosted:pollinations:flux"

    # Window-level device selector toggle keeps hosted model loaded & label intact
    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
        patch.object(eng, "list_local_assets", return_value={"models": [], "text_encoders": [], "vaes": []}),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            win._on_model_loaded(st_gpu)
            assert "Pollinations Flux" in win.lbl_active_model.text()

            cpu_idx = win.combo_device.findData("cpu")
            assert cpu_idx >= 0
            win.combo_device.setCurrentIndex(cpu_idx)
            qapp.processEvents()

            assert eng.device == "cpu"
            assert eng.pipe is hosted_pipe
            assert "Pollinations Flux" in win.lbl_active_model.text()
        finally:
            win.close()


def test_all_tabs_gate_hosted_capabilities_and_reset_cpu_resolution_defaults(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    with (
        patch.object(magic_mirror, "DiffusionEngine", return_value=eng),
        patch.object(magic_mirror, "apply_safe_vram_ceiling"),
        patch.object(magic_mirror.ResourceGuard, "start_polling"),
        patch.object(magic_mirror.ResourceGuard, "stop_polling"),
        patch.object(eng, "list_local_assets", return_value={"models": [], "text_encoders": [], "vaes": []}),
    ):
        win = magic_mirror.MagicMirrorWindow()
        try:
            # 1) Simulate local CPU model loaded -> sets 128x128 default
            local_cpu_status = {
                "device": "cpu",
                "model_id": "/models/local_sd.safetensors",
                "family": "sd15",
                "cpu_decode_default": True,
                "capabilities": {
                    "is_hosted": False,
                    "supports_mask": True,
                    "supports_image": True,
                    "supports_strength": True,
                    "supports_sculpt": True,
                },
            }
            eng.pipe = SimpleNamespace(is_hosted=False)
            win._on_model_loaded(local_cpu_status)
            win._set_busy(False)
            assert win.image_tab.combo_res.currentData() == (128, 128)
            assert win.image_tab.lbl_size_val.text() == "Size: 128"

            # 2) Switch to Hosted Pollinations Flux (default_size=768, no saved override)
            hosted_st = eng.load_model("hosted:pollinations:flux", allow_online=True)
            win._on_model_loaded(hosted_st)
            win._set_busy(False)

            # Resolution resets from 128x128 back to hosted preset default (768x768)
            assert win.image_tab.combo_res.currentData() == (768, 768)
            assert win.image_tab.lbl_size_val.text() == "Size: 768"

            # ImageTab disables img2img, strength, mask, and A/B Compare
            for ctrl in (
                win.image_tab.btn_pick_img,
                win.image_tab.slider_strength,
                win.image_tab.btn_compare,
                win.image_tab.btn_inpaint_mask,
            ):
                assert ctrl.isEnabled() is False
                assert "Get Models" in ctrl.toolTip()

            # VideoGenTab and ComicTab disable generation when no local model is selected
            assert win.video_tab.btn_gen.isEnabled() is False
            assert "Get Models" in win.video_tab.btn_gen.toolTip()
            assert win.comic_tab.btn_gen.isEnabled() is False
            assert "Get Models" in win.comic_tab.btn_gen.toolTip()

            # ModelViewerTab disables local inspection controls
            for ctrl in (
                win.viewer_tab.btn_scan,
                win.viewer_tab.btn_demo_scan,
                win.viewer_tab.btn_search,
                win.viewer_tab.btn_xray_scan,
                win.viewer_tab.btn_dict_decode,
                win.viewer_tab.btn_probe,
                win.viewer_tab.chk_auto_resolve,
            ):
                assert ctrl.isEnabled() is False
                assert "Get Models" in ctrl.toolTip()

            # SculptTab disables local sculpting & LoRA controls
            for ctrl in (
                win.sculpt_tab.btn_add,
                win.sculpt_tab.btn_rebuild,
                win.sculpt_tab.btn_load,
                win.sculpt_tab.btn_save,
                win.sculpt_tab.btn_compare,
            ):
                assert ctrl.isEnabled() is False
                assert "Get Models" in ctrl.toolTip()

            # Saved user resolution override on hosted model is preserved
            win.image_tab._settings_store.set_model_settings(
                "hosted:pollinations:flux", {"width": 512, "height": 512}
            )
            idx_512 = next(
                i for i in range(win.image_tab.combo_res.count())
                if win.image_tab.combo_res.itemData(i) == (512, 512)
            )
            win.image_tab.combo_res.setCurrentIndex(idx_512)
            win.image_tab.on_model_loaded(hosted_st)
            assert win.image_tab.combo_res.currentData() == (512, 512)

            # 3) Switching back to a local model re-enables all controls cleanly
            eng.pipe = SimpleNamespace(is_hosted=False)
            win._on_model_loaded(local_cpu_status)
            win._set_busy(False)
            for ctrl in (
                win.image_tab.btn_pick_img,
                win.image_tab.slider_strength,
                win.image_tab.btn_compare,
                win.image_tab.btn_inpaint_mask,
                win.video_tab.btn_gen,
                win.comic_tab.btn_gen,
                win.viewer_tab.btn_scan,
                win.viewer_tab.btn_search,
                win.viewer_tab.btn_xray_scan,
                win.viewer_tab.btn_dict_decode,
                win.sculpt_tab.btn_add,
                win.sculpt_tab.btn_rebuild,
                win.sculpt_tab.btn_load,
                win.sculpt_tab.btn_save,
                win.sculpt_tab.btn_compare,
            ):
                assert ctrl.isEnabled() is True
        finally:
            win.close()


# ---------------------------------------------------------------------------
# 4. Model Hub Overwrite Guards, Disk-Space Preflight, Installed Badges & Close Confirmations
# ---------------------------------------------------------------------------


def test_download_overwrite_guards_protect_existing_files_and_folders(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import huggingface_hub

    # 1) download_file_url with overwrite=False raises without modifying existing file
    existing_file = tmp_path / "existing.safetensors"
    existing_file.write_bytes(b"ORIGINAL_WEIGHTS")
    network_calls: list[str] = []

    def fake_get(url: str, **_kwargs: Any) -> _FakeResponse:
        network_calls.append(url)
        return _FakeResponse(
            status_code=200,
            content=b"NEW_WEIGHTS",
            headers={"Content-Length": "11"},
        )

    monkeypatch.setattr(model_hub.requests, "get", fake_get)

    with pytest.raises(FileExistsError):
        model_hub.download_file_url(
            "https://example.com/existing.safetensors",
            tmp_path,
            filename="existing.safetensors",
            overwrite=False,
        )
    assert existing_file.read_bytes() == b"ORIGINAL_WEIGHTS"
    assert network_calls == []

    # With overwrite=True, replaces cleanly
    saved_file = model_hub.download_file_url(
        "https://example.com/existing.safetensors",
        tmp_path,
        filename="existing.safetensors",
        overwrite=True,
    )
    assert saved_file == existing_file
    assert existing_file.read_bytes() == b"NEW_WEIGHTS"

    # 2) download_hf_repo with overwrite=False raises without deleting existing folder and restores HF_HUB_OFFLINE
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    existing_dir = tmp_path / "sd-turbo"
    existing_dir.mkdir()
    sentinel = existing_dir / "keep_me.txt"
    sentinel.write_text("keep", encoding="utf-8")

    class _FakeHfApi:
        def __init__(self, token: Any = None) -> None:
            self.token = token

        def model_info(self, repo_id: str, files_metadata: bool = True, token: Any = None) -> Any:
            return SimpleNamespace(
                siblings=[SimpleNamespace(rfilename="model_index.json", size=32)]
            )

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)

    with pytest.raises(FileExistsError):
        model_hub.download_hf_repo("stabilityai/sd-turbo", tmp_path, overwrite=False)
    assert sentinel.is_file()
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert os.environ.get("HF_HUB_OFFLINE") == "1"

    # With overwrite=True, replaces folder and still restores HF_HUB_OFFLINE
    saved_dir = model_hub.download_hf_repo("stabilityai/sd-turbo", tmp_path, overwrite=True)
    assert saved_dir == existing_dir
    assert (saved_dir / "model_index.json").is_file()
    assert not sentinel.exists()
    assert os.environ.get("HF_HUB_OFFLINE") == "1"


def test_download_disk_space_preflight_blocks_before_transfer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import huggingface_hub

    low_usage = SimpleNamespace(total=10 * 1024**3, used=9_900_000_000, free=100 * 1024**2)
    monkeypatch.setattr(model_hub.shutil, "disk_usage", lambda _p: low_usage)

    # 1) download_file_url blocks before writing .part file
    iterated = False

    class _TrackingResponse(_FakeResponse):
        def iter_content(self, chunk_size: int = 8192):
            nonlocal iterated
            iterated = True
            yield from super().iter_content(chunk_size=chunk_size)

    monkeypatch.setattr(
        model_hub.requests,
        "get",
        lambda *_a, **_kw: _TrackingResponse(
            status_code=200,
            content=b"X" * 1024,
            headers={"Content-Length": str(2 * 1024**3)},
        ),
    )
    with pytest.raises(model_hub.InsufficientDiskSpaceError, match="Not enough free disk space"):
        model_hub.download_file_url("https://example.com/big.safetensors", tmp_path, filename="big.safetensors")
    assert iterated is False
    assert not (tmp_path / "big.safetensors").exists()
    assert not (tmp_path / ".big.safetensors.part").exists()

    # 2) download_hf_repo blocks before creating tmp_dir or downloading files
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    file_gets: list[str] = []
    monkeypatch.setattr(model_hub.requests, "get", lambda url, **_kw: file_gets.append(url))

    class _BigHfApi:
        def __init__(self, token: Any = None) -> None:
            self.token = token

        def model_info(self, repo_id: str, files_metadata: bool = True, token: Any = None) -> Any:
            return SimpleNamespace(
                siblings=[SimpleNamespace(rfilename="model.safetensors", size=3 * 1024**3)]
            )

    monkeypatch.setattr(huggingface_hub, "HfApi", _BigHfApi)
    with pytest.raises(model_hub.InsufficientDiskSpaceError, match="Not enough free disk space"):
        model_hub.download_hf_repo("stabilityai/sd-turbo", tmp_path)
    assert file_gets == []
    assert not (tmp_path / ".sd-turbo.downloading").exists()
    assert os.environ.get("HF_HUB_OFFLINE") == "1"


def test_model_hub_installed_badges_refresh_and_overwrite_confirmation(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from PySide6.QtWidgets import QFileDialog, QLabel, QMessageBox, QPushButton
    from tabs import model_hub_dialog as mhd
    from tabs.settings_store import AppSettingsStore

    models_dir_a = tmp_path / "models_a"
    models_dir_b = tmp_path / "models_b"
    models_dir_a.mkdir()
    models_dir_b.mkdir()
    # Pre-install sd-turbo in models_dir_a
    sd_turbo_dir = models_dir_a / "sd-turbo"
    sd_turbo_dir.mkdir()
    (sd_turbo_dir / "model_index.json").write_text("{}", encoding="utf-8")

    store = AppSettingsStore(path=tmp_path / "settings.json", migrate_legacy=False)
    store.set_model_hub_dest_dir(models_dir_a)

    monkeypatch.setattr(native_backend, "_MODEL_ROOTS_PATH", tmp_path / "model_roots.json")
    monkeypatch.setattr(native_backend, "_BASE_ROOTS", list(native_backend._BASE_ROOTS))
    monkeypatch.setattr(native_backend, "LOCAL_MODEL_DIRS", list(native_backend.LOCAL_MODEL_DIRS))
    monkeypatch.setattr(native_backend, "LOCAL_TEXT_ENCODER_DIRS", list(native_backend.LOCAL_TEXT_ENCODER_DIRS))
    monkeypatch.setattr(native_backend, "LOCAL_VAE_DIRS", list(native_backend.LOCAL_VAE_DIRS))

    dlg = ModelHubDialog(settings_store=store)
    try:
        dlg.show()
        qapp.processEvents()

        # Header subtitle and Sites tab note reflect models_dir_a immediately on open
        assert str(models_dir_a) in dlg.lbl_header_sub.text()
        assert str(models_dir_a) in dlg.lbl_sites_note.text()
        assert "~/models" not in dlg.lbl_header_sub.text()
        assert "~/models" not in dlg.lbl_sites_note.text()

        # SD-Turbo card shows Installed badge and Re-download button
        labels = [lbl.text() for lbl in dlg._catalog_box.findChildren(QLabel)]
        assert any("Installed" in t for t in labels)
        buttons = dlg._catalog_box.findChildren(QPushButton)
        redl_btns = [b for b in buttons if "Re-download" in b.text()]
        assert len(redl_btns) == 1
        assert "SD-Turbo" in redl_btns[0].accessibleName()

        # Clicking Re-download when user declines leaves existing folder untouched and starts no thread
        prompts: list[str] = []
        monkeypatch.setattr(
            QMessageBox,
            "question",
            staticmethod(lambda _p, title, text, *_a, **_kw: (prompts.append(text), QMessageBox.StandardButton.No)[1]),
        )
        launched_calls: list[dict[str, Any]] = []
        monkeypatch.setattr(
            mhd,
            "execute_download",
            lambda target, dest_dir, **kw: (launched_calls.append({"target": target, "kw": kw}), dest_dir / target.suggested_name)[1],
        )

        redl_btns[0].click()
        qapp.processEvents()
        assert len(prompts) == 1
        assert "sd-turbo" in prompts[0]
        assert dlg._dl_thread is None
        assert launched_calls == []
        assert (sd_turbo_dir / "model_index.json").is_file()

        # URL tab overwrite confirmation when file exists: declining keeps file untouched
        existing_url_file = models_dir_a / "demo.safetensors"
        existing_url_file.write_bytes(b"KEEP")
        dlg.edit_url_input.setText("https://example.com/demo.safetensors")
        qapp.processEvents()
        dlg._start_url_download()
        qapp.processEvents()
        assert len(prompts) == 2
        assert "demo.safetensors" in prompts[1]
        assert dlg._dl_thread is None
        assert existing_url_file.read_bytes() == b"KEEP"

        # Confirming overwrite passes overwrite=True to execute_download
        monkeypatch.setattr(
            QMessageBox,
            "question",
            staticmethod(lambda *_a, **_kw: QMessageBox.StandardButton.Yes),
        )
        dlg._start_url_download()
        assert dlg._dl_thread is not None
        assert dlg._dl_thread.wait(2000)
        qapp.processEvents()
        assert len(launched_calls) == 1
        assert launched_calls[0]["kw"].get("overwrite") is True

        # Picking models_dir_b (empty) updates labels and clears Installed badges
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *_a, **_kw: str(models_dir_b)))
        dlg._on_pick_dest_dir()
        qapp.processEvents()
        assert str(models_dir_b) in dlg.lbl_header_sub.text()
        assert str(models_dir_b) in dlg.lbl_sites_note.text()
        assert not any("Re-download" in b.text() for b in dlg._catalog_box.findChildren(QPushButton))

        # Creating sd-turbo in models_dir_b and clicking Rescan refreshes Installed badge
        (models_dir_b / "sd-turbo").mkdir()
        dlg._on_rescan_clicked()
        qapp.processEvents()
        assert any("Re-download" in b.text() for b in dlg._catalog_box.findChildren(QPushButton))

        # Download completion in _on_dl_finished refreshes cards and keeps buttons enabled
        (models_dir_b / "sdxl-turbo").mkdir()
        dlg._on_dl_finished(str(models_dir_b / "sdxl-turbo"))
        qapp.processEvents()
        redl_after = [b for b in dlg._catalog_box.findChildren(QPushButton) if "Re-download" in b.text()]
        assert len(redl_after) == 2
        assert all(b.isEnabled() for b in redl_after)
    finally:
        dlg.close()


def test_model_hub_dialog_low_disk_space_blocks_download_in_ui(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from tabs.settings_store import AppSettingsStore

    store = AppSettingsStore(path=tmp_path / "settings.json", migrate_legacy=False)
    store.set_model_hub_dest_dir(tmp_path / "models")
    (tmp_path / "models").mkdir()

    low_usage = SimpleNamespace(total=20 * 1024**3, used=19_800_000_000, free=200 * 1024**2)
    monkeypatch.setattr(model_hub.shutil, "disk_usage", lambda _p: low_usage)

    dlg = ModelHubDialog(settings_store=store)
    try:
        dlg.show()
        qapp.processEvents()

        dlg._start_curated_download(model_hub.CURATED_FREE_MODELS[0])
        qapp.processEvents()
        assert dlg._dl_thread is None
        status = dlg.lbl_dl_status.text()
        assert "Not enough free disk space" in status
        assert "GB" in status and "MB" in status
    finally:
        dlg.close()


@pytest.mark.parametrize("action", ["btn_close", "reject", "close_event", "use_builtin", "use_hosted"])
def test_model_hub_dialog_prompts_before_cancelling_active_download(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    action: str,
) -> None:
    from PySide6.QtWidgets import QMessageBox
    from tabs import model_hub_dialog as mhd
    from tabs.settings_store import AppSettingsStore

    started = threading.Event()
    release = threading.Event()

    def slow_download(
        target: model_hub.DownloadTarget,
        dest_dir: Path,
        *,
        allow_patterns: list[str] | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Any = None,
    ) -> Path:
        started.set()
        release.wait(timeout=5.0)
        if cancel_event is not None and cancel_event.is_set():
            raise model_hub.DownloadCancelledError("cancelled")
        return dest_dir / "done.safetensors"

    monkeypatch.setattr(mhd, "execute_download", slow_download)
    monkeypatch.setattr(native_backend, "_MODEL_ROOTS_PATH", tmp_path / "model_roots.json")
    monkeypatch.setattr(native_backend, "_BASE_ROOTS", list(native_backend._BASE_ROOTS))
    monkeypatch.setattr(native_backend, "LOCAL_MODEL_DIRS", list(native_backend.LOCAL_MODEL_DIRS))
    monkeypatch.setattr(native_backend, "LOCAL_TEXT_ENCODER_DIRS", list(native_backend.LOCAL_TEXT_ENCODER_DIRS))
    monkeypatch.setattr(native_backend, "LOCAL_VAE_DIRS", list(native_backend.LOCAL_VAE_DIRS))

    store = AppSettingsStore(path=tmp_path / "settings.json", migrate_legacy=False)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    store.set_model_hub_dest_dir(models_dir)

    dlg = ModelHubDialog(settings_store=store)
    builtin_signals: list[str] = []
    hosted_signals: list[str] = []
    dlg.use_builtin_requested.connect(builtin_signals.append)
    dlg.use_hosted_requested.connect(hosted_signals.append)

    dlg.show()
    qapp.processEvents()

    target = model_hub.DownloadTarget(
        kind="file_url",
        source="https://example.com/demo.safetensors",
        suggested_name="demo.safetensors",
        host="Direct URL",
    )
    dlg._launch_download(target, models_dir)
    assert started.wait(timeout=2.0)
    worker = dlg._dl_thread
    assert worker is not None and worker.isRunning()

    def _trigger() -> None:
        if action == "btn_close":
            dlg.btn_close.click()
        elif action == "reject":
            dlg.reject()
        elif action == "close_event":
            dlg.close()
        elif action == "use_builtin":
            dlg.btn_try_builtin.click()
        else:
            dlg.btn_try_hosted.click()

    # 1) Declining keeps dialog open, keeps download running, and suppresses quick-start signals
    prompt_count = 0

    def _decline(*_a: Any, **_kw: Any) -> QMessageBox.StandardButton:
        nonlocal prompt_count
        prompt_count += 1
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", staticmethod(_decline))
    _trigger()
    qapp.processEvents()
    assert prompt_count == 1
    assert dlg.isVisible() is True
    assert dlg._dl_thread is worker
    assert worker.isRunning() is True
    assert builtin_signals == []
    assert hosted_signals == []

    # 2) Confirming prompts once, cancels download, and emits quick-start signal when applicable
    prompt_count = 0

    def _confirm(*_a: Any, **_kw: Any) -> QMessageBox.StandardButton:
        nonlocal prompt_count
        prompt_count += 1
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", staticmethod(_confirm))
    release.set()
    _trigger()
    qapp.processEvents()
    assert prompt_count == 1
    assert dlg._dl_thread is None
    assert worker.wait(2000)
    if action == "use_builtin":
        assert builtin_signals == ["builtin:nanoflow"]
    elif action == "use_hosted":
        assert hosted_signals == ["hosted:pollinations:flux"]
    dlg.deleteLater()
    qapp.processEvents()
