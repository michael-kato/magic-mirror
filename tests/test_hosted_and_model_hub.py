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

        # Tab 2 labels updated dynamically to custom_root
        assert str(custom_root) in dlg.combo_url_subdir.itemText(0)
        assert f"{custom_root}/checkpoints" in dlg.combo_url_subdir.itemText(1)
        assert "~/models" not in dlg.combo_url_subdir.itemText(0)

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
# 4. Concurrent Hosted Grid Execution, Session Reuse, Cancellation & Latency
# ---------------------------------------------------------------------------


def _make_hosted_dispatch(
    model_id: str,
    seeds: list[int],
    *,
    cancel_event: threading.Event | None = None,
    emit: Any = None,
    run_id: str = "hosted-concurrent",
) -> hosted_backend.StreamDispatchRequest:
    facade, caps = hosted_backend.load_hosted_model(model_id)
    req = GenerateRequest(
        run_id=run_id,
        prompt="aurora over mountain lake",
        negative_prompt="blurry",
        width=256,
        height=256,
        steps=16,
        guidance_scale=6.5,
        seed=seeds[0],
        model_id=model_id,
    )
    return hosted_backend.StreamDispatchRequest(
        facade=facade,
        caps=caps,
        req=req,
        prompts=[f"aurora over mountain lake #{i}" for i in range(len(seeds))],
        labels=[f"Seed {s}" for s in seeds],
        seeds=list(seeds),
        width=256,
        height=256,
        input_pil=None,
        mask_pil=None,
        cancel_event=cancel_event or threading.Event(),
        emit=emit or (lambda _ev: None),
    )


def test_pollinations_grid_runs_concurrently_and_preserves_seed_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    from urllib.parse import parse_qs, urlparse

    seeds_2x2 = [10, 20, 30, 40]
    color_by_seed = {s: (s, 100, 200) for s in seeds_2x2}
    png_by_seed = {s: _png_bytes(color, (16, 16)) for s, color in color_by_seed.items()}
    # Finish out of order: seed 40 finishes first, seed 10 finishes last
    delay_by_seed = {10: 0.09, 20: 0.06, 30: 0.03, 40: 0.005}

    lock = threading.Lock()
    in_flight = 0
    peak_in_flight = 0
    overlap_barrier = threading.Barrier(2, timeout=2.0)

    class _FakeSession:
        def __init__(self) -> None:
            self.mounts: dict[str, Any] = {}
            self.closed = False

        def mount(self, prefix: str, adapter: Any) -> None:
            self.mounts[prefix] = adapter

        def get(self, url: str, **_kwargs: Any) -> _FakeResponse:
            nonlocal in_flight, peak_in_flight
            seed = int(parse_qs(urlparse(url).query)["seed"][0])
            with lock:
                in_flight += 1
                peak_in_flight = max(peak_in_flight, in_flight)
            try:
                try:
                    overlap_barrier.wait()
                except threading.BrokenBarrierError:
                    pass
                time.sleep(delay_by_seed.get(seed, 0.02))
                return _FakeResponse(status_code=200, content=png_by_seed[seed])
            finally:
                with lock:
                    in_flight -= 1

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(hosted_backend.requests, "Session", _FakeSession)

    events: list[dict[str, Any]] = []
    dispatch = _make_hosted_dispatch("hosted:pollinations:flux", seeds_2x2, emit=events.append)
    images, count = hosted_backend.run_hosted_stream(dispatch)

    assert count == 4
    assert len(images) == 4
    assert peak_in_flight >= 2
    assert peak_in_flight <= hosted_backend.HOSTED_MAX_WORKERS
    for idx, seed in enumerate(seeds_2x2):
        assert images[idx].getpixel((0, 0)) == color_by_seed[seed]

    step_events = [e for e in events if e.get("type") == "step"]
    assert [e["step"] for e in step_events] == [1, 2, 3]
    assert all(e["total_steps"] == 4 and len(e["pil_images"]) == 4 for e in step_events)

    # Also verify a 3x3 grid never exceeds HOSTED_MAX_WORKERS in flight
    seeds_3x3 = list(range(100, 109))
    for s in seeds_3x3:
        png_by_seed[s] = _png_bytes((s, 80, 160), (8, 8))
    in_flight = 0
    peak_in_flight = 0
    overlap_barrier = threading.Barrier(4, timeout=2.0)
    dispatch_3x3 = _make_hosted_dispatch("hosted:pollinations:turbo", seeds_3x3)
    images_3x3, count_3x3 = hosted_backend.run_hosted_stream(dispatch_3x3)
    assert count_3x3 == 9
    assert len(images_3x3) == 9
    assert peak_in_flight >= 2
    assert peak_in_flight <= hosted_backend.HOSTED_MAX_WORKERS
    for idx, seed in enumerate(seeds_3x3):
        assert images_3x3[idx].getpixel((0, 0)) == (seed, 80, 160)


def test_aihorde_grid_runs_concurrently_and_preserves_seed_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    seeds_2x2 = [50, 60, 70, 80]
    png_by_seed = {s: _png_bytes((s, 140, 210), (16, 16)) for s in seeds_2x2}
    delay_by_seed = {50: 0.08, 60: 0.05, 70: 0.025, 80: 0.005}

    lock = threading.Lock()
    in_flight = 0
    peak_in_flight = 0
    overlap_barrier = threading.Barrier(2, timeout=2.0)
    seed_by_job: dict[str, int] = {}
    check_counts: dict[str, int] = {}

    class _FakeSession:
        def __init__(self) -> None:
            self.mounts: dict[str, Any] = {}
            self.closed = False

        def mount(self, prefix: str, adapter: Any) -> None:
            self.mounts[prefix] = adapter

        def post(self, url: str, json: dict[str, Any], **_kwargs: Any) -> _FakeResponse:
            nonlocal in_flight, peak_in_flight
            assert url.endswith("/generate/async")
            seed = int(json["params"]["seed"])
            job_id = f"job-{seed}"
            with lock:
                in_flight += 1
                peak_in_flight = max(peak_in_flight, in_flight)
                seed_by_job[job_id] = seed
                check_counts[job_id] = 0
            try:
                try:
                    overlap_barrier.wait()
                except threading.BrokenBarrierError:
                    pass
                time.sleep(delay_by_seed[seed])
                return _FakeResponse(status_code=202, json_data={"id": job_id})
            finally:
                with lock:
                    in_flight -= 1

        def get(self, url: str, **_kwargs: Any) -> _FakeResponse:
            if "/generate/check/" in url:
                job_id = url.rsplit("/", 1)[-1]
                with lock:
                    check_counts[job_id] += 1
                    n = check_counts[job_id]
                if n == 1:
                    return _FakeResponse(status_code=200, json_data={"done": False, "queue_position": 1, "wait_time": 2})
                return _FakeResponse(status_code=200, json_data={"done": True, "queue_position": 0, "wait_time": 0})
            if "/generate/status/" in url:
                job_id = url.rsplit("/", 1)[-1]
                return _FakeResponse(
                    status_code=200,
                    json_data={"done": True, "generations": [{"img": f"https://cdn.aihorde.net/{job_id}.png"}]},
                )
            if url.startswith("https://cdn.aihorde.net/"):
                job_id = url.rsplit("/", 1)[-1].removesuffix(".png")
                seed = seed_by_job[job_id]
                return _FakeResponse(status_code=200, content=png_by_seed[seed])
            raise AssertionError(f"Unexpected URL: {url}")

        def delete(self, _url: str, **_kwargs: Any) -> _FakeResponse:
            return _FakeResponse(status_code=200, json_data={"deleted": True})

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(hosted_backend.requests, "Session", _FakeSession)
    monkeypatch.setattr(hosted_backend.time, "sleep", lambda _s: None)

    # Verify emit is serialized (never called concurrently from two threads)
    emit_active = 0
    emit_overlap_detected = False
    events: list[dict[str, Any]] = []

    def _checking_emit(ev: dict[str, Any]) -> None:
        nonlocal emit_active, emit_overlap_detected
        emit_active += 1
        if emit_active > 1:
            emit_overlap_detected = True
        try:
            events.append(ev)
        finally:
            emit_active -= 1

    dispatch = _make_hosted_dispatch("hosted:aihorde:auto", seeds_2x2, emit=_checking_emit)
    images, count = hosted_backend.run_hosted_stream(dispatch)

    assert count == 4
    assert len(images) == 4
    assert peak_in_flight >= 2
    assert peak_in_flight <= hosted_backend.HOSTED_MAX_WORKERS
    assert emit_overlap_detected is False
    for idx, seed in enumerate(seeds_2x2):
        assert images[idx].getpixel((0, 0)) == (seed, 140, 210)

    step_events = [e for e in events if e.get("type") == "step"]
    assert [e["step"] for e in step_events] == [1, 2, 3]
    assert all(e["total_steps"] == 4 and len(e["pil_images"]) == 4 for e in step_events)


def test_hosted_grid_reuses_single_session_and_closes_on_success_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tiny_png = _png_bytes((30, 150, 90), (8, 8))
    created_sessions: list[Any] = []
    fail_with_429 = False

    class _TrackingSession:
        def __init__(self) -> None:
            self.mounts: dict[str, Any] = {}
            self.get_count = 0
            self.close_count = 0
            self._lock = threading.Lock()
            created_sessions.append(self)

        def mount(self, prefix: str, adapter: Any) -> None:
            self.mounts[prefix] = adapter

        def get(self, _url: str, **_kwargs: Any) -> _FakeResponse:
            with self._lock:
                self.get_count += 1
            if fail_with_429:
                return _FakeResponse(status_code=429, content=b"Too Many Requests")
            return _FakeResponse(status_code=200, content=tiny_png)

        def close(self) -> None:
            self.close_count += 1

    monkeypatch.setattr(hosted_backend.requests, "Session", _TrackingSession)

    # 1) Normal 3x3 completion: 1 session, 9 GETs through it, closed once, adapter sized to 4
    dispatch_ok = _make_hosted_dispatch("hosted:pollinations:flux", list(range(9)))
    images, count = hosted_backend.run_hosted_stream(dispatch_ok)
    assert count == 9
    assert len(images) == 9
    assert len(created_sessions) == 1
    s_ok = created_sessions[0]
    assert s_ok.get_count == 9
    assert s_ok.close_count == 1
    assert "https://" in s_ok.mounts
    assert s_ok.mounts["https://"]._pool_connections == hosted_backend.HOSTED_MAX_WORKERS
    assert s_ok.mounts["https://"]._pool_maxsize == hosted_backend.HOSTED_MAX_WORKERS

    # 2) Error completion (HTTP 429): 1 new session, closed once in finally
    created_sessions.clear()
    fail_with_429 = True
    dispatch_err = _make_hosted_dispatch("hosted:pollinations:flux", list(range(9)))
    with pytest.raises(RuntimeError, match="HTTP 429"):
        hosted_backend.run_hosted_stream(dispatch_err)
    assert len(created_sessions) == 1
    assert created_sessions[0].close_count == 1


def test_aihorde_grid_cancellation_stops_queued_tiles_and_deletes_active_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", engine.torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    lock = threading.Lock()
    submitted_jobs: list[str] = []
    deleted_jobs: list[str] = []
    cancel_triggered = threading.Event()

    class _CancelSession:
        def __init__(self) -> None:
            self.closed = False

        def mount(self, _prefix: str, _adapter: Any) -> None:
            return None

        def post(self, url: str, json: dict[str, Any], **_kwargs: Any) -> _FakeResponse:
            assert url.endswith("/generate/async")
            seed = json["params"]["seed"]
            job_id = f"cancel-job-{seed}"
            with lock:
                submitted_jobs.append(job_id)
                first_started = len(submitted_jobs) == 1
            if first_started:
                # Trigger cancellation as soon as the first tile starts
                eng.cancel()
                cancel_triggered.set()
            return _FakeResponse(status_code=202, json_data={"id": job_id})

        def get(self, _url: str, **_kwargs: Any) -> _FakeResponse:
            return _FakeResponse(status_code=200, json_data={"done": False, "queue_position": 5, "wait_time": 30})

        def delete(self, url: str, **_kwargs: Any) -> _FakeResponse:
            assert "/generate/status/" in url
            job_id = url.rsplit("/", 1)[-1]
            with lock:
                deleted_jobs.append(job_id)
            return _FakeResponse(status_code=200, json_data={"deleted": True})

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(hosted_backend.requests, "Session", _CancelSession)

    events: list[dict[str, Any]] = []
    req = GenerateRequest(
        run_id="horde-cancel-3x3",
        prompt="stormy lighthouse",
        grid=3,
        steps=16,
        guidance_scale=6.5,
        width=512,
        height=512,
        seed=1,
        model_id="hosted:aihorde:auto",
    )
    eng.generate_stream(req, events.append)

    assert cancel_triggered.is_set()
    # Unstarted tiles in the 3x3 (9-tile) grid must not execute
    assert 1 <= len(submitted_jobs) <= hosted_backend.HOSTED_MAX_WORKERS
    # Every active submitted AI Horde job must be cleaned up via DELETE /generate/status/{req_id}
    assert set(deleted_jobs) == set(submitted_jobs)
    cancelled_events = [e for e in events if e.get("type") == "cancelled"]
    assert len(cancelled_events) == 1
    assert not any(e.get("type") == "run_complete" for e in events)
    assert not any(e.get("type") == "error" for e in events)


def test_hosted_grid_http_429_aborts_queued_tiles_and_maps_hosted_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    from urllib.parse import parse_qs, urlparse

    tiny_png = _png_bytes((20, 40, 80), (8, 8))
    lock = threading.Lock()
    started_seeds: list[int] = []

    class _RateLimitSession:
        def mount(self, _prefix: str, _adapter: Any) -> None:
            return None

        def get(self, url: str, **_kwargs: Any) -> _FakeResponse:
            seed = int(parse_qs(urlparse(url).query)["seed"][0])
            with lock:
                started_seeds.append(seed)
            if seed == 0:
                return _FakeResponse(status_code=429, content=b"Too Many Requests")
            time.sleep(0.08)
            return _FakeResponse(status_code=200, content=tiny_png)

        def close(self) -> None:
            return None

    monkeypatch.setattr(hosted_backend.requests, "Session", _RateLimitSession)

    dispatch = _make_hosted_dispatch("hosted:pollinations:flux", list(range(9)))
    with pytest.raises(RuntimeError) as exc_info:
        hosted_backend.run_hosted_stream(dispatch)

    assert len(started_seeds) < 9
    rec = map_exception_to_recovery(exc_info.value, operation="generate")
    assert rec.category == "hosted_unavailable"
    assert "Get Models" in rec.guidance


def test_hosted_grid_mock_latency_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    tiny_png = _png_bytes((60, 120, 180), (8, 8))

    class _SleepSession:
        def mount(self, _prefix: str, _adapter: Any) -> None:
            return None

        def get(self, _url: str, **_kwargs: Any) -> _FakeResponse:
            time.sleep(0.10)
            return _FakeResponse(status_code=200, content=tiny_png)

        def close(self) -> None:
            return None

    monkeypatch.setattr(hosted_backend.requests, "Session", _SleepSession)

    # 2x2 grid (4 tiles, max_workers=4): ~100 ms concurrent vs ~400 ms serial
    dispatch_2x2 = _make_hosted_dispatch("hosted:pollinations:flux", list(range(4)))
    t0 = time.perf_counter()
    imgs_2x2, count_2x2 = hosted_backend.run_hosted_stream(dispatch_2x2)
    elapsed_2x2 = time.perf_counter() - t0
    assert count_2x2 == 4 and len(imgs_2x2) == 4
    assert elapsed_2x2 < 0.20, f"2x2 grid took {elapsed_2x2 * 1000:.1f} ms (expected < 200 ms)"

    # 3x3 grid (9 tiles, max_workers=4): 3 waves (~300 ms) vs ~900 ms serial
    dispatch_3x3 = _make_hosted_dispatch("hosted:pollinations:flux", list(range(9)))
    t1 = time.perf_counter()
    imgs_3x3, count_3x3 = hosted_backend.run_hosted_stream(dispatch_3x3)
    elapsed_3x3 = time.perf_counter() - t1
    assert count_3x3 == 9 and len(imgs_3x3) == 9
    assert elapsed_3x3 < 0.40, f"3x3 grid took {elapsed_3x3 * 1000:.1f} ms (expected < 400 ms)"

