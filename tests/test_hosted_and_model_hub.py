"""Unit and headless Qt regression tests for free hosted models, local Diffusers discovery, and Model Hub."""
from __future__ import annotations

import io
import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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

    tab = ImageGenTab(eng, {"models": [], "text_encoders": [], "vaes": []}, {}, lambda: None)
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
        tab2 = ImageGenTab(eng, {"models": [], "text_encoders": [], "vaes": []}, {}, lambda: None)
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
