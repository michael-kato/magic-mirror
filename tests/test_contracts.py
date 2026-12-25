"""Unit tests for shared TypedDict contracts, unified capabilities, and stream event guarantees."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import contracts
import ext_backend
from contracts import (
    BackendCapabilities,
    CancelledEvent,
    ErrorEvent,
    GenerateRequestKwargs,
    LocalAssetsBundle,
    LocalAuxAsset,
    LocalModelMetadata,
    RunCompleteEvent,
    RunStartEvent,
    StatusEvent,
    StepEvent,
    StreamEmitter,
    StreamEvent,
)
from engine import DiffusionEngine, GenerateRequest
from native_runtime import backend as native_backend
from native_runtime.backend import (
    NativeLocalPipelineFacade,
    _AsyncFramePresenter,
    _AsyncVideoFramePresenter,
    load_native_local_model,
)

# ---------------------------------------------------------------------------
# 1. Contract surface & GenerateRequest alignment
# ---------------------------------------------------------------------------


def test_contracts_exports_and_generate_request_alignment() -> None:
    expected_exports = {
        "RunStartEvent",
        "StepEvent",
        "RunCompleteEvent",
        "CancelledEvent",
        "ErrorEvent",
        "StatusEvent",
        "StreamEvent",
        "StreamEmitter",
        "BackendCapabilities",
        "LocalModelMetadata",
        "LocalAuxAsset",
        "LocalAssetsBundle",
        "GenerateRequestKwargs",
    }
    assert expected_exports.issubset(set(contracts.__all__))
    # Verify imported symbols resolve cleanly
    assert RunStartEvent is contracts.RunStartEvent
    assert StepEvent is contracts.StepEvent
    assert RunCompleteEvent is contracts.RunCompleteEvent
    assert CancelledEvent is contracts.CancelledEvent
    assert ErrorEvent is contracts.ErrorEvent
    assert StatusEvent is contracts.StatusEvent
    assert StreamEvent is contracts.StreamEvent
    assert StreamEmitter is contracts.StreamEmitter
    assert LocalModelMetadata is contracts.LocalModelMetadata
    assert LocalAuxAsset is contracts.LocalAuxAsset
    assert LocalAssetsBundle is contracts.LocalAssetsBundle

    req_fields = {f.name for f in dataclasses.fields(GenerateRequest)}
    kw_keys = set(GenerateRequestKwargs.__annotations__.keys())
    assert kw_keys == req_fields
    assert GenerateRequestKwargs.__required_keys__ == frozenset({"run_id"})


# ---------------------------------------------------------------------------
# 2. Unified BackendCapabilities across Native, External, and Diffusers
# ---------------------------------------------------------------------------


_REQUIRED_CAP_KEYS = set(BackendCapabilities.__required_keys__)
_UNIFIED_CORE_KEYS = {
    "spatial_stride",
    "modality",
    "pipeline_class",
    "is_dit",
    "is_video",
    "is_flow_match",
}


def test_diffusers_capabilities_emit_unified_keys() -> None:
    eng = DiffusionEngine()

    class _DummyScheduler:
        pass

    class FlowMatchEulerDiscreteScheduler:
        pass

    class _DummyImagePipe:
        scheduler = _DummyScheduler()
        vae = SimpleNamespace(config=SimpleNamespace(latent_channels=4))
        unet = SimpleNamespace(config=SimpleNamespace(sample_size=64))
        vae_scale_factor = 8

        def __call__(self, prompt: str = "", negative_prompt: str = "", width: int = 512, height: int = 512, guidance_scale: float = 7.5):
            pass

    eng.model_id = "stabilityai/stable-diffusion-xl-base-1.0"
    img_caps = eng._inspect_capabilities(_DummyImagePipe(), family="sdxl", is_dit=False)
    assert _REQUIRED_CAP_KEYS.issubset(img_caps.keys())
    assert _UNIFIED_CORE_KEYS.issubset(img_caps.keys())
    assert img_caps["spatial_stride"] == 16
    assert img_caps["modality"] == "image"
    assert img_caps["is_video"] is False
    assert img_caps["is_dit"] is False
    assert img_caps["is_flow_match"] is False
    assert img_caps["pipeline_class"] == "_DummyImagePipe"

    class _DummyWan22Pipe:
        scheduler = FlowMatchEulerDiscreteScheduler()
        vae = SimpleNamespace(config=SimpleNamespace(latent_channels=48))
        transformer = SimpleNamespace(config=SimpleNamespace(in_channels=48))
        vae_scale_factor = 16
        vae_scale_factor_spatial = 16

        def __call__(self, prompt: str = "", negative_prompt: str = "", width: int = 832, height: int = 480, num_frames: int = 25, guidance_scale: float = 5.0):
            pass

    eng.model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    vid_caps = eng._inspect_capabilities(_DummyWan22Pipe(), family="wan", is_dit=True)
    assert _REQUIRED_CAP_KEYS.issubset(vid_caps.keys())
    assert vid_caps["spatial_stride"] == 32
    assert vid_caps["modality"] == "video"
    assert vid_caps["is_video"] is True
    assert vid_caps["is_dit"] is True
    assert vid_caps["is_flow_match"] is True
    assert vid_caps["pipeline_class"] == "_DummyWan22Pipe"


@pytest.mark.parametrize(
    "family,expected_video,expected_modality,expected_stride",
    [
        ("cosmos_image", False, "image", 16),
        ("cosmos_video", True, "video", 16),
        ("wan22_video", True, "video", 32),
    ],
)
def test_native_loader_capabilities_emit_unified_keys(
    tmp_path: Path,
    family: str,
    expected_video: bool,
    expected_modality: str,
    expected_stride: int,
) -> None:
    model_file = tmp_path / f"{family}.safetensors"
    te_file = tmp_path / ("umt5_te.safetensors" if family == "wan22_video" else "te.safetensors")
    vae_file = tmp_path / "vae.safetensors"
    for p in (model_file, te_file, vae_file):
        p.write_bytes(b"stub")

    fake_meta: LocalModelMetadata = {
        "id": str(model_file),
        "name": f"[Native] {family}",
        "family": family,
        "native_supported": True,
        "local_kind": "diffusion_model",
        "input_kind": "video" if expected_video else "text",
        "modality": "video" if expected_video else "image",
        "clip_type": "WAN" if family == "wan22_video" else "COSMOS",
        "default_text_encoder": str(te_file),
        "default_vae": str(vae_file),
        "default_steps": 24,
        "default_cfg": 5.0,
        "default_size": 768,
        "default_teacache": False,
        "default_negative_prompt": "",
        "default_scheduler": "euler",
        "size_gb": 1.0,
        "notes": "stub",
    }

    fake_dit = MagicMock()
    fake_te = MagicMock()
    fake_vae = MagicMock()

    with (
        patch.object(native_backend, "protect_host_from_oom"),
        patch.object(native_backend, "assert_memory_safe"),
        patch.object(native_backend, "classify_local_model", return_value=fake_meta),
        patch.object(native_backend, "find_taew21_path", return_value=None),
        patch.object(native_backend, "load_cosmos_image_dit", return_value=fake_dit),
        patch.object(native_backend, "load_cosmos_video_dit", return_value=fake_dit),
        patch.object(native_backend, "load_wan22_ti2v_dit", return_value=fake_dit),
        patch.object(native_backend, "load_qwen3_encoder", return_value=fake_te),
        patch.object(native_backend, "load_oldt5_xxl", return_value=fake_te),
        patch.object(native_backend, "load_umt5_xxl", return_value=fake_te),
        patch.object(native_backend, "load_wan_vae", return_value=fake_vae),
        patch.object(native_backend, "load_wan22_vae", return_value=fake_vae),
        patch.object(native_backend.torch.cuda, "is_available", return_value=False),
    ):
        _facade, caps = load_native_local_model(str(model_file), str(te_file), str(vae_file))

    assert _REQUIRED_CAP_KEYS.issubset(caps.keys())
    assert _UNIFIED_CORE_KEYS.issubset(caps.keys())
    assert caps["pipeline_class"] == "NativeLocalPipelineFacade"
    assert caps["is_dit"] is True
    assert caps["is_video"] is expected_video
    assert caps["is_flow_match"] is True
    assert caps["modality"] == expected_modality
    assert caps["spatial_stride"] == expected_stride


@pytest.mark.parametrize(
    "filename,family,expected_video,expected_modality,expected_stride,expected_dit",
    [
        ("my_sdxl.safetensors", "sdxl", False, "image", 16, False),
        ("wan2.1_t2v.safetensors", "wan", True, "video", 16, True),
        ("Wan2.2-TI2V-5B-fp8.safetensors", "wan", True, "video", 32, True),
    ],
)
def test_external_loader_capabilities_emit_unified_keys(
    tmp_path: Path,
    filename: str,
    family: str,
    expected_video: bool,
    expected_modality: str,
    expected_stride: int,
    expected_dit: bool,
) -> None:
    model_file = tmp_path / filename
    te_file = tmp_path / "te.safetensors"
    vae_file = tmp_path / "vae.safetensors"
    for p in (model_file, te_file, vae_file):
        p.write_bytes(b"stub")

    fake_meta: LocalModelMetadata = {
        "id": str(model_file),
        "name": f"[Local] {filename}",
        "family": family,
        "native_supported": False,
        "local_kind": "checkpoint" if family == "sdxl" else "diffusion_model",
        "input_kind": "text",
        "modality": "video" if expected_video else "image",
        "clip_type": "WAN" if expected_video else "STABLE_DIFFUSION",
        "default_text_encoder": None if family == "sdxl" else str(te_file),
        "default_vae": None if family == "sdxl" else str(vae_file),
        "default_steps": 24,
        "default_cfg": 5.5,
        "default_size": 768,
        "default_teacache": False,
        "default_negative_prompt": "",
        "default_scheduler": "euler",
        "size_gb": 1.0,
        "notes": "stub",
    }

    fake_patcher = SimpleNamespace(
        model=SimpleNamespace(
            diffusion_model=MagicMock(),
            latent_format=SimpleNamespace(latent_channels=16 if expected_dit else 4, latent_dimensions=3 if expected_video else 2),
        )
    )
    fake_sd = SimpleNamespace(
        CLIPType=SimpleNamespace(STABLE_DIFFUSION=0, WAN=1),
        load_checkpoint_guess_config=MagicMock(return_value=(fake_patcher, MagicMock(), MagicMock())),
        load_diffusion_model=MagicMock(return_value=fake_patcher),
        load_clip=MagicMock(return_value=MagicMock()),
        VAE=MagicMock(return_value=MagicMock()),
    )
    fake_mm = SimpleNamespace(unload_all_models=MagicMock(), soft_empty_cache=MagicMock())
    fake_utils = SimpleNamespace(load_torch_file=MagicMock(return_value={}))

    with (
        patch.object(ext_backend, "_ensure_external_imported", return_value=(fake_sd, None, None, fake_mm, fake_utils, tmp_path)),
        patch.object(ext_backend, "classify_local_model", return_value=fake_meta),
    ):
        _facade, caps = ext_backend.load_external_local_model(str(model_file), str(te_file), str(vae_file))

    assert _REQUIRED_CAP_KEYS.issubset(caps.keys())
    assert _UNIFIED_CORE_KEYS.issubset(caps.keys())
    assert caps["is_video"] is expected_video
    assert caps["is_dit"] is expected_dit
    assert caps["modality"] == expected_modality
    assert caps["spatial_stride"] == expected_stride
    assert caps["pipeline_class"].startswith("ExternalLocal(")


# ---------------------------------------------------------------------------
# 3. Final video StepEvent includes fps on both native/external and Diffusers
# ---------------------------------------------------------------------------


def test_native_video_final_step_event_includes_fps() -> None:
    eng = DiffusionEngine()

    class _FakeNativeVideoFacade(NativeLocalPipelineFacade):
        def __init__(self) -> None:
            self.is_video_model = True
            self.is_wan22_video = True
            self.dit = MagicMock()
            self.transformer = self.dit
            self.unet = None
            self.vae = MagicMock()
            self.text_encoder = None
            self.tae = None

    eng.pipe = _FakeNativeVideoFacade()
    eng.model_id = "/tmp/wan22.gguf"
    eng.capabilities = cast(
        BackendCapabilities,
        {
            "arch": "Wan 2.2 TI2V-5B (Native PyTorch GGUF)",
            "default_size": 832,
            "spatial_stride": 32,
        },
    )

    fake_frame = Image.new("RGB", (16, 16), (10, 20, 30))
    events: list[StreamEvent] = []

    req = GenerateRequest(
        run_id="vid_native_fps",
        prompt="a wave crashing",
        steps=4,
        width=256,
        height=256,
        num_frames=5,
        fps=24,
        seed=42,
        capture_spatial_attn=False,
    )

    with (
        patch("engine.run_native_stream", return_value=([[fake_frame, fake_frame]], 4)),
        patch.object(eng.sculptor, "attach"),
    ):
        eng.generate_stream(req, emit=events.append)

    final_steps = [ev for ev in events if ev["type"] == "step" and ev.get("stage") == "final"]
    assert len(final_steps) == 1
    assert final_steps[0]["is_video"] is True
    assert final_steps[0].get("fps") == 24
    assert len(final_steps[0].get("pil_videos") or []) == 1


def test_diffusers_video_final_step_event_includes_fps() -> None:
    eng = DiffusionEngine()

    class _FakeScheduler:
        timesteps: ClassVar[list[int]] = [1000, 500]
        config: ClassVar[dict[str, Any]] = {}

        def step(self, *args: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(prev_sample=torch.zeros(1, 4, 2, 4, 4))

    fake_frame = Image.new("RGB", (16, 16), (40, 50, 60))

    class _FakeDiffusersVideoPipe:
        scheduler = _FakeScheduler()
        transformer = None
        unet = None

        def __call__(self, prompt: str = "", num_frames: int = 5, num_inference_steps: int = 2, guidance_scale: float = 5.0, width: int = 256, height: int = 256, generator: Any = None):
            return SimpleNamespace(frames=[[fake_frame, fake_frame]])

    eng.pipe = _FakeDiffusersVideoPipe()
    eng.model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    eng.capabilities = cast(
        BackendCapabilities,
        {
            "arch": "Video DiT",
            "is_video": True,
            "default_size": 256,
            "spatial_stride": 32,
        },
    )

    events: list[StreamEvent] = []
    req = GenerateRequest(
        run_id="vid_diffusers_fps",
        prompt="a wave crashing",
        steps=2,
        width=256,
        height=256,
        num_frames=5,
        fps=24,
        seed=42,
        capture_spatial_attn=False,
    )

    with patch.object(eng.sculptor, "attach"):
        eng.generate_stream(req, emit=events.append)

    final_steps = [ev for ev in events if ev["type"] == "step" and ev.get("stage") == "final"]
    assert len(final_steps) == 1
    assert final_steps[0]["is_video"] is True
    assert final_steps[0].get("fps") == 24


# ---------------------------------------------------------------------------
# 4. Async presenters do not mutate caller-owned event dicts
# ---------------------------------------------------------------------------


def test_async_frame_presenter_does_not_mutate_caller_event_dict() -> None:
    emitted: list[StreamEvent] = []
    presenter = _AsyncFramePresenter(emit_fn=emitted.append)

    caller_ev_gpu: StepEvent = {
        "type": "step",
        "run_id": "r1",
        "step": 1,
        "total_steps": 4,
        "stage": "x0",
        "decoder": "taew21",
        "elapsed_ms": 10,
        "step_ms": 5,
        "is_video": False,
    }
    caller_ev_pil: StepEvent = {
        "type": "step",
        "run_id": "r1",
        "step": 2,
        "total_steps": 4,
        "stage": "x0",
        "decoder": "latent_rgb",
        "elapsed_ms": 20,
        "step_ms": 10,
        "is_video": False,
    }

    arr = torch.randint(0, 256, (1, 8, 8, 3), dtype=torch.uint8)
    pil_in = [Image.new("RGB", (8, 8), (1, 2, 3))]

    presenter.submit_gpu_uint8(arr, caller_ev_gpu)
    presenter.submit_pils(pil_in, caller_ev_pil)
    presenter.flush()

    assert "pil_images" not in caller_ev_gpu
    assert "pil_images" not in caller_ev_pil
    assert len(emitted) == 2
    assert emitted[0] is not caller_ev_gpu
    assert emitted[1] is not caller_ev_pil
    assert emitted[0]["type"] == "step" and len(emitted[0].get("pil_images") or []) == 1
    assert emitted[1]["type"] == "step" and emitted[1].get("pil_images") == pil_in
    np.testing.assert_array_equal(np.asarray(emitted[0]["pil_images"][0]), arr[0].numpy())


def test_async_video_presenter_does_not_mutate_caller_event_dict() -> None:
    emitted: list[StreamEvent] = []
    presenter = _AsyncVideoFramePresenter(emit_fn=emitted.append)

    caller_ev: StepEvent = {
        "type": "step",
        "run_id": "rv1",
        "step": 1,
        "total_steps": 4,
        "stage": "x0",
        "decoder": "taew21",
        "elapsed_ms": 15,
        "step_ms": 8,
        "is_video": True,
    }
    arr = torch.randint(0, 256, (1, 2, 8, 8, 3), dtype=torch.uint8)
    presenter.submit_gpu_uint8(arr, caller_ev)
    presenter.flush()

    assert "pil_videos" not in caller_ev
    assert len(emitted) == 1
    assert emitted[0] is not caller_ev
    assert emitted[0]["type"] == "step"
    assert len(emitted[0].get("pil_videos") or []) == 1
    assert len(emitted[0]["pil_videos"][0]) == 2
