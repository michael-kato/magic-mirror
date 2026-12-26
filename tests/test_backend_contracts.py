"""Contract tests for BackendCapabilities, PipelineFacade/LocalPipelineFacade, and StreamDispatchRequest."""
from __future__ import annotations

import io
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from PIL import Image

import backend_contracts
import engine
import ext_backend
import hosted_backend
import native_runtime
from backend_contracts import (
    REQUIRED_CAPABILITY_KEYS,
    LocalPipelineFacade,
    PipelineFacade,
    StreamDispatchRequest,
    build_backend_capabilities,
)
from engine import DiffusionEngine, GenerateRequest
from ext_backend import ExternalPipelineFacade, load_external_local_model
from hosted_backend import HostedPipelineFacade, load_hosted_model, run_hosted_stream
from native_runtime import backend as native_backend
from native_runtime.backend import NativeLocalPipelineFacade, load_native_local_model

REPO_ROOT = Path(__file__).resolve().parent.parent

_EXPECTED_BASE_TYPES: dict[str, type] = {
    "pipeline_class": str,
    "is_dit": bool,
    "is_video": bool,
    "arch": str,
    "family": str,
    "latent_channels": int,
    "scheduler_class": str,
    "is_flow_match": bool,
    "supports_prompt": bool,
    "supports_negative_prompt": bool,
    "supports_class_labels": bool,
    "supports_image": bool,
    "native_image": bool,
    "supports_mask": bool,
    "native_mask": bool,
    "supports_control_image": bool,
    "supports_strength": bool,
    "supports_guidance_scale": bool,
    "supports_size": bool,
    "default_size": int,
    "default_frames": int,
    "default_fps": int,
    "class_count": int,
    "class_examples": list,
    "call_params": list,
}


def _assert_valid_capabilities(caps: dict[str, Any]) -> None:
    missing = REQUIRED_CAPABILITY_KEYS - set(caps.keys())
    assert not missing, f"Missing required BackendCapabilities keys: {sorted(missing)}"
    for key, expected_type in _EXPECTED_BASE_TYPES.items():
        val = caps[key]
        if expected_type is int:
            assert isinstance(val, int) and not isinstance(val, bool), f"{key} should be int, got {type(val).__name__}"
        else:
            assert isinstance(val, expected_type), f"{key} should be {expected_type.__name__}, got {type(val).__name__}"


def _png_bytes(color: tuple[int, int, int] = (30, 140, 210), size: tuple[int, int] = (64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, *, status_code: int = 200, content: bytes = b"") -> None:
        self.status_code = status_code
        self.content = content
        self.text = content.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# 1. BackendCapabilities builder & key parity across all four loaders
# ---------------------------------------------------------------------------


def test_build_backend_capabilities_defaults_and_fresh_lists() -> None:
    caps_a = build_backend_capabilities(pipeline_class="TestPipe")
    caps_b = build_backend_capabilities(pipeline_class="OtherPipe")

    _assert_valid_capabilities(caps_a)
    _assert_valid_capabilities(caps_b)
    assert caps_a["pipeline_class"] == "TestPipe"
    assert caps_a["class_examples"] is not caps_b["class_examples"]
    assert caps_a["call_params"] is not caps_b["call_params"]
    assert REQUIRED_CAPABILITY_KEYS == frozenset(_EXPECTED_BASE_TYPES.keys())


def test_diffusers_inspect_capabilities_conforms_to_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    class _DummyScheduler:
        pass

    class _DummyPipe:
        def __init__(self) -> None:
            self.vae = SimpleNamespace(config=SimpleNamespace(latent_channels=4))
            self.unet = SimpleNamespace(config=SimpleNamespace(sample_size=64, in_channels=4))
            self.transformer = None
            self.scheduler = _DummyScheduler()
            self.vae_scale_factor = 8

        def __call__(
            self,
            prompt: str = "",
            negative_prompt: str = "",
            width: int = 512,
            height: int = 512,
            guidance_scale: float = 7.5,
        ) -> Any:
            return None

    caps = eng._inspect_capabilities(_DummyPipe(), family="sd15", is_dit=False)
    _assert_valid_capabilities(caps)
    assert caps["pipeline_class"] == "_DummyPipe"
    assert caps["is_dit"] is False
    assert caps["is_video"] is False
    assert caps["supports_prompt"] is True
    assert caps["supports_size"] is True
    assert "prompt" in caps["call_params"]


def test_hosted_capabilities_conform_to_contract() -> None:
    for model_id, expected_horde in (
        ("hosted:pollinations:flux", False),
        ("hosted:aihorde:auto", True),
    ):
        facade, caps = load_hosted_model(model_id)
        _assert_valid_capabilities(caps)
        assert isinstance(facade, HostedPipelineFacade)
        assert caps["is_hosted"] is True
        assert caps["is_video"] is False
        assert "prompt" in caps["call_params"]
        assert ("negative_prompt" in caps["call_params"]) is expected_horde
        assert ("guidance_scale" in caps["call_params"]) is expected_horde


def test_external_capabilities_conform_to_contract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ckpt = tmp_path / "wan2.2_ti2v_fp8.safetensors"
    te = tmp_path / "umt5_xxl.safetensors"
    vae = tmp_path / "wan_vae.safetensors"
    for p in (ckpt, te, vae):
        p.write_bytes(b"stub")

    fake_dm = torch.nn.Linear(2, 2)
    fake_patcher = SimpleNamespace(
        model=SimpleNamespace(
            diffusion_model=fake_dm,
            latent_format=SimpleNamespace(latent_channels=16, latent_dimensions=3),
        )
    )
    fake_sd = SimpleNamespace(
        CLIPType=SimpleNamespace(WAN="WAN", STABLE_DIFFUSION="STABLE_DIFFUSION"),
        load_diffusion_model=lambda _p: fake_patcher,
        load_clip=lambda **_kw: SimpleNamespace(),
        VAE=lambda sd=None: SimpleNamespace(sd=sd),
    )
    fake_mm = SimpleNamespace(unload_all_models=lambda: None, soft_empty_cache=lambda: None)
    fake_utils = SimpleNamespace(load_torch_file=lambda _p: {})

    monkeypatch.setattr(
        ext_backend,
        "_ensure_external_imported",
        lambda: (fake_sd, None, None, fake_mm, fake_utils, tmp_path),
    )
    monkeypatch.setattr(
        ext_backend,
        "classify_local_model",
        lambda _p: {
            "family": "wan",
            "local_kind": "diffusion_model",
            "arch": "Wan Video DiT",
            "clip_type": "WAN",
            "default_size": 768,
            "default_frames": 17,
            "default_fps": 16,
        },
    )

    facade, caps = load_external_local_model(str(ckpt), text_encoder_path=str(te), vae_path=str(vae))
    _assert_valid_capabilities(caps)
    assert caps["is_video"] is True
    assert caps["is_local"] is True
    assert facade.is_video_model is True


@pytest.mark.parametrize("is_video_family", [False, True])
def test_native_capabilities_conform_to_contract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    is_video_family: bool,
) -> None:
    model_file = tmp_path / ("wan22_ti2v.gguf" if is_video_family else "cosmos_predict2.safetensors")
    te_file = tmp_path / ("umt5.safetensors" if is_video_family else "qwen3.safetensors")
    vae_file = tmp_path / ("wan22_vae.safetensors" if is_video_family else "qwen_vae.safetensors")
    for p in (model_file, te_file, vae_file):
        p.write_bytes(b"stub")

    monkeypatch.setattr(native_backend, "protect_host_from_oom", lambda: None)
    monkeypatch.setattr(native_backend, "assert_memory_safe", lambda *_a, **_kw: None)
    monkeypatch.setattr(native_backend, "apply_safe_vram_ceiling", lambda *_a, **_kw: None)
    monkeypatch.setattr(native_backend, "resolve_device_name", lambda _d=None: "cpu")
    monkeypatch.setattr(native_backend, "should_use_tiny_cpu_decode", lambda *_a, **_kw: True)
    monkeypatch.setattr(native_backend, "find_taew21_path", lambda *_a, **_kw: None)

    fake_dit = torch.nn.Linear(2, 2)
    fake_te = SimpleNamespace(tokenizer=None, t5_tokenizer=None)

    if is_video_family:
        meta = {
            "family": "wan22_video",
            "local_kind": "diffusion_model",
            "default_size": 768,
            "default_width": 832,
            "default_height": 480,
            "default_frames": 17,
            "default_fps": 16,
            "default_text_encoder": str(te_file),
            "default_vae": str(vae_file),
        }
        monkeypatch.setattr(native_backend, "load_wan22_ti2v_dit", lambda *_a, **_kw: fake_dit)
        monkeypatch.setattr(native_backend, "load_umt5_xxl", lambda *_a, **_kw: fake_te)
    else:
        meta = {
            "family": "cosmos_image",
            "local_kind": "diffusion_model",
            "default_size": 768,
            "default_frames": 1,
            "default_fps": 16,
            "default_text_encoder": str(te_file),
            "default_vae": str(vae_file),
        }
        monkeypatch.setattr(native_backend, "load_cosmos_image_dit", lambda *_a, **_kw: fake_dit)
        monkeypatch.setattr(native_backend, "load_qwen3_encoder", lambda *_a, **_kw: fake_te)

    monkeypatch.setattr(native_backend, "classify_local_model", lambda _p: meta)

    facade, caps = load_native_local_model(
        str(model_file),
        text_encoder_path=str(te_file),
        vae_path=str(vae_file),
        device="cpu",
    )
    _assert_valid_capabilities(caps)
    assert caps["pipeline_class"] == "NativeLocalPipelineFacade"
    assert caps["is_dit"] is True
    assert caps["is_flow_match"] is True
    assert caps["is_video"] is is_video_family
    assert caps["native_image"] is True
    assert caps["native_mask"] is (not is_video_family)
    assert caps["supports_class_labels"] is False
    assert caps["supports_control_image"] is False
    assert facade.is_video_model is is_video_family


# ---------------------------------------------------------------------------
# 2. PipelineFacade & LocalPipelineFacade conformance
# ---------------------------------------------------------------------------


def test_all_three_facades_satisfy_pipeline_facade_protocol() -> None:
    native_facade = NativeLocalPipelineFacade(
        dit=torch.nn.Linear(2, 2),
        text_encoder=SimpleNamespace(),
        vae=None,
        meta={"family": "cosmos_image"},
        text_encoder_path=None,
        vae_path=None,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    ext_wan_facade = ExternalPipelineFacade(
        model_patcher=SimpleNamespace(model=SimpleNamespace(diffusion_model=torch.nn.Linear(2, 2))),
        clip=SimpleNamespace(),
        vae=SimpleNamespace(),
        meta={"family": "wan"},
        text_encoder_path=None,
        vae_path=None,
    )
    ext_krea_facade = ExternalPipelineFacade(
        model_patcher=SimpleNamespace(model=SimpleNamespace(diffusion_model=torch.nn.Linear(2, 2))),
        clip=SimpleNamespace(),
        vae=SimpleNamespace(),
        meta={"family": "krea2"},
        text_encoder_path=None,
        vae_path=None,
    )
    hosted_facade, _ = load_hosted_model("hosted:pollinations:flux")

    for facade in (native_facade, ext_wan_facade, ext_krea_facade, hosted_facade):
        assert isinstance(facade, PipelineFacade)
        assert isinstance(facade.is_video_model, bool)

    assert isinstance(native_facade, LocalPipelineFacade)
    assert isinstance(ext_wan_facade, LocalPipelineFacade)
    assert isinstance(ext_krea_facade, LocalPipelineFacade)
    assert not isinstance(hosted_facade, LocalPipelineFacade)

    assert ext_wan_facade.is_video_model is True
    assert ext_krea_facade.is_video_model is False
    assert hosted_facade.is_video_model is False


# ---------------------------------------------------------------------------
# 3. External Wan video routing & zero string class-name dispatch in engine.py
# ---------------------------------------------------------------------------


def test_external_wan_routes_with_align_32_and_video_finalization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()

    wan_facade = ExternalPipelineFacade(
        model_patcher=SimpleNamespace(model=SimpleNamespace(diffusion_model=torch.nn.Linear(2, 2))),
        clip=SimpleNamespace(),
        vae=SimpleNamespace(),
        meta={"family": "wan"},
        text_encoder_path=None,
        vae_path=None,
    )
    assert wan_facade.is_video_model is True

    eng.pipe = wan_facade
    eng.model_id = "wan2.2_external.safetensors"
    eng.capabilities = build_backend_capabilities(
        pipeline_class="ExternalLocal(Wan)",
        is_dit=True,
        is_video=True,
        arch="Wan Video DiT",
        family="wan",
        supports_size=True,
    )

    captured_dispatch: list[StreamDispatchRequest] = []

    def _fake_external_stream(dispatch: StreamDispatchRequest) -> tuple[list[list[Image.Image]], int]:
        assert isinstance(dispatch, StreamDispatchRequest)
        captured_dispatch.append(dispatch)
        frames = [Image.new("RGB", (dispatch.width, dispatch.height), (10, 20, 30)) for _ in range(2)]
        return [frames], 4

    events: list[dict[str, Any]] = []
    # 500 -> floor to multiple of 32 is 480 (multiple of 16 would have been 496)
    # 340 -> floor to multiple of 32 is 320 (multiple of 16 would have been 336)
    req = GenerateRequest(
        run_id="ext-wan-video",
        prompt="a sailboat crossing glassy water",
        steps=4,
        width=500,
        height=340,
        grid=1,
        seed=11,
    )

    with patch("ext_backend.run_external_stream", side_effect=_fake_external_stream):
        eng.generate_stream(req, events.append)

    assert len(captured_dispatch) == 1
    assert captured_dispatch[0].width == 480
    assert captured_dispatch[0].height == 320

    run_starts = [e for e in events if e.get("type") == "run_start"]
    assert len(run_starts) == 1
    assert run_starts[0]["is_video"] is True
    assert run_starts[0]["width"] == 480
    assert run_starts[0]["height"] == 320

    final_steps = [e for e in events if e.get("type") == "step" and e.get("stage") == "final"]
    assert len(final_steps) == 1
    assert "pil_videos" in final_steps[0]
    assert len(final_steps[0]["pil_videos"]) == 1

    completes = [e for e in events if e.get("type") == "run_complete"]
    assert len(completes) == 1
    assert completes[0]["is_video"] is True


def test_engine_has_no_string_classname_pipe_dispatch() -> None:
    engine_src = (REPO_ROOT / "engine.py").read_text(encoding="utf-8")
    assert "type(self.pipe).__name__" not in engine_src
    assert native_runtime.StreamDispatchRequest is backend_contracts.StreamDispatchRequest


# ---------------------------------------------------------------------------
# 4. run_hosted_stream StreamDispatchRequest & legacy compatibility
# ---------------------------------------------------------------------------


def test_run_hosted_stream_accepts_dispatch_request_and_legacy_args(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        hosted_backend.requests,
        "get",
        lambda *_a, **_kw: _FakeResponse(status_code=200, content=_png_bytes((20, 160, 90), (64, 64))),
    )
    facade, caps = load_hosted_model("hosted:pollinations:flux")
    req = GenerateRequest(run_id="hosted-contract", prompt="aurora borealis", width=512, height=512, seed=5)
    cancel = threading.Event()

    # 1) Positional StreamDispatchRequest
    events_pos: list[dict[str, Any]] = []
    dispatch = StreamDispatchRequest(
        facade=facade,
        caps=caps,
        req=req,
        prompts=["aurora borealis"],
        labels=["Seed 5"],
        seeds=[5],
        width=512,
        height=512,
        input_pil=None,
        mask_pil=None,
        cancel_event=cancel,
        emit=events_pos.append,
    )
    imgs_pos, count_pos = run_hosted_stream(dispatch)
    assert count_pos == 1
    assert len(imgs_pos) == 1 and isinstance(imgs_pos[0], Image.Image)

    # 2) Keyword request=StreamDispatchRequest
    events_kw: list[dict[str, Any]] = []
    dispatch_kw = StreamDispatchRequest(
        facade=facade,
        caps=caps,
        req=req,
        prompts=["aurora borealis"],
        labels=["Seed 5"],
        seeds=[5],
        width=512,
        height=512,
        input_pil=None,
        mask_pil=None,
        cancel_event=cancel,
        emit=events_kw.append,
    )
    imgs_kw, count_kw = run_hosted_stream(request=dispatch_kw)
    assert count_kw == 1
    assert len(imgs_kw) == 1

    # 3) Legacy 10 positional arguments
    events_legacy: list[dict[str, Any]] = []
    imgs_legacy, count_legacy = run_hosted_stream(
        facade,
        caps,
        req,
        ["aurora borealis"],
        ["Seed 5"],
        [5],
        512,
        512,
        cancel,
        events_legacy.append,
    )
    assert count_legacy == 1
    assert len(imgs_legacy) == 1

    # 4) Invalid mixed / missing arguments raise TypeError
    with pytest.raises(TypeError, match="Cannot specify both StreamDispatchRequest"):
        run_hosted_stream(dispatch, caps)
    with pytest.raises(TypeError, match="received StreamDispatchRequest both positionally and via 'request'"):
        run_hosted_stream(dispatch, request=dispatch)
    with pytest.raises(TypeError, match="missing required argument"):
        run_hosted_stream(facade, caps)


def test_engine_dispatches_hosted_runs_with_stream_dispatch_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", torch.float32, False, "Mock CPU"))
    eng = DiffusionEngine()
    eng.load_model("hosted:pollinations:flux", allow_online=True)

    seen: list[StreamDispatchRequest] = []

    def _capture_hosted(dispatch: StreamDispatchRequest) -> tuple[list[Image.Image], int]:
        assert isinstance(dispatch, StreamDispatchRequest)
        seen.append(dispatch)
        return [Image.new("RGB", (dispatch.width, dispatch.height), (0, 0, 0))], 1

    events: list[dict[str, Any]] = []
    req = GenerateRequest(
        run_id="hosted-dispatch",
        prompt="crystal lighthouse",
        width=512,
        height=512,
        grid=1,
        seed=3,
        model_id="hosted:pollinations:flux",
    )
    with patch("engine.run_hosted_stream", side_effect=_capture_hosted):
        eng.generate_stream(req, events.append)

    assert len(seen) == 1
    assert seen[0].facade is eng.pipe
    assert seen[0].input_pil is None
    assert seen[0].mask_pil is None
    assert any(e.get("type") == "run_complete" for e in events)
