"""Contract tests for the refactored high-arity entrypoints and their frozen parameter dataclasses."""
from __future__ import annotations

import dataclasses
from datetime import datetime
import inspect
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

import ext_backend
import native_runtime
from native_runtime import StreamDispatchRequest
from native_runtime import backend as backend_mod
from native_runtime.backend import run_native_stream
from native_runtime.consistent_char import ConsistentPanelConfig, run_consistent_cosmos_panels
from native_runtime.cosmos_dit import CosmosImageDiT
from native_runtime.sampler import FlowSamplingConfig, VideoSamplingConfig, sample_flow_streaming
from native_runtime.wan22_dit import VideoSamplingConfig as Wan22VideoSamplingConfig
from native_runtime.wan22_dit import sample_wan22_video_streaming
from resource_guard import GuardPolicy, PreflightParams, ResourceGuard, ResourceSnapshot


# ---------------------------------------------------------------------------
# 1. Dataclass immutability, exports, and default value contracts
# ---------------------------------------------------------------------------


def test_dataclasses_are_frozen_and_exported() -> None:
    assert "StreamDispatchRequest" in native_runtime.__all__
    assert native_runtime.StreamDispatchRequest is StreamDispatchRequest
    assert Wan22VideoSamplingConfig is VideoSamplingConfig

    flow_cfg = FlowSamplingConfig(width=512, height=512, steps=8, cfg=4.0)
    assert dataclasses.is_dataclass(flow_cfg)
    assert flow_cfg.sampler_name == "euler"
    assert flow_cfg.half_step_cfg is True
    assert flow_cfg.preview_stage == "both"
    assert flow_cfg.step_delay_ms == 0
    assert flow_cfg.has_fast_tae is False
    assert flow_cfg.use_teacache is False
    assert flow_cfg.denoise_strength == 1.0
    assert flow_cfg.shift == 3.0
    assert flow_cfg.multiplier == 1.0
    assert flow_cfg.liteca_mode == "balanced"
    assert flow_cfg.liteca_config is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        flow_cfg.steps = 12  # type: ignore[misc]

    vid_cfg = VideoSamplingConfig(width=320, height=256, num_frames=5, steps=4, cfg=5.0)
    assert dataclasses.is_dataclass(vid_cfg)
    assert vid_cfg.half_step_cfg is True
    assert vid_cfg.use_teacache is False
    assert vid_cfg.sampler_name is None
    assert vid_cfg.liteca_mode == "balanced"
    assert vid_cfg.liteca_config is None
    assert vid_cfg.shift == 5.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        vid_cfg.num_frames = 9  # type: ignore[misc]

    panel_cfg = ConsistentPanelConfig(
        panel_prompts=("panel 1",),
        character_prompt="hero",
        negative_prompt="",
        seeds=(42,),
    )
    assert dataclasses.is_dataclass(panel_cfg)
    assert panel_cfg.width == 512
    assert panel_cfg.height == 512
    assert panel_cfg.steps == 18
    assert panel_cfg.cfg == 4.5
    assert panel_cfg.consistency == 0.65
    assert panel_cfg.layout_steps == 2
    assert panel_cfg.style == "concat_rope"
    assert panel_cfg.position_free is None
    assert panel_cfg.chunk_size == 2
    assert panel_cfg.run_id == "comic"
    with pytest.raises(dataclasses.FrozenInstanceError):
        panel_cfg.steps = 20  # type: ignore[misc]

    dispatch = StreamDispatchRequest(
        facade=object(),
        caps={},
        req=SimpleNamespace(),
        prompts=["p"],
        labels=["l"],
        seeds=[1],
        width=256,
        height=256,
        input_pil=None,
        mask_pil=None,
        cancel_event=threading.Event(),
        emit=lambda _ev: None,
    )
    assert dataclasses.is_dataclass(dispatch)
    with pytest.raises(dataclasses.FrozenInstanceError):
        dispatch.width = 512  # type: ignore[misc]

    preflight = PreflightParams()
    assert dataclasses.is_dataclass(preflight)
    assert preflight.model_path is None
    assert preflight.model_loaded is False
    assert preflight.width == 512
    assert preflight.height == 512
    assert preflight.grid == 1
    assert preflight.num_frames == 1
    assert preflight.is_video is False
    assert preflight.is_background is False
    assert preflight.snippet_count == 1
    assert preflight.use_liteca is False
    assert preflight.spatial_stride == 16
    with pytest.raises(dataclasses.FrozenInstanceError):
        preflight.width = 1024  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 2. inspect.signature contracts for all seven entrypoints
# ---------------------------------------------------------------------------


def test_entrypoint_signatures() -> None:
    sig_flow = inspect.signature(sample_flow_streaming)
    assert sig_flow.parameters["config"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig_flow.parameters["config"].default is None
    for name in ("dit", "cond_pos", "cond_neg", "seeds", "width", "height", "steps", "cfg", "emit_preview"):
        assert name in sig_flow.parameters

    sig_wan = inspect.signature(sample_wan22_video_streaming)
    assert sig_wan.parameters["config"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig_wan.parameters["config"].default is None
    for name in ("dit", "cond_pos", "cond_neg", "seeds", "num_frames", "steps", "cfg", "shift", "emit_video_preview"):
        assert name in sig_wan.parameters

    sig_panels = inspect.signature(run_consistent_cosmos_panels)
    assert sig_panels.parameters["facade"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert sig_panels.parameters["config"].kind is inspect.Parameter.KEYWORD_ONLY
    for name in ("panel_prompts", "character_prompt", "negative_prompt", "seeds", "reference_pil", "cancel_event", "emit"):
        assert sig_panels.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY

    sig_native = inspect.signature(run_native_stream)
    sig_ext = inspect.signature(ext_backend.run_external_stream)
    assert list(sig_native.parameters.keys()) == list(sig_ext.parameters.keys())
    assert sig_native.parameters["request"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig_native.parameters["request"].default is None

    sig_preflight = inspect.signature(ResourceGuard.check_preflight)
    assert sig_preflight.parameters["action"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert sig_preflight.parameters["params"].kind is inspect.Parameter.KEYWORD_ONLY
    for field in dataclasses.fields(PreflightParams):
        assert sig_preflight.parameters[field.name].kind is inspect.Parameter.KEYWORD_ONLY


# ---------------------------------------------------------------------------
# 3. Runtime equivalence + conflict rejection for all seven entrypoints
# ---------------------------------------------------------------------------


def test_sample_flow_streaming_dataclass_legacy_and_conflict() -> None:
    def dummy_dit(x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return x * 0.1 + cond.mean() * 0.01

    cond_pos = torch.ones((1, 2, 4), dtype=torch.float32)
    cond_neg = torch.zeros((1, 2, 4), dtype=torch.float32)
    cancel = threading.Event()
    previews_cfg: list[tuple[float, str, int, int]] = []
    previews_leg: list[tuple[float, str, int, int]] = []

    cfg = FlowSamplingConfig(
        width=16,
        height=16,
        steps=2,
        cfg=2.0,
        sampler_name="euler",
        half_step_cfg=False,
        preview_stage="denoised",
        step_delay_ms=0,
    )
    out_cfg = sample_flow_streaming(
        dit=dummy_dit,
        cond_pos=cond_pos,
        cond_neg=cond_neg,
        seeds=[123],
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=cancel,
        emit_preview=lambda _lat, step, stage, w, h: previews_cfg.append((step, stage, w, h)),
        config=cfg,
    )
    out_leg = sample_flow_streaming(
        dummy_dit,
        cond_pos,
        cond_neg,
        [123],
        16,
        16,
        2,
        2.0,
        "euler",
        False,
        "denoised",
        0,
        torch.device("cpu"),
        torch.float32,
        cancel,
        lambda _lat, step, stage, w, h: previews_leg.append((step, stage, w, h)),
    )
    torch.testing.assert_close(out_cfg, out_leg)
    assert previews_cfg == previews_leg

    with pytest.raises(TypeError, match="Cannot specify both 'config'"):
        sample_flow_streaming(
            dit=dummy_dit,
            cond_pos=cond_pos,
            cond_neg=cond_neg,
            seeds=[123],
            steps=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
            cancel_event=cancel,
            emit_preview=lambda *_a: None,
            config=cfg,
        )

    with pytest.raises(TypeError, match="missing required argument"):
        sample_flow_streaming(
            dit=dummy_dit,
            cond_pos=cond_pos,
            cond_neg=cond_neg,
            seeds=[123],
            device=torch.device("cpu"),
            dtype=torch.float32,
            cancel_event=cancel,
            emit_preview=lambda *_a: None,
        )


def test_sample_wan22_video_streaming_dataclass_legacy_and_conflict() -> None:
    class _DummyWanDiT:
        def __call__(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            return x * 0.05

    dit = _DummyWanDiT()
    cond_pos = torch.ones((1, 2, 4), dtype=torch.float32)
    cond_neg = torch.zeros((1, 2, 4), dtype=torch.float32)
    cancel = threading.Event()
    previews_cfg: list[tuple[float, str, int, int]] = []
    previews_leg: list[tuple[float, str, int, int]] = []

    cfg = VideoSamplingConfig(
        width=256,
        height=256,
        num_frames=5,
        steps=1,
        cfg=1.0,
        half_step_cfg=False,
        sampler_name="euler",
        shift=5.0,
    )
    out_cfg = sample_wan22_video_streaming(
        dit=dit,  # type: ignore[arg-type]
        cond_pos=cond_pos,
        cond_neg=cond_neg,
        seeds=[9],
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=cancel,
        emit_video_preview=lambda _lat, step, stage, w, h: previews_cfg.append((step, stage, w, h)),
        config=cfg,
    )
    out_leg = sample_wan22_video_streaming(
        dit,  # type: ignore[arg-type]
        cond_pos,
        cond_neg,
        [9],
        256,
        256,
        5,
        1,
        1.0,
        False,
        torch.device("cpu"),
        torch.float32,
        cancel,
        lambda _lat, step, stage, w, h: previews_leg.append((step, stage, w, h)),
        None,
        "euler",
        5.0,
    )
    torch.testing.assert_close(out_cfg, out_leg)
    assert previews_cfg == previews_leg

    with pytest.raises(TypeError, match="Cannot specify both 'config'"):
        sample_wan22_video_streaming(
            dit=dit,  # type: ignore[arg-type]
            cond_pos=cond_pos,
            cond_neg=cond_neg,
            seeds=[9],
            shift=3.0,
            device=torch.device("cpu"),
            dtype=torch.float32,
            cancel_event=cancel,
            emit_video_preview=lambda *_a: None,
            config=cfg,
        )


def test_run_consistent_cosmos_panels_dataclass_legacy_and_conflict() -> None:
    dummy_dit = object.__new__(CosmosImageDiT)
    facade = SimpleNamespace(dit=dummy_dit)
    cfg = ConsistentPanelConfig(
        panel_prompts=(),
        character_prompt="hero",
        negative_prompt="",
        seeds=(),
    )
    assert run_consistent_cosmos_panels(facade, config=cfg) == []
    assert (
        run_consistent_cosmos_panels(
            facade,
            panel_prompts=[],
            character_prompt="hero",
            negative_prompt="",
            seeds=[],
        )
        == []
    )

    with pytest.raises(TypeError, match="Cannot specify both 'config'"):
        run_consistent_cosmos_panels(facade, config=cfg, steps=10)

    with pytest.raises(TypeError, match="missing required keyword-only argument"):
        run_consistent_cosmos_panels(facade)


def test_stream_dispatch_request_native_and_external_contracts() -> None:
    facade = SimpleNamespace(is_wan22_video=True, is_video_model=True)
    cancel = threading.Event()
    emit = lambda _ev: None
    dispatch = StreamDispatchRequest(
        facade=facade,
        caps={"k": 1},
        req=SimpleNamespace(steps=2),
        prompts=["hello"],
        labels=["h"],
        seeds=[1],
        width=256,
        height=256,
        input_pil=None,
        mask_pil=None,
        cancel_event=cancel,
        emit=emit,
    )

    seen: list[StreamDispatchRequest] = []

    def _capture_wan22(arg: StreamDispatchRequest) -> tuple[list[Any], int]:
        seen.append(arg)
        return [], 2

    with patch.object(backend_mod, "_run_wan22_video_stream", side_effect=_capture_wan22):
        assert run_native_stream(dispatch) == ([], 2)
        assert run_native_stream(request=dispatch) == ([], 2)
        assert (
            run_native_stream(
                facade,
                {"k": 1},
                dispatch.req,
                ["hello"],
                ["h"],
                [1],
                256,
                256,
                None,
                None,
                cancel,
                emit,
            )
            == ([], 2)
        )
        assert (
            run_native_stream(
                facade=facade,
                caps={"k": 1},
                req=dispatch.req,
                prompts=["hello"],
                labels=["h"],
                seeds=[1],
                width=256,
                height=256,
                input_pil=None,
                mask_pil=None,
                cancel_event=cancel,
                emit=emit,
            )
            == ([], 2)
        )

    assert len(seen) == 4
    assert all(item == dispatch for item in seen)

    with pytest.raises(TypeError, match="Cannot specify both StreamDispatchRequest"):
        run_native_stream(dispatch, width=512)
    with pytest.raises(TypeError, match="both positionally and via 'request'"):
        run_native_stream(dispatch, request=dispatch)
    with pytest.raises(TypeError, match="Cannot specify both 'request'"):
        run_native_stream(facade=facade, request=dispatch)
    with pytest.raises(TypeError, match="missing required argument"):
        run_native_stream(facade)

    # External stream entrypoint contract (validates resolution before external import)
    with patch.object(ext_backend, "_ensure_external_imported", side_effect=RuntimeError("ext-stop")) as mock_ext:
        with pytest.raises(RuntimeError, match="ext-stop"):
            ext_backend.run_external_stream(dispatch)
        with pytest.raises(RuntimeError, match="ext-stop"):
            ext_backend.run_external_stream(request=dispatch)
        with pytest.raises(RuntimeError, match="ext-stop"):
            ext_backend.run_external_stream(
                facade,
                {"k": 1},
                dispatch.req,
                ["hello"],
                ["h"],
                [1],
                256,
                256,
                None,
                None,
                cancel,
                emit,
            )
        assert mock_ext.call_count == 3

    with pytest.raises(TypeError, match="Cannot specify both StreamDispatchRequest"):
        ext_backend.run_external_stream(dispatch, width=512)


def test_check_preflight_dataclass_legacy_and_conflict() -> None:
    guard = ResourceGuard(policy=GuardPolicy(enabled=True, min_vram_free_gb=2.5, min_ram_avail_gb=4.0))
    snap = ResourceSnapshot(
        timestamp=0.0,
        vram_total_gb=16.0,
        vram_used_gb=2.0,
        vram_free_gb=14.0,
        gpu_busy_pct=10,
        ram_total_gb=32.0,
        ram_avail_gb=20.0,
        ram_used_gb=12.0,
    )
    guard.sample_now = lambda: snap  # type: ignore[method-assign]

    params = PreflightParams(
        model_loaded=True,
        width=640,
        height=384,
        num_frames=17,
        is_video=True,
        use_liteca=True,
        spatial_stride=16,
    )
    dec_cfg = guard.check_preflight("video_gen", params=params)
    dec_leg = guard.check_preflight(
        "video_gen",
        model_loaded=True,
        width=640,
        height=384,
        num_frames=17,
        is_video=True,
        use_liteca=True,
        spatial_stride=16,
    )
    assert dec_cfg == dec_leg
    assert dec_cfg.allowed is True

    with pytest.raises(TypeError, match="Cannot specify both 'params'"):
        guard.check_preflight("video_gen", params=params, width=512)

    with pytest.raises(TypeError, match="params must be a PreflightParams instance"):
        guard.check_preflight("video_gen", params={"width": 512})  # type: ignore[arg-type]


def test_preflight_or_notify_validates_kwargs_into_preflight_params() -> None:
    import magic_mirror

    captured: list[tuple[str, PreflightParams]] = []

    class _FakeGuard:
        def check_preflight(self, action: str, *, params: PreflightParams | None = None) -> Any:
            assert isinstance(params, PreflightParams)
            captured.append((action, params))
            return SimpleNamespace(allowed=True, reason="", suggestion="")

    fake_win = SimpleNamespace(
        engine=SimpleNamespace(pipe=object()),
        guard=_FakeGuard(),
    )
    ok = magic_mirror.MagicMirrorWindow._preflight_or_notify(
        fake_win,  # type: ignore[arg-type]
        "image_gen",
        width=768,
        height=512,
        grid=2,
    )
    assert ok is True
    assert len(captured) == 1
    assert captured[0][0] == "image_gen"
    assert captured[0][1] == PreflightParams(model_loaded=True, width=768, height=512, grid=2)

    # Typo in forwarded kwargs must fail fast with TypeError instead of passing unvalidated **kwargs
    with pytest.raises(TypeError):
        magic_mirror.MagicMirrorWindow._preflight_or_notify(
            fake_win,  # type: ignore[arg-type]
            "image_gen",
            widht=768,
        )


def test_stream_contracts_reexports_and_hosted_import_isolation() -> None:
    import stream_contracts
    from native_runtime import sampler as sampler_mod

    assert backend_mod.StreamDispatchRequest is stream_contracts.StreamDispatchRequest
    assert backend_mod._UNSET is stream_contracts._UNSET
    assert backend_mod._resolve_stream_dispatch_request is stream_contracts._resolve_stream_dispatch_request
    assert sampler_mod.StreamDispatchRequest is stream_contracts.StreamDispatchRequest
    assert sampler_mod._UNSET is stream_contracts._UNSET
    assert sampler_mod._resolve_stream_dispatch_request is stream_contracts._resolve_stream_dispatch_request
    assert native_runtime.StreamDispatchRequest is stream_contracts.StreamDispatchRequest

    repo_root = Path(__file__).resolve().parent.parent
    code = (
        "import sys, hosted_backend; "
        "assert 'torch' not in sys.modules, 'torch imported'; "
        "assert 'numpy' not in sys.modules, 'numpy imported'; "
        "assert hosted_backend.StreamDispatchRequest is not None"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"hosted_backend import check failed: {proc.stderr or proc.stdout}"


def test_new_workflow_dataclasses_are_frozen_and_exported() -> None:
    import engine
    import hosted_backend
    import tabs
    from native_runtime.nano_flow import NanoGenerationConfig
    from tabs.export_service import ExportNameSpec

    assert "NanoGenerationConfig" in native_runtime.__all__
    assert native_runtime.NanoGenerationConfig is NanoGenerationConfig
    assert "ExportNameSpec" in tabs.__all__
    assert tabs.ExportNameSpec is ExportNameSpec

    tile_req = hosted_backend.AiHordeTileRequest(prompt="sunset")
    assert dataclasses.is_dataclass(tile_req)
    with pytest.raises(dataclasses.FrozenInstanceError):
        tile_req.width = 1024  # type: ignore[misc]

    run_meta = engine.StreamRunMetadata(
        display_prompt="sunset",
        grid=1,
        batch_size=1,
        total_steps=4,
        width=512,
        height=512,
        is_video=False,
        seeds=[42],
        labels=["Seed 42"],
    )
    assert dataclasses.is_dataclass(run_meta)
    with pytest.raises(dataclasses.FrozenInstanceError):
        run_meta.grid = 2  # type: ignore[misc]

    step_ev = engine.StreamStepEvent(
        run_id="r1",
        step=1,
        total_steps=4,
        stage="x0",
        decoder="tae",
        elapsed_ms=10,
        step_ms=5,
        is_video=False,
        media=[],
    )
    assert dataclasses.is_dataclass(step_ev)
    with pytest.raises(dataclasses.FrozenInstanceError):
        step_ev.step = 2  # type: ignore[misc]

    run_res = engine.StreamRunResult(
        is_video=False,
        media=[],
        total_steps=4,
        elapsed_ms=40,
        step_ms=5,
        seeds=[42],
        labels=["Seed 42"],
        stage="final",
    )
    assert dataclasses.is_dataclass(run_res)
    with pytest.raises(dataclasses.FrozenInstanceError):
        run_res.total_steps = 8  # type: ignore[misc]

    nano_cfg = NanoGenerationConfig(prompt="alpine lake")
    assert dataclasses.is_dataclass(nano_cfg)
    with pytest.raises(dataclasses.FrozenInstanceError):
        nano_cfg.steps = 12  # type: ignore[misc]

    export_spec = ExportNameSpec(slug_source="alpine lake", ext="png")
    assert dataclasses.is_dataclass(export_spec)
    with pytest.raises(dataclasses.FrozenInstanceError):
        export_spec.ext = "jpg"  # type: ignore[misc]


def test_run_hosted_stream_and_aihorde_tile_contracts() -> None:
    import hosted_backend

    facade, caps = hosted_backend.load_hosted_model("hosted:pollinations:flux")
    cancel = threading.Event()
    events: list[dict[str, Any]] = []
    req = SimpleNamespace(run_id="hosted-contract", negative_prompt="", steps=12, guidance_scale=6.0)
    dispatch = StreamDispatchRequest(
        facade=facade,
        caps=caps,
        req=req,
        prompts=["neon cat"],
        labels=["Seed 7"],
        seeds=[7],
        width=256,
        height=256,
        input_pil=None,
        mask_pil=None,
        cancel_event=cancel,
        emit=events.append,
    )
    fake_img = Image.new("RGB", (256, 256), (12, 34, 56))

    with patch.object(hosted_backend, "_generate_pollinations_tile", return_value=fake_img) as mock_tile:
        imgs_pos, steps_pos = hosted_backend.run_hosted_stream(dispatch)
        imgs_req, steps_req = hosted_backend.run_hosted_stream(request=dispatch)
        imgs_leg_pos, steps_leg_pos = hosted_backend.run_hosted_stream(
            facade,
            {"is_hosted": True},
            req,
            ["neon cat"],
            ["Seed 7"],
            [7],
            256,
            256,
            cancel,
            events.append,
        )
        imgs_leg_kw, steps_leg_kw = hosted_backend.run_hosted_stream(
            facade=facade,
            _capabilities={"is_hosted": True},
            req=req,
            prompts=["neon cat"],
            _labels=["Seed 7"],
            seeds=[7],
            width=256,
            height=256,
            cancel_event=cancel,
            emit=events.append,
        )
        assert mock_tile.call_count == 4

    assert steps_pos == steps_req == steps_leg_pos == steps_leg_kw == 1
    assert all(len(imgs) == 1 and imgs[0].size == (256, 256) for imgs in (imgs_pos, imgs_req, imgs_leg_pos, imgs_leg_kw))

    with pytest.raises(TypeError, match="Cannot specify both StreamDispatchRequest"):
        hosted_backend.run_hosted_stream(dispatch, width=512)
    with pytest.raises(TypeError, match="Cannot specify both StreamDispatchRequest"):
        hosted_backend.run_hosted_stream(dispatch, _capabilities={})
    with pytest.raises(TypeError, match="both positionally and via 'request'"):
        hosted_backend.run_hosted_stream(dispatch, request=dispatch)
    with pytest.raises(TypeError, match="Cannot specify both 'request'"):
        hosted_backend.run_hosted_stream(facade=facade, request=dispatch)
    with pytest.raises(TypeError, match="request must be a StreamDispatchRequest instance"):
        hosted_backend.run_hosted_stream(request={"width": 256})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="missing required argument"):
        hosted_backend.run_hosted_stream(facade)

    # _generate_aihorde_tile contract (dataclass positional, request=, legacy kwargs, conflicts)
    tile_req = hosted_backend.AiHordeTileRequest(
        prompt="neon cat",
        negative_prompt="blurry",
        width=256,
        height=256,
        steps=12,
        cfg=6.0,
        seed=7,
        cancel_event=cancel,
    )
    with patch.object(hosted_backend.requests, "post", side_effect=RuntimeError("stop-post")) as mock_post:
        with pytest.raises(RuntimeError, match="stop-post"):
            hosted_backend._generate_aihorde_tile(tile_req)
        with pytest.raises(RuntimeError, match="stop-post"):
            hosted_backend._generate_aihorde_tile(request=tile_req)
        with pytest.raises(RuntimeError, match="stop-post"):
            hosted_backend._generate_aihorde_tile(
                "neon cat",
                negative_prompt="blurry",
                width=256,
                height=256,
                steps=12,
                cfg=6.0,
                seed=7,
                cancel_event=cancel,
            )
        assert mock_post.call_count == 3

    with pytest.raises(TypeError, match="Cannot specify both AiHordeTileRequest"):
        hosted_backend._generate_aihorde_tile(tile_req, width=512)
    with pytest.raises(TypeError, match="both positionally and via 'request'"):
        hosted_backend._generate_aihorde_tile(tile_req, request=tile_req)
    with pytest.raises(TypeError, match="Cannot specify both 'request'"):
        hosted_backend._generate_aihorde_tile("neon cat", request=tile_req)
    with pytest.raises(TypeError, match="missing required argument"):
        hosted_backend._generate_aihorde_tile("neon cat")


def test_engine_stream_lifecycle_dataclasses_and_legacy_shims() -> None:
    import engine

    eng = engine.DiffusionEngine()
    eng.model_id = "test-model"
    req = engine.GenerateRequest(run_id="r-life", prompt="hello", num_frames=5, fps=12)

    meta = engine.StreamRunMetadata(
        display_prompt="hello",
        grid=1,
        batch_size=1,
        total_steps=4,
        width=256,
        height=256,
        is_video=False,
        seeds=[1],
        labels=["Seed 1"],
    )
    ev_dc: list[dict[str, Any]] = []
    ev_leg: list[dict[str, Any]] = []
    eng._emit_run_start(ev_dc.append, req, meta)
    eng._emit_run_start(
        ev_leg.append,
        req,
        display_prompt="hello",
        grid=1,
        batch_size=1,
        total_steps=4,
        width=256,
        height=256,
        is_video=False,
        seeds=[1],
        labels=["Seed 1"],
    )
    assert ev_dc == ev_leg
    with pytest.raises(TypeError, match="Cannot specify both 'metadata'"):
        eng._emit_run_start(ev_dc.append, req, meta, grid=2)

    step_ev = engine.StreamStepEvent(
        run_id="r-life",
        step=2,
        total_steps=4,
        stage="x0",
        decoder="tae",
        elapsed_ms=20,
        step_ms=10,
        is_video=False,
        media=["img"],
    )
    p_dc = eng._build_step_payload(step_ev)
    p_leg = eng._build_step_payload(
        run_id="r-life",
        step=2,
        total_steps=4,
        stage="x0",
        decoder="tae",
        elapsed_ms=20,
        step_ms=10,
        is_video=False,
        media=["img"],
    )
    assert p_dc == p_leg
    with pytest.raises(TypeError, match="Cannot specify both 'event'"):
        eng._build_step_payload(step_ev, step=3)

    run_res = engine.StreamRunResult(
        is_video=False,
        media=["img"],
        total_steps=4,
        elapsed_ms=40,
        step_ms=10,
        seeds=[1],
        labels=["Seed 1"],
        stage="x0",
        token_maps=None,
    )
    fin_dc: list[dict[str, Any]] = []
    fin_leg: list[dict[str, Any]] = []
    eng._finalize_stream_run(fin_dc.append, req, run_res)
    eng._finalize_stream_run(
        fin_leg.append,
        req,
        is_video=False,
        media=["img"],
        total_steps=4,
        elapsed_ms=40,
        step_ms=10,
        seeds=[1],
        labels=["Seed 1"],
        stage="x0",
        token_maps=None,
    )
    assert fin_dc == fin_leg
    with pytest.raises(TypeError, match="Cannot specify both 'result'"):
        eng._finalize_stream_run(fin_dc.append, req, run_res, stage="final")


def test_nano_generation_config_pipeline_and_wrapper_contracts() -> None:
    from native_runtime.nano_flow import NanoFlowPipeline, NanoGenerationConfig, generate_nano_image

    pipe = NanoFlowPipeline()
    cfg = NanoGenerationConfig(
        prompt="sunrise over calm lake",
        negative_prompt="blurry",
        width=64,
        height=64,
        steps=1,
        cfg=2.0,
        seed=11,
        sampler="euler",
        shift=3.0,
        strict_latent_decode=True,
    )

    res_pos = pipe.generate(cfg)
    res_req = pipe.generate(request=cfg)
    res_cfg = pipe.generate(config=cfg)
    res_leg_pos = pipe.generate("sunrise over calm lake", width=64, height=64, steps=1, cfg=2.0, seed=11, sampler="euler", negative_prompt="blurry", strict_latent_decode=True)
    res_leg_kw = pipe.generate(
        prompt="sunrise over calm lake",
        negative_prompt="blurry",
        width=64,
        height=64,
        steps=1,
        cfg=2.0,
        seed=11,
        sampler="euler",
        shift=3.0,
        strict_latent_decode=True,
    )
    expected_bytes = res_pos.image.tobytes()
    assert res_req.image.tobytes() == expected_bytes
    assert res_cfg.image.tobytes() == expected_bytes
    assert res_leg_pos.image.tobytes() == expected_bytes
    assert res_leg_kw.image.tobytes() == expected_bytes

    with pytest.raises(TypeError, match="Cannot specify both NanoGenerationConfig"):
        pipe.generate(cfg, width=128)
    with pytest.raises(TypeError, match="both positionally and via 'request'"):
        pipe.generate(cfg, request=cfg)
    with pytest.raises(TypeError, match="Cannot specify both 'request'"):
        pipe.generate(prompt="sunrise", request=cfg)
    with pytest.raises(TypeError, match="via both 'config' and 'request'"):
        pipe.generate(config=cfg, request=cfg)
    with pytest.raises(TypeError, match="missing required argument"):
        pipe.generate()

    # One-shot generate_nano_image wrapper contracts
    wrap_pos = generate_nano_image(cfg)
    wrap_req = generate_nano_image(request=cfg)
    wrap_leg_pos = generate_nano_image(
        "sunrise over calm lake",
        negative_prompt="blurry",
        width=64,
        height=64,
        steps=1,
        cfg=2.0,
        seed=11,
        sampler="euler",
        strict_latent_decode=True,
    )
    wrap_leg_kw = generate_nano_image(
        prompt="sunrise over calm lake",
        negative_prompt="blurry",
        width=64,
        height=64,
        steps=1,
        cfg=2.0,
        seed=11,
        sampler="euler",
        strict_latent_decode=True,
    )
    assert wrap_pos.image.tobytes() == expected_bytes
    assert wrap_req.image.tobytes() == expected_bytes
    assert wrap_leg_pos.image.tobytes() == expected_bytes
    assert wrap_leg_kw.image.tobytes() == expected_bytes

    with pytest.raises(TypeError, match="Cannot specify both NanoGenerationConfig"):
        generate_nano_image(cfg, steps=4)
    with pytest.raises(TypeError, match="both positionally and via 'request'"):
        generate_nano_image(cfg, request=cfg)
    with pytest.raises(TypeError, match="Cannot specify both 'request'"):
        generate_nano_image("sunrise", request=cfg)
    with pytest.raises(TypeError, match="missing required argument"):
        generate_nano_image()


def test_export_name_spec_filename_and_path_contracts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tabs import export_service
    from tabs.export_service import (
        CATEGORY_IMAGES,
        ExportNameSpec,
        build_export_filename,
        build_export_path,
    )

    ts = datetime(2026, 5, 14, 9, 8, 7)
    spec = ExportNameSpec(
        slug_source="Neon Samurai Portrait",
        ext=".PNG",
        seed=4242,
        prefix="batch",
        suffix="tile2",
        timestamp=ts,
        fallback="magic_mirror",
        max_slug_len=40,
    )
    expected_name = "batch_neon_samurai_portrait_tile2_seed4242_20260514_090807.png"

    assert build_export_filename(spec) == expected_name
    assert build_export_filename(request=spec) == expected_name
    assert build_export_filename(spec=spec) == expected_name
    assert (
        build_export_filename(
            "Neon Samurai Portrait",
            ".PNG",
            seed=4242,
            prefix="batch",
            suffix="tile2",
            timestamp=ts,
        )
        == expected_name
    )
    assert (
        build_export_filename(
            slug_source="Neon Samurai Portrait",
            ext=".PNG",
            seed=4242,
            prefix="batch",
            suffix="tile2",
            timestamp=ts,
        )
        == expected_name
    )

    with pytest.raises(TypeError, match="Cannot specify both ExportNameSpec"):
        build_export_filename(spec, seed=1)
    with pytest.raises(TypeError, match="both positionally and via 'request'"):
        build_export_filename(spec, request=spec)
    with pytest.raises(TypeError, match="Cannot specify both 'request'"):
        build_export_filename("Neon Samurai Portrait", ".PNG", request=spec)
    with pytest.raises(TypeError, match="via both 'spec' and 'request'"):
        build_export_filename(spec=spec, request=spec)
    with pytest.raises(TypeError, match="missing required argument"):
        build_export_filename("only-slug")

    monkeypatch.setattr(export_service, "get_export_dir", lambda _cat, settings=None: tmp_path)
    expected_path = str(tmp_path / expected_name)

    assert build_export_path(CATEGORY_IMAGES, spec) == expected_path
    assert build_export_path(CATEGORY_IMAGES, request=spec) == expected_path
    assert build_export_path(CATEGORY_IMAGES, spec=spec) == expected_path
    assert (
        build_export_path(
            CATEGORY_IMAGES,
            "Neon Samurai Portrait",
            ".PNG",
            seed=4242,
            prefix="batch",
            suffix="tile2",
            timestamp=ts,
        )
        == expected_path
    )
    assert (
        build_export_path(
            category=CATEGORY_IMAGES,
            slug_source="Neon Samurai Portrait",
            ext=".PNG",
            seed=4242,
            prefix="batch",
            suffix="tile2",
            timestamp=ts,
        )
        == expected_path
    )

    with pytest.raises(TypeError, match="Cannot specify both ExportNameSpec"):
        build_export_path(CATEGORY_IMAGES, spec, seed=1)
    with pytest.raises(TypeError, match="both positionally and via 'request'"):
        build_export_path(CATEGORY_IMAGES, spec, request=spec)
    with pytest.raises(TypeError, match="Cannot specify both 'request'"):
        build_export_path(CATEGORY_IMAGES, "Neon Samurai Portrait", ".PNG", request=spec)
    with pytest.raises(TypeError, match="missing required argument"):
        build_export_path(CATEGORY_IMAGES)

