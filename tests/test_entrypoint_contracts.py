"""Contract tests for the seven refactored high-arity entrypoints and their frozen parameter dataclasses."""
from __future__ import annotations

import dataclasses
import inspect
import threading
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
from native_runtime.cosmos_video import VideoSamplingConfig as CosmosVideoSamplingConfig
from native_runtime.cosmos_video import sample_cosmos_video_streaming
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
    assert CosmosVideoSamplingConfig is VideoSamplingConfig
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

    sig_cosmos = inspect.signature(sample_cosmos_video_streaming)
    assert sig_cosmos.parameters["config"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig_cosmos.parameters["config"].default is None
    for name in ("dit", "cond_pos", "cond_neg", "seeds", "num_frames", "steps", "cfg", "emit_video_preview"):
        assert name in sig_cosmos.parameters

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


def test_sample_cosmos_video_streaming_dataclass_legacy_and_conflict() -> None:
    class _DummyVideoDiT:
        def __call__(
            self,
            x: torch.Tensor,
            t: torch.Tensor,
            cond: torch.Tensor,
            *,
            cond_mask_inv: torch.Tensor | None = None,
            cache_state: Any = None,
            use_cache: bool = False,
            step_idx: int = 0,
            record_anchor: bool = False,
            has_i2v_frame0: bool = False,
        ) -> torch.Tensor:
            return x[:, :16] * 0.05

    dit = _DummyVideoDiT()
    cond_pos = torch.ones((1, 2, 4), dtype=torch.float32)
    cond_neg = torch.zeros((1, 2, 4), dtype=torch.float32)
    cancel = threading.Event()
    previews_cfg: list[tuple[float, str, int, int]] = []
    previews_leg: list[tuple[float, str, int, int]] = []

    cfg = VideoSamplingConfig(
        width=16,
        height=16,
        num_frames=5,
        steps=1,
        cfg=1.0,
        half_step_cfg=False,
        use_teacache=False,
    )
    out_cfg = sample_cosmos_video_streaming(
        dit=dit,  # type: ignore[arg-type]
        cond_pos=cond_pos,
        cond_neg=cond_neg,
        seeds=[7],
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=cancel,
        emit_video_preview=lambda _lat, step, stage, w, h: previews_cfg.append((step, stage, w, h)),
        config=cfg,
    )
    out_leg = sample_cosmos_video_streaming(
        dit,  # type: ignore[arg-type]
        cond_pos,
        cond_neg,
        [7],
        16,
        16,
        5,
        1,
        1.0,
        False,
        False,
        torch.device("cpu"),
        torch.float32,
        cancel,
        lambda _lat, step, stage, w, h: previews_leg.append((step, stage, w, h)),
    )
    torch.testing.assert_close(out_cfg, out_leg)
    assert previews_cfg == previews_leg

    with pytest.raises(TypeError, match="Cannot specify both 'config'"):
        sample_cosmos_video_streaming(
            dit=dit,  # type: ignore[arg-type]
            cond_pos=cond_pos,
            cond_neg=cond_neg,
            seeds=[7],
            num_frames=9,
            device=torch.device("cpu"),
            dtype=torch.float32,
            cancel_event=cancel,
            emit_video_preview=lambda *_a: None,
            config=cfg,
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
    facade = SimpleNamespace(is_wan22_video=False, is_video_model=True)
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

    def _capture_cosmos(arg: StreamDispatchRequest) -> tuple[list[Any], int]:
        seen.append(arg)
        return [], 2

    with patch.object(backend_mod, "_run_cosmos_video_stream", side_effect=_capture_cosmos):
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
