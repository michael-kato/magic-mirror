from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from engine import DiffusionEngine, GenerateRequest, _GenerationCancelled
from native_runtime.backend import NativeLocalPipelineFacade


class InterruptProcessingException(Exception):
    """Test double matching ComfyUI/external backend interrupt exception by class name."""


class _DummyScheduler:
    def __init__(self, num_steps: int = 1) -> None:
        self.config = SimpleNamespace(prediction_type="epsilon")
        self.timesteps = list(range(num_steps))

    def step(self, *args, **kwargs):
        sample = args[2] if len(args) > 2 else args[0]
        return SimpleNamespace(prev_sample=sample)


class _DummyDenoiser(torch.nn.Module):
    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return sample


def _make_native_engine(*, is_video: bool = False) -> DiffusionEngine:
    facade = object.__new__(NativeLocalPipelineFacade)
    facade.transformer = _DummyDenoiser()
    facade.is_video_model = is_video

    engine = DiffusionEngine()
    engine.pipe = facade
    engine.model_id = "cosmos_test.safetensors"
    engine.capabilities = {
        "arch": "Cosmos Video DiT" if is_video else "Cosmos Image DiT",
        "supports_size": True,
        "is_video": is_video,
    }
    return engine


def _make_diffusers_engine(
    call_fn,
    *,
    is_video: bool = False,
    num_steps: int = 1,
) -> tuple[DiffusionEngine, object, _DummyScheduler]:
    scheduler = _DummyScheduler(num_steps=num_steps)
    denoiser = _DummyDenoiser()

    class DummyDiffusersPipe:
        def __init__(self) -> None:
            self.transformer = denoiser
            self.scheduler = scheduler

        def __call__(self, prompt=None, num_frames=None, num_inference_steps=None, **_kwargs):
            return call_fn(
                self,
                prompt=prompt,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                **_kwargs,
            )

    pipe = DummyDiffusersPipe()
    engine = DiffusionEngine()
    engine.pipe = pipe
    engine.model_id = "dummy-diffusers"
    engine.capabilities = {
        "arch": "Video DiT" if is_video else "DiT",
        "supports_prompt": True,
        "supports_size": True,
        "supports_guidance_scale": True,
        "supports_negative_prompt": False,
        "is_video": is_video,
    }
    return engine, pipe, scheduler


def _make_video_frames(count: int = 2) -> list[list[Image.Image]]:
    return [[Image.new("RGB", (16, 16), color=(i * 40, 0, 0)) for i in range(count)]]


def test_native_and_diffusers_video_finalization_share_cache_cap_and_fps() -> None:
    cap = DiffusionEngine._MAX_CACHED_RUN_VIDEOS
    assert cap >= 1

    # Native video branch
    native_engine = _make_native_engine(is_video=True)
    for idx in range(cap + 2):
        events: list[dict] = []
        req = GenerateRequest(
            run_id=f"native-vid-{idx}",
            prompt="ocean waves",
            steps=1,
            grid=1,
            fps=24,
        )
        with patch("engine.run_native_stream", return_value=(_make_video_frames(), 1)):
            native_engine.generate_stream(req, events.append)

        final_steps = [e for e in events if e.get("type") == "step" and e.get("stage") == "final"]
        assert len(final_steps) == 1
        assert final_steps[0]["is_video"] is True
        assert final_steps[0]["fps"] == 24
        assert "pil_videos" in final_steps[0]
        assert any(e.get("type") == "run_complete" and e.get("fps") == 24 for e in events)

    assert len(native_engine._last_run_videos) == cap
    assert list(native_engine._last_run_videos.keys()) == [
        f"native-vid-{i}" for i in range(2, cap + 2)
    ]

    # Diffusers video branch
    def fake_video_pipe(_pipe, **_kwargs):
        return SimpleNamespace(frames=_make_video_frames())

    diffusers_engine, _, _ = _make_diffusers_engine(fake_video_pipe, is_video=True)
    for idx in range(cap + 2):
        events = []
        req = GenerateRequest(
            run_id=f"diffusers-vid-{idx}",
            prompt="ocean waves",
            steps=1,
            grid=1,
            fps=24,
        )
        diffusers_engine.generate_stream(req, events.append)

        final_steps = [e for e in events if e.get("type") == "step" and e.get("stage") == "final"]
        assert len(final_steps) == 1
        assert final_steps[0]["is_video"] is True
        assert final_steps[0]["fps"] == 24
        assert "pil_videos" in final_steps[0]
        assert any(e.get("type") == "run_complete" and e.get("fps") == 24 for e in events)

    assert len(diffusers_engine._last_run_videos) == cap
    assert list(diffusers_engine._last_run_videos.keys()) == [
        f"diffusers-vid-{i}" for i in range(2, cap + 2)
    ]


def test_cancellation_parity_across_native_and_diffusers_branches() -> None:
    cases = [
        ("generation_cancelled", lambda _eng: _GenerationCancelled()),
        ("interrupt_processing", lambda _eng: InterruptProcessingException("interrupted")),
        ("cancel_event_during_exc", lambda eng: (eng._cancel_event.set(), RuntimeError("aborted"))[1]),
    ]

    for label, exc_factory in cases:
        # Native branch
        native_engine = _make_native_engine(is_video=False)
        native_events: list[dict] = []

        def _raise_native(*_args, _eng=native_engine, _factory=exc_factory, **_kwargs):
            raise _factory(_eng)

        with patch("engine.run_native_stream", side_effect=_raise_native):
            native_engine.generate_stream(
                GenerateRequest(run_id=f"nat-{label}", prompt="test", steps=1, grid=1),
                native_events.append,
            )

        assert any(e.get("type") == "cancelled" for e in native_events), f"native {label}"
        assert not any(e.get("type") == "error" for e in native_events), f"native {label}"
        assert native_events[-1]["type"] == "status"
        assert native_engine.generating is False

        # Diffusers branch
        diffusers_engine_ref: list[DiffusionEngine] = []

        def _raise_diffusers(_pipe, _factory=exc_factory, _engine_ref=diffusers_engine_ref, **_kwargs):
            raise _factory(_engine_ref[0])

        diffusers_engine, _, scheduler = _make_diffusers_engine(_raise_diffusers, is_video=False)
        orig_step = scheduler.step
        diffusers_engine_ref.append(diffusers_engine)
        diffusers_events: list[dict] = []

        diffusers_engine.generate_stream(
            GenerateRequest(run_id=f"dif-{label}", prompt="test", steps=1, grid=1),
            diffusers_events.append,
        )

        assert any(e.get("type") == "cancelled" for e in diffusers_events), f"diffusers {label}"
        assert not any(e.get("type") == "error" for e in diffusers_events), f"diffusers {label}"
        assert diffusers_events[-1]["type"] == "status"
        assert diffusers_engine.generating is False
        assert scheduler.step == orig_step


def test_post_run_cancel_event_emits_cancelled_without_run_complete() -> None:
    native_engine = _make_native_engine(is_video=False)
    native_events: list[dict] = []

    def _native_set_cancel(*_args, **_kwargs):
        native_engine._cancel_event.set()
        return [Image.new("RGB", (16, 16))], 1

    with patch("engine.run_native_stream", side_effect=_native_set_cancel):
        native_engine.generate_stream(
            GenerateRequest(run_id="nat-post-cancel", prompt="test", steps=1, grid=1),
            native_events.append,
        )

    assert any(e.get("type") == "cancelled" for e in native_events)
    assert not any(e.get("type") == "run_complete" for e in native_events)

    diffusers_engine_ref: list[DiffusionEngine] = []

    def _diffusers_set_cancel(_pipe, **_kwargs):
        diffusers_engine_ref[0]._cancel_event.set()
        return SimpleNamespace(images=[Image.new("RGB", (16, 16))])

    diffusers_engine, _, _ = _make_diffusers_engine(_diffusers_set_cancel, is_video=False)
    diffusers_engine_ref.append(diffusers_engine)
    diffusers_events: list[dict] = []

    diffusers_engine.generate_stream(
        GenerateRequest(run_id="dif-post-cancel", prompt="test", steps=1, grid=1),
        diffusers_events.append,
    )

    assert any(e.get("type") == "cancelled" for e in diffusers_events)
    assert not any(e.get("type") == "run_complete" for e in diffusers_events)


def test_setup_errors_reset_generating_and_emit_error_then_status() -> None:
    # 1. Native setup error (empty prompt without image)
    native_engine = _make_native_engine(is_video=False)
    events: list[dict] = []
    native_engine.generate_stream(
        GenerateRequest(run_id="setup-native", prompt="   ", steps=1, grid=1),
        events.append,
    )
    assert native_engine.generating is False
    assert [e["type"] for e in events] == ["error", "status"]
    assert events[0]["run_id"] == "setup-native"

    # 2. Diffusers _get_active_pipeline setup error
    diffusers_engine, _, _ = _make_diffusers_engine(
        lambda _pipe, **_kwargs: SimpleNamespace(images=[Image.new("RGB", (16, 16))]),
        is_video=False,
    )
    events = []
    with patch.object(diffusers_engine, "_get_active_pipeline", side_effect=RuntimeError("pipe unavailable")):
        diffusers_engine.generate_stream(
            GenerateRequest(run_id="setup-pipe", prompt="hello", steps=1, grid=1),
            events.append,
        )
    assert diffusers_engine.generating is False
    assert [e["type"] for e in events] == ["error", "status"]
    assert events[0]["run_id"] == "setup-pipe"
    assert "pipe unavailable" in events[0]["message"]

    # 3. Diffusers conditioning setup error (empty prompt without image/control)
    events = []
    diffusers_engine.generate_stream(
        GenerateRequest(run_id="setup-cond", prompt="   ", steps=1, grid=1),
        events.append,
    )
    assert diffusers_engine.generating is False
    assert [e["type"] for e in events] == ["error", "status"]
    assert events[0]["run_id"] == "setup-cond"


def test_diffusers_step0_and_intermediate_step_payloads_and_cleanup() -> None:
    def _run_two_step_pipe(pipe, **_kwargs):
        latent = torch.zeros((1, 4, 8, 8))
        pipe.transformer(latent)
        pipe.scheduler.step(latent, 0, latent)
        pipe.scheduler.step(latent, 1, latent)
        return SimpleNamespace(images=[Image.new("RGB", (16, 16))])

    engine, pipe, scheduler = _make_diffusers_engine(_run_two_step_pipe, is_video=False, num_steps=2)
    orig_step = scheduler.step
    events: list[dict] = []

    with patch.object(engine, "_decode_preview", return_value=[Image.new("RGB", (16, 16))]):
        engine.generate_stream(
            GenerateRequest(run_id="steps-test", prompt="forest", steps=2, grid=1),
            events.append,
        )

    step_events = [e for e in events if e.get("type") == "step"]
    assert [e["step"] for e in step_events] == [0, 1, 2]
    assert [e["stage"] for e in step_events] == ["noise", "xt", "final"]
    assert all(e["is_video"] is False and "pil_images" in e for e in step_events)
    assert scheduler.step == orig_step
    assert len(pipe.transformer._forward_pre_hooks) == 0
    assert engine.generating is False
