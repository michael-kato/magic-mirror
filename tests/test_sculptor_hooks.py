from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from safetensors.torch import load_file as load_safetensors

from engine import DiffusionEngine, GenerateRequest
from gpu_accel import has_active_hooks
from native_runtime.backend import NativeLocalPipelineFacade, StreamDispatchRequest
from native_runtime.cosmos_dit import CosmosImageDiT
from native_runtime.cosmos_video import CosmosPredict2VideoDiT
from xray import NegativeLoRASculptor, discover_cross_attn_layers


def _make_cosmos_image_dit(num_blocks: int = 28) -> CosmosImageDiT:
    return CosmosImageDiT(
        in_channels=16,
        out_channels=16,
        model_channels=32,
        num_blocks=num_blocks,
        num_heads=2,
        crossattn_emb_channels=16,
        adaln_lora_dim=16,
        concat_padding_mask=True,
    )


def _make_cosmos_video_dit(num_blocks: int = 28) -> CosmosPredict2VideoDiT:
    return CosmosPredict2VideoDiT(
        in_channels=17,
        out_channels=16,
        model_channels=32,
        num_blocks=num_blocks,
        num_heads=2,
        crossattn_emb_channels=16,
        adaln_lora_dim=16,
        concat_padding_mask=True,
    )


def _add_dummy_lora(sculptor: NegativeLoRASculptor, pipe: object, layer_index: int = 0) -> str:
    layers = discover_cross_attn_layers(pipe)
    layer = layers[layer_index]
    d_out, d_in = layer.to_v.weight.shape
    lora_a = torch.ones((2, d_in), dtype=torch.float32) * 0.05
    lora_b = torch.ones((d_out, 2), dtype=torch.float32) * 0.05
    sculptor.lora_weights[layer.to_v_path] = (lora_a, lora_b)
    return layer.to_v_path


def test_idle_load_registers_zero_hooks() -> None:
    dit = _make_cosmos_image_dit(num_blocks=28)
    pipe = SimpleNamespace(transformer=dit)
    sculptor = NegativeLoRASculptor()

    sculptor.attach(pipe)

    assert sculptor._attached_pipe is pipe
    assert len(sculptor._handles) == 0
    assert not has_active_hooks(dit.blocks)
    assert not has_active_hooks(dit)


def test_active_lora_attaches_and_detaches_on_flags() -> None:
    dit = _make_cosmos_image_dit(num_blocks=4)
    pipe = SimpleNamespace(transformer=dit)
    sculptor = NegativeLoRASculptor()
    _add_dummy_lora(sculptor, pipe, layer_index=0)

    # Active LoRA attaches exactly one hook and modifies output
    sculptor.lora_enabled = True
    sculptor.global_lora_scale = 1.0
    sculptor.attach(pipe)
    assert len(sculptor._handles) == 1
    assert has_active_hooks(dit.blocks)

    x = torch.randn(1, 16, 1, 2, 2)
    t = torch.tensor([0.5])
    ctx = torch.randn(1, 4, 16)
    with torch.inference_mode():
        out_with_lora = dit(x, t, ctx)

    # Disabling lora_enabled detaches hooks
    sculptor.lora_enabled = False
    sculptor.attach(pipe)
    assert len(sculptor._handles) == 0
    assert not has_active_hooks(dit.blocks)

    with torch.inference_mode():
        out_no_lora = dit(x, t, ctx)
    assert not torch.allclose(out_with_lora, out_no_lora)

    # Near-zero global_lora_scale also detaches hooks
    sculptor.lora_enabled = True
    sculptor.global_lora_scale = 0.0
    sculptor.attach(pipe)
    assert len(sculptor._handles) == 0
    assert not has_active_hooks(dit.blocks)


def test_single_layer_head_dampening_attaches_only_target_layer() -> None:
    dit = _make_cosmos_image_dit(num_blocks=28)
    pipe = SimpleNamespace(transformer=dit)
    sculptor = NegativeLoRASculptor()

    sculptor.set_head_scale(layer_idx=5, head_idx=0, scale=0.2)
    sculptor.attach(pipe)

    assert len(sculptor._handles) == 1
    assert has_active_hooks(dit.blocks)

    # Only the single targeted layer's to_v should have a forward hook
    hooked_blocks = [
        idx for idx, blk in enumerate(dit.blocks) if has_active_hooks(blk)
    ]
    assert len(hooked_blocks) == 1

    # Disabling dampen_enabled detaches the hook
    sculptor.dampen_enabled = False
    sculptor.attach(pipe)
    assert len(sculptor._handles) == 0
    assert not has_active_hooks(dit.blocks)


def test_reset_head_scales_detaches_dampening_hooks() -> None:
    dit = _make_cosmos_image_dit(num_blocks=6)
    pipe = SimpleNamespace(transformer=dit)
    sculptor = NegativeLoRASculptor()

    sculptor.set_head_scale(layer_idx=2, head_idx=1, scale=0.1)
    sculptor.attach(pipe)
    assert len(sculptor._handles) == 1
    assert has_active_hooks(dit.blocks)

    sculptor.reset_head_scales()
    assert len(sculptor._handles) == 0
    assert not has_active_hooks(dit.blocks)

    # When LoRA is also active, reset_head_scales removes only dampening hooks
    _add_dummy_lora(sculptor, pipe, layer_index=0)
    sculptor.set_head_scale(layer_idx=2, head_idx=1, scale=0.1)
    sculptor.attach(pipe)
    assert len(sculptor._handles) == 2

    sculptor.reset_head_scales()
    assert len(sculptor._handles) == 1
    assert has_active_hooks(dit.blocks)


def test_save_lora_lazily_discovers_layers_after_idle_attach(tmp_path: Path) -> None:
    dit = _make_cosmos_image_dit(num_blocks=4)
    pipe = SimpleNamespace(transformer=dit)
    sculptor = NegativeLoRASculptor()

    # Idle attach leaves _layers_cache empty and registers 0 hooks
    sculptor.attach(pipe)
    assert len(sculptor._handles) == 0
    assert len(sculptor._layers_cache) == 0

    # User adjusts head_scales before any generation runs, then exports LoRA
    sculptor.set_head_scale(layer_idx=1, head_idx=0, scale=0.25)
    out_file = sculptor.save_lora(tmp_path / "baked.safetensors", bake_head_dampening=True)

    assert out_file.exists()
    assert len(sculptor._layers_cache) > 0
    saved = load_safetensors(str(out_file))
    assert any(k.endswith(".lora_A.weight") for k in saved)
    assert any(k.endswith(".lora_B.weight") for k in saved)


def test_engine_native_bypass_sculptor_detaches_and_restores() -> None:
    dit = _make_cosmos_image_dit(num_blocks=4)
    facade = object.__new__(NativeLocalPipelineFacade)
    facade.transformer = dit
    facade.is_video_model = False

    engine = DiffusionEngine()
    engine.pipe = facade
    engine.model_id = "cosmos_test.safetensors"
    engine.capabilities = {"arch": "Cosmos Image DiT (Native PyTorch)", "supports_size": True}

    _add_dummy_lora(engine.sculptor, facade, layer_index=0)
    engine.sculptor.set_head_scale(layer_idx=1, head_idx=0, scale=0.2)
    engine.sculptor.attach(facade)
    assert has_active_hooks(dit.blocks)
    assert len(engine.sculptor._handles) == 2

    observed_hooks: list[bool] = []
    observed_handles: list[int] = []

    def fake_run_native_stream(dispatch: StreamDispatchRequest):
        assert isinstance(dispatch, StreamDispatchRequest)
        assert dispatch.facade is facade
        assert dispatch.req is req
        assert callable(dispatch.emit)
        observed_hooks.append(has_active_hooks(dit.blocks))
        observed_handles.append(len(engine.sculptor._handles))
        return [Image.new("RGB", (16, 16))], 1

    events: list[dict] = []
    req = GenerateRequest(run_id="native-bypass", prompt="test prompt", steps=1, grid=1, bypass_sculptor=True)

    with patch("engine.run_native_stream", side_effect=fake_run_native_stream):
        engine.generate_stream(req, events.append)

    assert observed_hooks == [False]
    assert observed_handles == [0]
    # Hooks and flags are restored in finally
    assert engine.sculptor.lora_enabled is True
    assert engine.sculptor.dampen_enabled is True
    assert has_active_hooks(dit.blocks)
    assert len(engine.sculptor._handles) == 2


def test_engine_native_bypass_restores_on_exception() -> None:
    dit = _make_cosmos_image_dit(num_blocks=4)
    facade = object.__new__(NativeLocalPipelineFacade)
    facade.transformer = dit
    facade.is_video_model = False

    engine = DiffusionEngine()
    engine.pipe = facade
    engine.model_id = "cosmos_test.safetensors"
    engine.capabilities = {"arch": "Cosmos Image DiT (Native PyTorch)", "supports_size": True}

    engine.sculptor.set_head_scale(layer_idx=1, head_idx=0, scale=0.2)
    engine.sculptor.attach(facade)
    assert has_active_hooks(dit.blocks)

    events: list[dict] = []
    req = GenerateRequest(run_id="native-exc", prompt="test prompt", steps=1, grid=1, bypass_sculptor=True)

    with patch("engine.run_native_stream", side_effect=RuntimeError("boom")):
        engine.generate_stream(req, events.append)

    assert any(ev.get("type") == "error" for ev in events)
    assert engine.sculptor.dampen_enabled is True
    assert has_active_hooks(dit.blocks)
    assert len(engine.sculptor._handles) == 1


def test_engine_diffusers_bypass_sculptor_detaches_and_restores() -> None:
    dit = _make_cosmos_image_dit(num_blocks=4)

    class DummyScheduler:
        def __init__(self) -> None:
            self.config = SimpleNamespace(prediction_type="epsilon")
            self.timesteps = [1]

        def step(self, *args, **kwargs):
            return SimpleNamespace(prev_sample=args[0])

    observed_hooks: list[bool] = []
    observed_handles: list[int] = []

    class DummyDiffusersPipe:
        def __init__(self, transformer):
            self.transformer = transformer
            self.scheduler = DummyScheduler()

        def __call__(self, **_kwargs):
            observed_hooks.append(has_active_hooks(self.transformer.blocks))
            observed_handles.append(len(engine.sculptor._handles))
            return SimpleNamespace(images=[Image.new("RGB", (16, 16))])

    pipe = DummyDiffusersPipe(dit)
    engine = DiffusionEngine()
    engine.pipe = pipe
    engine.model_id = "dummy-diffusers"
    engine.capabilities = {
        "arch": "DiT",
        "supports_prompt": True,
        "supports_size": True,
        "supports_guidance_scale": True,
        "supports_negative_prompt": False,
        "is_video": False,
    }

    _add_dummy_lora(engine.sculptor, pipe, layer_index=0)
    engine.sculptor.attach(pipe)
    assert has_active_hooks(dit.blocks)

    events: list[dict] = []
    req = GenerateRequest(run_id="diffusers-bypass", prompt="test prompt", steps=1, grid=1, bypass_sculptor=True)
    engine.generate_stream(req, events.append)

    assert observed_hooks == [False]
    assert observed_handles == [0]
    assert engine.sculptor.lora_enabled is True
    assert has_active_hooks(dit.blocks)
    assert len(engine.sculptor._handles) == 1


def test_cosmos_28_block_idle_zero_callbacks_and_compile_eligible() -> None:
    dit = _make_cosmos_image_dit(num_blocks=28)
    pipe = SimpleNamespace(transformer=dit)
    sculptor = NegativeLoRASculptor()
    sculptor.attach(pipe)

    callback_count = 0
    for blk in dit.blocks:
        v_proj = blk.cross_attn.v_proj
        for k, fn in list(v_proj._forward_hooks.items()):
            def _wrapped(m, inp, out, _fn=fn):
                nonlocal callback_count
                callback_count += 1
                return _fn(m, inp, out)
            v_proj._forward_hooks[k] = _wrapped

    x = torch.randn(1, 16, 1, 2, 2)
    t = torch.tensor([0.5])
    ctx = torch.randn(1, 4, 16)
    with torch.inference_mode():
        for _step in range(20):
            dit(x, t, ctx)
            dit(x, t, ctx)

    assert callback_count == 0
    assert len(sculptor._handles) == 0
    assert not has_active_hooks(dit.blocks)

    # Verify compile eligibility matches CosmosImageDiT.forward & CosmosPredict2VideoDiT.forward
    # when MAGIC_MIRROR_COMPILE=1 sets _compile_enabled=True on CUDA
    with patch.dict(os.environ, {"MAGIC_MIRROR_COMPILE": "1"}):
        assert os.environ.get("MAGIC_MIRROR_COMPILE", "0") == "1"
        dit._compile_enabled = True
        has_skv = any(blk.self_attn._shared_kv is not None for blk in dit.blocks)
        use_compiled_image = dit._compile_enabled and (not has_active_hooks(dit.blocks)) and (not has_skv)
        assert use_compiled_image is True

    video_dit = _make_cosmos_video_dit(num_blocks=28)
    video_pipe = SimpleNamespace(transformer=video_dit)
    sculptor.attach(video_pipe)
    assert len(sculptor._handles) == 0
    assert not has_active_hooks(video_dit.blocks)
    video_dit._compile_enabled = True
    use_compiled_video = video_dit._compile_enabled and (not has_active_hooks(video_dit.blocks))
    assert use_compiled_video is True
