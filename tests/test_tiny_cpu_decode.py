"""Unit, integration, and CLI tests for the tiered tiny CPU decoder (Cosmos 16-ch & Wan 2.2 48-ch)."""
from __future__ import annotations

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
from safetensors.numpy import save_file as st_save_np
from safetensors.torch import save_file as st_save_torch

REPO_ROOT = Path(__file__).resolve().parent.parent

from native_runtime import backend as backend_mod
from native_runtime.taew21 import TAEW21Decoder
from native_runtime.tiny_cpu_decode import (
    WAN21_LATENTS_MEAN,
    WAN21_LATENTS_STD,
    WAN22_LATENTS_MEAN,
    WAN22_LATENTS_STD,
    MicroCPUColorDecoder,
    TieredTinyCPUDecoder,
    TinyCPUTAEDecoder,
    load_tiny_cpu_tae,
    main as cli_main,
    should_use_tiny_cpu_decode,
)
from native_runtime.wan22_dit import Wan22TI2VDiT


def test_zero_torch_import_in_subprocess() -> None:
    """Importing native_runtime.tiny_cpu_decode and running Tier 1 decode must not import torch."""
    code = (
        "import sys, numpy as np\n"
        "from native_runtime.tiny_cpu_decode import MicroCPUColorDecoder, TieredTinyCPUDecoder\n"
        "assert 'torch' not in sys.modules, 'torch was imported unexpectedly!'\n"
        "dec = TieredTinyCPUDecoder(tier='micro')\n"
        "pils, tag = dec.decode_final(np.zeros((1, 16, 8, 8), dtype=np.float32))\n"
        "assert tag == 'tiny_cpu_micro' and pils[0].size == (64, 64)\n"
        "assert 'torch' not in sys.modules\n"
        "print('ZERO_TORCH_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in proc.stdout


def test_micro_decoder_footprint_and_wan21_wan22_shapes() -> None:
    dec = MicroCPUColorDecoder(family="auto", enhance=True)
    # Must be genuinely sub-4 KB static weights
    assert dec.resident_bytes() < 4096

    # 16-ch Cosmos / Wan 2.1 image (normalized vs unnormalized equivalence)
    rng = np.random.default_rng(7)
    z16_norm = rng.normal(0.0, 0.5, size=(2, 16, 16, 20)).astype(np.float32)
    mean16 = np.asarray(WAN21_LATENTS_MEAN, dtype=np.float32).reshape(1, 16, 1, 1)
    std16 = np.asarray(WAN21_LATENTS_STD, dtype=np.float32).reshape(1, 16, 1, 1)
    z16_raw = z16_norm * std16 + mean16

    u8_norm = dec.decode_image_u8(z16_norm, normalized=True, enhance=False)
    u8_raw = dec.decode_image_u8(z16_raw, normalized=False, enhance=False)
    assert u8_norm.shape == (2, 128, 160, 3)
    assert u8_norm.dtype == np.uint8
    np.testing.assert_array_equal(u8_norm, u8_raw)

    # Preview max_side preserves aspect ratio
    pils_prev = dec.decode_image_pils(z16_norm, width=512, height=256, max_side=128, enhance=False)
    assert len(pils_prev) == 2
    assert pils_prev[0].size == (128, 64)

    # 48-ch Wan 2.2 video with Catmull-Rom temporal expansion (5 latent -> 17 frames)
    z48_norm = rng.normal(0.0, 0.5, size=(1, 48, 5, 8, 12)).astype(np.float32)
    mean48 = np.asarray(WAN22_LATENTS_MEAN, dtype=np.float32).reshape(1, 48, 1, 1, 1)
    std48 = np.asarray(WAN22_LATENTS_STD, dtype=np.float32).reshape(1, 48, 1, 1, 1)
    z48_raw = z48_norm * std48 + mean48

    vid_u8 = dec.decode_video_u8(z48_norm, normalized=True, temporal_expand=True)
    vid_u8_raw = dec.decode_video_u8(z48_raw, normalized=False, temporal_expand=True)
    assert vid_u8.shape == (1, 17, 128, 192, 3)
    assert vid_u8.dtype == np.uint8
    np.testing.assert_array_equal(vid_u8, vid_u8_raw)

    # Explicit target_frames override
    vids_25 = dec.decode_video_pils(z48_norm, width=256, height=160, target_frames=25, temporal_expand=True)
    assert len(vids_25) == 1
    assert len(vids_25[0]) == 25
    assert vids_25[0][0].size == (256, 160)

    # Non-expanded preview returns T_lat frames
    vids_lat = dec.decode_video_pils(z48_norm, temporal_expand=False, max_side=96, enhance=False)
    assert len(vids_lat[0]) == 5
    assert max(vids_lat[0][0].size) == 96

    # Rejects unknown channel count cleanly
    with pytest.raises(ValueError, match="Unsupported native latent channel count"):
        dec.decode_image_pils(np.zeros((1, 4, 8, 8), dtype=np.float32))


def test_tier2_int8_tae_compression_accuracy_and_tiling(tmp_path: Path) -> None:
    torch.manual_seed(123)
    base_tae = TAEW21Decoder(latent_channels=16).eval()
    fp32_bytes = sum(p.numel() * p.element_size() for p in base_tae.parameters())

    # Save weights to a temporary taew2_1.safetensors and load through load_tiny_cpu_tae
    tae_file = tmp_path / "taew2_1.safetensors"
    st_save_torch(base_tae.state_dict(), str(tae_file))

    tiny_tae = load_tiny_cpu_tae(
        tae_file,
        quantize_int8=True,
        tile_latent=0,  # single pass first for exact accuracy check
        compute_dtype=torch.float32,
    )
    int8_bytes = tiny_tae.resident_bytes()
    assert tiny_tae.quantized_layers > 10
    # INT8 weight compression must be > 3.5x smaller than FP32 (~10 MB vs ~39.4 MB)
    assert int8_bytes < fp32_bytes * 0.30

    z = torch.randn(1, 16, 12, 12, dtype=torch.float32)
    with torch.inference_mode():
        ref_rgb = base_tae.decode_2d(z).clamp(0.0, 1.0)
    ref_u8 = (ref_rgb.mul(255.0).round().to(torch.uint8).permute(0, 2, 3, 1).numpy())
    got_u8 = tiny_tae.decode_image_u8(z, normalized=True)
    assert got_u8.shape == (1, 96, 96, 3)
    mean_abs_px = float(np.mean(np.abs(got_u8.astype(np.float32) - ref_u8.astype(np.float32))))
    assert mean_abs_px < 1.5

    # Now verify overlap-feathered tiled decoding on a larger latent (24x20 -> 192x160 with tile=12, overlap=4)
    tiled_tae = TinyCPUTAEDecoder(
        base_tae,
        quantize_int8=True,
        tile_latent=12,
        overlap_latent=4,
        compute_dtype=torch.float32,
    )
    z_big = torch.randn(1, 16, 24, 20, dtype=torch.float32)
    tiled_pils = tiled_tae.decode_image_pils(z_big, normalized=True)
    assert len(tiled_pils) == 1
    assert tiled_pils[0].size == (160, 192)

    # Verify TieredTinyCPUDecoder auto-selects Tier 2 for 16-ch and Tier 1 for 48-ch
    tiered = TieredTinyCPUDecoder(family="auto", tae_path=tae_file, tile_latent=12, overlap_latent=4)
    assert tiered.active_tier_name == "tiny_cpu_tae"
    pils_16, tag_16 = tiered.decode_final(z_big)
    assert tag_16 == "tiny_cpu_tae"
    assert pils_16[0].size == (160, 192)

    vids_48, tag_48 = tiered.decode_video_final(np.zeros((1, 48, 3, 4, 6), dtype=np.float32))
    assert tag_48 == "tiny_cpu_micro"
    assert len(vids_48[0]) == 9
    assert vids_48[0][0].size == (96, 64)


def test_should_use_tiny_cpu_decode_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    assert should_use_tiny_cpu_decode("cpu", None) is True
    assert should_use_tiny_cpu_decode("cpu", "latent_rgb") is True
    assert should_use_tiny_cpu_decode("cpu", "vae") is False
    assert should_use_tiny_cpu_decode("cuda", None) is False
    assert should_use_tiny_cpu_decode("cuda", "latent_rgb") is False
    assert should_use_tiny_cpu_decode("cuda", "tiny_cpu") is True

    monkeypatch.setenv("MAGIC_MIRROR_CPU_DECODE", "1")
    assert should_use_tiny_cpu_decode("cuda", "latent_rgb") is True
    assert should_use_tiny_cpu_decode("cuda", "vae") is False


def test_load_native_local_model_cpu_skips_missing_full_vae(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a GPU-less device (no CUDA), load_native_local_model succeeds with ZERO VAE file on disk."""
    model_file = tmp_path / "CosmosTest.safetensors"
    te_file = tmp_path / "qwen_3_06b_base.safetensors"
    model_file.write_bytes(b"stub")
    te_file.write_bytes(b"stub")

    fake_meta = {
        "id": str(model_file),
        "name": model_file.name,
        "family": "cosmos_image",
        "native_supported": True,
        "default_text_encoder": str(te_file),
        "default_vae": None,
        "default_size": 512,
    }

    fake_dit = torch.nn.Linear(4, 4)
    fake_te = SimpleNamespace(t5_tokenizer=None)
    vae_load_called = False

    def _forbid_vae_load(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal vae_load_called
        vae_load_called = True
        raise AssertionError("Full WanVAE must not be eagerly loaded on CPU-only device!")

    monkeypatch.delenv("MAGIC_MIRROR_CPU_DECODE", raising=False)
    monkeypatch.setattr(backend_mod, "LOCAL_VAE_DIRS", [])
    with (
        patch.object(backend_mod, "protect_host_from_oom", return_value=True),
        patch.object(backend_mod, "assert_memory_safe"),
        patch.object(backend_mod, "classify_local_model", return_value=fake_meta),
        patch.object(backend_mod.torch.cuda, "is_available", return_value=False),
        patch.object(backend_mod, "load_cosmos_image_dit", return_value=fake_dit),
        patch.object(backend_mod, "load_qwen3_encoder", return_value=fake_te),
        patch.object(backend_mod, "load_wan_vae", side_effect=_forbid_vae_load),
    ):
        facade, caps = backend_mod.load_native_local_model(str(model_file))

    assert not vae_load_called
    assert facade.vae is None
    assert facade.cpu_decode_default is True
    assert caps["cpu_decode_default"] is True
    assert caps["vae_loaded"] is False
    assert caps["cpu_decode_tier"] == "tiny_cpu_micro"


def test_run_native_image_and_video_stream_without_full_vae() -> None:
    """Both Cosmos Image (16-ch) and Wan 2.2 Video (48-ch) stream and finalize with facade.vae=None."""
    # 1) Cosmos Image 16-ch
    img_facade = SimpleNamespace(
        is_wan22_video=False,
        is_video_model=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        dit=torch.nn.Identity(),
        text_encoder=torch.nn.Identity(),
        vae=None,
        tae=None,
        tae_path=None,
        cpu_decode_default=True,
        cpu_decoder=TieredTinyCPUDecoder(family="wan21", tier="micro"),
        latent_fmt=SimpleNamespace(process_in=lambda x: x, process_out=lambda x: x),
        encode_prompt_cached=lambda _p: torch.zeros((1, 4, 8), dtype=torch.float32),
        _move_only=lambda _k: None,
        _module_on_gpu=lambda _m: False,
    )

    def _fake_img_sampler(**kwargs: Any) -> torch.Tensor:
        lat = torch.randn((1, 16, 1, 32, 32), dtype=torch.float32)
        kwargs["emit_preview"](lat, 1, "x0", 256, 256)
        if kwargs.get("emit_crisp_stage"):
            kwargs["emit_crisp_stage"](lat, 2, "crisp", 256, 256)
        return lat

    img_events: list[dict[str, Any]] = []
    img_req = SimpleNamespace(
        run_id="cpu-img-1",
        steps=2,
        guidance_scale=4.0,
        scheduler="euler",
        negative_prompt="",
        half_step_cfg=False,
        teacache=False,
        liteca_mode="off",
        crisp_stages=True,
        preview_stage="x0",
        preview_decoder="tiny_cpu",
        step_delay_ms=0,
        strength=0.75,
    )
    with patch.object(backend_mod, "sample_flow_streaming", side_effect=_fake_img_sampler):
        pils, steps_done = backend_mod.run_native_stream(
            facade=img_facade,  # type: ignore[arg-type]
            caps={},
            req=img_req,
            prompts=["a red apple"],
            labels=["Seed 1"],
            seeds=[1],
            width=256,
            height=256,
            input_pil=None,
            mask_pil=None,
            cancel_event=threading.Event(),
            emit=img_events.append,
        )

    assert steps_done == 2
    assert len(pils) == 1
    assert pils[0].size == (256, 256)
    assert any(ev.get("decoder") == "tiny_cpu_micro" for ev in img_events)

    # 2) Wan 2.2 Video 48-ch
    class _StubWan22DiT(Wan22TI2VDiT):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)

    vid_facade = SimpleNamespace(
        is_wan22_video=True,
        is_video_model=True,
        device=torch.device("cpu"),
        dtype=torch.float32,
        dit=_StubWan22DiT(),
        vae=None,
        tae=None,
        cpu_decode_default=True,
        cpu_decoder=TieredTinyCPUDecoder(family="wan22", tier="micro"),
        latent_fmt=SimpleNamespace(process_in=lambda x: x, process_out=lambda x: x),
        encode_prompt_cached=lambda _p: torch.zeros((1, 4, 8), dtype=torch.float32),
        _move_only=lambda _k: None,
    )

    def _fake_vid_sampler(**kwargs: Any) -> torch.Tensor:
        lat = torch.randn((1, 48, 5, 16, 16), dtype=torch.float32)
        kwargs["emit_video_preview"](lat, 1, "x0", 256, 256)
        return lat

    vid_events: list[dict[str, Any]] = []
    vid_req = SimpleNamespace(
        run_id="cpu-vid-1",
        steps=2,
        num_frames=17,
        guidance_scale=5.0,
        half_step_cfg=False,
        negative_prompt="",
        scheduler="euler",
        preview_decoder="tiny_cpu",
    )
    with (
        patch.object(backend_mod, "protect_host_from_oom", return_value=True),
        patch.object(backend_mod, "sample_wan22_video_streaming", side_effect=_fake_vid_sampler),
    ):
        vids, vid_steps = backend_mod._run_wan22_video_stream(
            facade=vid_facade,  # type: ignore[arg-type]
            caps={},
            req=vid_req,
            prompts=["ocean waves"],
            labels=["Seed 7"],
            seeds=[7],
            width=256,
            height=256,
            input_pil=None,
            cancel_event=threading.Event(),
            emit=vid_events.append,
        )

    assert vid_steps == 2
    assert len(vids) == 1
    assert len(vids[0]) == 17  # Temporally expanded from 5 latent frames without 1.4 GB Wan22VAE!
    assert vids[0][0].size == (256, 256)
    assert any(ev.get("decoder") == "tiny_cpu_micro" for ev in vid_events)


def test_standalone_cli_image_and_video(tmp_path: Path) -> None:
    # 1) .npy 16-ch image -> .png
    img_lat = tmp_path / "cosmos_lat.npy"
    img_out = tmp_path / "cosmos_out.png"
    np.save(str(img_lat), np.zeros((1, 16, 16, 16), dtype=np.float32))
    assert cli_main([str(img_lat), "-o", str(img_out), "--tier", "micro"]) == 0
    assert img_out.is_file()
    with Image.open(img_out) as im:
        assert im.size == (128, 128)

    # 2) .safetensors 48-ch video -> .gif (distinct frames across time)
    vid_lat = tmp_path / "wan22_lat.safetensors"
    vid_out = tmp_path / "wan22_out.gif"
    rng = np.random.default_rng(42)
    vid_arr = rng.normal(0.0, 0.8, size=(1, 48, 3, 8, 10)).astype(np.float32)
    st_save_np({"latent": vid_arr}, str(vid_lat))
    assert cli_main([str(vid_lat), "-o", str(vid_out), "--frames", "9"]) == 0
    assert vid_out.is_file()
    with Image.open(vid_out) as gif:
        assert getattr(gif, "n_frames", 1) == 9
        assert gif.size == (160, 128)

    # 3) --info --benchmark
    assert cli_main(["--info", "--benchmark", "--tier", "micro"]) == 0


def test_tiled_int8_weight_cache_reuse_bit_exact_and_cleanup() -> None:
    """Multi-tile decode dequantizes each Int8Conv2d once, stays bit-exact, and cleans up on exit/error."""
    import contextlib

    torch.manual_seed(77)
    base_tae = TAEW21Decoder(latent_channels=16).eval()
    tiled_tae = TinyCPUTAEDecoder(
        base_tae,
        quantize_int8=True,
        tile_latent=12,
        overlap_latent=4,
        compute_dtype=torch.float32,
    )
    assert tiled_tae.quantized_layers == 31
    assert len(tiled_tae._int8_layers) == tiled_tae.quantized_layers
    assert all(layer._cached_weight is None for layer in tiled_tae._int8_layers)

    resident_before = tiled_tae.resident_bytes()
    state_keys_before = set(tiled_tae.model.state_dict().keys())

    # 24x20 latent with tile=12, overlap=4 -> 3x2 = 6 spatial tiles
    z_multi = torch.randn(1, 16, 24, 20, dtype=torch.float32)

    int8_cls = type(tiled_tae._int8_layers[0])
    orig_dequant = int8_cls._dequantize_weight
    call_counts: dict[int, int] = {}

    def _counting_dequant(self: Any) -> torch.Tensor:
        call_counts[id(self)] = call_counts.get(id(self), 0) + 1
        return orig_dequant(self)

    # 1) Cached multi-tile decode: exactly 1 dequantization per Int8Conv2d layer
    with patch.object(int8_cls, "_dequantize_weight", _counting_dequant):
        with torch.inference_mode():
            cached_f32 = tiled_tae._decode_2d_tiled_f32(z_multi)
        cached_u8 = tiled_tae.decode_image_u8(z_multi, normalized=True)

    # Two multi-tile decodes above -> each layer dequantized once per decode (2 total)
    assert len(call_counts) == tiled_tae.quantized_layers
    assert all(count == 2 for count in call_counts.values())
    assert all(layer._cached_weight is None for layer in tiled_tae._int8_layers)
    assert tiled_tae.resident_bytes() == resident_before
    assert set(tiled_tae.model.state_dict().keys()) == state_keys_before

    # 2) Bit-exact match against uncached tiled decode (with caching disabled)
    @contextlib.contextmanager
    def _noop_cache() -> Any:
        yield

    uncached_calls = 0

    def _counting_uncached(self: Any) -> torch.Tensor:
        nonlocal uncached_calls
        uncached_calls += 1
        return orig_dequant(self)

    with (
        patch.object(tiled_tae, "_cached_dequantized_weights", _noop_cache),
        patch.object(int8_cls, "_dequantize_weight", _counting_uncached),
    ):
        with torch.inference_mode():
            uncached_f32 = tiled_tae._decode_2d_tiled_f32(z_multi)
        uncached_u8 = tiled_tae.decode_image_u8(z_multi, normalized=True)

    # 6 tiles * 31 layers * 2 decodes = 372 uncached dequant calls
    assert uncached_calls == 6 * tiled_tae.quantized_layers * 2
    assert torch.equal(cached_f32, uncached_f32)
    np.testing.assert_array_equal(cached_u8, uncached_u8)

    # 3) Single-tile fast path remains uncached during decode_2d
    z_single = torch.randn(1, 16, 8, 8, dtype=torch.float32)
    observed_cached_in_single: list[bool] = []
    orig_decode_2d = tiled_tae.model.decode_2d

    def _spy_single_decode(x: torch.Tensor) -> torch.Tensor:
        observed_cached_in_single.append(any(layer._cached_weight is not None for layer in tiled_tae._int8_layers))
        return orig_decode_2d(x)

    with patch.object(tiled_tae.model, "decode_2d", side_effect=_spy_single_decode):
        _ = tiled_tae.decode_image_u8(z_single, normalized=True)
    assert observed_cached_in_single == [False]
    assert all(layer._cached_weight is None for layer in tiled_tae._int8_layers)

    # 4) Exception mid-frame still clears every cached weight via finally
    tiles_seen = 0

    def _failing_decode(x: torch.Tensor) -> torch.Tensor:
        nonlocal tiles_seen
        tiles_seen += 1
        assert all(layer._cached_weight is not None for layer in tiled_tae._int8_layers)
        if tiles_seen == 2:
            raise RuntimeError("simulated mid-frame cancellation")
        return orig_decode_2d(x)

    with patch.object(tiled_tae.model, "decode_2d", side_effect=_failing_decode):
        with pytest.raises(RuntimeError, match="simulated mid-frame cancellation"):
            tiled_tae.decode_image_u8(z_multi, normalized=True)

    assert tiles_seen == 2
    assert all(layer._cached_weight is None for layer in tiled_tae._int8_layers)
    assert tiled_tae.resident_bytes() == resident_before

    # 5) quantize_int8=False leaves _int8_layers empty and multi-tile decode acts as no-op
    fp32_tae = TinyCPUTAEDecoder(
        TAEW21Decoder(latent_channels=16).eval(),
        quantize_int8=False,
        tile_latent=12,
        overlap_latent=4,
        compute_dtype=torch.float32,
    )
    assert fp32_tae.quantized_layers == 0
    assert fp32_tae._int8_layers == []
    fp32_u8 = fp32_tae.decode_image_u8(z_multi, normalized=True)
    assert fp32_u8.shape == (1, 192, 160, 3)


def _reference_unpruned_decode_video(model: TAEW21Decoder, z_5d: torch.Tensor) -> torch.Tensor:
    """Independent baseline unpruned NCHW single-pass reference matching pre-streaming TAEW21Decoder."""
    from native_runtime.taew21 import MemBlock, TGrow

    b, c, t_lat, h, w = z_5d.shape
    x = z_5d.permute(0, 2, 1, 3, 4).reshape(b * t_lat, c, h, w).contiguous()
    cur_t = t_lat
    with torch.inference_mode():
        for layer in model.decoder:
            if isinstance(layer, MemBlock):
                ch, hh, ww = x.shape[1], x.shape[2], x.shape[3]
                x_bt = x.view(b, cur_t, ch, hh, ww)
                past = torch.cat([torch.zeros_like(x_bt[:, :1]), x_bt[:, :-1]], dim=1).reshape_as(x)
                x = layer(x, past)
            elif isinstance(layer, TGrow):
                ch, hh, ww = x.shape[1], x.shape[2], x.shape[3]
                y = layer.conv(x)
                cur_t *= layer.stride
                x = y.view(b, cur_t, ch, hh, ww).reshape(b * cur_t, ch, hh, ww)
            else:
                x = layer(x)
        out = x.view(b, cur_t, 3, x.shape[-2], x.shape[-1])
        out = out[:, 3:] if cur_t > 3 else out[:, -1:]
        return out.clamp_(0.0, 1.0)


@pytest.mark.parametrize("t_lat", [2, 4, 7])
def test_streaming_video_decode_numerical_parity(t_lat: int) -> None:
    """Untiled streaming decode (chunk_t_lat=1 and 2) matches unpruned single-pass FP32 within < 1e-5."""
    torch.manual_seed(100 + t_lat)
    base_tae = TAEW21Decoder(latent_channels=16).eval()
    z = torch.randn(1, 16, t_lat, 8, 8, dtype=torch.float32)

    ref = _reference_unpruned_decode_video(base_tae, z)
    assert ref.shape == (1, 4 * t_lat - 3, 3, 64, 64)

    # Full-sequence pruned decode_video (NCHW) matches unpruned reference
    pruned_nchw = base_tae.decode_video(z)
    assert (pruned_nchw - ref).abs().max().item() < 1e-5

    # Untiled FP32 TinyCPUTAEDecoder (channels_last) streaming with chunk_t_lat=1 and chunk_t_lat=2
    for chunk_t in (1, 2):
        tae_fp32 = TinyCPUTAEDecoder(
            TAEW21Decoder(latent_channels=16).eval(),
            quantize_int8=False,
            tile_latent=0,
            chunk_t_lat=chunk_t,
            compute_dtype=torch.float32,
        )
        tae_fp32.model.load_state_dict(base_tae.state_dict(), strict=True)
        tae_fp32.model.to(memory_format=torch.channels_last)
        with torch.inference_mode():
            streamed = tae_fp32._decode_video_tiled_f32(z)
        assert streamed.shape == ref.shape
        assert (streamed - ref).abs().max().item() < 1e-5

    # Untiled INT8 TinyCPUTAEDecoder streaming matches FP32 reference within < 1.5 mean abs px
    tae_int8 = TinyCPUTAEDecoder(
        TAEW21Decoder(latent_channels=16).eval(),
        quantize_int8=False,
        tile_latent=0,
        chunk_t_lat=1,
        compute_dtype=torch.float32,
    )
    tae_int8.model.load_state_dict(base_tae.state_dict(), strict=True)
    tae_int8 = TinyCPUTAEDecoder(
        tae_int8.model,
        quantize_int8=True,
        tile_latent=0,
        chunk_t_lat=1,
        compute_dtype=torch.float32,
    )
    pils = tae_int8.decode_video_pils(z, normalized=True)
    assert len(pils) == 1
    assert len(pils[0]) == 4 * t_lat - 3
    got_u8 = np.stack([np.asarray(im, dtype=np.uint8) for im in pils[0]], axis=0)
    ref_u8 = ref[0].mul(255.0).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
    mean_abs_px = float(np.mean(np.abs(got_u8.astype(np.float32) - ref_u8.astype(np.float32))))
    assert mean_abs_px < 1.5

    # Invalid mem_states length raises ValueError
    with pytest.raises(ValueError, match="Expected 9 MemBlock carry states"):
        base_tae.decode_video_chunk(z[:, :, :1], mem_states=[None, None])


def test_tiled_video_decode_visual_parity_and_batch_support() -> None:
    """Overlap-feathered tiled video decode matches untiled FP32 reference within < 2.0 mean abs px."""
    torch.manual_seed(2026)
    base_tae = TAEW21Decoder(latent_channels=16).eval()
    z = torch.randn(1, 16, 3, 24, 20, dtype=torch.float32)

    ref = _reference_unpruned_decode_video(base_tae, z)
    ref_u8 = ref.mul(255.0).round().to(torch.uint8).permute(0, 1, 3, 4, 2).numpy()
    assert ref_u8.shape == (1, 9, 192, 160, 3)

    tae_copy = TAEW21Decoder(latent_channels=16).eval()
    tae_copy.load_state_dict(base_tae.state_dict(), strict=True)
    tiled_tae = TinyCPUTAEDecoder(
        tae_copy,
        quantize_int8=True,
        tile_latent=12,
        overlap_latent=4,
        chunk_t_lat=1,
        compute_dtype=torch.float32,
    )
    vids = tiled_tae.decode_video_pils(z, normalized=True)
    assert len(vids) == 1
    assert len(vids[0]) == 9
    assert vids[0][0].size == (160, 192)

    got_u8 = np.stack([np.asarray(im, dtype=np.uint8) for im in vids[0]], axis=0)[None, ...]
    assert got_u8.shape == (1, 9, 192, 160, 3)
    mean_abs_px = float(np.mean(np.abs(got_u8.astype(np.float32) - ref_u8.astype(np.float32))))
    assert mean_abs_px < 2.0

    # Verify T_lat == 1 continues routing to decode_image_pils
    with patch.object(tiled_tae, "decode_image_pils", wraps=tiled_tae.decode_image_pils) as spy_img:
        vids_t1 = tiled_tae.decode_video_pils(z[:, :, :1], normalized=True)
    assert spy_img.call_count == 1
    assert len(vids_t1) == 1 and len(vids_t1[0]) == 1

    # Verify B=2 batch parity for streaming chunk decode
    z_b2 = torch.randn(2, 16, 2, 8, 8, dtype=torch.float32)
    ref_b2 = _reference_unpruned_decode_video(base_tae, z_b2)
    fp32_b2 = TinyCPUTAEDecoder(
        TAEW21Decoder(latent_channels=16).eval(),
        quantize_int8=False,
        tile_latent=0,
        chunk_t_lat=1,
        compute_dtype=torch.float32,
    )
    fp32_b2.model.load_state_dict(base_tae.state_dict(), strict=True)
    fp32_b2.model.to(memory_format=torch.channels_last)
    with torch.inference_mode():
        got_b2 = fp32_b2._decode_video_tiled_f32(z_b2)
    assert got_b2.shape == (2, 5, 3, 64, 64)
    assert (got_b2 - ref_b2).abs().max().item() < 1e-5


def test_video_decode_int8_cache_hygiene_and_exception_cleanup() -> None:
    """Multi-tile, multi-chunk video decode dequantizes each Int8Conv2d once and cleans up on error."""
    torch.manual_seed(303)
    base_tae = TAEW21Decoder(latent_channels=16).eval()
    tiled_tae = TinyCPUTAEDecoder(
        base_tae,
        quantize_int8=True,
        tile_latent=12,
        overlap_latent=4,
        chunk_t_lat=1,
        compute_dtype=torch.float32,
    )
    assert tiled_tae.quantized_layers == 31
    resident_before = tiled_tae.resident_bytes()
    state_keys_before = set(tiled_tae.model.state_dict().keys())

    # 24x20 with tile=12, overlap=4 -> 6 spatial tiles; T_lat=3 with chunk_t_lat=1 -> 18 chunk calls
    z_vid = torch.randn(1, 16, 3, 24, 20, dtype=torch.float32)

    int8_cls = type(tiled_tae._int8_layers[0])
    orig_dequant = int8_cls._dequantize_weight
    call_counts: dict[int, int] = {}

    def _counting_dequant(self: Any) -> torch.Tensor:
        call_counts[id(self)] = call_counts.get(id(self), 0) + 1
        return orig_dequant(self)

    with patch.object(int8_cls, "_dequantize_weight", _counting_dequant):
        vids = tiled_tae.decode_video_pils(z_vid, normalized=True)

    assert len(vids[0]) == 9
    assert len(call_counts) == 31
    assert all(count == 1 for count in call_counts.values())
    assert all(layer._cached_weight is None for layer in tiled_tae._int8_layers)
    assert tiled_tae.resident_bytes() == resident_before
    assert set(tiled_tae.model.state_dict().keys()) == state_keys_before

    # Simulated exception mid-video clears all cached weights via finally
    chunks_seen = 0
    orig_chunk = tiled_tae.model.decode_video_chunk

    def _failing_chunk(*args: Any, **kwargs: Any) -> Any:
        nonlocal chunks_seen
        chunks_seen += 1
        assert all(layer._cached_weight is not None for layer in tiled_tae._int8_layers)
        if chunks_seen == 3:
            raise RuntimeError("simulated mid-video cancellation")
        return orig_chunk(*args, **kwargs)

    with patch.object(tiled_tae.model, "decode_video_chunk", side_effect=_failing_chunk):
        with pytest.raises(RuntimeError, match="simulated mid-video cancellation"):
            tiled_tae.decode_video_pils(z_vid, normalized=True)

    assert chunks_seen == 3
    assert all(layer._cached_weight is None for layer in tiled_tae._int8_layers)
    assert tiled_tae.resident_bytes() == resident_before
    assert set(tiled_tae.model.state_dict().keys()) == state_keys_before


def test_video_decode_channels_last_layout_and_stage4_warmup_pruning() -> None:
    """Verify channels_last reaches all 35 Conv2d ops on CPU and Stage 4 prunes 3 warmup frames."""
    torch.manual_seed(404)
    base_tae = TAEW21Decoder(latent_channels=16).eval()
    tiled_tae = TinyCPUTAEDecoder(
        base_tae,
        quantize_int8=True,
        tile_latent=0,
        chunk_t_lat=1,
        compute_dtype=torch.float32,
    )
    int8_cls = type(tiled_tae._int8_layers[0])

    # Register hooks on every nn.Conv2d and Int8Conv2d inside tiled_tae.model
    observed_layouts: dict[str, list[bool]] = {}
    stage4_batch_sizes: list[int] = []
    handles = []

    for name, mod in tiled_tae.model.named_modules():
        if isinstance(mod, (torch.nn.Conv2d, int8_cls)):
            observed_layouts[name] = []

            def _make_hook(mod_name: str) -> Any:
                def _hook(_m: Any, inputs: tuple[torch.Tensor, ...]) -> None:
                    inp = inputs[0]
                    is_cl = inp.is_contiguous(memory_format=torch.channels_last) and not inp.is_contiguous()
                    observed_layouts[mod_name].append(is_cl)
                    if mod_name == "decoder.20":
                        stage4_batch_sizes.append(int(inp.shape[0]))

                return _hook

            handles.append(mod.register_forward_pre_hook(_make_hook(name)))

    try:
        z_vid = torch.randn(1, 16, 3, 8, 8, dtype=torch.float32)
        vids = tiled_tae.decode_video_pils(z_vid, normalized=True)
    finally:
        for h in handles:
            h.remove()

    assert len(vids[0]) == 9
    # All 35 Conv2d/Int8Conv2d modules were invoked and received channels_last activations
    assert len(observed_layouts) == 35
    for name, flags in observed_layouts.items():
        assert len(flags) > 0, f"Conv module {name} was never called"
        assert all(flags), f"Conv module {name} received non-channels_last input: {flags}"

    # Stage 4 warmup pruning: chunk 0 (t0=0, chunk_t_lat=1) runs decoder[20] on 1 frame (not 4),
    # chunks 1 and 2 run decoder[20] on 4 frames each.
    assert stage4_batch_sizes == [1, 4, 4]

    # Contiguous NCHW TAEW21Decoder keeps NCHW activations (no unnecessary channels_last copies)
    nchw_tae = TAEW21Decoder(latent_channels=16).eval()
    nchw_flags: list[bool] = []
    nchw_stage4_b: list[int] = []
    h1 = nchw_tae.decoder[1].register_forward_pre_hook(
        lambda _m, inp: nchw_flags.append(inp[0].is_contiguous() and not inp[0].is_contiguous(memory_format=torch.channels_last))
    )
    h2 = nchw_tae.decoder[20].register_forward_pre_hook(lambda _m, inp: nchw_stage4_b.append(int(inp[0].shape[0])))
    try:
        out_nchw = nchw_tae.decode_video(torch.randn(1, 16, 2, 8, 8, dtype=torch.float32))
    finally:
        h1.remove()
        h2.remove()
    assert out_nchw.shape == (1, 5, 3, 64, 64)
    assert nchw_flags == [True]
    # Full decode_video with T_lat=2 prunes 3 warmup frames -> 5 frames enter decoder[20] (not 8)
    assert nchw_stage4_b == [5]


