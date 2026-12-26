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


def _max_pil_list_abs_diff(frames_a: list[Image.Image], frames_b: list[Image.Image]) -> int:
    assert len(frames_a) == len(frames_b)
    max_diff = 0
    for im_a, im_b in zip(frames_a, frames_b, strict=True):
        assert im_a.size == im_b.size
        assert im_a.mode == im_b.mode == "RGB"
        arr_a = np.asarray(im_a, dtype=np.int16)
        arr_b = np.asarray(im_b, dtype=np.int16)
        diff = int(np.max(np.abs(arr_a - arr_b)))
        if diff > max_diff:
            max_diff = diff
    return max_diff


@pytest.mark.parametrize("channels", [16, 48])
@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("enhance", [True, False])
@pytest.mark.parametrize("temporal_expand", [True, False])
def test_micro_pure_video_pillow_float_plane_parity(
    monkeypatch: pytest.MonkeyPatch,
    channels: int,
    normalized: bool,
    enhance: bool,
    temporal_expand: bool,
) -> None:
    """Pillow float-plane pure-Python video decode matches scalar reference within 1 LSB across all modes."""
    from native_runtime.tiny_cpu_decode import micro_decoder as md

    rng = np.random.default_rng(1000 + channels * 10 + int(normalized) * 4 + int(enhance) * 2 + int(temporal_expand))
    # Use std=1.5 so enhance=True exercises both in-range and >soft_knee tanh compression pixels
    lat_np = rng.normal(0.0, 1.5, size=(1, channels, 4, 6, 8)).astype(np.float32)
    if not normalized:
        mean = np.asarray(WAN21_LATENTS_MEAN if channels == 16 else WAN22_LATENTS_MEAN, dtype=np.float32).reshape(
            1, channels, 1, 1, 1
        )
        std = np.asarray(WAN21_LATENTS_STD if channels == 16 else WAN22_LATENTS_STD, dtype=np.float32).reshape(
            1, channels, 1, 1, 1
        )
        lat_np = lat_np * std + mean

    dec = MicroCPUColorDecoder(family="auto", enhance=enhance)
    expected_frames = 13 if temporal_expand else 4
    spatial_scale = 8 if channels == 16 else 16
    expected_size = (8 * spatial_scale, 6 * spatial_scale)

    monkeypatch.setattr(md, "np", None)
    got_vids = dec.decode_video_pils(
        lat_np,
        temporal_expand=temporal_expand,
        normalized=normalized,
        enhance=enhance,
    )
    with monkeypatch.context() as m_ref:
        m_ref.setattr(md, "_imagemath_available", lambda: False)
        ref_vids = dec.decode_video_pils(
            lat_np,
            temporal_expand=temporal_expand,
            normalized=normalized,
            enhance=enhance,
        )

    assert len(got_vids) == 1
    assert len(got_vids[0]) == expected_frames
    assert got_vids[0][0].size == expected_size
    assert _max_pil_list_abs_diff(got_vids[0], ref_vids[0]) <= 1


def test_micro_pure_image_pillow_float_plane_parity_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pillow float-plane pure-Python image decode (3D/4D/5D) and Pillow 10.0-10.2 eval fallback stay within 1 LSB."""
    from native_runtime.tiny_cpu_decode import micro_decoder as md

    rng = np.random.default_rng(2026)
    dec = MicroCPUColorDecoder(family="auto", enhance=True)
    monkeypatch.setattr(md, "np", None)

    for shape in ((16, 6, 8), (2, 16, 6, 8), (1, 48, 3, 4, 6)):
        lat_np = rng.normal(0.0, 1.2, size=shape).astype(np.float32)
        for normalized in (True, False):
            got = dec.decode_image_pils(lat_np, normalized=normalized, enhance=True)
            with monkeypatch.context() as m_ref:
                m_ref.setattr(md, "_imagemath_available", lambda: False)
                ref = dec.decode_image_pils(lat_np, normalized=normalized, enhance=True)
            assert _max_pil_list_abs_diff(got, ref) <= 1

    # Verify Pillow 10.0-10.2 ImageMath.eval fallback when lambda_eval is absent
    vid_np = rng.normal(0.0, 0.8, size=(1, 48, 4, 4, 6)).astype(np.float32)
    got_lambda = dec.decode_video_pils(vid_np, temporal_expand=True, normalized=True, enhance=True)

    eval_calls = 0

    def _fake_imagemath_eval(expr: str, **kw: Any) -> Image.Image:
        nonlocal eval_calls
        eval_calls += 1
        # Evaluate the simple addition expression using Pillow 10.3+ lambda_eval under the hood
        keys = [part.strip() for part in expr.split("+")]

        def _fn(a: dict[str, Any]) -> Any:
            acc = a[keys[0]]
            for k in keys[1:]:
                acc = acc + a[k]
            return acc

        return orig_lambda_eval(_fn, **kw)

    orig_lambda_eval = md.ImageMath.lambda_eval
    with monkeypatch.context() as m_eval:
        m_eval.delattr(md.ImageMath, "lambda_eval")
        m_eval.setattr(md.ImageMath, "eval", _fake_imagemath_eval, raising=False)
        got_eval = dec.decode_video_pils(vid_np, temporal_expand=True, normalized=True, enhance=True)

    assert eval_calls > 0
    assert _max_pil_list_abs_diff(got_lambda[0], got_eval[0]) == 0


def test_micro_pure_video_keyframe_bypass_and_no_per_pixel_round(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exact keyframes (frac == 0.0) bypass interpolation and builtins.round is not called per pixel."""
    import builtins

    from native_runtime.tiny_cpu_decode import micro_decoder as md

    rng = np.random.default_rng(77)
    # Small amplitude keeps all projected planes inside [-soft_knee, soft_knee] to also test extrema skip
    lat_np = rng.normal(0.0, 0.15, size=(1, 48, 4, 6, 8)).astype(np.float32)
    dec = MicroCPUColorDecoder(family="wan22", enhance=True)
    monkeypatch.setattr(md, "np", None)

    blend4_calls = 0
    orig_blend4 = md._im_blend4

    def _counting_blend4(*args: Any, **kwargs: Any) -> Image.Image:
        nonlocal blend4_calls
        blend4_calls += 1
        return orig_blend4(*args, **kwargs)

    round_calls = 0
    orig_round = builtins.round

    def _counting_round(*args: Any, **kwargs: Any) -> Any:
        nonlocal round_calls
        round_calls += 1
        return orig_round(*args, **kwargs)

    with (
        monkeypatch.context() as m,
    ):
        m.setattr(md, "_im_blend4", _counting_blend4)
        m.setattr(builtins, "round", _counting_round)
        vids_expanded = dec.decode_video_pils(lat_np, temporal_expand=True, normalized=True, enhance=True)

    # T_lat=4 -> out_t=13 has 4 exact keyframes (0, 4, 8, 12) and 9 interpolated frames * 3 RGB planes = 27 blend4 calls
    assert len(vids_expanded[0]) == 13
    assert blend4_calls == 9 * 3
    assert round_calls == 0

    # Keyframes 0, 4, 8, 12 must match non-expanded projected keyframes identically
    vids_keyframes = dec.decode_video_pils(lat_np, temporal_expand=False, normalized=True, enhance=True)
    assert len(vids_keyframes[0]) == 4
    for kf_idx, out_idx in enumerate((0, 4, 8, 12)):
        assert _max_pil_list_abs_diff([vids_expanded[0][out_idx]], [vids_keyframes[0][kf_idx]]) == 0


