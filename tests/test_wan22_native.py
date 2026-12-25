"""Unit tests for native pure-PyTorch Wan 2.2 TI2V-5B GGUF, UMT5-XXL, and 48-ch Wan 2.2 VAE."""
from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from native_runtime import backend
from native_runtime.gguf_loader import (
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q8_0,
    GGUFLinear,
    dequantize_gguf_tensor,
    load_gguf_tensor_raw,
    read_gguf_header,
)
from native_runtime.wan22_dit import (
    Wan22TI2VDiT,
    build_wan22_sigmas,
    detect_wan22_ti2v_arch,
)
from native_runtime.wan22_vae import (
    Wan22Decoder3d,
    Wan22Encoder3d,
    Wan22LatentFormat,
    Wan22VAE,
    latent_to_rgb_48ch_pils,
    latent_video_to_rgb_48ch_u8_gpu,
    patchify_5d,
    unpatchify_5d,
)
from native_runtime.wan_vae import (
    WAN21_LATENT_RGB_16CH,
    WAN21_LATENT_RGB_BIAS,
    Decoder3d,
    Encoder3d,
    ResidualBlock,
    Wan21LatentFormat,
    WanVAE,
    _RGB_PROJ_CACHE,
    _WanLatentFormat,
    _count_cache_layers,
    latent_to_rgb_pils,
)
from resource_guard import compute_video_token_count


def _pack_q8_0(arr: np.ndarray) -> bytes:
    """Pack a float32 array (last dim divisible by 32) into GGML Q8_0 raw bytes."""
    flat = arr.reshape(-1, 32).astype(np.float32)
    out = bytearray()
    for row in flat:
        amax = float(np.max(np.abs(row)))
        scale = np.float16(amax / 127.0 if amax > 0 else 1.0)
        q = np.clip(np.round(row / float(scale)), -127, 127).astype(np.int8)
        out.extend(scale.tobytes())
        out.extend(q.tobytes())
    return bytes(out)


def _write_minimal_gguf(
    path: Path,
    metadata: dict[str, Any],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
) -> None:
    """Write a valid GGUF v3 file with given metadata and raw tensor payloads."""
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(metadata)))

    def w_str(s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    for k, v in metadata.items():
        w_str(k)
        if isinstance(v, str):
            buf.extend(struct.pack("<I", 8))
            w_str(v)
        elif isinstance(v, int):
            buf.extend(struct.pack("<II", 4, v))
        else:
            raise TypeError(type(v))

    alignment = 32
    offset = 0
    payloads: list[bytes] = []
    for name, pt_shape, qtype, raw in tensors:
        w_str(name)
        gguf_dims = tuple(reversed(pt_shape))
        buf.extend(struct.pack("<I", len(gguf_dims)))
        for d in gguf_dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", qtype, offset))
        pad = (alignment - (len(raw) % alignment)) % alignment
        payloads.append(raw + b"\x00" * pad)
        offset += len(raw) + pad

    rem = len(buf) % alignment
    if rem:
        buf.extend(b"\x00" * (alignment - rem))
    for p in payloads:
        buf.extend(p)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def test_gguf_q8_0_roundtrip_and_linear(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.5, size=(16, 64)).astype(np.float32)
    b = rng.normal(0.0, 0.1, size=(16,)).astype(np.float16)
    gguf_path = tmp_path / "toy_q8.gguf"

    _write_minimal_gguf(
        gguf_path,
        {"general.architecture": "wan"},
        [
            ("blocks.0.self_attn.q.weight", (16, 64), GGML_TYPE_Q8_0, _pack_q8_0(w)),
            ("blocks.0.self_attn.q.bias", (16,), GGML_TYPE_F16, b.tobytes()),
        ],
    )

    hdr = read_gguf_header(gguf_path)
    assert hdr.version == 3
    assert hdr.metadata["general.architecture"] == "wan"
    assert hdr.tensors["blocks.0.self_attn.q.weight"].shape == (16, 64)

    with open(gguf_path, "rb") as fh:
        qw, qs, qt = load_gguf_tensor_raw(fh, hdr, hdr.tensors["blocks.0.self_attn.q.weight"])
        bd, bs, bt = load_gguf_tensor_raw(fh, hdr, hdr.tensors["blocks.0.self_attn.q.bias"])

    assert qt == GGML_TYPE_Q8_0
    assert bt == GGML_TYPE_F16
    w_rec = dequantize_gguf_tensor(qw, qs, qt, dtype=torch.float32)
    assert torch.allclose(w_rec, torch.from_numpy(w), atol=0.025)

    lin = GGUFLinear(64, 16, bias=True)
    lin.set_gguf_weight(qw, qs, qt, torch.float32)
    lin.set_bias(dequantize_gguf_tensor(bd, bs, bt, dtype=torch.float32), torch.float32)
    x = torch.randn(2, 5, 64, dtype=torch.float32)
    y = lin(x)
    y_ref = torch.nn.functional.linear(x, w_rec, torch.from_numpy(b.astype(np.float32)))
    assert torch.allclose(y, y_ref, atol=1e-4)


def test_gguf_q4_0_dequantize() -> None:
    # 1 block of 32 elements: low nibbles = 0..15 -> -8..7; high nibbles = 15..0 -> 7..-8
    packed = torch.tensor([(15 - i) << 4 | i for i in range(16)], dtype=torch.uint8).view(1, 16)
    scale = torch.tensor([[0.5]], dtype=torch.float16)
    out = dequantize_gguf_tensor(packed, scale, GGML_TYPE_Q4_0, dtype=torch.float32)
    expected = torch.tensor([((i - 8) * 0.5) for i in range(16)] + [((15 - i - 8) * 0.5) for i in range(16)])
    assert torch.allclose(out[0], expected, atol=1e-3)


def test_wan22_ti2v_dit_forward_t2v_and_i2v() -> None:
    dit = Wan22TI2VDiT(
        in_channels=48,
        out_channels=48,
        dim=96,
        ffn_dim=192,
        num_heads=4,
        num_layers=2,
        text_dim=64,
        freq_dim=32,
        patch_size=(1, 2, 2),
    ).eval()
    # Initialize GGUFLinear weights densely for toy forward pass
    for m in dit.modules():
        if isinstance(m, GGUFLinear):
            w = torch.randn(m.out_features, m.in_features, dtype=torch.float32) * 0.02
            m.set_gguf_weight(w, None, GGML_TYPE_F32, torch.float32)
            if m.bias is not None:
                m.set_bias(torch.zeros(m.out_features, dtype=torch.float32), torch.float32)

    x = torch.randn(1, 48, 3, 4, 6, dtype=torch.float32)
    ctx = torch.randn(1, 8, 64, dtype=torch.float32)

    # T2V uniform timestep (B,)
    out_t2v = dit(x, torch.tensor([500.0]), ctx)
    assert out_t2v.shape == x.shape
    assert torch.isfinite(out_t2v).all()

    # I2V per-frame timestep (B, T_lat) with frame 0 at t=0
    out_i2v = dit(x, torch.tensor([[0.0, 500.0, 500.0]]), ctx)
    assert out_i2v.shape == x.shape
    assert torch.isfinite(out_i2v).all()


def test_wan22_vae_helpers_and_sigmas() -> None:
    x = torch.randn(1, 3, 5, 32, 48)
    xp = patchify_5d(x, 2)
    assert xp.shape == (1, 12, 5, 16, 24)
    xr = unpatchify_5d(xp, 2)
    assert torch.equal(x, xr)

    fmt = Wan22LatentFormat()
    z = torch.randn(1, 48, 3, 8, 12)
    z_in = fmt.process_in(z)
    z_out = fmt.process_out(z_in)
    assert torch.allclose(z, z_out, atol=1e-5)

    pils = latent_to_rgb_48ch_pils(z_in, 192, 128)
    assert len(pils) == 1
    assert pils[0].size == (192, 128)

    u8 = latent_video_to_rgb_48ch_u8_gpu(z_in, 192, 128)
    assert u8.shape == (1, 3, 128, 192, 3)
    assert u8.dtype == torch.uint8

    sigs = build_wan22_sigmas(20, shift=5.0)
    assert sigs.shape == (21,)
    assert float(sigs[0]) == pytest.approx(1.0)
    assert float(sigs[-1]) == 0.0
    assert torch.all(sigs[:-1] > sigs[1:])

    # Wan 2.2 uses 32px spatial stride -> 4x fewer tokens than 16px Cosmos
    assert compute_video_token_count(832, 480, 25, spatial_stride=32) == 7 * (480 // 32) * (832 // 32)
    assert compute_video_token_count(1280, 704, 25, spatial_stride=32) == 7 * 22 * 40


def test_flat_models_root_discovers_wan22_gguf_and_companions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    flat_root = tmp_path / "models"
    flat_root.mkdir(parents=True)

    # Write minimal Wan 2.2 TI2V-5B GGUF header (48 input channels in patch_embedding.weight)
    gguf_path = flat_root / "Wan2.2-TI2V-5B-Q8_0.gguf"
    pe_bytes = np.zeros((3072, 48, 1, 2, 2), dtype=np.float16).tobytes()
    _write_minimal_gguf(
        gguf_path,
        {"general.architecture": "wan"},
        [("patch_embedding.weight", (3072, 48, 1, 2, 2), GGML_TYPE_F16, pe_bytes[:64])],
    )
    (flat_root / "umt5_xxl_fp8_e4m3fn_scaled.safetensors").write_bytes(b"te")
    (flat_root / "wan2.2_vae.safetensors").write_bytes(b"vae")
    (flat_root / "wav2vec2_large_english_fp16.safetensors").write_bytes(b"audio")

    assert detect_wan22_ti2v_arch(gguf_path) is True

    monkeypatch.setattr(backend, "_USER_MODELS_ROOT", flat_root)
    monkeypatch.setattr(backend, "LOCAL_MODEL_DIRS", [flat_root])
    monkeypatch.setattr(backend, "LOCAL_TEXT_ENCODER_DIRS", [])
    monkeypatch.setattr(backend, "LOCAL_VAE_DIRS", [])
    monkeypatch.setattr(backend, "_ARCH_CACHE_PATH", tmp_path / "cache.json")
    backend._reset_arch_cache_memory()

    assets = backend.discover_local_models()
    assert len(assets["models"]) == 1
    m = assets["models"][0]
    assert m["family"] == "wan22_video"
    assert m["native_supported"] is True
    assert m["spatial_stride"] == 32
    assert m["default_text_encoder"] == str(flat_root / "umt5_xxl_fp8_e4m3fn_scaled.safetensors")
    assert m["default_vae"] == str(flat_root / "wan2.2_vae.safetensors")
    assert [te["name"] for te in assets["text_encoders"]] == ["umt5_xxl_fp8_e4m3fn_scaled.safetensors"]
    assert [v["name"] for v in assets["vaes"]] == ["wan2.2_vae.safetensors"]


def test_wan_latent_formats_4d_and_5d_roundtrips() -> None:
    fmt21 = Wan21LatentFormat()
    fmt22 = Wan22LatentFormat()
    assert isinstance(fmt21, _WanLatentFormat)
    assert isinstance(fmt22, _WanLatentFormat)
    assert (fmt21.latent_channels, fmt21.spacial_downscale_ratio) == (16, 8)
    assert (fmt22.latent_channels, fmt22.spacial_downscale_ratio) == (48, 16)

    for fmt, channels in ((fmt21, 16), (fmt22, 48)):
        z4 = torch.randn(2, channels, 6, 8)
        z4_in = fmt.process_in(z4)
        assert z4_in.shape == z4.shape
        assert torch.allclose(fmt.process_out(z4_in), z4, atol=1e-5)

        z5 = torch.randn(2, channels, 3, 6, 8)
        z5_in = fmt.process_in(z5)
        assert z5_in.shape == z5.shape
        assert torch.allclose(fmt.process_out(z5_in), z5, atol=1e-5)


def test_wan_preview_shape_rounding_consistency_and_cache_isolation() -> None:
    # Verify 16-ch preview uses rounded uint8 (not truncated) and matches float reference exactly.
    # Zero latent projects to WAN21_LATENT_RGB_BIAS = (-0.1835, -0.0868, -0.3360):
    # ((bias + 1.0) * 0.5) * 255 = (104.10375, 116.433, 84.66) -> round() gives (104, 116, 85),
    # whereas truncation would have given (104, 116, 84).
    z16 = torch.zeros(1, 16, 64, 64)
    pils16 = latent_to_rgb_pils(z16, 64, 64, max_preview_side=256)
    assert len(pils16) == 1
    assert pils16[0].size == (64, 64)
    arr16 = np.array(pils16[0])
    expected16 = np.round(np.clip((np.array(WAN21_LATENT_RGB_BIAS) + 1.0) * 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    assert np.array_equal(arr16[0, 0], expected16)
    assert int(arr16[0, 0, 2]) == 85

    # Interleave 48-ch and 16-ch previews on the same device to ensure cache keys never collide.
    z48_5d = torch.randn(2, 48, 3, 8, 12)
    pils48 = latent_to_rgb_48ch_pils(z48_5d, 192, 128, max_preview_side=160)
    u8_48 = latent_video_to_rgb_48ch_u8_gpu(z48_5d, 192, 128, max_preview_side=160)
    assert len(pils48) == 2
    assert pils48[0].size == (160, 107)
    assert u8_48.shape == (2, 3, 107, 160, 3)
    assert u8_48.dtype == torch.uint8
    assert np.array_equal(np.array(pils48[0]), u8_48[0, 0].cpu().numpy())
    assert np.array_equal(np.array(pils48[1]), u8_48[1, 0].cpu().numpy())

    # Re-run 16-ch with 5D input and verify cache entry for 16-ch is intact and distinct from 48-ch.
    z16_5d = torch.zeros(1, 16, 2, 64, 64)
    pils16_again = latent_to_rgb_pils(z16_5d, 128, 64, max_preview_side=128)
    assert pils16_again[0].size == (128, 64)
    assert np.array_equal(np.array(pils16_again[0])[0, 0], expected16)
    assert (id(WAN21_LATENT_RGB_16CH), "cpu") in _RGB_PROJ_CACHE


def test_residual_block_checkpoint_key_alignment() -> None:
    block_diff = ResidualBlock(8, 16)
    assert isinstance(block_diff.residual[5], torch.nn.Identity)
    assert set(block_diff.state_dict().keys()) == {
        "residual.0.gamma",
        "residual.2.weight",
        "residual.2.bias",
        "residual.3.gamma",
        "residual.6.weight",
        "residual.6.bias",
        "shortcut.weight",
        "shortcut.bias",
    }

    block_same = ResidualBlock(8, 8)
    assert isinstance(block_same.residual[5], torch.nn.Identity)
    assert set(block_same.state_dict().keys()) == {
        "residual.0.gamma",
        "residual.2.weight",
        "residual.2.bias",
        "residual.3.gamma",
        "residual.6.weight",
        "residual.6.bias",
    }

    block_drop = ResidualBlock(8, 8, dropout=0.1)
    assert isinstance(block_drop.residual[5], torch.nn.Dropout)
    assert set(block_drop.state_dict().keys()) == set(block_same.state_dict().keys())

    tiny_wan21 = WanVAE(dim=8, z_dim=4)
    tiny_wan22 = Wan22VAE(dim=8, dec_dim=8, z_dim=4, dim_mult=(1, 1), num_res_blocks=1, temporal_downsample=(False,))
    assert "encoder.middle.0.residual.6.weight" in tiny_wan21.state_dict()
    assert "encoder.middle.0.residual.6.weight" in tiny_wan22.state_dict()
    assert "decoder.middle.0.residual.6.weight" in tiny_wan22.state_dict()


def test_multi_chunk_causal_cache_parity() -> None:
    torch.manual_seed(0)

    # 1. ResidualBlock multi-chunk parity and cloned cache storage check
    block = ResidualBlock(8, 12).eval()
    x = torch.randn(1, 8, 5, 4, 4)
    with torch.inference_mode():
        y_full = block(x)
        feat_cache: list[Any] = [None, None]
        y_c0 = block(x[:, :, :1], feat_cache=feat_cache, feat_idx=[0])
        y_c1 = block(x[:, :, 1:5], feat_cache=feat_cache, feat_idx=[0])
        y_chunked = torch.cat([y_c0, y_c1], dim=2)
    assert torch.allclose(y_full, y_chunked, atol=1e-5)
    # 4-frame chunk cached only 2 frames; verify cloned tensor does not pin the larger chunk storage.
    assert feat_cache[0].shape[2] == 2
    assert feat_cache[0].untyped_storage().nbytes() == feat_cache[0].numel() * feat_cache[0].element_size()

    # 2. Encoder3d (Wan 2.1) multi-chunk causal-cache parity
    enc21 = Encoder3d(dim=8, z_dim=8, input_channels=3, dim_mult=[1, 1], num_res_blocks=1, temperal_downsample=[False]).eval()
    x21 = torch.randn(1, 3, 5, 8, 8)
    with torch.inference_mode():
        out21_full = enc21(x21)
        cache21: list[Any] = [None] * _count_cache_layers(enc21)
        parts21 = [
            enc21(x21[:, :, :1], feat_cache=cache21, feat_idx=[0]),
            enc21(x21[:, :, 1:3], feat_cache=cache21, feat_idx=[0]),
            enc21(x21[:, :, 3:5], feat_cache=cache21, feat_idx=[0], final=True),
        ]
        out21_chunked = torch.cat([p for p in parts21 if p is not None], dim=2)
    assert out21_full is not None
    assert torch.allclose(out21_full, out21_chunked, atol=1e-5)

    # 3. Wan22Encoder3d multi-chunk causal-cache parity
    enc22 = Wan22Encoder3d(dim=8, z_dim=8, dim_mult=(1, 1), num_res_blocks=1, temporal_downsample=(False,), in_channels=12).eval()
    x22 = torch.randn(1, 12, 5, 8, 8)
    with torch.inference_mode():
        out22_full = enc22(x22)
        cache22: list[Any] = [None] * sum(1 for m in enc22.modules() if isinstance(m, torch.nn.Conv3d))
        parts22 = [
            enc22(x22[:, :, :1], feat_cache=cache22, feat_idx=[0]),
            enc22(x22[:, :, 1:5], feat_cache=cache22, feat_idx=[0]),
        ]
        out22_chunked = torch.cat(parts22, dim=2)
    assert torch.allclose(out22_full, out22_chunked, atol=1e-5)

    # 4. Decoder3d (Wan 2.1) multi-chunk causal-cache parity
    dec21 = Decoder3d(dim=8, z_dim=4, output_channels=3, dim_mult=[1, 1], num_res_blocks=1, temperal_upsample=[False]).eval()
    z21 = torch.randn(1, 4, 3, 4, 4)
    with torch.inference_mode():
        dec21_full = dec21(z21)
        dcache21: list[Any] = [None] * _count_cache_layers(dec21)
        dparts21 = [dec21(z21[:, :, i : i + 1], feat_cache=dcache21, feat_idx=[0]) for i in range(z21.shape[2])]
        dec21_chunked = torch.cat(dparts21, dim=2)
    assert torch.allclose(dec21_full, dec21_chunked, atol=1e-5)

    # 5. Wan22Decoder3d multi-chunk causal-cache parity
    dec22 = Wan22Decoder3d(dim=8, z_dim=4, dim_mult=(1, 1), num_res_blocks=1, temporal_upsample=(False,), out_channels=12).eval()
    z22 = torch.randn(1, 4, 3, 4, 4)
    with torch.inference_mode():
        dec22_full = dec22(z22)
        dcache22: list[Any] = [None] * sum(1 for m in dec22.modules() if isinstance(m, torch.nn.Conv3d))
        dparts22 = [
            dec22(z22[:, :, i : i + 1], feat_cache=dcache22, feat_idx=[0], first_chunk=(i == 0))
            for i in range(z22.shape[2])
        ]
        dec22_chunked = torch.cat(dparts22, dim=2)
    assert torch.allclose(dec22_full, dec22_chunked, atol=1e-5)

    # 6. End-to-end tiny Wan22VAE multi-frame encode & decode
    vae22 = Wan22VAE(dim=8, dec_dim=8, z_dim=4, dim_mult=(1, 1), num_res_blocks=1, temporal_downsample=(False,)).eval()
    vid = torch.randn(1, 3, 5, 16, 16)
    z = vae22.encode(vid)
    assert z.shape == (1, 4, 5, 4, 4)
    rec = vae22.decode(z)
    assert rec.shape == vid.shape
    assert torch.isfinite(rec).all()
