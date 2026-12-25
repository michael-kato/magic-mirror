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
from native_runtime.umt5 import FP8Linear, T5LayerNorm
from native_runtime.wan22_dit import (
    Wan22TI2VDiT,
    build_wan22_sigmas,
    detect_wan22_ti2v_arch,
)
from native_runtime.wan22_vae import (
    Wan22LatentFormat,
    latent_to_rgb_48ch_pils,
    latent_video_to_rgb_48ch_u8_gpu,
    patchify_5d,
    unpatchify_5d,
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
    assert lin.qscale is not None
    assert lin.qscale.dtype == torch.float32
    lin.set_bias(dequantize_gguf_tensor(bd, bs, bt, dtype=torch.float32), torch.float32)
    x = torch.randn(2, 5, 64, dtype=torch.float32)
    y = lin(x)
    y_ref = torch.nn.functional.linear(x, w_rec, torch.from_numpy(b.astype(np.float32)))
    assert torch.allclose(y, y_ref, atol=1e-4)

    # Verify target_dtype=bfloat16 stores qscale in bfloat16 and preserves exact parity
    lin_bf16 = GGUFLinear(64, 16, bias=True)
    lin_bf16.set_gguf_weight(qw, qs, qt, torch.bfloat16)
    assert lin_bf16.qscale is not None
    assert lin_bf16.qscale.dtype == torch.bfloat16
    lin_bf16.set_bias(dequantize_gguf_tensor(bd, bs, bt, dtype=torch.bfloat16), torch.bfloat16)
    w_bf16_ref = (
        qw.reshape(16, 2, 32).to(dtype=torch.bfloat16)
        * qs.to(dtype=torch.bfloat16).unsqueeze(-1)
    ).reshape(16, 64)
    w_bf16 = dequantize_gguf_tensor(lin_bf16.qweight, lin_bf16.qscale, qt, dtype=torch.bfloat16)
    assert torch.equal(w_bf16, w_bf16_ref)

    # Fallback casting when activation x.dtype differs from stored qscale.dtype
    y_fallback = lin_bf16(x)  # x is float32 while qscale is bfloat16
    w_fallback_ref = (
        qw.reshape(16, 2, 32).to(dtype=torch.float32)
        * lin_bf16.qscale.to(dtype=torch.float32).unsqueeze(-1)
    ).reshape(16, 64)
    y_fallback_ref = torch.nn.functional.linear(x, w_fallback_ref, lin_bf16.bias.to(dtype=torch.float32))
    assert y_fallback.dtype == torch.float32
    assert torch.allclose(y_fallback, y_fallback_ref, atol=1e-4)

    # Edge cases: caller buffer is not mutated when data.dtype == dtype, and autograd works with scale.requires_grad
    data_f32 = qw.to(torch.float32)
    data_f32_orig = data_f32.clone()
    scale_grad = qs.to(torch.float32).requires_grad_(True)
    w_edge = dequantize_gguf_tensor(data_f32, scale_grad, GGML_TYPE_Q8_0, dtype=torch.float32)
    assert torch.equal(data_f32, data_f32_orig)
    assert w_edge.requires_grad
    w_edge.sum().backward()
    assert scale_grad.grad is not None


def test_gguf_q4_0_dequantize() -> None:
    # 1 block of 32 elements: low nibbles = 0..15 -> -8..7; high nibbles = 15..0 -> 7..-8
    packed = torch.tensor([(15 - i) << 4 | i for i in range(16)], dtype=torch.uint8).view(1, 16)
    scale = torch.tensor([[0.5]], dtype=torch.float16)
    out = dequantize_gguf_tensor(packed, scale, GGML_TYPE_Q4_0, dtype=torch.float32)
    expected = torch.tensor([((i - 8) * 0.5) for i in range(16)] + [((15 - i - 8) * 0.5) for i in range(16)])
    assert torch.allclose(out[0], expected, atol=1e-3)

    # Exact bit-for-bit parity against reference unpack across dtypes + GGUFLinear qscale dtype & fallback
    torch.manual_seed(7)
    packed_rand = torch.randint(0, 256, (8, 32), dtype=torch.uint8)
    scale_rand = torch.randn(8, 2, dtype=torch.float16) * 0.25
    p = packed_rand.reshape(8, 2, 16)
    lo = (p & 0x0F).to(torch.int8) - 8
    hi = ((p >> 4) & 0x0F).to(torch.int8) - 8
    q_int8 = torch.cat([lo, hi], dim=-1)

    for target_dtype in (torch.bfloat16, torch.float32):
        lin = GGUFLinear(64, 8, bias=False)
        lin.set_gguf_weight(packed_rand, scale_rand, GGML_TYPE_Q4_0, target_dtype)
        assert lin.qscale is not None
        assert lin.qscale.dtype == target_dtype

        w_got = dequantize_gguf_tensor(lin.qweight, lin.qscale, GGML_TYPE_Q4_0, dtype=target_dtype)
        w_ref = (q_int8.to(dtype=target_dtype) * scale_rand.to(dtype=target_dtype).unsqueeze(-1)).reshape(8, 64)
        assert torch.equal(w_got, w_ref)

        # Fallback casting when x.dtype differs from qscale.dtype
        other_dtype = torch.float32 if target_dtype == torch.bfloat16 else torch.bfloat16
        x_other = torch.randn(2, 64, dtype=other_dtype)
        y_other = lin(x_other)
        w_other_ref = (q_int8.to(dtype=other_dtype) * lin.qscale.to(dtype=other_dtype).unsqueeze(-1)).reshape(8, 64)
        assert y_other.dtype == other_dtype
        assert torch.allclose(y_other, torch.nn.functional.linear(x_other, w_other_ref), atol=1e-3)

    # Autograd safety when scale.requires_grad is True
    scale_grad = scale_rand.to(torch.float32).requires_grad_(True)
    w_grad = dequantize_gguf_tensor(packed_rand, scale_grad, GGML_TYPE_Q4_0, dtype=torch.float32)
    assert w_grad.requires_grad
    w_grad.sum().backward()
    assert scale_grad.grad is not None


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

    # Wan 2.2 uses 32px spatial stride -> 4x fewer tokens than 16px stride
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


def test_umt5_fp8_linear_and_layer_norm() -> None:
    lin = FP8Linear(8, 4)
    w = torch.randn(4, 8, dtype=torch.float32)
    lin.weight = torch.nn.Parameter(w.to(torch.float8_e4m3fn), requires_grad=False)
    lin.register_buffer("scale_weight", torch.tensor(0.5, dtype=torch.float32), persistent=False)
    x = torch.randn(2, 3, 8, dtype=torch.float32)
    out = lin(x)
    ref = torch.nn.functional.linear(x, lin.weight.float() * 0.5)
    assert torch.allclose(out, ref, atol=1e-5)

    norm = T5LayerNorm(8)
    y = norm(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
