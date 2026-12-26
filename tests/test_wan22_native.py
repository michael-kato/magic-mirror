"""Unit tests for native pure-PyTorch Wan 2.2 TI2V-5B GGUF, UMT5-XXL, and 48-ch Wan 2.2 VAE."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from native_runtime import backend, gguf_loader, wan22_dit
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
from native_runtime.umt5 import FP8Linear, T5LayerNorm, UMT5Attention, UMT5Stack, UMT5XXLEncoder
from native_runtime.wan22_dit import (
    Wan22Block,
    Wan22Head,
    Wan22TI2VDiT,
    WanFP32LayerNorm,
    WanRMSNorm,
    _apply_per_frame_gate_residual,
    _apply_per_frame_shift_scale,
    _apply_wan_rope,
    _batched_cfg_within_memory_budget,
    _should_drain_gpu_ring,
    build_wan22_sigmas,
    detect_wan22_ti2v_arch,
    sample_wan22_video_streaming,
)
from native_runtime.wan22_vae import (
    Wan22LatentFormat,
    latent_to_rgb_48ch_pils,
    latent_video_to_rgb_48ch_u8_gpu,
    patchify_5d,
    unpatchify_5d,
)
from resource_guard import (
    GuardPolicy,
    MemorySafetyError,
    ResourceGuard,
    ResourceSnapshot,
    compute_video_token_count,
)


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


def _ref_expand_per_frame_mod(mod: torch.Tensor, seq_len: int) -> torch.Tensor:
    if mod.shape[1] == 1 or mod.shape[1] == seq_len:
        return mod
    return mod.repeat_interleave(seq_len // mod.shape[1], dim=1)


def _ref_block_forward(
    blk: Wan22Block,
    x: torch.Tensor,
    e: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
    context: torch.Tensor,
    *,
    fp32_modulation: bool = False,
) -> torch.Tensor:
    seq_len = x.shape[1]
    mod_p = blk.modulation.to(device=x.device, dtype=torch.float32)
    if e.ndim == 4:
        m0, m1, m2, m3, m4, m5 = (mod_p.unsqueeze(0) + e.float()).unbind(dim=2)
        s0 = _ref_expand_per_frame_mod(m0, seq_len)
        sc0 = _ref_expand_per_frame_mod(m1, seq_len)
        g0 = _ref_expand_per_frame_mod(m2, seq_len)
        s1 = _ref_expand_per_frame_mod(m3, seq_len)
        sc1 = _ref_expand_per_frame_mod(m4, seq_len)
        g1 = _ref_expand_per_frame_mod(m5, seq_len)
    else:
        s0, sc0, g0, s1, sc1, g1 = (mod_p + e.float()).chunk(6, dim=1)

    if fp32_modulation:
        h = (blk.norm1(x).float() * (1.0 + sc0) + s0).to(x.dtype)
        y = blk.self_attn(h, freqs_cos, freqs_sin)
        x = (x.float() + y.float() * g0).to(x.dtype)
        x = x + blk.cross_attn(blk.norm3(x).to(x.dtype), context)
        h = (blk.norm2(x).float() * (1.0 + sc1) + s1).to(x.dtype)
        y = blk.ffn(h)
        return (x.float() + y.float() * g1).to(x.dtype)

    s0, sc0, g0, s1, sc1, g1 = (t.to(dtype=x.dtype) for t in (s0, sc0, g0, s1, sc1, g1))
    h = blk.norm1(x) * (1.0 + sc0) + s0
    y = blk.self_attn(h, freqs_cos, freqs_sin)
    x = x + y * g0
    x = x + blk.cross_attn(blk.norm3(x), context)
    h = blk.norm2(x) * (1.0 + sc1) + s1
    y = blk.ffn(h)
    return x + y * g1


def _ref_head_forward(
    head: Wan22Head,
    x: torch.Tensor,
    t_emb: torch.Tensor,
    *,
    fp32_modulation: bool = False,
) -> torch.Tensor:
    seq_len = x.shape[1]
    mod_p = head.modulation.to(device=x.device, dtype=torch.float32)
    if t_emb.ndim == 3:
        m0, m1 = (mod_p.unsqueeze(0) + t_emb.float().unsqueeze(2)).unbind(dim=2)
        shift = _ref_expand_per_frame_mod(m0, seq_len)
        scale = _ref_expand_per_frame_mod(m1, seq_len)
    else:
        shift, scale = (mod_p + t_emb.float().unsqueeze(1)).chunk(2, dim=1)
    if fp32_modulation:
        h = (head.norm(x).float() * (1.0 + scale) + shift).to(x.dtype)
    else:
        h = head.norm(x) * (1.0 + scale.to(dtype=x.dtype)) + shift.to(dtype=x.dtype)
    return head.head(h)


def _ref_dit_forward(
    dit: Wan22TI2VDiT,
    x_lat: torch.Tensor,
    timesteps: torch.Tensor,
    context: torch.Tensor,
    *,
    fp32_modulation: bool = False,
) -> torch.Tensor:
    from native_runtime.wan22_dit import sinusoidal_embedding_1d

    b, _, t_lat, h_lat, w_lat = x_lat.shape
    pt, ph, pw = dit.patch_size
    ppf, pph, ppw = t_lat // pt, h_lat // ph, w_lat // pw

    x = dit.patch_embedding(x_lat.to(dtype=dit.patch_embedding.weight.dtype))
    x = x.flatten(2).transpose(1, 2).contiguous()

    if timesteps.ndim == 2:
        b_t, n_t = timesteps.shape
        sin_t = sinusoidal_embedding_1d(dit.freq_dim, timesteps.reshape(-1)).to(device=x.device, dtype=x.dtype)
        t_emb = dit.time_fc2(torch.nn.functional.silu(dit.time_fc1(sin_t))).view(b_t, n_t, dit.dim)
        e_proj = dit.time_proj(torch.nn.functional.silu(t_emb)).view(b_t, n_t, 6, dit.dim)
    else:
        sin_t = sinusoidal_embedding_1d(dit.freq_dim, timesteps).to(device=x.device, dtype=x.dtype)
        t_emb = dit.time_fc2(torch.nn.functional.silu(dit.time_fc1(sin_t)))
        e_proj = dit.time_proj(torch.nn.functional.silu(t_emb)).view(b, 6, dit.dim)

    ctx = dit.text_fc2(
        torch.nn.functional.gelu(dit.text_fc1(context.to(device=x.device, dtype=x.dtype)), approximate="tanh")
    )
    freqs_cos, freqs_sin = dit._get_rope_3d(ppf, pph, ppw, x.device, dtype=x.dtype)
    for blk in dit.blocks:
        x = _ref_block_forward(blk, x, e_proj, freqs_cos, freqs_sin, ctx, fp32_modulation=fp32_modulation)
    out = _ref_head_forward(dit.head, x, t_emb, fp32_modulation=fp32_modulation)
    out = out.view(b, ppf, pph, ppw, pt, ph, pw, dit.out_channels)
    out = out.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
    return out.view(b, dit.out_channels, t_lat, h_lat, w_lat)


def _init_toy_wan22_dit(
    *,
    dim: int = 96,
    ffn_dim: int = 192,
    num_heads: int = 4,
    num_layers: int = 2,
    dtype: torch.dtype = torch.float32,
) -> Wan22TI2VDiT:
    dit = Wan22TI2VDiT(
        in_channels=48,
        out_channels=48,
        dim=dim,
        ffn_dim=ffn_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        text_dim=64,
        freq_dim=32,
        patch_size=(1, 2, 2),
    ).eval()
    for m in dit.modules():
        if isinstance(m, GGUFLinear):
            w = torch.randn(m.out_features, m.in_features, dtype=dtype) * 0.02
            m.set_gguf_weight(w, None, GGML_TYPE_F32, dtype)
            if m.bias is not None:
                m.set_bias(torch.randn(m.out_features, dtype=dtype) * 0.01, dtype)
        elif isinstance(m, (Wan22Block, Wan22Head)):
            m.modulation.copy_(torch.randn_like(m.modulation) * 0.05)
    dit.patch_embedding.to(dtype)
    return dit


@pytest.mark.parametrize("t_frames", [1, 3, 12])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("non_contiguous", [False, True])
def test_per_frame_broadcast_helpers_equivalence(
    t_frames: int, dtype: torch.dtype, non_contiguous: bool
) -> None:
    torch.manual_seed(123)
    b, seq_len, c = 2, 12, 32
    x = torch.randn(b, seq_len, c, dtype=dtype)
    y = torch.randn(b, seq_len, c, dtype=dtype)
    if non_contiguous:
        x = x.transpose(1, 2).contiguous().transpose(1, 2)
        y = y.transpose(1, 2).contiguous().transpose(1, 2)
        assert not x.is_contiguous()

    shift = torch.randn(b, t_frames, c, dtype=torch.float32)
    scale = torch.randn(b, t_frames, c, dtype=torch.float32)
    gate = torch.randn(b, t_frames, c, dtype=torch.float32)

    # Shift-scale operates in native x.dtype by default
    actual_ss = _apply_per_frame_shift_scale(x, shift, scale)
    ref_ss = (
        x * (1.0 + _ref_expand_per_frame_mod(scale.to(dtype), seq_len))
        + _ref_expand_per_frame_mod(shift.to(dtype), seq_len)
    )
    assert actual_ss.shape == ref_ss.shape
    assert actual_ss.dtype == dtype
    assert torch.equal(actual_ss, ref_ss)

    # Residual gate operates in native x.dtype by default
    actual_gate = _apply_per_frame_gate_residual(x, y, gate)
    ref_gate = x + y * _ref_expand_per_frame_mod(gate.to(dtype), seq_len)
    assert actual_gate.shape == ref_gate.shape
    assert actual_gate.dtype == dtype
    assert torch.equal(actual_gate, ref_gate)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_wan22_block_head_and_dit_broadcast_equivalence(dtype: torch.dtype) -> None:
    torch.manual_seed(7)
    dit = _init_toy_wan22_dit(dtype=dtype)

    # 1. Wan22Block equivalence in uniform (3D e) and per-frame (4D e) modes
    blk = dit.blocks[0]
    b, ppf, pph, ppw = 2, 3, 2, 3
    seq_len = ppf * pph * ppw
    x_tok = torch.randn(b, seq_len, dit.dim, dtype=dtype)
    ctx_proj = torch.randn(b, 5, dit.dim, dtype=dtype)
    freqs_cos, freqs_sin = dit._get_rope_3d(ppf, pph, ppw, x_tok.device, dtype=dtype)

    e_uniform = torch.randn(b, 6, dit.dim, dtype=dtype)
    out_blk_u = blk(x_tok, e_uniform, freqs_cos, freqs_sin, ctx_proj)
    ref_blk_u = _ref_block_forward(blk, x_tok, e_uniform, freqs_cos, freqs_sin, ctx_proj)
    assert out_blk_u.dtype == dtype
    assert torch.equal(out_blk_u, ref_blk_u)

    e_per_frame = torch.randn(b, ppf, 6, dit.dim, dtype=dtype)
    out_blk_pf = blk(x_tok, e_per_frame, freqs_cos, freqs_sin, ctx_proj)
    ref_blk_pf = _ref_block_forward(blk, x_tok, e_per_frame, freqs_cos, freqs_sin, ctx_proj)
    assert out_blk_pf.dtype == dtype
    assert torch.equal(out_blk_pf, ref_blk_pf)

    # 2. Wan22Head equivalence in uniform (2D t_emb) and per-frame (3D t_emb) modes
    t_emb_u = torch.randn(b, dit.dim, dtype=dtype)
    out_head_u = dit.head(x_tok, t_emb_u)
    ref_head_u = _ref_head_forward(dit.head, x_tok, t_emb_u)
    assert out_head_u.dtype == dtype
    assert torch.equal(out_head_u, ref_head_u)

    t_emb_pf = torch.randn(b, ppf, dit.dim, dtype=dtype)
    out_head_pf = dit.head(x_tok, t_emb_pf)
    ref_head_pf = _ref_head_forward(dit.head, x_tok, t_emb_pf)
    assert out_head_pf.dtype == dtype
    assert torch.equal(out_head_pf, ref_head_pf)

    # 3. Full Wan22TI2VDiT equivalence in T2V and I2V modes
    x_lat = torch.randn(b, 48, ppf, pph * 2, ppw * 2, dtype=dtype)
    ctx_raw = torch.randn(b, 6, 64, dtype=dtype)

    t_t2v = torch.tensor([500.0, 250.0])
    out_t2v = dit(x_lat, t_t2v, ctx_raw)
    ref_t2v = _ref_dit_forward(dit, x_lat, t_t2v, ctx_raw)
    assert out_t2v.shape == x_lat.shape
    assert out_t2v.dtype == dtype
    assert torch.equal(out_t2v, ref_t2v)

    t_i2v = torch.tensor([[0.0, 500.0, 500.0], [0.0, 250.0, 750.0]])
    out_i2v = dit(x_lat, t_i2v, ctx_raw)
    ref_i2v = _ref_dit_forward(dit, x_lat, t_i2v, ctx_raw)
    assert out_i2v.shape == x_lat.shape
    assert out_i2v.dtype == dtype
    assert torch.equal(out_i2v, ref_i2v)


def test_per_frame_broadcast_raises_on_non_divisible_seq_len() -> None:
    b, seq_len, c = 1, 10, 16
    x = torch.randn(b, seq_len, c)
    y = torch.randn(b, seq_len, c)
    bad_t = 3  # 10 % 3 != 0

    with pytest.raises(ValueError, match="not divisible"):
        _apply_per_frame_shift_scale(x, torch.randn(b, bad_t, c), torch.randn(b, bad_t, c))

    with pytest.raises(ValueError, match="not divisible"):
        _apply_per_frame_gate_residual(x, y, torch.randn(b, bad_t, c))

    dit = _init_toy_wan22_dit(dim=32, ffn_dim=64, num_heads=4, num_layers=1)
    freqs_cos, freqs_sin = dit._get_rope_3d(1, 2, 5, x.device)
    x_blk = torch.randn(b, seq_len, 32)
    ctx = torch.randn(b, 4, 32)
    with pytest.raises(ValueError, match="not divisible"):
        dit.blocks[0](x_blk, torch.randn(b, bad_t, 6, 32), freqs_cos, freqs_sin, ctx)

    with pytest.raises(ValueError, match="not divisible"):
        dit.head(x_blk, torch.randn(b, bad_t, 32))


def test_wan22_i2v_broadcast_reduces_modulation_allocations() -> None:
    from torch.utils._python_dispatch import TorchDispatchMode

    class _TensorAllocCounter(TorchDispatchMode):
        _VIEW_OPS = (
            "view",
            "reshape",
            "unsqueeze",
            "squeeze",
            "unbind",
            "transpose",
            "permute",
            "slice",
            "select",
            "expand",
            "chunk",
            "split",
            "alias",
            "detach",
        )

        def __init__(self) -> None:
            self.total_bytes = 0

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            out = func(*args, **(kwargs or {}))
            op_name = func.__name__
            if not func._schema.is_mutable and not any(v in op_name for v in self._VIEW_OPS):
                tensors = (
                    [out]
                    if isinstance(out, torch.Tensor)
                    else ([t for t in out if isinstance(t, torch.Tensor)] if isinstance(out, (tuple, list)) else [])
                )
                for t in tensors:
                    self.total_bytes += t.numel() * t.element_size()
            return out

    torch.manual_seed(99)
    num_layers = 4
    dim = 128
    dit = _init_toy_wan22_dit(dim=dim, ffn_dim=256, num_heads=4, num_layers=num_layers, dtype=torch.bfloat16)

    # Synthetic I2V pass: T_lat=6, H_lat=8, W_lat=12 -> seq_len = 6 * 4 * 6 = 144
    x_lat = torch.randn(1, 48, 6, 8, 12, dtype=torch.bfloat16)
    t_i2v = torch.tensor([[0.0, 500.0, 500.0, 500.0, 500.0, 500.0]])
    ctx = torch.randn(1, 6, 64, dtype=torch.bfloat16)
    seq_len = 6 * 4 * 6

    with torch.no_grad():
        ref_counter = _TensorAllocCounter()
        with ref_counter:
            ref_out = _ref_dit_forward(dit, x_lat, t_i2v, ctx)

        new_counter = _TensorAllocCounter()
        with new_counter:
            new_out = dit(x_lat, t_i2v, ctx)

    assert torch.equal(new_out, ref_out)
    # Eliminated 6 * num_layers + 2 full-sequence modulation tensors in native dtype
    expected_saved_bytes = (6 * num_layers + 2) * seq_len * dim * x_lat.element_size()
    saved_bytes = ref_counter.total_bytes - new_counter.total_bytes
    assert saved_bytes >= expected_saved_bytes


@pytest.mark.parametrize("t_frames", [1, 3, 12])
def test_wan22_fp32_modulation_env_toggle_restores_fp32_accumulation(
    t_frames: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(321)
    monkeypatch.setenv("MAGIC_MIRROR_WAN22_FP32_MODULATION", "1")
    b, seq_len, c = 2, 12, 32
    x = torch.randn(b, seq_len, c, dtype=torch.bfloat16)
    y = torch.randn(b, seq_len, c, dtype=torch.bfloat16)
    shift = torch.randn(b, t_frames, c, dtype=torch.float32)
    scale = torch.randn(b, t_frames, c, dtype=torch.float32)
    gate = torch.randn(b, t_frames, c, dtype=torch.float32)

    ln_plain = WanFP32LayerNorm(c, affine=False)
    ln_affine = WanFP32LayerNorm(c, affine=True)
    with torch.no_grad():
        ln_affine.weight.copy_(torch.randn(c, dtype=torch.float32))
        ln_affine.bias.copy_(torch.randn(c, dtype=torch.float32))

    out_ln_plain = ln_plain(x)
    assert out_ln_plain.dtype == torch.float32
    assert torch.equal(out_ln_plain, torch.nn.functional.layer_norm(x.float(), (c,), None, None, ln_plain.eps))

    out_ln_affine = ln_affine(x)
    assert out_ln_affine.dtype == torch.float32
    assert torch.equal(
        out_ln_affine,
        torch.nn.functional.layer_norm(x.float(), (c,), ln_affine.weight.float(), ln_affine.bias.float(), ln_affine.eps),
    )

    out_ss = _apply_per_frame_shift_scale(x, shift, scale)
    ref_ss = x.float() * (1.0 + _ref_expand_per_frame_mod(scale, seq_len)) + _ref_expand_per_frame_mod(shift, seq_len)
    assert out_ss.dtype == torch.float32
    assert torch.equal(out_ss, ref_ss)

    out_gate = _apply_per_frame_gate_residual(x, y, gate)
    ref_gate = (x.float() + y.float() * _ref_expand_per_frame_mod(gate, seq_len)).to(torch.bfloat16)
    assert out_gate.dtype == torch.bfloat16
    assert torch.equal(out_gate, ref_gate)

    # Full DiT matches FP32-modulation reference bit-for-bit when env flag is enabled
    dit = _init_toy_wan22_dit(dim=64, ffn_dim=128, num_heads=4, num_layers=2, dtype=torch.bfloat16)
    x_lat = torch.randn(1, 48, 3, 4, 6, dtype=torch.bfloat16)
    ctx = torch.randn(1, 5, 64, dtype=torch.bfloat16)
    t_i2v = torch.tensor([[0.0, 500.0, 500.0]])
    assert torch.equal(dit(x_lat, t_i2v, ctx), _ref_dit_forward(dit, x_lat, t_i2v, ctx, fp32_modulation=True))


def test_wan22_native_dtype_numerical_parity_against_fp32_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(2026)
    monkeypatch.delenv("MAGIC_MIRROR_WAN22_FP32_MODULATION", raising=False)

    # 1. WanRMSNorm BF16 vs FP32 reference
    dim = 64
    x_f32 = torch.randn(2, 16, dim, dtype=torch.float32)
    x_bf16 = x_f32.to(torch.bfloat16)
    rmsnorm = WanRMSNorm(dim, eps=1e-6)
    with torch.no_grad():
        rmsnorm.weight.copy_(torch.randn(dim, dtype=torch.bfloat16))
    rms_bf16 = rmsnorm(x_bf16)
    rms_f32_ref = torch.nn.functional.rms_norm(x_f32, (dim,), rmsnorm.weight.float(), 1e-6)
    assert rms_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(rms_bf16.float(), rms_f32_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(rmsnorm(x_f32), rms_f32_ref, rtol=1e-5, atol=1e-5)

    # 2. _get_rope_3d caching per dtype + _apply_wan_rope BF16 vs FP32 reference
    dit_f32 = _init_toy_wan22_dit(dim=96, ffn_dim=192, num_heads=4, num_layers=2, dtype=torch.float32)
    cos_f32, sin_f32 = dit_f32._get_rope_3d(3, 2, 3, torch.device("cpu"), dtype=torch.float32)
    cos_bf16, sin_bf16 = dit_f32._get_rope_3d(3, 2, 3, torch.device("cpu"), dtype=torch.bfloat16)
    assert cos_f32.dtype == torch.float32 and sin_f32.dtype == torch.float32
    assert cos_bf16.dtype == torch.bfloat16 and sin_bf16.dtype == torch.bfloat16
    assert dit_f32._get_rope_3d(3, 2, 3, torch.device("cpu"), dtype=torch.bfloat16)[0] is cos_bf16
    torch.testing.assert_close(cos_bf16.float(), cos_f32, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(sin_bf16.float(), sin_f32, rtol=2e-2, atol=2e-2)

    q_f32 = torch.randn(2, 18, 4, 24, dtype=torch.float32)
    rope_bf16 = _apply_wan_rope(q_f32.to(torch.bfloat16), cos_bf16, sin_bf16)
    rope_f32_ref = _apply_wan_rope(q_f32, cos_f32, sin_f32)
    assert rope_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(rope_bf16.float(), rope_f32_ref, rtol=3e-2, atol=3e-2)

    # 3. Single Wan22Block, Wan22Head, and full Wan22TI2VDiT (T2V & I2V): BF16 native vs FP32-modulation reference
    dit_bf16 = _init_toy_wan22_dit(dim=96, ffn_dim=192, num_heads=4, num_layers=2, dtype=torch.bfloat16)
    b, ppf, pph, ppw = 2, 3, 2, 3
    seq_len = ppf * pph * ppw
    x_tok = torch.randn(b, seq_len, 96, dtype=torch.bfloat16)
    ctx_proj = torch.randn(b, 5, 96, dtype=torch.bfloat16)
    e_pf = torch.randn(b, ppf, 6, 96, dtype=torch.bfloat16)
    t_emb_pf = torch.randn(b, ppf, 96, dtype=torch.bfloat16)
    cos_b, sin_b = dit_bf16._get_rope_3d(ppf, pph, ppw, x_tok.device, dtype=torch.bfloat16)

    blk_native = dit_bf16.blocks[0](x_tok, e_pf, cos_b, sin_b, ctx_proj)
    head_native = dit_bf16.head(x_tok, t_emb_pf)
    x_lat = torch.randn(b, 48, ppf, pph * 2, ppw * 2, dtype=torch.bfloat16)
    ctx_raw = torch.randn(b, 6, 64, dtype=torch.bfloat16)
    t_t2v = torch.tensor([500.0, 250.0])
    t_i2v = torch.tensor([[0.0, 500.0, 500.0], [0.0, 250.0, 750.0]])
    dit_t2v_native = dit_bf16(x_lat, t_t2v, ctx_raw)
    dit_i2v_native = dit_bf16(x_lat, t_i2v, ctx_raw)

    with monkeypatch.context() as mp:
        mp.setenv("MAGIC_MIRROR_WAN22_FP32_MODULATION", "1")
        blk_fp32_mod = dit_bf16.blocks[0](x_tok, e_pf, cos_b, sin_b, ctx_proj)
        head_fp32_mod = dit_bf16.head(x_tok, t_emb_pf)
        dit_t2v_fp32_mod = dit_bf16(x_lat, t_t2v, ctx_raw)
        dit_i2v_fp32_mod = dit_bf16(x_lat, t_i2v, ctx_raw)

    torch.testing.assert_close(blk_native.float(), blk_fp32_mod.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(head_native.float(), head_fp32_mod.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(dit_t2v_native.float(), dit_t2v_fp32_mod.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(dit_i2v_native.float(), dit_i2v_fp32_mod.float(), rtol=3e-2, atol=3e-2)


def test_wan22_bf16_eliminates_full_shape_fp32_intermediates(monkeypatch: pytest.MonkeyPatch) -> None:
    """TorchDispatchMode regression test: BF16 Wan22TI2VDiT.forward must not allocate full-shape FP32 intermediates."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class _FullShapeFP32AllocCounter(TorchDispatchMode):
        _VIEW_OPS = (
            "view",
            "reshape",
            "unsqueeze",
            "squeeze",
            "unbind",
            "transpose",
            "permute",
            "slice",
            "select",
            "expand",
            "chunk",
            "split",
            "alias",
            "detach",
        )

        def __init__(self, min_numel: int) -> None:
            self.min_numel = min_numel
            self.fp32_bytes = 0
            self.fp32_ops: list[tuple[str, tuple[int, ...]]] = []

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            out = func(*args, **(kwargs or {}))
            op_name = func.__name__
            if not func._schema.is_mutable and not any(v in op_name for v in self._VIEW_OPS):
                tensors = (
                    [out]
                    if isinstance(out, torch.Tensor)
                    else ([t for t in out if isinstance(t, torch.Tensor)] if isinstance(out, (tuple, list)) else [])
                )
                for t in tensors:
                    if t.dtype == torch.float32 and t.numel() >= self.min_numel:
                        self.fp32_bytes += t.numel() * t.element_size()
                        self.fp32_ops.append((op_name, tuple(t.shape)))
            return out

    torch.manual_seed(77)
    num_layers = 4
    dim = 128
    dit = _init_toy_wan22_dit(dim=dim, ffn_dim=256, num_heads=4, num_layers=num_layers, dtype=torch.bfloat16)

    # T_lat=6, H_lat=8, W_lat=12 -> seq_len = 144, full token activation numel = 144 * 128 = 18432
    x_lat = torch.randn(1, 48, 6, 8, 12, dtype=torch.bfloat16)
    ctx = torch.randn(1, 6, 64, dtype=torch.bfloat16)
    seq_len = 6 * 4 * 6
    full_seq_numel = seq_len * dim

    # Verify all WanRMSNorm layers use fused cast_mode="native"
    for blk in dit.blocks:
        for norm in (blk.self_attn.norm_q, blk.self_attn.norm_k, blk.cross_attn.norm_q, blk.cross_attn.norm_k):
            assert norm._cast_mode == "native"

    # Measure PyTorch's internal F.rms_norm decomposition overhead on this device
    # (0 bytes on CUDA/ROCm fused kernels; composite FP32 ops on CPU).
    sample_tok = torch.randn(1, seq_len, dim, dtype=torch.bfloat16)
    sample_w = torch.ones(dim, dtype=torch.bfloat16)
    rms_probe = _FullShapeFP32AllocCounter(min_numel=full_seq_numel)
    with torch.no_grad(), rms_probe:
        torch.nn.functional.rms_norm(sample_tok, (dim,), sample_w, 1e-6)
    # 3 full-sequence WanRMSNorm calls per block (self_attn.norm_q, self_attn.norm_k, cross_attn.norm_q)
    expected_rms_fp32_bytes = 3 * num_layers * rms_probe.fp32_bytes

    # Warm up RoPE cache once before measuring steady-state forward pass
    with torch.no_grad():
        dit(x_lat, torch.tensor([500.0]), ctx)

    monkeypatch.delenv("MAGIC_MIRROR_WAN22_FP32_MODULATION", raising=False)
    for timesteps in (torch.tensor([500.0]), torch.tensor([[0.0, 500.0, 500.0, 500.0, 500.0, 500.0]])):
        native_counter = _FullShapeFP32AllocCounter(min_numel=full_seq_numel)
        with torch.no_grad(), native_counter:
            out_native = dit(x_lat, timesteps, ctx)
        assert out_native.dtype == torch.bfloat16
        assert native_counter.fp32_bytes == expected_rms_fp32_bytes, (
            f"Unexpected full-shape FP32 allocations in BF16 mode "
            f"(got {native_counter.fp32_bytes} vs expected {expected_rms_fp32_bytes}): {native_counter.fp32_ops}"
        )

    # Verify the counter detects FP32 traffic when MAGIC_MIRROR_WAN22_FP32_MODULATION=1 is enabled
    monkeypatch.setenv("MAGIC_MIRROR_WAN22_FP32_MODULATION", "1")
    fp32_mod_counter = _FullShapeFP32AllocCounter(min_numel=full_seq_numel)
    with torch.no_grad(), fp32_mod_counter:
        dit(x_lat, torch.tensor([[0.0, 500.0, 500.0, 500.0, 500.0, 500.0]]), ctx)
    # At least 3 LayerNorms + 2 shift-scale + 2 gated-residuals per block + head norm/shift-scale
    min_expected_extra_fp32_bytes = (num_layers * 7 + 2) * full_seq_numel * 4
    assert fp32_mod_counter.fp32_bytes - expected_rms_fp32_bytes >= min_expected_extra_fp32_bytes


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


def test_wan22_video_stream_full_vae_live_preview_and_dit_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from types import SimpleNamespace

    class _FakeVAE:
        def __init__(self, *, fail_once: bool = False, cancel_on_decode: threading.Event | None = None) -> None:
            self.decode_calls = 0
            self.fail_once = fail_once
            self.cancel_on_decode = cancel_on_decode

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            self.decode_calls += 1
            if self.cancel_on_decode is not None:
                self.cancel_on_decode.set()
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("simulated vae preview error")
            b, _c, t_lat, h_lat, w_lat = z.shape
            return torch.zeros((b, 3, t_lat, h_lat * 2, w_lat * 2), dtype=torch.float32)

    class _FakeFacade:
        def __init__(self, vae: _FakeVAE) -> None:
            self.device = torch.device("cpu")
            self.dtype = torch.float32
            self.is_wan22_video = True
            self.cpu_decode_default = False
            self.latent_fmt = Wan22LatentFormat()
            self.dit = Wan22TI2VDiT(
                in_channels=48,
                out_channels=48,
                dim=32,
                ffn_dim=64,
                num_heads=4,
                num_layers=1,
                text_dim=16,
                freq_dim=16,
                patch_size=(1, 2, 2),
            )
            self.vae = vae
            self.moves: list[str] = []

        def _move_only(self, active: str) -> None:
            self.moves.append(active)

        def encode_prompt_cached(self, _text: str) -> torch.Tensor:
            return torch.zeros((1, 4, 16), dtype=torch.float32)

    def _fake_sampler(**kwargs: Any) -> torch.Tensor:
        cfg = kwargs.get("config")
        w = cfg.width if cfg is not None else kwargs["width"]
        h = cfg.height if cfg is not None else kwargs["height"]
        lat = torch.zeros((1, 48, 2, 4, 4), dtype=torch.float32)
        kwargs["emit_video_preview"](lat, 1.0, "x0", w, h)
        return lat

    monkeypatch.setattr(backend, "sample_wan22_video_streaming", _fake_sampler)

    req = SimpleNamespace(
        run_id="wan22_vae_preview",
        steps=2,
        num_frames=5,
        guidance_scale=5.0,
        negative_prompt="",
        half_step_cfg=False,
        preview_decoder="vae",
        scheduler="euler",
    )

    # 1) Normal Full VAE live preview emits decoder='vae' and restores DiT before returning to sampling
    vae = _FakeVAE()
    facade = _FakeFacade(vae)
    emitted: list[dict[str, Any]] = []
    final_vids, steps = backend._run_wan22_video_stream(
        facade=facade,  # type: ignore[arg-type]
        caps={},
        req=req,
        prompts=["a glowing reef"],
        labels=["clip"],
        seeds=[123],
        width=256,
        height=256,
        input_pil=None,
        cancel_event=threading.Event(),
        emit=emitted.append,
    )
    assert steps == 2
    assert len(final_vids) == 1
    assert len(emitted) == 1
    assert emitted[0]["decoder"] == "vae"
    assert emitted[0]["is_video"] is True
    assert len(emitted[0]["pil_videos"]) == 1
    assert len(emitted[0]["pil_videos"][0]) == 2
    assert vae.decode_calls == 2  # 1 live preview + 1 final decode
    assert facade.moves == ["dit", "vae", "dit", "vae"]

    # 2) Exception during Full VAE preview still restores DiT in finally
    failing_vae = _FakeVAE(fail_once=True)
    failing_facade = _FakeFacade(failing_vae)
    with pytest.raises(RuntimeError, match="simulated vae preview error"):
        backend._run_wan22_video_stream(
            facade=failing_facade,  # type: ignore[arg-type]
            caps={},
            req=req,
            prompts=["a glowing reef"],
            labels=["clip"],
            seeds=[123],
            width=256,
            height=256,
            input_pil=None,
            cancel_event=threading.Event(),
            emit=lambda _ev: None,
        )
    assert failing_facade.moves == ["dit", "vae", "dit"]

    # 3) Cancel during decode restores DiT and suppresses preview submission
    cancel_ev = threading.Event()
    cancel_vae = _FakeVAE(cancel_on_decode=cancel_ev)
    cancel_facade = _FakeFacade(cancel_vae)
    cancel_emitted: list[dict[str, Any]] = []
    out_vids, out_steps = backend._run_wan22_video_stream(
        facade=cancel_facade,  # type: ignore[arg-type]
        caps={},
        req=req,
        prompts=["a glowing reef"],
        labels=["clip"],
        seeds=[123],
        width=256,
        height=256,
        input_pil=None,
        cancel_event=cancel_ev,
        emit=cancel_emitted.append,
    )
    assert out_vids == []
    assert out_steps == 0
    assert cancel_emitted == []
    assert cancel_facade.moves == ["dit", "vae", "dit"]


class TestShouldDrainGpuRing:
    def _configure_env(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        platform: str = "linux",
        hip_version: str | None = None,
        display: str | None = None,
        wayland_display: str | None = None,
        override: str | None = None,
    ) -> None:
        monkeypatch.setattr(wan22_dit.sys, "platform", platform)
        monkeypatch.setattr(torch.version, "hip", hip_version, raising=False)
        for key, val in (
            ("DISPLAY", display),
            ("WAYLAND_DISPLAY", wayland_display),
            ("MAGIC_MIRROR_WAN22_RING_DRAIN", override),
        ):
            if val is None:
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, val)

    def test_disabled_on_nvidia_cuda(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._configure_env(monkeypatch, platform="linux", hip_version=None, display=":0")
        assert _should_drain_gpu_ring(torch.device("cuda", 0), t_lat=4) is False

    def test_disabled_on_headless_rocm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._configure_env(monkeypatch, platform="linux", hip_version="6.4.0")
        assert _should_drain_gpu_ring(torch.device("cuda", 0), t_lat=4) is False

        self._configure_env(monkeypatch, platform="linux", hip_version="6.4.0", display="   ", wayland_display="")
        assert _should_drain_gpu_ring(torch.device("cuda", 0), t_lat=4) is False

    def test_disabled_on_non_linux_rocm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._configure_env(monkeypatch, platform="win32", hip_version="6.4.0", display=":0")
        assert _should_drain_gpu_ring(torch.device("cuda", 0), t_lat=4) is False

    def test_enabled_on_linux_rocm_desktop_x11_and_wayland(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._configure_env(monkeypatch, platform="linux", hip_version="6.4.0", display=":0")
        assert _should_drain_gpu_ring(torch.device("cuda", 0), t_lat=4) is True

        self._configure_env(monkeypatch, platform="linux", hip_version="6.4.0", wayland_display="wayland-0")
        assert _should_drain_gpu_ring(torch.device("cuda", 0), t_lat=4) is True

    def test_disabled_on_cpu_even_with_rocm_desktop_or_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._configure_env(monkeypatch, platform="linux", hip_version="6.4.0", display=":0")
        assert _should_drain_gpu_ring(torch.device("cpu"), t_lat=4) is False

        self._configure_env(monkeypatch, platform="linux", hip_version="6.4.0", display=":0", override="1")
        assert _should_drain_gpu_ring(torch.device("cpu"), t_lat=4) is False

    @pytest.mark.parametrize("t_lat", [0, 1])
    def test_disabled_on_single_frame_even_with_rocm_desktop_or_override(
        self, monkeypatch: pytest.MonkeyPatch, t_lat: int
    ) -> None:
        self._configure_env(monkeypatch, platform="linux", hip_version="6.4.0", display=":0")
        assert _should_drain_gpu_ring(torch.device("cuda", 0), t_lat=t_lat) is False

        self._configure_env(monkeypatch, platform="linux", hip_version="6.4.0", display=":0", override="1")
        assert _should_drain_gpu_ring(torch.device("cuda", 0), t_lat=t_lat) is False

    @pytest.mark.parametrize("val", ["1", "true", "TRUE", "yes", "on", " on "])
    def test_env_override_enables_on_cuda_and_headless_rocm(
        self, monkeypatch: pytest.MonkeyPatch, val: str
    ) -> None:
        self._configure_env(monkeypatch, platform="linux", hip_version=None, display=":0", override=val)
        assert _should_drain_gpu_ring(torch.device("cuda", 0), t_lat=4) is True

        self._configure_env(monkeypatch, platform="linux", hip_version="6.4.0", override=val)
        assert _should_drain_gpu_ring(torch.device("cuda", 0), t_lat=4) is True

    @pytest.mark.parametrize("val", ["0", "false", "FALSE", "no", "off", " off "])
    def test_env_override_disables_on_rocm_desktop(self, monkeypatch: pytest.MonkeyPatch, val: str) -> None:
        self._configure_env(monkeypatch, platform="linux", hip_version="6.4.0", display=":0", override=val)
        assert _should_drain_gpu_ring(torch.device("cuda", 0), t_lat=4) is False


def test_wan22_dit_forward_ring_drain_barriers(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(11)
    dit = _init_toy_wan22_dit(dim=32, ffn_dim=64, num_heads=4, num_layers=6, dtype=torch.float32)
    x = torch.randn(1, 48, 3, 4, 4, dtype=torch.float32)
    t = torch.tensor([500.0])
    ctx = torch.randn(1, 4, 64, dtype=torch.float32)

    sync_calls = 0
    sleep_calls: list[float] = []
    mem_calls: list[str] = []

    def _fake_sync() -> None:
        nonlocal sync_calls
        sync_calls += 1

    def _fake_sleep(secs: float) -> None:
        sleep_calls.append(secs)

    def _fake_mem_safe(label: str, *args: Any, **kwargs: Any) -> None:
        mem_calls.append(label)

    monkeypatch.setattr(torch.cuda, "synchronize", _fake_sync)
    monkeypatch.setattr(wan22_dit.time, "sleep", _fake_sleep)
    monkeypatch.setattr(wan22_dit, "assert_memory_safe", _fake_mem_safe)
    monkeypatch.setattr(wan22_dit.sys, "platform", "linux")
    monkeypatch.delenv("MAGIC_MIRROR_WAN22_RING_DRAIN", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    # First verify real CPU path triggers zero barriers even on Linux ROCm desktop
    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    with torch.no_grad():
        dit(x, t, ctx)
    assert sync_calls == 0
    assert sleep_calls == []
    assert mem_calls == []

    # Simulate CUDA device while running real _should_drain_gpu_ring logic on CPU tensors
    real_should_drain = _should_drain_gpu_ring
    monkeypatch.setattr(
        wan22_dit,
        "_should_drain_gpu_ring",
        lambda _dev, t_lat: real_should_drain(torch.device("cuda", 0), t_lat),
    )

    # 1. NVIDIA CUDA on Linux desktop -> zero sync, sleep, or assert_memory_safe
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    with torch.no_grad():
        dit(x, t, ctx)
    assert sync_calls == 0
    assert sleep_calls == []
    assert mem_calls == []

    # 2. Headless ROCm on Linux -> zero sync, sleep, or assert_memory_safe
    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising=False)
    monkeypatch.delenv("DISPLAY", raising=False)
    with torch.no_grad():
        dit(x, t, ctx)
    assert sync_calls == 0
    assert sleep_calls == []
    assert mem_calls == []

    # 3. Linux ROCm desktop -> sync + 3 ms sleep every 3rd block, zero assert_memory_safe
    monkeypatch.setenv("DISPLAY", ":0")
    with torch.no_grad():
        dit(x, t, ctx)
    assert sync_calls == 2  # 6 layers // 3
    assert sleep_calls == [0.003, 0.003]
    assert mem_calls == []


class _CountingDiTWrapper:
    """Thin proxy around a Wan22TI2VDiT (or callable) that records batch sizes per forward call."""

    def __init__(self, dit: Any, *, fail_on_batch_exc: BaseException | None = None) -> None:
        self._dit = dit
        self._fail_on_batch_exc = fail_on_batch_exc
        self.batch_sizes: list[int] = []
        self.t_shapes: list[tuple[int, ...]] = []

    def __call__(self, x_lat: torch.Tensor, timesteps: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        self.batch_sizes.append(int(x_lat.shape[0]))
        self.t_shapes.append(tuple(timesteps.shape))
        if self._fail_on_batch_exc is not None and x_lat.shape[0] > 1:
            raise self._fail_on_batch_exc
        return self._dit(x_lat, timesteps, context)


def _disabled_guard() -> ResourceGuard:
    return ResourceGuard(GuardPolicy(enabled=False))


def test_wan22_batched_cfg_call_count_24_steps_and_parity_t2v_i2v(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    # 1) 24-step run with half_step_cfg=False invokes dit 24 times (B=2) instead of 48
    fast_dit = _CountingDiTWrapper(lambda x, _t, c: x * 0.05 + c.mean(dim=(1, 2)).view(-1, 1, 1, 1, 1))
    cond_pos_fast = torch.ones((1, 4, 8), dtype=torch.float32)
    cond_neg_fast = -torch.ones((1, 4, 8), dtype=torch.float32)
    out_24 = sample_wan22_video_streaming(
        dit=fast_dit,  # type: ignore[arg-type]
        cond_pos=cond_pos_fast,
        cond_neg=cond_neg_fast,
        seeds=[42],
        width=64,
        height=64,
        num_frames=5,
        steps=24,
        cfg=5.0,
        half_step_cfg=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=threading.Event(),
        emit_video_preview=lambda *_a: None,
        guard=_disabled_guard(),
    )
    assert out_24.shape == (1, 48, 2, 4, 4)
    assert len(fast_dit.batch_sizes) == 24
    assert all(b == 2 for b in fast_dit.batch_sizes)

    # 2) Numerical parity with real Wan22TI2VDiT for T2V ((B,) timesteps) and I2V ((B, T_lat) timesteps)
    torch.manual_seed(123)
    dit = _init_toy_wan22_dit(dim=32, ffn_dim=64, num_heads=4, num_layers=2, dtype=torch.float32)
    cond_pos = torch.randn(1, 5, 64, dtype=torch.float32)
    cond_neg = torch.randn(1, 5, 64, dtype=torch.float32)
    cond_f0 = torch.randn(1, 48, 2, 4, 4, dtype=torch.float32)

    for mode, f0_lat, sampler_name in (
        ("t2v_euler", None, "euler"),
        ("i2v_euler", cond_f0, "euler"),
        ("i2v_multistep", cond_f0, "res_multistep"),
    ):
        batched_proxy = _CountingDiTWrapper(dit)
        out_batched = sample_wan22_video_streaming(
            dit=batched_proxy,  # type: ignore[arg-type]
            cond_pos=cond_pos,
            cond_neg=cond_neg,
            seeds=[7],
            width=64,
            height=64,
            num_frames=5,
            steps=3,
            cfg=5.0,
            half_step_cfg=False,
            device=torch.device("cpu"),
            dtype=torch.float32,
            cancel_event=threading.Event(),
            emit_video_preview=lambda *_a: None,
            cond_frame0_lat_in=f0_lat,
            sampler_name=sampler_name,
            guard=_disabled_guard(),
        )
        assert batched_proxy.batch_sizes == [2, 2, 2], mode
        if f0_lat is not None:
            assert all(ts == (2, 2) for ts in batched_proxy.t_shapes), mode
            assert torch.allclose(out_batched[:, :, 0], f0_lat[:, :, 0], atol=1e-6), mode
        else:
            assert all(ts == (2,) for ts in batched_proxy.t_shapes), mode

        # Force sequential CFG via budget guard to verify exact numerical parity
        seq_proxy = _CountingDiTWrapper(dit)
        with monkeypatch.context() as mp:
            mp.setattr(wan22_dit, "_batched_cfg_within_memory_budget", lambda **_kw: False)
            out_seq = sample_wan22_video_streaming(
                dit=seq_proxy,  # type: ignore[arg-type]
                cond_pos=cond_pos,
                cond_neg=cond_neg,
                seeds=[7],
                width=64,
                height=64,
                num_frames=5,
                steps=3,
                cfg=5.0,
                half_step_cfg=False,
                device=torch.device("cpu"),
                dtype=torch.float32,
                cancel_event=threading.Event(),
                emit_video_preview=lambda *_a: None,
                cond_frame0_lat_in=f0_lat,
                sampler_name=sampler_name,
                guard=_disabled_guard(),
            )
        assert seq_proxy.batch_sizes == [1, 1, 1, 1, 1, 1], mode
        assert torch.allclose(out_batched, out_seq, atol=1e-5, rtol=1e-5), mode


def test_wan22_batched_cfg_half_step_previews_and_final_step_batching() -> None:
    import threading

    torch.manual_seed(11)
    dit = _init_toy_wan22_dit(dim=32, ffn_dim=64, num_heads=4, num_layers=1, dtype=torch.float32)
    proxy = _CountingDiTWrapper(dit)
    previews: list[tuple[float, str]] = []

    sample_wan22_video_streaming(
        dit=proxy,  # type: ignore[arg-type]
        cond_pos=torch.randn(1, 4, 64, dtype=torch.float32),
        cond_neg=torch.randn(1, 4, 64, dtype=torch.float32),
        seeds=[99],
        width=64,
        height=64,
        num_frames=5,
        steps=4,
        cfg=5.0,
        half_step_cfg=True,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=threading.Event(),
        emit_video_preview=lambda _lat, step, stage, _w, _h: previews.append((step, stage)),
        guard=_disabled_guard(),
    )

    # Steps 0, 1, 2 run sequentially (2 calls each) with cfg½ previews; step 3 batches into 1 call (B=2)
    assert proxy.batch_sizes == [1, 1, 1, 1, 1, 1, 2]
    half_steps = [step for step, stage in previews if stage == "cfg½"]
    assert half_steps == [0.5, 1.5, 2.5]
    x0_steps = [step for step, stage in previews if stage == "x0"]
    assert x0_steps == [1, 2, 3]


def test_wan22_batched_cfg_fallbacks_mismatched_cond_budget_and_oom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    torch.manual_seed(55)
    dit = _init_toy_wan22_dit(dim=32, ffn_dim=64, num_heads=4, num_layers=1, dtype=torch.float32)

    # 1) Mismatched conditioning sequence lengths -> sequential fallback
    mismatch_proxy = _CountingDiTWrapper(dit)
    out_mismatch = sample_wan22_video_streaming(
        dit=mismatch_proxy,  # type: ignore[arg-type]
        cond_pos=torch.randn(1, 6, 64, dtype=torch.float32),
        cond_neg=torch.randn(1, 4, 64, dtype=torch.float32),
        seeds=[1],
        width=64,
        height=64,
        num_frames=5,
        steps=2,
        cfg=5.0,
        half_step_cfg=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=threading.Event(),
        emit_video_preview=lambda *_a: None,
        guard=_disabled_guard(),
    )
    assert out_mismatch.shape == (1, 48, 2, 4, 4)
    assert mismatch_proxy.batch_sizes == [1, 1, 1, 1]

    # 2) Token ceiling & VRAM headroom guard helper checks on CUDA
    guard = ResourceGuard(
        GuardPolicy(
            enabled=True,
            max_safe_video_tokens_16g=100,
            min_vram_free_gb=2.5,
            emergency_vram_free_gb=1.25,
            emergency_gtt_spill_gb=3.0,
        )
    )
    def _make_snap(*, vram_free_gb: float = 8.0, gtt_used_gb: float = 0.2) -> ResourceSnapshot:
        return ResourceSnapshot(
            timestamp=0.0,
            vram_total_gb=16.0,
            vram_used_gb=16.0 - vram_free_gb,
            vram_free_gb=vram_free_gb,
            gtt_used_gb=gtt_used_gb,
            ram_total_gb=32.0,
            ram_avail_gb=20.0,
        )

    cuda_dev = torch.device("cuda")
    monkeypatch.setattr(guard, "sample_now", lambda _execution_device=None: _make_snap(vram_free_gb=8.0, gtt_used_gb=0.2))
    assert _batched_cfg_within_memory_budget(device=cuda_dev, active_guard=guard, n_tokens=50, max_tokens=100) is True
    assert _batched_cfg_within_memory_budget(device=cuda_dev, active_guard=guard, n_tokens=51, max_tokens=100) is False

    # Low VRAM headroom blocks batching
    monkeypatch.setattr(guard, "sample_now", lambda _execution_device=None: _make_snap(vram_free_gb=1.8, gtt_used_gb=0.2))
    assert _batched_cfg_within_memory_budget(device=cuda_dev, active_guard=guard, n_tokens=40, max_tokens=100) is False

    # Elevated GTT spillover blocks batching
    monkeypatch.setattr(guard, "sample_now", lambda _execution_device=None: _make_snap(vram_free_gb=8.0, gtt_used_gb=2.5))
    assert _batched_cfg_within_memory_budget(device=cuda_dev, active_guard=guard, n_tokens=40, max_tokens=100) is False

    # End-to-end token ceiling > max_tokens // 2 falls back cleanly to sequential
    monkeypatch.setattr(guard, "sample_now", lambda _execution_device=None: _make_snap(vram_free_gb=8.0, gtt_used_gb=0.2))
    orig_budget_fn = wan22_dit._batched_cfg_within_memory_budget
    # width=128, height=128, num_frames=5 -> t_lat=2, (128//32)*(128//32)=16 -> n_tokens=32; max_tokens=50 -> 2*32=64 > 50
    budget_proxy = _CountingDiTWrapper(dit)
    with monkeypatch.context() as mp:
        mp.setattr(
            wan22_dit,
            "_batched_cfg_within_memory_budget",
            lambda **kw: orig_budget_fn(
                device=cuda_dev,
                active_guard=guard,
                n_tokens=kw["n_tokens"],
                max_tokens=50,
            ),
        )
        sample_wan22_video_streaming(
            dit=budget_proxy,  # type: ignore[arg-type]
            cond_pos=torch.randn(1, 4, 64, dtype=torch.float32),
            cond_neg=torch.randn(1, 4, 64, dtype=torch.float32),
            seeds=[2],
            width=128,
            height=128,
            num_frames=5,
            steps=2,
            cfg=5.0,
            half_step_cfg=False,
            device=torch.device("cpu"),
            dtype=torch.float32,
            cancel_event=threading.Event(),
            emit_video_preview=lambda *_a: None,
            guard=_disabled_guard(),
        )
    assert budget_proxy.batch_sizes == [1, 1, 1, 1]

    # 3) Simulated torch.cuda.OutOfMemoryError and MemorySafetyError fall back, clear cache, and disable batching
    cond_pos = torch.randn(1, 4, 64, dtype=torch.float32)
    cond_neg = torch.randn(1, 4, 64, dtype=torch.float32)
    ref_proxy = _CountingDiTWrapper(dit)
    ref_out = sample_wan22_video_streaming(
        dit=ref_proxy,  # type: ignore[arg-type]
        cond_pos=cond_pos,
        cond_neg=cond_neg,
        seeds=[3],
        width=64,
        height=64,
        num_frames=5,
        steps=3,
        cfg=5.0,
        half_step_cfg=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=threading.Event(),
        emit_video_preview=lambda *_a: None,
        guard=_disabled_guard(),
    )

    for exc in (torch.cuda.OutOfMemoryError("simulated CUDA OOM"), MemorySafetyError("simulated VRAM low")):
        empty_cache_calls = 0

        def _count_empty_cache() -> None:
            nonlocal empty_cache_calls
            empty_cache_calls += 1

        oom_proxy = _CountingDiTWrapper(dit, fail_on_batch_exc=exc)
        with monkeypatch.context() as mp:
            mp.setattr(torch.cuda, "empty_cache", _count_empty_cache)
            out_oom = sample_wan22_video_streaming(
                dit=oom_proxy,  # type: ignore[arg-type]
                cond_pos=cond_pos,
                cond_neg=cond_neg,
                seeds=[3],
                width=64,
                height=64,
                num_frames=5,
                steps=3,
                cfg=5.0,
                half_step_cfg=False,
                device=torch.device("cpu"),
                dtype=torch.float32,
                cancel_event=threading.Event(),
                emit_video_preview=lambda *_a: None,
                guard=_disabled_guard(),
            )
        # Step 0 attempts B=2 (fails), retries sequentially [1, 1]; steps 1 & 2 stay sequential [1, 1, 1, 1]
        assert oom_proxy.batch_sizes == [2, 1, 1, 1, 1, 1, 1]
        assert empty_cache_calls == 1
        assert torch.allclose(out_oom, ref_out, atol=1e-5, rtol=1e-5)


def test_wan22_batched_cfg_halves_gguf_dequantization_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    torch.manual_seed(77)
    dit = _init_toy_wan22_dit(dim=32, ffn_dim=64, num_heads=4, num_layers=1, dtype=torch.float32)
    # Quantize every GGUFLinear layer with in_features divisible by 32 into Q8_0
    quantized_layers = 0
    for mod in dit.modules():
        if isinstance(mod, GGUFLinear) and mod.in_features % 32 == 0 and mod.weight is not None:
            w_np = mod.weight.detach().float().numpy()
            raw = _pack_q8_0(w_np)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(mod.out_features, mod.in_features // 32, 34)
            scales = torch.from_numpy(arr[:, :, :2].copy().view(np.float16).reshape(mod.out_features, mod.in_features // 32))
            qdata = torch.from_numpy(arr[:, :, 2:].copy().view(np.int8).reshape(mod.out_features, mod.in_features))
            mod.set_gguf_weight(qdata, scales, GGML_TYPE_Q8_0, torch.float32)
            quantized_layers += 1
    assert quantized_layers > 0

    dequant_calls = 0
    orig_dequant = gguf_loader.dequantize_gguf_tensor

    def _counting_dequant(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal dequant_calls
        dequant_calls += 1
        return orig_dequant(*args, **kwargs)

    monkeypatch.setattr(gguf_loader, "dequantize_gguf_tensor", _counting_dequant)

    cond_pos = torch.randn(1, 4, 64, dtype=torch.float32)
    cond_neg = torch.randn(1, 4, 64, dtype=torch.float32)

    # Batched CFG (half_step_cfg=False)
    dequant_calls = 0
    out_batched = sample_wan22_video_streaming(
        dit=dit,
        cond_pos=cond_pos,
        cond_neg=cond_neg,
        seeds=[5],
        width=64,
        height=64,
        num_frames=5,
        steps=4,
        cfg=5.0,
        half_step_cfg=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=threading.Event(),
        emit_video_preview=lambda *_a: None,
        guard=_disabled_guard(),
    )
    batched_dequant_calls = dequant_calls

    # Forced sequential CFG
    dequant_calls = 0
    with monkeypatch.context() as mp:
        mp.setattr(wan22_dit, "_batched_cfg_within_memory_budget", lambda **_kw: False)
        out_seq = sample_wan22_video_streaming(
            dit=dit,
            cond_pos=cond_pos,
            cond_neg=cond_neg,
            seeds=[5],
            width=64,
            height=64,
            num_frames=5,
            steps=4,
            cfg=5.0,
            half_step_cfg=False,
            device=torch.device("cpu"),
            dtype=torch.float32,
            cancel_event=threading.Event(),
            emit_video_preview=lambda *_a: None,
            guard=_disabled_guard(),
        )
    seq_dequant_calls = dequant_calls

    assert batched_dequant_calls == 4 * quantized_layers
    assert seq_dequant_calls == 8 * quantized_layers
    assert batched_dequant_calls * 2 == seq_dequant_calls
    assert torch.allclose(out_batched, out_seq, atol=1e-5, rtol=1e-5)


class _TinyWordTokenizer:
    """Deterministic lightweight tokenizer matching _SPieceTokenizerAdapter interface."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 1
        self.pad_token_id = 0

    def encode_ids(self, text: str, max_len: int = 512) -> list[int]:
        words = [w for w in text.strip().split() if w]
        ids = [2 + (sum(ord(ch) * (i + 1) for i, ch in enumerate(w)) % (self.vocab_size - 2)) for w in words]
        if len(ids) >= max_len:
            ids = ids[: max_len - 1]
        ids.append(self.eos_token_id)
        return ids

    def tokenize(self, text: str) -> list[str]:
        return [w for w in text.strip().split() if w]


def _make_toy_umt5_encoder(
    *,
    d_model: int = 32,
    d_ff: int = 64,
    num_heads: int = 4,
    num_layers: int = 2,
    dtype: torch.dtype = torch.float32,
    seed: int = 77,
) -> UMT5XXLEncoder:
    torch.manual_seed(seed)
    enc = UMT5XXLEncoder(
        d_model=d_model,
        inner_dim=d_model,
        d_ff=d_ff,
        num_heads=num_heads,
        num_layers=num_layers,
        vocab_size=128,
        sp_processor=None,
    )
    enc.tokenizer = _TinyWordTokenizer(vocab_size=128)  # type: ignore[assignment]
    with torch.no_grad():
        torch.nn.init.normal_(enc.shared.weight, mean=0.0, std=0.1)
        for mod in enc.modules():
            if isinstance(mod, FP8Linear):
                w = torch.randn(mod.out_features, mod.in_features, dtype=torch.float32) * 0.05
                mod.weight = torch.nn.Parameter(w.to(torch.float8_e4m3fn), requires_grad=False)
                mod.register_buffer("scale_weight", torch.tensor(0.25, dtype=torch.float32), persistent=False)
        enc.shared.weight.data = enc.shared.weight.data.to(dtype=dtype)
        for p in enc.parameters():
            if p.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
                p.data = p.data.to(dtype=dtype)
    enc.eval()
    return enc


@pytest.mark.parametrize("weight_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize(
    ("input_dtype", "atol"),
    [
        (torch.float32, 1e-5),
        (torch.bfloat16, 2e-2),
        (torch.float16, 1e-2),
    ],
)
@pytest.mark.parametrize(
    "scale_kind",
    ["none", "scalar_0d", "scalar_1d", "scalar_2d", "per_out_channel", "per_in_channel", "full"],
)
def test_umt5_fp8_linear_scaling_shapes_and_no_weight_mutation(
    weight_dtype: torch.dtype,
    input_dtype: torch.dtype,
    atol: float,
    scale_kind: str,
) -> None:
    torch.manual_seed(123)
    in_features, out_features = 16, 12
    lin = FP8Linear(in_features, out_features)
    base_w = (torch.randn(out_features, in_features, dtype=torch.float32) * 0.5).to(weight_dtype)
    lin.weight = torch.nn.Parameter(base_w.clone(), requires_grad=False)
    weight_snapshot = lin.weight.detach().clone()

    scale: torch.Tensor | None
    if scale_kind == "none":
        scale = None
    elif scale_kind == "scalar_0d":
        scale = torch.tensor(0.35, dtype=torch.float32)
    elif scale_kind == "scalar_1d":
        scale = torch.tensor([0.35], dtype=torch.float32)
    elif scale_kind == "scalar_2d":
        scale = torch.tensor([[0.35]], dtype=torch.float32)
    elif scale_kind == "per_out_channel":
        scale = torch.linspace(0.1, 0.9, out_features, dtype=torch.float32).view(out_features, 1)
    elif scale_kind == "per_in_channel":
        scale = torch.linspace(0.1, 0.9, in_features, dtype=torch.float32).view(1, in_features)
    else:
        scale = torch.rand(out_features, in_features, dtype=torch.float32) * 0.5 + 0.1

    lin.register_buffer("scale_weight", scale, persistent=False)
    x = torch.randn(2, 5, in_features, dtype=input_dtype)

    out = lin(x)
    ref_w = weight_snapshot.to(dtype=input_dtype)
    if scale is not None:
        ref_w = ref_w * scale.to(dtype=input_dtype)
    ref = torch.nn.functional.linear(x, ref_w)

    assert out.shape == (2, 5, out_features)
    assert out.dtype == input_dtype
    assert torch.isfinite(out).all()
    assert torch.allclose(out.float(), ref.float(), atol=atol, rtol=1e-2)
    # Guardrail: self.weight must never be mutated in place
    assert torch.equal(lin.weight.data, weight_snapshot)


def test_umt5_fp8_linear_avoids_second_bf16_weight_allocation() -> None:
    from torch.utils._python_dispatch import TorchDispatchMode

    class _WeightAllocCounter(TorchDispatchMode):
        def __init__(self, min_bytes: int, excluded_ptrs: set[int]) -> None:
            super().__init__()
            self.min_bytes = min_bytes
            self.excluded_ptrs = excluded_ptrs
            self.storage_ptrs: set[int] = set()

        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.dtype == torch.bfloat16:
                if out.numel() * out.element_size() >= self.min_bytes:
                    ptr = out.untyped_storage().data_ptr()
                    if ptr not in self.excluded_ptrs:
                        self.storage_ptrs.add(ptr)
            return out

    lin = FP8Linear(256, 256)
    lin.weight = torch.nn.Parameter(
        (torch.randn(256, 256, dtype=torch.float32) * 0.1).to(torch.float8_e4m3fn),
        requires_grad=False,
    )
    x = torch.randn(2, 8, 256, dtype=torch.bfloat16)
    weight_bytes = 256 * 256 * 2  # 131,072 bytes for one BF16 weight matrix

    for scale in (
        torch.tensor(0.25, dtype=torch.float32),
        torch.linspace(0.1, 0.5, 256, dtype=torch.float32).view(256, 1),
        (torch.rand(256, 256, dtype=torch.float32) * 0.25).to(torch.bfloat16),
    ):
        lin.register_buffer("scale_weight", scale, persistent=False)
        excluded = {
            lin.weight.untyped_storage().data_ptr(),
            scale.untyped_storage().data_ptr(),
            x.untyped_storage().data_ptr(),
        }
        counter = _WeightAllocCounter(min_bytes=weight_bytes, excluded_ptrs=excluded)
        with torch.inference_mode(), counter:
            _ = lin(x)
        assert len(counter.storage_ptrs) == 1, (
            f"Expected 1 BF16 weight allocation for scale shape {tuple(scale.shape)}, got {len(counter.storage_ptrs)}"
        )


def test_umt5_stack_computes_relative_position_buckets_once_per_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(321)
    stack = UMT5Stack(num_layers=4, d_model=16, inner_dim=16, d_ff=32, num_heads=4).eval()
    for mod in stack.modules():
        if isinstance(mod, FP8Linear):
            torch.nn.init.normal_(mod.weight, mean=0.0, std=0.05)
    stack.to(dtype=torch.float32)

    x = torch.randn(2, 9, 16, dtype=torch.float32)

    # Reference: run each block independently with position_buckets=None
    with torch.inference_mode():
        ref = x
        for blk in stack.block:
            ref = blk(ref, mask=None, position_buckets=None)
        ref = stack.final_layer_norm(ref)

    calls = 0
    orig_bucket = UMT5Attention._relative_position_bucket

    def spy_bucket(rel_pos: torch.Tensor, num_buckets: int = 32, max_distance: int = 128) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return orig_bucket(rel_pos, num_buckets=num_buckets, max_distance=max_distance)

    monkeypatch.setattr(UMT5Attention, "_relative_position_bucket", staticmethod(spy_bucket))
    with torch.inference_mode():
        out = stack(x, attention_mask=None)

    assert calls == 1, f"Expected _relative_position_bucket to run once across 4 layers, got {calls}"
    assert torch.allclose(out, ref, atol=1e-6)


def test_native_facade_encode_prompts_cached_batches_misses_and_preserves_order() -> None:
    enc = _make_toy_umt5_encoder(d_model=32, d_ff=64, num_heads=4, num_layers=2, dtype=torch.bfloat16, seed=88)
    facade = backend.NativeLocalPipelineFacade.__new__(backend.NativeLocalPipelineFacade)
    facade.text_encoder = enc
    facade.device = torch.device("cpu")
    facade.dtype = torch.bfloat16
    facade.is_video_model = True
    facade.is_wan22_video = True
    facade._cond_cache = {}

    stack_batch_sizes: list[int] = []
    orig_fwd = enc.encoder.forward

    def spy_fwd(x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        stack_batch_sizes.append(int(x.shape[0]))
        return orig_fwd(x, attention_mask=attention_mask)

    enc.encoder.forward = spy_fwd  # type: ignore[method-assign]

    # 1) Cold batch with duplicate prompt deduplicates misses into 1 stack pass of size 2
    first = facade.encode_prompts_cached(["sunlit ocean reef", "blurry artifacts", "sunlit ocean reef"])
    assert stack_batch_sizes == [2]
    assert len(first) == 3
    assert first[0] is first[2]
    for text, tensor in zip(["sunlit ocean reef", "blurry artifacts", "sunlit ocean reef"], first, strict=True):
        assert tensor.shape == (1, 512, 32)
        assert tensor.device.type == "cpu"
        assert tensor.dtype == torch.bfloat16
        active_len = len(enc.tokenizer.encode_ids(text, max_len=512))  # type: ignore[union-attr]
        assert torch.equal(tensor[:, active_len:, :], torch.zeros_like(tensor[:, active_len:, :]))

    # Compare numerical equivalence with single-prompt encode_prompt
    enc.encoder.forward = orig_fwd  # type: ignore[method-assign]
    for text, tensor in zip(["sunlit ocean reef", "blurry artifacts"], first[:2], strict=True):
        ref = enc.encode_prompt(text, max_len=512, device=torch.device("cpu"), dtype=torch.bfloat16)
        assert torch.allclose(tensor.float(), ref.float(), atol=2e-2, rtol=0.0)

    # 2) Mixed cache hit + cache miss batches only the single miss
    enc.encoder.forward = spy_fwd  # type: ignore[method-assign]
    mixed = facade.encode_prompts_cached(["blurry artifacts", "glowing lantern night", "sunlit ocean reef"])
    assert stack_batch_sizes == [2, 1]
    assert mixed[0] is first[1]
    assert mixed[2] is first[0]
    assert mixed[1].shape == (1, 512, 32)

    # 3) All cached -> 0 stack passes
    warm = facade.encode_prompts_cached(["sunlit ocean reef", "glowing lantern night"])
    assert stack_batch_sizes == [2, 1]
    assert warm[0] is first[0]
    assert warm[1] is mixed[1]


def test_wan22_video_stream_batches_cold_prompt_pair_in_single_umt5_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from types import SimpleNamespace

    enc = _make_toy_umt5_encoder(d_model=16, d_ff=32, num_heads=4, num_layers=2, dtype=torch.float32, seed=99)

    class _FakeVAE:
        def decode(self, z: torch.Tensor) -> torch.Tensor:
            b, _c, t_lat, h_lat, w_lat = z.shape
            return torch.zeros((b, 3, t_lat, h_lat * 2, w_lat * 2), dtype=torch.float32)

    facade = backend.NativeLocalPipelineFacade.__new__(backend.NativeLocalPipelineFacade)
    facade.text_encoder = enc
    facade.device = torch.device("cpu")
    facade.dtype = torch.float32
    facade.is_video_model = True
    facade.is_wan22_video = True
    facade.cpu_decode_default = False
    facade.latent_fmt = Wan22LatentFormat()
    facade.dit = Wan22TI2VDiT(
        in_channels=48,
        out_channels=48,
        dim=32,
        ffn_dim=64,
        num_heads=4,
        num_layers=1,
        text_dim=16,
        freq_dim=16,
        patch_size=(1, 2, 2),
    )
    facade.vae = _FakeVAE()
    facade._cond_cache = {}
    facade._move_only = lambda _active: None  # type: ignore[method-assign]

    captured: dict[str, torch.Tensor] = {}

    def _fake_sampler(**kwargs: Any) -> torch.Tensor:
        captured["cond_pos"] = kwargs["cond_pos"].detach().clone()
        captured["cond_neg"] = kwargs["cond_neg"].detach().clone()
        b = int(kwargs["cond_pos"].shape[0])
        return torch.zeros((b, 48, 2, 4, 4), dtype=torch.float32)

    monkeypatch.setattr(backend, "sample_wan22_video_streaming", _fake_sampler)

    stack_batch_sizes: list[int] = []
    orig_fwd = enc.encoder.forward

    def spy_fwd(x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        stack_batch_sizes.append(int(x.shape[0]))
        return orig_fwd(x, attention_mask=attention_mask)

    enc.encoder.forward = spy_fwd  # type: ignore[method-assign]

    req = SimpleNamespace(
        run_id="wan22_batch_prompt_test",
        steps=2,
        num_frames=5,
        guidance_scale=5.0,
        negative_prompt="  blurry static artifacts  ",
        half_step_cfg=False,
        preview_decoder="vae",
        scheduler="euler",
    )

    final_vids, steps = backend._run_wan22_video_stream(
        facade=facade,
        caps={},
        req=req,
        prompts=["a glowing underwater coral reef", "a glowing underwater coral reef"],
        labels=["clip1", "clip2"],
        seeds=[101, 102],
        width=256,
        height=256,
        input_pil=None,
        cancel_event=threading.Event(),
        emit=lambda _ev: None,
    )

    assert steps == 2
    assert len(final_vids) == 2
    # Cold positive + negative prompt pair executes a single UMT5Stack.forward pass of batch size 2
    assert stack_batch_sizes == [2], f"Expected 1 UMT5Stack.forward pass of batch 2, got {stack_batch_sizes}"
    assert captured["cond_pos"].shape == (2, 512, 16)
    assert captured["cond_neg"].shape == (2, 512, 16)

    enc.encoder.forward = orig_fwd  # type: ignore[method-assign]
    ref_pos = enc.encode_prompt("a glowing underwater coral reef", max_len=512, device=torch.device("cpu"), dtype=torch.float32)
    ref_neg = enc.encode_prompt("blurry static artifacts", max_len=512, device=torch.device("cpu"), dtype=torch.float32)
    assert torch.allclose(captured["cond_pos"], ref_pos.repeat(2, 1, 1), atol=1e-4)
    assert torch.allclose(captured["cond_neg"], ref_neg.repeat(2, 1, 1), atol=1e-4)


