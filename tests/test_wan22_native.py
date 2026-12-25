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
from native_runtime import wan22_vae as wan22_vae_mod
from native_runtime.wan22_vae import (
    Wan22LatentFormat,
    Wan22Resample,
    Wan22ResidualBlock,
    Wan22VAE,
    _tile_starts,
    latent_to_rgb_48ch_pils,
    latent_video_to_rgb_48ch_u8_gpu,
    patchify_5d,
    unpatchify_5d,
)
from native_runtime.wan_vae import CACHE_T, _next_causal_cache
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


def test_wan22_vae_tile_starts_and_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    # 832x480 -> lh=30, lw=52 with tile=16, stride=12 -> 3x4 = 12 tiles (down from 3x5 = 15)
    assert _tile_starts(30, 16, 12) == [0, 12, 24]
    assert _tile_starts(52, 16, 12) == [0, 12, 24, 36]
    # Single row when lh <= 16 (<= 256px)
    for lh in (1, 4, 8, 12, 16):
        assert _tile_starts(lh, 16, 12) == [0]
    # Zero redundant trailing tiles whenever 0 < (dim % 192) <= 64
    for dim in (208, 224, 240, 256, 400, 416, 432, 448, 592, 640, 784, 832):
        assert 0 < (dim % 192) <= 64
        lat_len = dim // 16
        starts = _tile_starts(lat_len, 16, 12)
        assert starts[-1] + 16 >= lat_len
        if len(starts) > 1:
            assert starts[-2] + 16 < lat_len
        # Old range(0, lat_len, 12) would have launched an extra trailing tile
        assert len(starts) == len(range(0, lat_len, 12)) - 1

    vae = Wan22VAE(dim=8, dec_dim=8, z_dim=4, dim_mult=(1, 1, 1, 1), num_res_blocks=1).eval()
    conv2_calls = 0
    tile_calls: list[tuple[int, int]] = []
    orig_conv2 = vae.conv2.forward

    def counted_conv2(x: torch.Tensor) -> torch.Tensor:
        nonlocal conv2_calls
        conv2_calls += 1
        return orig_conv2(x)

    def stub_decode_projected(x: torch.Tensor, *, pace_chunks: bool = True, pace_interval_s: float = 0.05) -> torch.Tensor:
        assert pace_chunks is False
        b, _c, t_lat, th, tw = x.shape
        tile_calls.append((th, tw))
        out_t = 1 + 4 * (t_lat - 1)
        return torch.zeros((b, 3, out_t, th * 16, tw * 16), dtype=x.dtype)

    monkeypatch.setattr(vae.conv2, "forward", counted_conv2)
    monkeypatch.setattr(vae, "_decode_projected", stub_decode_projected)

    # 832x480 (lh=30, lw=52) -> 12 tiles, 1 conv2 call
    z_480p = torch.randn(1, 4, 2, 30, 52)
    out_480p = vae.tiled_decode(z_480p)
    assert out_480p.shape == (1, 3, 5, 480, 832)
    assert len(tile_calls) == 12
    assert conv2_calls == 1

    # 832x256 (lh=16, lw=52) -> 1 row x 4 cols = 4 tiles, 1 conv2 call
    conv2_calls = 0
    tile_calls.clear()
    z_256h = torch.randn(1, 4, 2, 16, 52)
    out_256h = vae.tiled_decode(z_256h)
    assert out_256h.shape == (1, 3, 5, 256, 832)
    assert len(tile_calls) == 4
    assert conv2_calls == 1

    # 448x208 (lh=13, lw=28, both satisfy 0 < dim % 192 <= 64) -> 1x2 = 2 tiles
    conv2_calls = 0
    tile_calls.clear()
    z_edge = torch.randn(1, 4, 1, 13, 28)
    out_edge = vae.tiled_decode(z_edge)
    assert out_edge.shape == (1, 3, 1, 208, 448)
    assert len(tile_calls) == 2
    assert conv2_calls == 1


def test_wan22_vae_tiled_decode_conv2_once_and_numerical_equivalence(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(123)
    vae = Wan22VAE(dim=8, dec_dim=8, z_dim=4, dim_mult=(1, 1, 1, 1), num_res_blocks=1).eval()

    conv2_calls = 0
    orig_conv2 = vae.conv2.forward

    def counted_conv2(x: torch.Tensor) -> torch.Tensor:
        nonlocal conv2_calls
        conv2_calls += 1
        return orig_conv2(x)

    monkeypatch.setattr(vae.conv2, "forward", counted_conv2)

    # 288x352 (lh=18, lw=22) -> 2x2 tiles with 64px interior H/W blend seams
    z = torch.randn(1, 4, 2, 18, 22) * 0.25
    out_tiled = vae.tiled_decode(z)
    assert conv2_calls == 1
    assert out_tiled.shape == (1, 3, 5, 288, 352)
    assert torch.isfinite(out_tiled).all()

    # Reference: per-tile _decode_direct with identical 64px linear blending
    with torch.inference_mode():
        ref_rows: list[list[torch.Tensor]] = []
        for i in (0, 12):
            ref_row: list[torch.Tensor] = []
            for j in (0, 12):
                ref_row.append(vae._decode_direct(z[:, :, :, i : i + 16, j : j + 16]).cpu())
            ref_rows.append(ref_row)
        assembled_rows: list[torch.Tensor] = []
        for i, row in enumerate(ref_rows):
            assembled_row: list[torch.Tensor] = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = vae._blend_v(ref_rows[i - 1][j], tile, 64)
                if j > 0:
                    tile = vae._blend_h(row[j - 1], tile, 64)
                end_h = None if i == 1 else 192
                end_w = None if j == 1 else 192
                assembled_row.append(tile[:, :, :, :end_h, :end_w])
            assembled_rows.append(torch.cat(assembled_row, dim=-1))
        out_ref_tiled = torch.cat(assembled_rows, dim=-2)[:, :, :, :288, :352].clamp(-1.0, 1.0)
    assert torch.allclose(out_tiled, out_ref_tiled, atol=1e-5, rtol=1e-5)

    # Also verify exact match against direct decode when decoder is spatially pointwise
    def pointwise_decode_projected(x: torch.Tensor, *, pace_chunks: bool = True, pace_interval_s: float = 0.05) -> torch.Tensor:
        rgb = x[:, :3].repeat_interleave(16, dim=-2).repeat_interleave(16, dim=-1)
        return rgb.clamp(-1.0, 1.0)

    monkeypatch.setattr(vae, "_decode_projected", pointwise_decode_projected)
    z_asym = torch.randn(1, 4, 2, 16, 28) * 0.5  # 256x448 -> 1x2 tiles
    conv2_calls = 0
    out_pw_tiled = vae.tiled_decode(z_asym)
    assert conv2_calls == 1
    with torch.inference_mode():
        out_pw_direct = vae._decode_direct(z_asym)
    assert out_pw_tiled.shape == out_pw_direct.shape == (1, 3, 2, 256, 448)
    assert torch.allclose(out_pw_tiled, out_pw_direct, atol=1e-6)


def test_next_causal_cache_clone_free_and_slice_detach(monkeypatch: pytest.MonkeyPatch) -> None:
    clone_calls = 0
    orig_clone = torch.Tensor.clone

    def tracked_clone(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal clone_calls
        clone_calls += 1
        return orig_clone(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", tracked_clone)

    # 1-frame chunk with tensor prev -> torch.cat allocates fresh tensor, 0 .clone() calls
    prev = torch.randn(1, 4, 1, 4, 4)
    cur = torch.randn(1, 4, 1, 4, 4)
    expected = torch.cat([prev, cur], dim=2)
    clone_calls = 0
    cache = _next_causal_cache(prev, cur)
    assert clone_calls == 0
    assert cache.shape == (1, 4, CACHE_T, 4, 4)
    assert cache.is_contiguous()
    assert torch.equal(cache, expected)
    # Mutating inputs must not affect cached tensor
    prev.zero_()
    cur.zero_()
    assert torch.equal(cache, expected)

    # Multi-frame chunk (t >= CACHE_T) -> slice view is detached via clone
    wide = torch.randn(1, 4, CACHE_T + 1, 4, 4)
    wide_tail = orig_clone(wide[:, :, -CACHE_T:, :, :])
    clone_calls = 0
    cache_wide = _next_causal_cache(prev, wide)
    assert clone_calls == 1
    assert cache_wide.data_ptr() != wide.data_ptr()
    wide.zero_()
    assert torch.equal(cache_wide, wide_tail)

    # First 1-frame chunk with prev=None -> slice view is detached via clone
    first = torch.randn(1, 4, 1, 4, 4)
    first_copy = orig_clone(first)
    clone_calls = 0
    cache_first = _next_causal_cache(None, first)
    assert clone_calls == 1
    assert cache_first.data_ptr() != first.data_ptr()
    first.zero_()
    assert torch.equal(cache_first, first_copy)

    # Wan22ResidualBlock and Wan22Resample("upsample3d") do not call .clone() on 1-frame chunks once primed
    res_block = Wan22ResidualBlock(4, 4).eval()
    feat_cache: list[Any] = [None, None]
    x0 = torch.randn(1, 4, 1, 4, 4)
    x1 = torch.randn(1, 4, 1, 4, 4)
    _ = res_block(x0, feat_cache=feat_cache, feat_idx=[0])
    clone_calls = 0
    _ = res_block(x1, feat_cache=feat_cache, feat_idx=[0])
    assert clone_calls == 0

    up3d = Wan22Resample(4, "upsample3d").eval()
    up_cache: list[Any] = [None]
    _ = up3d(x0, feat_cache=up_cache, feat_idx=[0])  # sets "Rep"
    clone_calls = 0
    _ = up3d(x1, feat_cache=up_cache, feat_idx=[0])  # "Rep" + 1-frame chunk -> torch.cat(zeros, cur)
    assert clone_calls == 0
    _ = up3d(torch.randn(1, 4, 1, 4, 4), feat_cache=up_cache, feat_idx=[0])  # tensor prev + 1-frame chunk
    assert clone_calls == 0


def test_wan22_vae_tiled_decode_cuda_pacing_and_no_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    vae = Wan22VAE(dim=8, dec_dim=8, z_dim=4, dim_mult=(1, 1, 1, 1), num_res_blocks=1).eval()

    class _FakeCudaTensor:
        class _Dev:
            type = "cuda"

        device = _Dev()

        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape

        def __getitem__(self, item: Any) -> _FakeCudaTensor:
            _, _, _, h_sl, w_sl = item
            b, c, t, lh, lw = self.shape
            h_start, h_stop, _ = h_sl.indices(lh)
            w_start, w_stop, _ = w_sl.indices(lw)
            return _FakeCudaTensor((b, c, t, h_stop - h_start, w_stop - w_start))

    guard_calls: list[str] = []
    sleep_calls: list[float] = []
    sync_calls = 0

    monkeypatch.setattr(wan22_vae_mod, "assert_memory_safe", lambda ctx="": guard_calls.append(ctx))
    monkeypatch.setattr(wan22_vae_mod.time, "sleep", lambda s: sleep_calls.append(s))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected cuda.synchronize")))
    monkeypatch.setattr(vae.conv2, "forward", lambda z: _FakeCudaTensor(tuple(z.shape)))
    monkeypatch.setattr(
        vae,
        "_decode_projected",
        lambda x_tile, *, pace_chunks=True, pace_interval_s=0.05: torch.zeros(
            (x_tile.shape[0], 3, 1 + 4 * (x_tile.shape[2] - 1), x_tile.shape[3] * 16, x_tile.shape[4] * 16)
        ),
    )

    # 832x480x81f (t_lat=21, lh=30, lw=52) -> 12 tiles, 12 guard checks, 12 sleeps, 0 cuda.synchronize
    z_fake = _FakeCudaTensor((1, 4, 21, 30, 52))
    out = vae.tiled_decode(z_fake)  # type: ignore[arg-type]
    assert out.shape == (1, 3, 81, 480, 832)
    assert len(guard_calls) == 12
    assert len(sleep_calls) == 12
    assert sync_calls == 0

