"""Unit tests for native pure-PyTorch Wan 2.2 TI2V-5B GGUF, UMT5-XXL, and 48-ch Wan 2.2 VAE."""
from __future__ import annotations

import gc
import struct
import sys
import threading
import weakref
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
from native_runtime.sampler import CancelledError
from native_runtime.wan22_dit import (
    Wan22TI2VDiT,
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


def _make_toy_wan22_dit(*, quantized: bool = False, seed: int = 1234) -> Wan22TI2VDiT:
    """Build a small deterministic Wan22TI2VDiT with either F32 or Q8_0 GGUFLinear weights."""
    gen = torch.Generator().manual_seed(seed)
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
    for m in dit.modules():
        if isinstance(m, GGUFLinear):
            w = torch.randn((m.out_features, m.in_features), generator=gen, dtype=torch.float32) * 0.02
            if quantized:
                # Pack as Q8_0 (blocks of 32 along in_features)
                flat = w.view(-1, 32)
                amax = flat.abs().amax(dim=-1, keepdim=True)
                scale = (amax / 127.0).clamp(min=1e-6).to(torch.float16)
                q = torch.clamp(torch.round(flat / scale.float()), -127, 127).to(torch.int8)
                qw = q.view(m.out_features, m.in_features)
                qs = scale.view(m.out_features, m.in_features // 32)
                m.set_gguf_weight(qw, qs, GGML_TYPE_Q8_0, torch.float32)
            else:
                m.set_gguf_weight(w, None, GGML_TYPE_F32, torch.float32)
            if m.bias is not None:
                b = torch.randn((m.out_features,), generator=gen, dtype=torch.float32) * 0.01
                m.set_bias(b, torch.float32)
    return dit


def test_wan22_precomputed_kv_equivalence_t2v_i2v_and_batch_broadcast() -> None:
    dit = _make_toy_wan22_dit(quantized=True, seed=7)
    before_attrs = set(dit.__dict__.keys())

    x1 = torch.randn(1, 48, 3, 4, 6, dtype=torch.float32)
    ctx1 = torch.randn(1, 8, 64, dtype=torch.float32)

    with torch.inference_mode():
        kv1 = dit.prepare_cross_attn_kv(ctx1)
        assert isinstance(kv1, tuple)
        assert len(kv1) == len(dit.blocks)
        for k, v in kv1:
            assert k.shape == (1, dit.num_heads, 8, dit.head_dim)
            assert v.shape == (1, dit.num_heads, 8, dit.head_dim)

        # Ensure no long-lived KV state is stored on the model instance
        assert set(dit.__dict__.keys()) == before_attrs

        # T2V uniform timestep (B=1)
        t_t2v = torch.tensor([500.0])
        ref_t2v = dit(x1, t_t2v, ctx1)
        cached_t2v = dit(x1, t_t2v, cross_attn_kv=kv1)
        assert torch.allclose(cached_t2v, ref_t2v, atol=1e-5, rtol=1e-5)

        # I2V per-frame timestep (B=1, T_lat=3)
        t_i2v = torch.tensor([[0.0, 500.0, 500.0]])
        ref_i2v = dit(x1, t_i2v, ctx1)
        cached_i2v = dit(x1, t_i2v, cross_attn_kv=kv1)
        assert torch.allclose(cached_i2v, ref_i2v, atol=1e-5, rtol=1e-5)

        # Batch broadcasting: repeated identical prompt across B=2 deduplicates to B_ctx=1
        x2 = torch.randn(2, 48, 3, 4, 6, dtype=torch.float32)
        ctx_shared = ctx1.repeat(2, 1, 1)
        kv_shared = dit.prepare_cross_attn_kv(ctx_shared)
        for k, v in kv_shared:
            assert k.shape == (1, dit.num_heads, 8, dit.head_dim)
            assert v.shape == (1, dit.num_heads, 8, dit.head_dim)

        t2_t2v = torch.tensor([500.0, 500.0])
        ref_shared = dit(x2, t2_t2v, ctx_shared)
        cached_shared = dit(x2, t2_t2v, cross_attn_kv=kv_shared)
        assert torch.allclose(cached_shared, ref_shared, atol=1e-5, rtol=1e-5)

        # Distinct prompts across B=2 retain B_ctx=2
        ctx_distinct = torch.cat([ctx1, torch.randn(1, 8, 64, dtype=torch.float32)], dim=0)
        kv_distinct = dit.prepare_cross_attn_kv(ctx_distinct)
        for k, v in kv_distinct:
            assert k.shape == (2, dit.num_heads, 8, dit.head_dim)
            assert v.shape == (2, dit.num_heads, 8, dit.head_dim)

        t2_i2v = torch.tensor([[0.0, 500.0, 500.0], [0.0, 500.0, 500.0]])
        ref_distinct = dit(x2, t2_i2v, ctx_distinct)
        cached_distinct = dit(x2, t2_i2v, cross_attn_kv=kv_distinct)
        assert torch.allclose(cached_distinct, ref_distinct, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("cfg", "use_i2v", "sampler_name"),
    [
        (5.0, False, "euler"),
        (1.0, False, "euler"),
        (5.0, True, "euler"),
        (5.0, False, "res_multistep"),
    ],
)
def test_wan22_sampling_matches_uncached_reference(cfg: float, use_i2v: bool, sampler_name: str) -> None:
    dit = _make_toy_wan22_dit(quantized=True, seed=19)
    cond_pos = torch.randn(1, 6, 64, dtype=torch.float32)
    cond_neg = torch.randn(1, 6, 64, dtype=torch.float32)
    cond_f0 = torch.randn(1, 48, 1, 16, 16, dtype=torch.float32) if use_i2v else None
    cancel_event = threading.Event()
    noop_preview = lambda *_args, **_kwargs: None

    # Run optimized (cached KV) sampler
    out_cached = sample_wan22_video_streaming(
        dit=dit,
        cond_pos=cond_pos,
        cond_neg=cond_neg,
        seeds=[42],
        width=256,
        height=256,
        num_frames=5,
        steps=3,
        cfg=cfg,
        half_step_cfg=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=cancel_event,
        emit_video_preview=noop_preview,
        cond_frame0_lat_in=cond_f0,
        sampler_name=sampler_name,
    )

    # Compare against uncached forward pass by routing forward calls without cross_attn_kv
    orig_forward = dit.forward

    def _uncached_forward(
        x_lat: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor | None = None,
        cross_attn_kv: Any = None,
    ) -> torch.Tensor:
        if cross_attn_kv is not None:
            ctx = cond_pos if cross_attn_kv is pos_kv_ref[0] else cond_neg
            return orig_forward(x_lat, timesteps, ctx, cross_attn_kv=None)
        return orig_forward(x_lat, timesteps, context, cross_attn_kv=None)

    pos_kv_ref: list[Any] = []
    orig_prepare = dit.prepare_cross_attn_kv

    def _capture_prepare(context: torch.Tensor, **kwargs: Any) -> Any:
        kv = orig_prepare(context, **kwargs)
        if not pos_kv_ref:
            pos_kv_ref.append(kv)
        return kv

    dit.prepare_cross_attn_kv = _capture_prepare  # type: ignore[method-assign]
    dit.forward = _uncached_forward  # type: ignore[method-assign]
    try:
        out_uncached = sample_wan22_video_streaming(
            dit=dit,
            cond_pos=cond_pos,
            cond_neg=cond_neg,
            seeds=[42],
            width=256,
            height=256,
            num_frames=5,
            steps=3,
            cfg=cfg,
            half_step_cfg=False,
            device=torch.device("cpu"),
            dtype=torch.float32,
            cancel_event=cancel_event,
            emit_video_preview=noop_preview,
            cond_frame0_lat_in=cond_f0,
            sampler_name=sampler_name,
        )
    finally:
        dit.prepare_cross_attn_kv = orig_prepare  # type: ignore[method-assign]
        dit.forward = orig_forward  # type: ignore[method-assign]

    assert torch.allclose(out_cached, out_uncached, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(("cfg", "expected_branches"), [(5.0, 2), (1.0, 1)])
def test_wan22_sampling_gguf_linear_prompt_projection_runs_once_per_branch(
    monkeypatch: pytest.MonkeyPatch,
    cfg: float,
    expected_branches: int,
) -> None:
    dit = _make_toy_wan22_dit(quantized=True, seed=31)
    module_names = {mod: name for name, mod in dit.named_modules() if isinstance(mod, GGUFLinear)}
    counts: dict[str, int] = {name: 0 for name in module_names.values()}

    orig_linear_forward = GGUFLinear.forward

    def _counted_forward(self: GGUFLinear, x: torch.Tensor) -> torch.Tensor:
        name = module_names.get(self)
        if name is not None:
            counts[name] += 1
        return orig_linear_forward(self, x)

    monkeypatch.setattr(GGUFLinear, "forward", _counted_forward)

    steps = 5
    cond_pos = torch.randn(1, 6, 64, dtype=torch.float32)
    cond_neg = torch.randn(1, 6, 64, dtype=torch.float32)
    cancel_event = threading.Event()

    sample_wan22_video_streaming(
        dit=dit,
        cond_pos=cond_pos,
        cond_neg=cond_neg,
        seeds=[101],
        width=256,
        height=256,
        num_frames=5,
        steps=steps,
        cfg=cfg,
        half_step_cfg=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cancel_event=cancel_event,
        emit_video_preview=lambda *_args, **_kwargs: None,
    )

    assert counts["text_fc1"] == expected_branches
    assert counts["text_fc2"] == expected_branches
    for bi in range(len(dit.blocks)):
        assert counts[f"blocks.{bi}.cross_attn.k"] == expected_branches
        assert counts[f"blocks.{bi}.cross_attn.v"] == expected_branches
        # Query and output projections still run every step per branch
        assert counts[f"blocks.{bi}.cross_attn.q"] == steps * expected_branches
        assert counts[f"blocks.{bi}.cross_attn.o"] == steps * expected_branches


def test_wan22_sampling_releases_precomputed_kv_on_cancel_and_completion() -> None:
    dit = _make_toy_wan22_dit(quantized=False, seed=55)
    cond_pos = torch.randn(1, 6, 64, dtype=torch.float32)
    cond_neg = torch.randn(1, 6, 64, dtype=torch.float32)

    def _run_and_collect_weakrefs(*, cancel_on_step: bool) -> list[weakref.ReferenceType[torch.Tensor]]:
        weak_tensors: list[weakref.ReferenceType[torch.Tensor]] = []
        orig_prepare = dit.prepare_cross_attn_kv

        def _tracking_prepare(context: torch.Tensor, **kwargs: Any) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
            kv = orig_prepare(context, **kwargs)
            for k, v in kv:
                weak_tensors.append(weakref.ref(k))
                weak_tensors.append(weakref.ref(v))
            return kv

        cancel_event = threading.Event()

        def _preview(_lat: torch.Tensor, step_num: float, _stage: str, _w: int, _h: int) -> None:
            if cancel_on_step and step_num >= 0.5:
                cancel_event.set()

        dit.prepare_cross_attn_kv = _tracking_prepare  # type: ignore[method-assign]
        try:
            if cancel_on_step:
                with pytest.raises(CancelledError):
                    sample_wan22_video_streaming(
                        dit=dit,
                        cond_pos=cond_pos,
                        cond_neg=cond_neg,
                        seeds=[7],
                        width=256,
                        height=256,
                        num_frames=5,
                        steps=4,
                        cfg=5.0,
                        half_step_cfg=True,
                        device=torch.device("cpu"),
                        dtype=torch.float32,
                        cancel_event=cancel_event,
                        emit_video_preview=_preview,
                    )
            else:
                sample_wan22_video_streaming(
                    dit=dit,
                    cond_pos=cond_pos,
                    cond_neg=cond_neg,
                    seeds=[7],
                    width=256,
                    height=256,
                    num_frames=5,
                    steps=2,
                    cfg=5.0,
                    half_step_cfg=False,
                    device=torch.device("cpu"),
                    dtype=torch.float32,
                    cancel_event=cancel_event,
                    emit_video_preview=_preview,
                )
        finally:
            dit.prepare_cross_attn_kv = orig_prepare  # type: ignore[method-assign]
        return weak_tensors

    # 1. Mid-run cancellation drops all precomputed KV tensors
    cancel_refs = _run_and_collect_weakrefs(cancel_on_step=True)
    assert len(cancel_refs) == 2 * len(dit.blocks) * 2  # pos + neg branches, k + v per block
    gc.collect()
    assert all(ref() is None for ref in cancel_refs)

    # 2. Normal completion also drops all precomputed KV tensors
    done_refs = _run_and_collect_weakrefs(cancel_on_step=False)
    assert len(done_refs) == 2 * len(dit.blocks) * 2
    gc.collect()
    assert all(ref() is None for ref in done_refs)
