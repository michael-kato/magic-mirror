#!/usr/bin/env python3
"""
Standalone CUDA / CPU benchmark and self-verification script for GGUF Q4_0
dequantization peak VRAM (`gguf-q4-0-dequant-peak-vram`) and run-scoped BF16
weight caching on `GGUFLinear` / `Wan22TI2VDiT`.

Usage:
  # Run full CUDA benchmark (auto-detects CUDA; falls back cleanly with message if unavailable)
  python3 scripts/bench_gguf_q4_0.py

  # Quick CPU parity + lifecycle verification + benchmark
  python3 scripts/bench_gguf_q4_0.py --device cpu --verify

  # Full CUDA benchmark + self-verification
  python3 scripts/bench_gguf_q4_0.py --device cuda --verify
"""
from __future__ import annotations

import argparse
import gc
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import gpu_accel

    gpu_accel.configure_gpu_env()
except Exception:
    pass

import torch

from native_runtime import gguf_loader
from native_runtime.gguf_loader import (
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q8_0,
    GGUFLinear,
    dequantize_gguf_tensor,
)
from native_runtime.sampler import CancelledError, VideoSamplingConfig
from native_runtime.wan22_dit import (
    Wan22TI2VDiT,
    compute_wan22_weight_cache_budget_bytes,
    sample_wan22_video_streaming,
)
from resource_guard import GuardPolicy, ResourceGuard, ResourceSnapshot

METRIC_NAME = "gguf-q4-0-dequant-peak-vram"


def baseline_dequantize_q4_0(
    data: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reference pre-optimization Q4_0 dequantization (full-size nibble temporaries + BF16 sub_)."""
    prefix = data.shape[:-1]
    n_blk = scale.shape[-1]
    s = scale if scale.dtype == dtype else scale.to(dtype=dtype)
    p = data.reshape(*prefix, n_blk, 16)
    out = torch.empty((*prefix, n_blk, 32), dtype=dtype, device=data.device)
    out[..., :16] = p & 0x0F
    out[..., 16:] = p >> 4
    out.sub_(8.0)
    if s.requires_grad:
        out = out * s.unsqueeze(-1)
    else:
        out.mul_(s.unsqueeze(-1))
    return out.reshape(*prefix, n_blk * 32)


def _make_q4_0_tensors(
    rows: int,
    cols: int,
    *,
    device: torch.device,
    scale_dtype: torch.dtype = torch.float16,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cols % 32 != 0:
        raise ValueError(f"cols must be divisible by 32 for Q4_0, got {cols}")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    packed = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=gen).to(device)
    scale = (torch.randn((rows, cols // 32), dtype=torch.float32, generator=gen) * 0.05).to(
        device=device, dtype=scale_dtype
    )
    return packed.contiguous(), scale.contiguous()


def _make_q8_0_tensors(
    rows: int,
    cols: int,
    *,
    device: torch.device,
    scale_dtype: torch.dtype = torch.float16,
    seed: int = 43,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cols % 32 != 0:
        raise ValueError(f"cols must be divisible by 32 for Q8_0, got {cols}")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    quants = torch.randint(-127, 128, (rows, cols), dtype=torch.int8, generator=gen).to(device)
    scale = (torch.randn((rows, cols // 32), dtype=torch.float32, generator=gen) * 0.05).to(
        device=device, dtype=scale_dtype
    )
    return quants.contiguous(), scale.contiguous()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_dequant(
    fn: Any,
    packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    device: torch.device,
    warmup: int,
    iters: int,
) -> dict[str, float]:
    for _ in range(max(1, warmup)):
        out = fn(packed, scale)
        del out
    _sync(device)

    peak_vram_mb = float("nan")
    delta_peak_mb = float("nan")
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        base_alloc = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        out = fn(packed, scale)
        torch.cuda.synchronize(device)
        peak_bytes = torch.cuda.max_memory_allocated(device)
        peak_vram_mb = peak_bytes / (1024.0 * 1024.0)
        delta_peak_mb = (peak_bytes - base_alloc) / (1024.0 * 1024.0)
        del out
        torch.cuda.empty_cache()

    times_ms: list[float] = []
    for _ in range(max(1, iters)):
        _sync(device)
        t0 = time.perf_counter()
        out = fn(packed, scale)
        _sync(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        del out

    return {
        "peak_vram_mb": peak_vram_mb,
        "delta_peak_mb": delta_peak_mb,
        "median_ms": statistics.median(times_ms),
        "min_ms": min(times_ms),
    }


def _benchmark_gguf_linear_multistep(
    rows: int,
    cols: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    steps: int,
    batch_tokens: int = 32,
) -> dict[str, float]:
    packed, scale = _make_q4_0_tensors(rows, cols, device=device, scale_dtype=dtype, seed=77)
    layer = GGUFLinear(cols, rows, bias=True).to(device)
    layer.set_gguf_weight(packed, scale, GGML_TYPE_Q4_0, dtype)
    layer.set_bias(torch.zeros(rows, device=device, dtype=dtype), dtype)

    gen = torch.Generator(device="cpu").manual_seed(99)
    x = torch.randn((1, batch_tokens, cols), dtype=torch.float32, generator=gen).to(device=device, dtype=dtype)

    def _run_steps(use_cache: bool) -> tuple[float, float, torch.Tensor]:
        layer.enable_weight_cache(use_cache)
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        _sync(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            y = x
            for _ in range(steps):
                y = layer(x)
        _sync(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else float("nan")
        )
        out_copy = y.detach().clone()
        layer.enable_weight_cache(False)
        del y
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return elapsed_ms, peak_mb, out_copy

    # Warmup
    with torch.inference_mode():
        _ = layer(x)
    _sync(device)

    uncached_ms, uncached_peak_mb, y_uncached = _run_steps(False)
    cached_ms, cached_peak_mb, y_cached = _run_steps(True)
    max_diff = (y_uncached.float() - y_cached.float()).abs().max().item()
    assert torch.allclose(y_uncached.float(), y_cached.float(), atol=1e-5, rtol=1e-5), (
        f"GGUFLinear cached vs uncached mismatch: max_diff={max_diff}"
    )

    return {
        "steps": float(steps),
        "uncached_ms": uncached_ms,
        "cached_ms": cached_ms,
        "speedup": uncached_ms / max(cached_ms, 1e-9),
        "uncached_peak_mb": uncached_peak_mb,
        "cached_peak_mb": cached_peak_mb,
        "max_diff": max_diff,
    }


def _make_tiny_quantized_wan_dit(qtype: int, dtype: torch.dtype, device: torch.device) -> Wan22TI2VDiT:
    dit = Wan22TI2VDiT(
        in_channels=48,
        out_channels=48,
        dim=64,
        ffn_dim=128,
        num_heads=2,
        num_layers=2,
        text_dim=64,
        freq_dim=32,
        patch_size=(1, 2, 2),
    )
    seed = 100
    for mod in dit.modules():
        if isinstance(mod, GGUFLinear):
            seed += 1
            if qtype == GGML_TYPE_Q4_0:
                qdata, qscale = _make_q4_0_tensors(
                    mod.out_features, mod.in_features, device=torch.device("cpu"), scale_dtype=dtype, seed=seed
                )
            else:
                qdata, qscale = _make_q8_0_tensors(
                    mod.out_features, mod.in_features, device=torch.device("cpu"), scale_dtype=dtype, seed=seed
                )
            mod.set_gguf_weight(qdata, qscale, qtype, dtype)
            mod.set_bias(torch.zeros(mod.out_features, dtype=dtype), dtype)
    dit.to(device=device)
    dit.eval()
    return dit


def run_verification(device: torch.device) -> None:
    """Self-verification suite covering Q4_0/Q8_0 parity, budgeting, call counts, and lifecycle."""
    print(f"[verify] Running self-verification suite on {device}...")

    # 1. Q4_0 dequantize_gguf_tensor parity across shapes, dtypes, and scale dtypes
    for shape in ((64, 128), (129, 256), (3072, 12288)):
        rows, cols = shape
        for scale_dtype in (torch.float16, torch.bfloat16):
            packed, scale = _make_q4_0_tensors(rows, cols, device=device, scale_dtype=scale_dtype, seed=11)
            for out_dtype in (torch.bfloat16, torch.float32):
                ref = baseline_dequantize_q4_0(packed, scale, dtype=out_dtype)
                opt = dequantize_gguf_tensor(packed, scale, GGML_TYPE_Q4_0, dtype=out_dtype)
                assert ref.shape == opt.shape == (rows, cols)
                assert ref.dtype == opt.dtype == out_dtype
                assert torch.allclose(ref.float(), opt.float(), atol=1e-5, rtol=1e-5), (
                    f"Q4_0 parity failed for shape={shape}, scale={scale_dtype}, out={out_dtype}"
                )
                del ref, opt

    # 1D and autograd-scale edge cases
    p_1d = torch.randint(0, 256, (64,), dtype=torch.uint8, device=device)
    s_1d = torch.randn((4,), dtype=torch.float32, device=device, requires_grad=True)
    ref_1d = baseline_dequantize_q4_0(p_1d, s_1d, dtype=torch.float32)
    opt_1d = dequantize_gguf_tensor(p_1d, s_1d, GGML_TYPE_Q4_0, dtype=torch.float32)
    assert torch.allclose(ref_1d, opt_1d, atol=1e-5, rtol=1e-5)
    assert opt_1d.requires_grad
    print("[verify] PASS: Q4_0 dequantize_gguf_tensor numerical parity (shapes, dtypes, 1D, requires_grad)")

    # 2. GGUFLinear cached vs uncached parity for Q8_0 and Q4_0 across BF16 and FP32 + immutability
    for qtype, qname in ((GGML_TYPE_Q8_0, "Q8_0"), (GGML_TYPE_Q4_0, "Q4_0")):
        for out_dtype in (torch.bfloat16, torch.float32):
            layer = GGUFLinear(128, 64, bias=True).to(device)
            if qtype == GGML_TYPE_Q4_0:
                qdata, qscale = _make_q4_0_tensors(64, 128, device=device, scale_dtype=out_dtype, seed=21)
            else:
                qdata, qscale = _make_q8_0_tensors(64, 128, device=device, scale_dtype=out_dtype, seed=21)
            qw_orig = qdata.clone()
            qs_orig = qscale.clone()
            layer.set_gguf_weight(qdata, qscale, qtype, out_dtype)
            layer.set_bias(torch.randn(64, device=device, dtype=out_dtype) * 0.01, out_dtype)
            x = torch.randn((2, 4, 128), device=device, dtype=out_dtype)

            layer.enable_weight_cache(False)
            y_uncached = layer(x)
            assert layer._cached_weight is None

            layer.enable_weight_cache(True)
            y_cached_1 = layer(x)
            cached_ref = layer._cached_weight
            assert cached_ref is not None
            y_cached_2 = layer(x)
            assert layer._cached_weight is cached_ref

            assert torch.allclose(y_uncached.float(), y_cached_1.float(), atol=1e-5, rtol=1e-5), f"{qname}/{out_dtype} mismatch"
            assert torch.allclose(y_uncached.float(), y_cached_2.float(), atol=1e-5, rtol=1e-5), f"{qname}/{out_dtype} reuse mismatch"

            # Verify immutable quantized buffers
            assert layer.qweight is not None and torch.equal(layer.qweight, qw_orig)
            assert layer.qscale is not None and torch.equal(layer.qscale, qs_orig)

            # Verify dtype key refresh
            alt_dtype = torch.float32 if out_dtype == torch.bfloat16 else torch.bfloat16
            _ = layer(x.to(dtype=alt_dtype))
            assert layer._cached_weight is not None and layer._cached_weight.dtype == alt_dtype

            # Verify .to("cpu") clears cache automatically
            layer.to("cpu")
            assert layer._cached_weight is None
    print("[verify] PASS: GGUFLinear Q8_0/Q4_0 cached vs uncached parity, immutability, and _apply clearing")

    # 3. Multi-step Wan22TI2VDiT dequantization call count (full, partial, zero budget) + FFN priority
    dit = _make_tiny_quantized_wan_dit(GGML_TYPE_Q4_0, torch.float32, device)
    quant_layers = [m for m in dit.modules() if isinstance(m, GGUFLinear) and m.is_quantized]
    n_quant = len(quant_layers)
    assert n_quant > 0

    call_count = 0
    orig_dequant = gguf_loader.dequantize_gguf_tensor

    def _counting_dequant(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal call_count
        call_count += 1
        return orig_dequant(*args, **kwargs)

    gguf_loader.dequantize_gguf_tensor = _counting_dequant
    try:
        cond_pos = torch.randn((1, 4, 64), device=device, dtype=torch.float32)
        cond_neg = torch.randn((1, 4, 64), device=device, dtype=torch.float32)
        cancel_ev = threading.Event()
        cfg_4step = VideoSamplingConfig(
            width=32,
            height=32,
            num_frames=1,
            steps=4,
            cfg=5.0,
            half_step_cfg=False,
            sampler_name="euler",
            shift=5.0,
        )

        # Full budget: 1 dequant per layer across 4 batched steps (instead of 4 * n_quant)
        call_count = 0
        with dit.weight_cache_scope(max_bytes=1024 * 1024 * 1024, dtype=torch.float32) as (cached_n, _):
            assert cached_n == n_quant
            _ = sample_wan22_video_streaming(
                dit=dit,
                cond_pos=cond_pos,
                cond_neg=cond_neg,
                seeds=[123],
                device=device,
                dtype=torch.float32,
                cancel_event=cancel_ev,
                emit_video_preview=lambda *_a: None,
                config=cfg_4step,
            )
        assert call_count == n_quant, f"Expected {n_quant} dequant calls with full cache, got {call_count}"
        assert all(m._cached_weight is None for m in quant_layers), "Cache was not cleared after scope exit"

        # Zero budget: falls back to on-the-fly dequantization (4 * n_quant calls)
        call_count = 0
        with dit.weight_cache_scope(max_bytes=0, dtype=torch.float32) as (cached_n, cached_b):
            assert cached_n == 0 and cached_b == 0
            _ = sample_wan22_video_streaming(
                dit=dit,
                cond_pos=cond_pos,
                cond_neg=cond_neg,
                seeds=[123],
                device=device,
                dtype=torch.float32,
                cancel_event=cancel_ev,
                emit_video_preview=lambda *_a: None,
                config=cfg_4step,
            )
        assert call_count == 4 * n_quant, f"Expected {4 * n_quant} dequant calls with zero budget, got {call_count}"

        # Partial budget: fits only 2 largest layers (should prioritize FFN fc1/fc2 or largest layers)
        ffn_bytes = dit.blocks[0].ffn.fc1.dequantized_nbytes(dtype=torch.float32)
        cached_n, cached_b = dit.enable_weight_cache(max_bytes=ffn_bytes * 2, dtype=torch.float32)
        assert cached_b <= ffn_bytes * 2
        assert cached_n >= 1
        dit.clear_weight_cache(disable=True)
        assert all(m._cached_weight is None and not m._cache_dequantized for m in quant_layers)

        # Lifecycle: CancelledError clears cache
        cancel_ev.set()
        try:
            with dit.weight_cache_scope(max_bytes=1024 * 1024 * 1024, dtype=torch.float32):
                _ = sample_wan22_video_streaming(
                    dit=dit,
                    cond_pos=cond_pos,
                    cond_neg=cond_neg,
                    seeds=[123],
                    device=device,
                    dtype=torch.float32,
                    cancel_event=cancel_ev,
                    emit_video_preview=lambda *_a: None,
                    config=cfg_4step,
                )
            raise AssertionError("Expected CancelledError")
        except CancelledError:
            pass
        assert all(m._cached_weight is None and not m._cache_dequantized for m in quant_layers)

        # Lifecycle: OutOfMemoryError clears cache
        try:
            with dit.weight_cache_scope(max_bytes=1024 * 1024 * 1024, dtype=torch.float32):
                # Populate at least one cached weight
                _ = dit.blocks[0].ffn.fc1(torch.randn((1, 2, 64), device=device, dtype=torch.float32))
                assert dit.blocks[0].ffn.fc1._cached_weight is not None
                raise torch.cuda.OutOfMemoryError("simulated OOM")
        except torch.cuda.OutOfMemoryError:
            pass
        assert all(m._cached_weight is None and not m._cache_dequantized for m in quant_layers)
    finally:
        gguf_loader.dequantize_gguf_tensor = orig_dequant
    print(f"[verify] PASS: Wan22TI2VDiT multi-step call counts (full={n_quant}, zero={4 * n_quant}), partial budget, and lifecycle")

    # 4. ResourceGuard budget helper checks
    class _StubGuard(ResourceGuard):
        def __init__(self, snap: ResourceSnapshot, policy: GuardPolicy) -> None:
            self._snap = snap
            super().__init__(policy=policy)

        def sample_now(self) -> ResourceSnapshot:
            return self._snap

    policy = GuardPolicy(
        enabled=True,
        min_vram_free_gb=2.0,
        emergency_vram_free_gb=1.0,
        emergency_gtt_spill_gb=4.0,
    )
    cuda_dev = torch.device("cuda")

    # High VRAM headroom (24 GB GPU after 5 GB DiT -> 18 GB free)
    g_hi = _StubGuard(
        ResourceSnapshot(timestamp=0.0, vram_free_gb=18.0, vram_total_gb=24.0, gtt_used_gb=0.2),
        policy,
    )
    b_hi = compute_wan22_weight_cache_budget_bytes(
        device=cuda_dev, active_guard=g_hi, n_tokens=2000, max_tokens=20000
    )
    assert b_hi > 10 * (1024**3), f"Expected >10 GiB budget on 24 GB GPU, got {b_hi / (1024**3):.2f} GiB"

    # High GTT spill (>= 0.75 * emergency_gtt_spill_gb = 3.0 GB) -> disabled (0)
    g_gtt = _StubGuard(
        ResourceSnapshot(timestamp=0.0, vram_free_gb=18.0, vram_total_gb=24.0, gtt_used_gb=3.1),
        policy,
    )
    assert (
        compute_wan22_weight_cache_budget_bytes(
            device=cuda_dev, active_guard=g_gtt, n_tokens=2000, max_tokens=20000
        )
        == 0
    )

    # Tight free VRAM -> disabled (0)
    g_low = _StubGuard(
        ResourceSnapshot(timestamp=0.0, vram_free_gb=2.5, vram_total_gb=16.0, gtt_used_gb=0.1),
        policy,
    )
    assert (
        compute_wan22_weight_cache_budget_bytes(
            device=cuda_dev, active_guard=g_low, n_tokens=2000, max_tokens=20000
        )
        == 0
    )

    # Full-VAE preview -> disabled (0)
    assert (
        compute_wan22_weight_cache_budget_bytes(
            device=cuda_dev,
            active_guard=g_hi,
            n_tokens=2000,
            max_tokens=20000,
            use_full_vae_preview=True,
        )
        == 0
    )
    print("[verify] PASS: compute_wan22_weight_cache_budget_bytes guardrails (24GB headroom, GTT spill, low VRAM, VAE preview)")


def _resolve_device(choice: str) -> torch.device:
    if choice == "cuda":
        if not torch.cuda.is_available():
            print(
                "[warn] --device cuda requested, but CUDA/ROCm is not available in this environment. "
                "Falling back to CPU for parity/latency check (CUDA peak VRAM requires a GPU)."
            )
            return torch.device("cpu")
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    print(
        "[info] CUDA/ROCm GPU not detected; running on CPU fallback. "
        "Re-run on a CUDA/ROCm GPU machine to measure real CUDA VRAM (`gguf-q4-0-dequant-peak-vram`)."
    )
    return torch.device("cpu")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark GGUF Q4_0 dequantization peak VRAM and run-scoped GGUFLinear BF16 weight caching."
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--scale-dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument("--rows", type=int, default=3072)
    parser.add_argument("--cols", type=int, default=12288)
    parser.add_argument("--steps", type=int, default=8, help="Forward steps for GGUFLinear cached vs uncached benchmark")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--verify", action="store_true", help="Run full numerical parity, budget, and lifecycle self-checks")
    args = parser.parse_args()

    device = _resolve_device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    scale_dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    scale_dtype = scale_dtype_map[args.scale_dtype]

    print("=" * 76)
    print(f"GGUF Q4_0 Dequantization & Weight Cache Benchmark ({METRIC_NAME})")
    print(f"  device      : {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    print(f"  torch       : {torch.__version__}")
    print(f"  shape       : ({args.rows}, {args.cols}) | out_dtype={dtype} | scale_dtype={scale_dtype}")
    print("=" * 76)

    if args.verify:
        run_verification(device)
        print("-" * 76)

    packed, scale = _make_q4_0_tensors(args.rows, args.cols, device=device, scale_dtype=scale_dtype, seed=42)
    ref_out = baseline_dequantize_q4_0(packed, scale, dtype=dtype)
    opt_out = dequantize_gguf_tensor(packed, scale, GGML_TYPE_Q4_0, dtype=dtype)
    max_diff = (ref_out.float() - opt_out.float()).abs().max().item()
    parity_ok = torch.allclose(ref_out.float(), opt_out.float(), atol=1e-5, rtol=1e-5)
    del ref_out, opt_out
    if device.type == "cuda":
        torch.cuda.empty_cache()

    base_stats = _measure_dequant(
        lambda p, s: baseline_dequantize_q4_0(p, s, dtype=dtype),
        packed,
        scale,
        device=device,
        warmup=args.warmup,
        iters=args.iters,
    )
    opt_stats = _measure_dequant(
        lambda p, s: dequantize_gguf_tensor(p, s, GGML_TYPE_Q4_0, dtype=dtype),
        packed,
        scale,
        device=device,
        warmup=args.warmup,
        iters=args.iters,
    )

    del packed, scale
    if device.type == "cuda":
        torch.cuda.empty_cache()

    linear_stats = _benchmark_gguf_linear_multistep(
        args.rows,
        args.cols,
        device=device,
        dtype=dtype,
        steps=args.steps,
    )

    print(f"\n[1] Q4_0 Dequantization ({args.rows}x{args.cols}, {args.dtype}, scale={args.scale_dtype})")
    print(f"    Numerical parity (atol=1e-5, rtol=1e-5): {'PASS' if parity_ok else 'FAIL'} (max_abs_diff={max_diff:.3e})")
    if device.type == "cuda":
        vram_saved_mb = base_stats["peak_vram_mb"] - opt_stats["peak_vram_mb"]
        vram_saved_pct = (vram_saved_mb / max(base_stats["peak_vram_mb"], 1e-9)) * 100.0
        print(
            f"    Baseline  : peak_vram={base_stats['peak_vram_mb']:.2f} MB "
            f"(delta={base_stats['delta_peak_mb']:.2f} MB) | median={base_stats['median_ms']:.3f} ms"
        )
        print(
            f"    Optimized : peak_vram={opt_stats['peak_vram_mb']:.2f} MB "
            f"(delta={opt_stats['delta_peak_mb']:.2f} MB) | median={opt_stats['median_ms']:.3f} ms"
        )
        print(f"    VRAM delta: -{vram_saved_mb:.2f} MB ({vram_saved_pct:.2f}% reduction)")
    else:
        print(f"    Baseline  : median={base_stats['median_ms']:.3f} ms (CUDA unavailable for peak VRAM)")
        print(f"    Optimized : median={opt_stats['median_ms']:.3f} ms (CUDA unavailable for peak VRAM)")

    print(f"\n[2] GGUFLinear Multi-Step Forward ({args.rows}x{args.cols}, {args.steps} steps, {args.dtype})")
    if device.type == "cuda":
        print(f"    Uncached  : {linear_stats['uncached_ms']:.2f} ms | peak_vram={linear_stats['uncached_peak_mb']:.2f} MB")
        print(f"    Cached    : {linear_stats['cached_ms']:.2f} ms | peak_vram={linear_stats['cached_peak_mb']:.2f} MB")
    else:
        print(f"    Uncached  : {linear_stats['uncached_ms']:.2f} ms")
        print(f"    Cached    : {linear_stats['cached_ms']:.2f} ms")
    print(f"    Speedup   : {linear_stats['speedup']:.2f}x | max_abs_diff={linear_stats['max_diff']:.3e}")

    print("\nSummary:")
    if device.type == "cuda":
        print(f"  {METRIC_NAME} (baseline):  {base_stats['peak_vram_mb']:.2f} MB")
        print(f"  {METRIC_NAME} (optimized): {opt_stats['peak_vram_mb']:.2f} MB")
    else:
        print(f"  {METRIC_NAME}: N/A (CPU mode — run on CUDA GPU to report MB)")

    if not parity_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
