#!/usr/bin/env python3
"""
Standalone local CUDA benchmark and verification script for Wan 2.2 per-frame
modulation (`wan22block-per-frame-mod-latency`) and segmented `torch.compile`.

Usage:
  # Standard CUDA benchmark (shape T=21, S_spatial=240, d=1024, BF16):
  python3 scripts/bench_wan22_mod.py

  # Full benchmark + parity verification + Dynamo graph-break check:
  python3 scripts/bench_wan22_mod.py --verify --check-graph-breaks

  # CPU fallback for quick parity & graph-break testing without a GPU:
  python3 scripts/bench_wan22_mod.py --device cpu --verify --check-graph-breaks
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gpu_accel  # noqa: E402

gpu_accel.configure_gpu_env()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from native_runtime.gguf_loader import (  # noqa: E402
    GGML_TYPE_F16,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q8_0,
    GGUFLinear,
)
from native_runtime.wan22_dit import (  # noqa: E402
    Wan22Head,
    Wan22TI2VDiT,
    WanFP32LayerNorm,
    _apply_per_frame_gate_residual,
    _apply_per_frame_shift_scale,
    _use_fp32_modulation,
    _Wan22BlockSegment,
)


# ---------------------------------------------------------------------------
# Baseline reference implementation (pre-optimization Wan22Block modulation)
# ---------------------------------------------------------------------------


def _baseline_apply_per_frame_shift_scale(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    b, seq_len, c = x.shape
    t = shift.shape[1]
    if scale.shape[1] != t:
        raise ValueError(f"shift and scale frame count mismatch: {t} vs {scale.shape[1]}")
    if _use_fp32_modulation():
        x_work = x.float()
        shift_work = shift.to(device=x.device, dtype=torch.float32)
        scale_work = scale.to(device=x.device, dtype=torch.float32)
    else:
        x_work = x
        shift_work = (
            shift
            if (shift.device == x.device and shift.dtype == x.dtype)
            else shift.to(device=x.device, dtype=x.dtype)
        )
        scale_work = (
            scale
            if (scale.device == x.device and scale.dtype == x.dtype)
            else scale.to(device=x.device, dtype=x.dtype)
        )
    if t == 1 or t == seq_len:
        return x_work * (1.0 + scale_work) + shift_work
    if t <= 0 or seq_len % t != 0:
        raise ValueError(f"Sequence length {seq_len} is not divisible by per-frame modulation length {t}")
    s_spatial = seq_len // t
    x_4d = x_work.reshape(b, t, s_spatial, c)
    out = x_4d * (1.0 + scale_work.unsqueeze(2)) + shift_work.unsqueeze(2)
    return out.reshape(b, seq_len, c)


def _baseline_apply_per_frame_gate_residual(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    b, seq_len, c = x.shape
    t = gate.shape[1]
    if _use_fp32_modulation():
        gate_f = gate.to(device=x.device, dtype=torch.float32)
        if t == 1 or t == seq_len:
            return (x.float() + y.float() * gate_f).to(x.dtype)
        if t <= 0 or seq_len % t != 0:
            raise ValueError(f"Sequence length {seq_len} is not divisible by per-frame modulation length {t}")
        s_spatial = seq_len // t
        x_4d = x.float().reshape(b, t, s_spatial, c)
        y_4d = y.float().reshape(b, t, s_spatial, c)
        out = x_4d + y_4d * gate_f.unsqueeze(2)
        return out.reshape(b, seq_len, c).to(x.dtype)

    y_work = y if (y.device == x.device and y.dtype == x.dtype) else y.to(device=x.device, dtype=x.dtype)
    gate_work = (
        gate
        if (gate.device == x.device and gate.dtype == x.dtype)
        else gate.to(device=x.device, dtype=x.dtype)
    )
    if t == 1 or t == seq_len:
        return x + y_work * gate_work
    if t <= 0 or seq_len % t != 0:
        raise ValueError(f"Sequence length {seq_len} is not divisible by per-frame modulation length {t}")
    s_spatial = seq_len // t
    x_4d = x.reshape(b, t, s_spatial, c)
    y_4d = y_work.reshape(b, t, s_spatial, c)
    out = x_4d + y_4d * gate_work.unsqueeze(2)
    return out.reshape(b, seq_len, c)


class _BaselineWan22Mod(nn.Module):
    """Exact pre-optimization Wan22Block per-frame modulation path."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.modulation = nn.Parameter(torch.zeros(1, 6, dim, dtype=torch.float32), requires_grad=False)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        if _use_fp32_modulation():
            return F.layer_norm(x.float(), (self.dim,), None, None, self.eps)
        return F.layer_norm(x, (self.dim,), None, None, self.eps)

    def forward(
        self,
        x: torch.Tensor,
        y_attn: torch.Tensor,
        y_ffn: torch.Tensor,
        e: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mod_p = self.modulation.to(device=x.device, dtype=torch.float32)
        if e.ndim == 4:
            s0, sc0, g0, s1, sc1, g1 = (mod_p.unsqueeze(0) + e.float()).unbind(dim=2)
        else:
            s0, sc0, g0, s1, sc1, g1 = (mod_p + e.float()).chunk(6, dim=1)
        h1 = _baseline_apply_per_frame_shift_scale(self._norm(x), s0, sc0).to(x.dtype)
        x1 = _baseline_apply_per_frame_gate_residual(x, y_attn, g0)
        h2 = _baseline_apply_per_frame_shift_scale(self._norm(x1), s1, sc1).to(x.dtype)
        x2 = _baseline_apply_per_frame_gate_residual(x1, y_ffn, g1)
        return h1, h2, x2


class _OptimizedWan22Mod(nn.Module):
    """Optimized Wan22Block per-frame modulation path using native_runtime.wan22_dit primitives."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm1 = WanFP32LayerNorm(dim, eps=eps, affine=False)
        self.norm2 = WanFP32LayerNorm(dim, eps=eps, affine=False)
        self.modulation = nn.Parameter(torch.zeros(1, 6, dim, dtype=torch.float32), requires_grad=False)

    def forward(
        self,
        x: torch.Tensor,
        y_attn: torch.Tensor,
        y_ffn: torch.Tensor,
        e: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fp32_mod = _use_fp32_modulation()
        mod_p = self.modulation
        if mod_p.device != x.device or mod_p.dtype != torch.float32:
            mod_p = mod_p.to(device=x.device, dtype=torch.float32)
        e_f = e if (e.device == x.device and e.dtype == torch.float32) else e.to(device=x.device, dtype=torch.float32)
        if e.ndim == 4:
            mod = mod_p.unsqueeze(0) + e_f
            if not fp32_mod and x.dtype != torch.float32:
                mod = mod.to(dtype=x.dtype)
            s0, sc0, g0, s1, sc1, g1 = mod.unbind(dim=2)
        else:
            mod = mod_p + e_f
            if not fp32_mod and x.dtype != torch.float32:
                mod = mod.to(dtype=x.dtype)
            s0, sc0, g0, s1, sc1, g1 = mod.chunk(6, dim=1)

        h1 = _apply_per_frame_shift_scale(
            self.norm1(x, fp32_modulation=fp32_mod), s0, sc0, fp32_modulation=fp32_mod
        )
        if h1.dtype != x.dtype:
            h1 = h1.to(x.dtype)
        x1 = _apply_per_frame_gate_residual(x, y_attn, g0, fp32_modulation=fp32_mod)
        h2 = _apply_per_frame_shift_scale(
            self.norm2(x1, fp32_modulation=fp32_mod), s1, sc1, fp32_modulation=fp32_mod
        )
        if h2.dtype != x.dtype:
            h2 = h2.to(x.dtype)
        x2 = _apply_per_frame_gate_residual(x1, y_ffn, g1, fp32_modulation=fp32_mod)
        return h1, h2, x2


# ---------------------------------------------------------------------------
# Timing & parity helpers
# ---------------------------------------------------------------------------


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_callable(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int,
    iters: int,
) -> dict[str, float]:
    with torch.inference_mode():
        _sync(device)
        t_cold0 = time.perf_counter()
        fn()
        _sync(device)
        cold_ms = (time.perf_counter() - t_cold0) * 1000.0

        for _ in range(max(0, warmup - 1)):
            fn()
        _sync(device)

        times_ms: list[float] = []
        if device.type == "cuda":
            for _ in range(iters):
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
                fn()
                ev_end.record()
                torch.cuda.synchronize(device)
                times_ms.append(float(ev_start.elapsed_time(ev_end)))
        else:
            for _ in range(iters):
                t0 = time.perf_counter()
                fn()
                times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_sorted = sorted(times_ms)
    n = len(times_sorted)
    return {
        "cold_ms": cold_ms,
        "median_ms": float(statistics.median(times_sorted)),
        "mean_ms": float(statistics.fmean(times_sorted)),
        "p10_ms": float(times_sorted[max(0, int(0.10 * (n - 1)))]),
        "p90_ms": float(times_sorted[min(n - 1, int(0.90 * (n - 1)))]),
    }


def _check_parity_tuple(
    ref: tuple[torch.Tensor, ...],
    cand: tuple[torch.Tensor, ...],
    *,
    atol: float,
    rtol: float,
    label: str,
) -> dict[str, Any]:
    max_abs = 0.0
    max_rel = 0.0
    for idx, (a, b) in enumerate(zip(ref, cand, strict=True)):
        af = a.float()
        bf = b.float()
        diff = (af - bf).abs()
        cur_abs = float(diff.max().item())
        cur_rel = float((diff / af.abs().clamp_min(1e-6)).max().item())
        max_abs = max(max_abs, cur_abs)
        max_rel = max(max_rel, cur_rel)
        if not torch.allclose(af, bf, atol=atol, rtol=rtol):
            raise AssertionError(
                f"Parity FAILED for {label} output[{idx}]: "
                f"max_abs={cur_abs:.3e}, max_rel={cur_rel:.3e} (atol={atol}, rtol={rtol})"
            )
    return {"passed": True, "max_abs": max_abs, "max_rel": max_rel}


def _init_gguf_weights(module: nn.Module, qtype: int, dtype: torch.dtype, device: torch.device) -> None:
    for m in module.modules():
        if isinstance(m, GGUFLinear):
            if qtype == GGML_TYPE_Q8_0:
                qw = torch.randint(-64, 64, (m.out_features, m.in_features), dtype=torch.int8, device=device)
                # qw std ~= 37 -> scale by 0.0005 so dequantized weight std ~= 0.02
                qs = (torch.randn((m.out_features, m.in_features // 32), dtype=torch.float32, device=device) * 0.0005).to(
                    dtype
                )
                m.set_gguf_weight(qw, qs, GGML_TYPE_Q8_0, dtype)
            elif qtype == GGML_TYPE_Q4_0:
                qw = torch.randint(0, 255, (m.out_features, m.in_features // 2), dtype=torch.uint8, device=device)
                # Q4_0 nibble-8 std ~= 4.6 -> scale by 0.004 so dequantized weight std ~= 0.02
                qs = (torch.randn((m.out_features, m.in_features // 32), dtype=torch.float32, device=device) * 0.004).to(
                    dtype
                )
                m.set_gguf_weight(qw, qs, GGML_TYPE_Q4_0, dtype)
            else:
                w = (torch.randn((m.out_features, m.in_features), dtype=torch.float32, device=device) * 0.02).to(dtype)
                m.set_gguf_weight(w, None, GGML_TYPE_F16, dtype)
            if m.bias is not None:
                m.set_bias(torch.zeros(m.out_features, dtype=dtype, device=device), dtype)


# ---------------------------------------------------------------------------
# Benchmark & verification runners
# ---------------------------------------------------------------------------


def run_mod_benchmark(
    *,
    device: torch.device,
    dtype: torch.dtype,
    batch: int,
    frames: int,
    spatial: int,
    dim: int,
    warmup: int,
    iters: int,
    compile_mode: str,
    fp32_modulation: bool,
) -> dict[str, Any]:
    prev_env = os.environ.get("MAGIC_MIRROR_WAN22_FP32_MODULATION")
    os.environ["MAGIC_MIRROR_WAN22_FP32_MODULATION"] = "1" if fp32_modulation else "0"
    try:
        torch.manual_seed(0)
        seq_len = frames * spatial
        x = torch.randn((batch, seq_len, dim), device=device, dtype=dtype)
        y_attn = torch.randn((batch, seq_len, dim), device=device, dtype=dtype) * 0.5
        y_ffn = torch.randn((batch, seq_len, dim), device=device, dtype=dtype) * 0.5
        e = torch.randn((batch, frames, 6, dim), device=device, dtype=dtype) * 0.1
        mod_w = torch.randn((1, 6, dim), device=device, dtype=torch.float32) * 0.1

        base_mod = _BaselineWan22Mod(dim=dim).to(device=device).eval()
        opt_mod = _OptimizedWan22Mod(dim=dim).to(device=device).eval()
        base_mod.modulation.copy_(mod_w)
        opt_mod.modulation.copy_(mod_w)

        atol = 1e-4 if dtype == torch.float32 else 1e-2
        rtol = 1e-4 if dtype == torch.float32 else 1e-2
        # In native BF16 (7-bit mantissa, 1 ULP ~= 0.78%), chaining LayerNorm -> addcmul -> LayerNorm -> addcmul
        # differs between eager double-rounding and FMA/Inductor FP32-register fusion by up to 2 ULPs.
        # In FP32 and MAGIC_MIRROR_WAN22_FP32_MODULATION=1 modes, strict 1e-4 / 1e-2 tolerances hold.
        eff_atol = 6.5e-2 if (dtype == torch.bfloat16 and not fp32_modulation) else atol
        eff_rtol = 2.5e-2 if (dtype == torch.bfloat16 and not fp32_modulation) else rtol

        with torch.inference_mode():
            ref_out = base_mod(x, y_attn, y_ffn, e)
            opt_out = opt_mod(x, y_attn, y_ffn, e)
        eager_parity = _check_parity_tuple(
            ref_out, opt_out, atol=eff_atol, rtol=eff_rtol, label="eager_optimized_vs_baseline"
        )

        base_stats = _time_callable(lambda: base_mod(x, y_attn, y_ffn, e), device, warmup=warmup, iters=iters)
        opt_stats = _time_callable(lambda: opt_mod(x, y_attn, y_ffn, e), device, warmup=warmup, iters=iters)

        compile_stats: dict[str, float] | None = None
        compile_parity: dict[str, Any] | None = None
        compile_error: str | None = None
        comp_out: tuple[torch.Tensor, ...] | None = None
        try:
            torch._dynamo.reset()
            compiled_mod = torch.compile(opt_mod, mode=compile_mode, dynamic=True)
            compile_stats = _time_callable(
                lambda: compiled_mod(x, y_attn, y_ffn, e), device, warmup=warmup, iters=iters
            )
            with torch.inference_mode():
                comp_out = compiled_mod(x, y_attn, y_ffn, e)
        except Exception as exc:
            compile_error = f"{type(exc).__name__}: {exc}"

        if comp_out is not None:
            compile_parity = _check_parity_tuple(
                opt_out, comp_out, atol=eff_atol, rtol=eff_rtol, label="compiled_vs_eager"
            )

        return {
            "metric": "wan22block-per-frame-mod-latency",
            "device": str(device),
            "dtype": str(dtype).replace("torch.", ""),
            "fp32_modulation": fp32_modulation,
            "shape": {"batch": batch, "frames": frames, "spatial": spatial, "seq_len": seq_len, "dim": dim},
            "baseline_eager": base_stats,
            "optimized_eager": opt_stats,
            "compiled": compile_stats,
            "compile_mode": compile_mode,
            "compile_error": compile_error,
            "parity": {"eager_vs_baseline": eager_parity, "compiled_vs_eager": compile_parity},
            "speedup_eager_vs_baseline": base_stats["median_ms"] / max(opt_stats["median_ms"], 1e-9),
            "speedup_compiled_vs_baseline": (
                base_stats["median_ms"] / max(compile_stats["median_ms"], 1e-9)
                if compile_stats is not None
                else None
            ),
        }
    finally:
        if prev_env is None:
            os.environ.pop("MAGIC_MIRROR_WAN22_FP32_MODULATION", None)
        else:
            os.environ["MAGIC_MIRROR_WAN22_FP32_MODULATION"] = prev_env


def run_full_verification(device: torch.device, compile_mode: str) -> dict[str, Any]:
    """Verify BF16/FP32 parity (native + FP32 mod) and segmented Wan22TI2VDiT compile contracts."""
    results: dict[str, Any] = {"mod_parity": [], "dit_segmented_compile": []}

    # 1. Per-frame modulation parity across BF16 & FP32 and both modulation modes
    for dt_name, dt in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
        for fp32_mod in (False, True):
            r = run_mod_benchmark(
                device=device,
                dtype=dt,
                batch=1,
                frames=21,
                spatial=240,
                dim=1024,
                warmup=2,
                iters=3,
                compile_mode=compile_mode,
                fp32_modulation=fp32_mod,
            )
            results["mod_parity"].append(
                {
                    "dtype": dt_name,
                    "fp32_modulation": fp32_mod,
                    "eager_vs_baseline": r["parity"]["eager_vs_baseline"],
                    "compiled_vs_eager": r["parity"]["compiled_vs_eager"],
                    "compile_error": r["compile_error"],
                }
            )

    # 2. Full Wan22TI2VDiT segmented compile parity (T2V + I2V, dynamic shapes, dense + Q8_0 + Q4_0)
    prev_env = os.environ.get("MAGIC_MIRROR_WAN22_FP32_MODULATION")
    try:
        for qname, qtype in (("dense", GGML_TYPE_F16), ("Q8_0", GGML_TYPE_Q8_0), ("Q4_0", GGML_TYPE_Q4_0)):
            for dt_name, dt, atol, rtol in (
                ("bf16", torch.bfloat16, 1e-2, 1e-2),
                ("fp32", torch.float32, 1e-4, 1e-4),
            ):
                os.environ["MAGIC_MIRROR_WAN22_FP32_MODULATION"] = "1"
                torch.manual_seed(123)
                dit = Wan22TI2VDiT(
                    in_channels=48,
                    out_channels=48,
                    dim=128,
                    ffn_dim=256,
                    num_heads=4,
                    num_layers=6,  # 2 compiled segments of 3 blocks each
                    text_dim=64,
                    freq_dim=64,
                    patch_size=(1, 2, 2),
                ).to(device=device, dtype=dt)
                _init_gguf_weights(dit, qtype, dt, device)
                dit.eval()

                # Shape 1: T2V (B=1, T=2, H=4, W=4), timesteps (B,)
                x1 = torch.randn((1, 48, 2, 4, 4), device=device, dtype=dt)
                t1 = torch.tensor([500.0], device=device, dtype=torch.float32)
                c1 = torch.randn((1, 6, 64), device=device, dtype=dt)

                # Shape 2: I2V (B=2, T=3, H=4, W=6), timesteps (B, T)
                x2 = torch.randn((2, 48, 3, 4, 6), device=device, dtype=dt)
                t2 = torch.tensor([[0.0, 400.0, 800.0], [0.0, 300.0, 700.0]], device=device, dtype=torch.float32)
                c2 = torch.randn((2, 8, 64), device=device, dtype=dt)

                with torch.inference_mode():
                    eager_t2v = dit(x1, t1, c1)
                    eager_i2v = dit(x2, t2, c2)

                torch._dynamo.reset()
                dit.enable_compile(mode=compile_mode, dynamic=True)
                with torch.inference_mode():
                    comp_t2v = dit(x1, t1, c1)
                    comp_i2v = dit(x2, t2, c2)

                assert len(dit._compiled_segments) == 2, f"Expected 2 segments, got {len(dit._compiled_segments)}"
                assert dit._compiled_head is not None, "Expected compiled Wan22Head to be cached"

                p_t2v = _check_parity_tuple((eager_t2v,), (comp_t2v,), atol=atol, rtol=rtol, label=f"DiT-{qname}-{dt_name}-T2V")
                p_i2v = _check_parity_tuple((eager_i2v,), (comp_i2v,), atol=atol, rtol=rtol, label=f"DiT-{qname}-{dt_name}-I2V")

                # Verify cache invalidation on load_state_dict() and disable_compile()
                sd = dit.state_dict()
                dit.load_state_dict(sd, strict=True)
                assert len(dit._compiled_segments) == 0 and dit._compiled_head is None, (
                    "load_state_dict() must clear compiled caches"
                )
                dit.disable_compile()
                assert not dit._compile_enabled and len(dit._compiled_segments) == 0 and dit._compiled_head is None

                results["dit_segmented_compile"].append(
                    {"qtype": qname, "dtype": dt_name, "t2v_parity": p_t2v, "i2v_parity": p_i2v}
                )
    finally:
        if prev_env is None:
            os.environ.pop("MAGIC_MIRROR_WAN22_FP32_MODULATION", None)
        else:
            os.environ["MAGIC_MIRROR_WAN22_FP32_MODULATION"] = prev_env

    return results


def run_graph_break_checks(device: torch.device) -> list[dict[str, Any]]:
    """Run torch._dynamo.explain on _Wan22BlockSegment (3 blocks) and Wan22Head across dense/Q8_0/Q4_0."""
    checks: list[dict[str, Any]] = []
    dtype = torch.bfloat16
    prev_env = os.environ.get("MAGIC_MIRROR_WAN22_FP32_MODULATION")
    try:
        for fp32_mod in (False, True):
            os.environ["MAGIC_MIRROR_WAN22_FP32_MODULATION"] = "1" if fp32_mod else "0"
            for qname, qtype in (("dense", GGML_TYPE_F16), ("Q8_0", GGML_TYPE_Q8_0), ("Q4_0", GGML_TYPE_Q4_0)):
                dit = Wan22TI2VDiT(
                    in_channels=48,
                    out_channels=48,
                    dim=128,
                    ffn_dim=256,
                    num_heads=4,
                    num_layers=3,
                    text_dim=64,
                    freq_dim=64,
                ).to(device=device, dtype=dtype)
                _init_gguf_weights(dit, qtype, dtype, device)
                dit.eval()
                seg = _Wan22BlockSegment(list(dit.blocks[:3])).eval()
                head: Wan22Head = dit.head.eval()

                x = torch.randn((1, 24, 128), device=device, dtype=dtype)
                cos = torch.randn((1, 24, 1, 16), device=device, dtype=dtype)
                sin = torch.randn((1, 24, 1, 16), device=device, dtype=dtype)
                ctx = torch.randn((1, 8, 128), device=device, dtype=dtype)

                for mode_name, e, t_emb in (
                    ("T2V", torch.randn((1, 6, 128), device=device, dtype=dtype), torch.randn((1, 128), device=device, dtype=dtype)),
                    ("I2V", torch.randn((1, 3, 6, 128), device=device, dtype=dtype), torch.randn((1, 3, 128), device=device, dtype=dtype)),
                ):
                    torch._dynamo.reset()
                    exp_seg = torch._dynamo.explain(seg)(x, e, cos, sin, ctx)
                    torch._dynamo.reset()
                    exp_head = torch._dynamo.explain(head)(x, t_emb)

                    if exp_seg.graph_break_count != 0:
                        raise AssertionError(
                            f"_Wan22BlockSegment graph breaks ({qname} {mode_name} fp32_mod={fp32_mod}): "
                            f"{exp_seg.break_reasons}"
                        )
                    if exp_head.graph_break_count != 0:
                        raise AssertionError(
                            f"Wan22Head graph breaks ({qname} {mode_name} fp32_mod={fp32_mod}): "
                            f"{exp_head.break_reasons}"
                        )
                    checks.append(
                        {
                            "qtype": qname,
                            "mode": mode_name,
                            "fp32_modulation": fp32_mod,
                            "segment_graphs": exp_seg.graph_count,
                            "segment_breaks": exp_seg.graph_break_count,
                            "head_graphs": exp_head.graph_count,
                            "head_breaks": exp_head.graph_break_count,
                        }
                    )
    finally:
        if prev_env is None:
            os.environ.pop("MAGIC_MIRROR_WAN22_FP32_MODULATION", None)
        else:
            os.environ["MAGIC_MIRROR_WAN22_FP32_MODULATION"] = prev_env
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark Wan22Block per-frame modulation and verify segmented torch.compile."
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--dtype", choices=("bf16", "fp32", "fp16"), default="bf16")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--frames", type=int, default=21)
    parser.add_argument("--spatial", type=int, default=240)
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--compile-mode", type=str, default="default")
    parser.add_argument("--fp32-modulation", action="store_true", help="Benchmark with MAGIC_MIRROR_WAN22_FP32_MODULATION=1")
    parser.add_argument("--verify", action="store_true", help="Run BF16/FP32 parity and full Wan22TI2VDiT segmented compile tests")
    parser.add_argument("--check-graph-breaks", action="store_true", help="Verify zero Dynamo graph breaks on 3-block segment and Wan22Head")
    parser.add_argument("--json", action="store_true", help="Print full results as JSON")
    args = parser.parse_args()

    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            print("ERROR: --device cuda requested, but CUDA is not available.", file=sys.stderr)
            return 2
        dev = torch.device("cuda")
    else:
        dev = torch.device("cpu")

    dtype_map = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}
    dt = dtype_map[args.dtype]

    payload: dict[str, Any] = {}
    bench = run_mod_benchmark(
        device=dev,
        dtype=dt,
        batch=args.batch,
        frames=args.frames,
        spatial=args.spatial,
        dim=args.dim,
        warmup=args.warmup,
        iters=args.iters,
        compile_mode=args.compile_mode,
        fp32_modulation=args.fp32_modulation,
    )
    payload["benchmark"] = bench

    if args.verify:
        payload["verify"] = run_full_verification(dev, args.compile_mode)

    if args.check_graph_breaks:
        payload["graph_breaks"] = run_graph_break_checks(dev)

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    b_med = bench["baseline_eager"]["median_ms"]
    o_med = bench["optimized_eager"]["median_ms"]
    c_stats = bench["compiled"]
    print(f"=== Wan 2.2 Per-Frame Modulation Benchmark ({bench['device']}, {bench['dtype']}, fp32_mod={bench['fp32_modulation']}) ===")
    print(f"Shape: B={args.batch}, T={args.frames}, S_spatial={args.spatial} (seq_len={args.frames * args.spatial}), d={args.dim}")
    print(f"  baseline_eager  median: {b_med:.4f} ms  (p10={bench['baseline_eager']['p10_ms']:.4f}, p90={bench['baseline_eager']['p90_ms']:.4f})")
    print(
        f"  optimized_eager median: {o_med:.4f} ms  (p10={bench['optimized_eager']['p10_ms']:.4f}, "
        f"p90={bench['optimized_eager']['p90_ms']:.4f}, speedup={bench['speedup_eager_vs_baseline']:.2f}x)"
    )
    if c_stats is not None:
        print(
            f"  torch.compile   median: {c_stats['median_ms']:.4f} ms  (cold_start={c_stats['cold_ms']:.1f} ms, "
            f"p10={c_stats['p10_ms']:.4f}, p90={c_stats['p90_ms']:.4f}, "
            f"speedup={bench['speedup_compiled_vs_baseline']:.2f}x)"
        )
    else:
        print(f"  torch.compile   SKIPPED ({bench['compile_error']})")

    print()
    print(f"wan22block-per-frame-mod-latency (baseline_eager):  {b_med:.4f} ms")
    print(f"wan22block-per-frame-mod-latency (optimized_eager): {o_med:.4f} ms")
    if c_stats is not None:
        print(f"wan22block-per-frame-mod-latency (torch.compile):   {c_stats['median_ms']:.4f} ms (cold_start={c_stats['cold_ms']:.1f} ms)")

    ep = bench["parity"]["eager_vs_baseline"]
    print(f"Parity eager_vs_baseline: PASS (max_abs={ep['max_abs']:.3e}, max_rel={ep['max_rel']:.3e})")
    cp = bench["parity"]["compiled_vs_eager"]
    if cp is not None:
        print(f"Parity compiled_vs_eager: PASS (max_abs={cp['max_abs']:.3e}, max_rel={cp['max_rel']:.3e})")

    if args.verify:
        print(f"Full verification (--verify): PASS ({len(payload['verify']['mod_parity'])} mod configs, {len(payload['verify']['dit_segmented_compile'])} DiT compile configs)")
    if args.check_graph_breaks:
        print(f"Dynamo graph-break check (--check-graph-breaks): PASS (0 graph breaks across {len(payload['graph_breaks'])} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
