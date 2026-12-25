#!/usr/bin/env python3
"""
Repeatable benchmark comparing baseline vs optimized Wan 2.2 VAE tiled_decode
on a representative 832x480 latent tensor (lh=30, lw=52).

Measures:
  - Wall time (ms)
  - Tile count
  - Decoded pixel count (and overhead ratio vs output frame)
  - `self.conv2` call count
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from native_runtime.wan22_vae import Wan22VAE


@torch.inference_mode()
def baseline_tiled_decode(
    vae: Wan22VAE,
    z: torch.Tensor,
    tile_sample_min_h: int = 256,
    tile_sample_min_w: int = 256,
    tile_sample_stride_h: int = 192,
    tile_sample_stride_w: int = 192,
) -> tuple[torch.Tensor, int, int]:
    """Previous tiled_decode algorithm: range-stepped loops, per-tile conv2, stride cropping."""
    _, _, _t_lat, lh, lw = z.shape
    spatial_ratio = 8 * vae.patch_size
    sample_h = lh * spatial_ratio
    sample_w = lw * spatial_ratio

    tile_lh = max(4, tile_sample_min_h // spatial_ratio)
    tile_lw = max(4, tile_sample_min_w // spatial_ratio)
    stride_lh = max(2, tile_sample_stride_h // spatial_ratio)
    stride_lw = max(2, tile_sample_stride_w // spatial_ratio)
    blend_h = tile_sample_min_h - tile_sample_stride_h
    blend_w = tile_sample_min_w - tile_sample_stride_w

    tile_count = 0
    decoded_pixels = 0
    rows: list[list[torch.Tensor]] = []
    for i in range(0, lh, stride_lh):
        row: list[torch.Tensor] = []
        for j in range(0, lw, stride_lw):
            z_tile = z[:, :, :, i : i + tile_lh, j : j + tile_lw]
            dec_tile = vae._decode_direct(z_tile).cpu()
            tile_count += 1
            decoded_pixels += dec_tile.shape[-2] * dec_tile.shape[-1]
            row.append(dec_tile)
        rows.append(row)

    result_rows: list[torch.Tensor] = []
    for i, row in enumerate(rows):
        result_row: list[torch.Tensor] = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = vae._blend_v(rows[i - 1][j], tile, blend_h)
            if j > 0:
                tile = vae._blend_h(row[j - 1], tile, blend_w)
            result_row.append(tile[:, :, :, :tile_sample_stride_h, :tile_sample_stride_w])
        result_rows.append(torch.cat(result_row, dim=-1))
    out = torch.cat(result_rows, dim=-2)[:, :, :, :sample_h, :sample_w]
    return out.clamp(-1.0, 1.0), tile_count, decoded_pixels


def run_benchmark(
    *,
    t_lat: int = 3,
    lh: int = 30,
    lw: int = 52,
    dim: int = 16,
    dec_dim: int = 16,
    z_dim: int = 48,
    repeats: int = 2,
) -> dict[str, Any]:
    torch.manual_seed(0)
    vae = Wan22VAE(dim=dim, dec_dim=dec_dim, z_dim=z_dim, dim_mult=(1, 1, 1, 1), num_res_blocks=1).eval()
    z = torch.randn(1, z_dim, t_lat, lh, lw)
    out_pixels = (lh * 16) * (lw * 16)

    conv2_calls = 0
    orig_conv2 = vae.conv2.forward

    def counted_conv2(x: torch.Tensor) -> torch.Tensor:
        nonlocal conv2_calls
        conv2_calls += 1
        return orig_conv2(x)

    vae.conv2.forward = counted_conv2  # type: ignore[method-assign]

    # Warmup
    _ = vae.tiled_decode(z)

    # Measure baseline
    base_times: list[float] = []
    base_tiles = 0
    base_pixels = 0
    base_conv2 = 0
    for _ in range(repeats):
        conv2_calls = 0
        t0 = time.perf_counter()
        out_base, base_tiles, base_pixels = baseline_tiled_decode(vae, z)
        base_times.append((time.perf_counter() - t0) * 1000.0)
        base_conv2 = conv2_calls

    # Measure optimized
    opt_tile_count = 0
    opt_pixels = 0
    orig_decode_projected = vae._decode_projected

    def counted_decode_projected(x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        nonlocal opt_tile_count, opt_pixels
        res = orig_decode_projected(x, **kwargs)
        opt_tile_count += 1
        opt_pixels += res.shape[-2] * res.shape[-1]
        return res

    vae._decode_projected = counted_decode_projected  # type: ignore[method-assign]

    opt_times: list[float] = []
    opt_conv2 = 0
    for _ in range(repeats):
        conv2_calls = 0
        opt_tile_count = 0
        opt_pixels = 0
        t0 = time.perf_counter()
        out_opt = vae.tiled_decode(z)
        opt_times.append((time.perf_counter() - t0) * 1000.0)
        opt_conv2 = conv2_calls

    assert out_base.shape == out_opt.shape

    base_ms = min(base_times)
    opt_ms = min(opt_times)
    speedup = base_ms / opt_ms if opt_ms > 0 else 0.0
    pixel_reduction_pct = (1.0 - (opt_pixels / base_pixels)) * 100.0 if base_pixels > 0 else 0.0

    results = {
        "resolution": f"{lw * 16}x{lh * 16}",
        "latent_shape": tuple(z.shape),
        "output_pixels": out_pixels,
        "baseline": {
            "wall_ms": round(base_ms, 2),
            "tile_count": base_tiles,
            "decoded_pixels": base_pixels,
            "pixel_overhead_x": round(base_pixels / out_pixels, 2),
            "conv2_calls": base_conv2,
        },
        "optimized": {
            "wall_ms": round(opt_ms, 2),
            "tile_count": opt_tile_count,
            "decoded_pixels": opt_pixels,
            "pixel_overhead_x": round(opt_pixels / out_pixels, 2),
            "conv2_calls": opt_conv2,
        },
        "speedup_x": round(speedup, 2),
        "pixel_reduction_pct": round(pixel_reduction_pct, 1),
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Wan 2.2 VAE boundary-aware tiling.")
    parser.add_argument("--t-lat", type=int, default=3)
    parser.add_argument("--lh", type=int, default=30)
    parser.add_argument("--lw", type=int, default=52)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()

    res = run_benchmark(t_lat=args.t_lat, lh=args.lh, lw=args.lw, repeats=args.repeats)
    b = res["baseline"]
    o = res["optimized"]
    print(f"Wan 2.2 VAE Tiled Decode Benchmark @ {res['resolution']} (latent={res['latent_shape']})")
    print(
        f"  Baseline : {b['wall_ms']:8.2f} ms | tiles={b['tile_count']:2d} | "
        f"pixels={b['decoded_pixels']:,} ({b['pixel_overhead_x']:.2f}x) | conv2_calls={b['conv2_calls']}"
    )
    print(
        f"  Optimized: {o['wall_ms']:8.2f} ms | tiles={o['tile_count']:2d} | "
        f"pixels={o['decoded_pixels']:,} ({o['pixel_overhead_x']:.2f}x) | conv2_calls={o['conv2_calls']}"
    )
    print(f"  Delta    : {res['speedup_x']:.2f}x faster | -{res['pixel_reduction_pct']:.1f}% decoded pixels")


if __name__ == "__main__":
    main()
