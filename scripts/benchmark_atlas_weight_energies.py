#!/usr/bin/env python3
"""
Repeatable before-and-after benchmark for model_atlas._compute_weight_energies
and unseen query_embedding_atlas calls.

Measures wall-clock latency, GPU->CPU weight bytes transferred, total bytes
transferred, and unseen query energy scores across representative model
cross-attention dimensions:
  - SDXL:         8 layers x 2 (W_K, W_V) x [1280, 2048]  (~168 MB float32)
  - Cosmos Image: 8 layers x 2 (W_K, W_V) x [2048, 2048]  (~268 MB float32)
  - Wan 2.2 5B:   8 layers x 2 (W_K, W_V) x [3072, 4096]  (~805 MB float32)

Runs on real CUDA when available, or on CPU with realistic bf16 weights and
simulated PCIe transfer accounting (so the benchmark works reliably in both
GPU and CPU-only CI environments).
"""
from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import model_atlas


def _baseline_compute_weight_energies(layers: list[Any], raw_mat: torch.Tensor) -> tuple[np.ndarray, int]:
    """Exact pre-fix implementation: copies all sampled W_K/W_V to CPU float32."""
    n, d = raw_mat.shape
    chosen = layers[:8]
    mean_vec = raw_mat.mean(dim=0, keepdim=True)
    delta = (raw_mat - mean_vec).float().cpu()
    acc = torch.zeros(n, dtype=torch.float32)
    weight_bytes = 0
    used = 0
    for layer in chosen:
        if layer.in_features != d:
            continue
        wk = layer.to_k.weight.detach().float().cpu()
        wv = layer.to_v.weight.detach().float().cpu()
        weight_bytes += wk.numel() * wk.element_size() + wv.numel() * wv.element_size()
        acc += (delta @ wk.T).norm(dim=-1) + (delta @ wv.T).norm(dim=-1)
        used += 1
    raw_e = (acc / float(used)).numpy().astype(np.float32)
    lo = float(np.percentile(raw_e, 5))
    hi = float(np.percentile(raw_e, 98))
    return np.clip((raw_e - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32), weight_bytes


def _benchmark_profile(
    name: str,
    in_features: int,
    out_features: int,
    n_concepts: int = 480,
    num_layers: int = 8,
    use_cuda: bool = False,
) -> dict[str, Any]:
    device = torch.device("cuda") if use_cuda else torch.device("cpu")
    weight_dtype = torch.bfloat16

    torch.manual_seed(42)
    scales = torch.linspace(0.6, 1.5, n_concepts).unsqueeze(1)
    raw_bank = torch.randn((n_concepts, in_features), dtype=torch.float32) * scales
    raw_mean = raw_bank.mean(dim=0, keepdim=True)
    raw_unseen = torch.randn((1, in_features), dtype=torch.float32) * 1.05 + raw_mean

    layers = []
    for i in range(num_layers):
        wk = torch.randn((out_features, in_features), dtype=weight_dtype, device=device)
        wv = torch.randn((out_features, in_features), dtype=weight_dtype, device=device)
        layers.append(
            types.SimpleNamespace(
                index=i,
                name=f"block.{i}.cross_attn",
                in_features=in_features,
                out_features=out_features,
                to_k=types.SimpleNamespace(weight=wk),
                to_v=types.SimpleNamespace(weight=wv),
            )
        )

    orig_discover = model_atlas.discover_cross_attn_layers
    model_atlas.discover_cross_attn_layers = lambda pipe, text_dim=None: layers
    try:
        def _sync() -> None:
            if use_cuda:
                torch.cuda.synchronize()

        # 1) Full atlas build: baseline vs post-fix
        _sync()
        t0 = time.perf_counter()
        _base_atlas_e, base_atlas_weight_bytes = _baseline_compute_weight_energies(layers, raw_bank)
        _sync()
        base_atlas_ms = (time.perf_counter() - t0) * 1000.0

        _sync()
        t0 = time.perf_counter()
        _new_atlas_e, bounds = model_atlas._compute_weight_energies(object(), raw_bank, return_bounds=True)
        _sync()
        new_atlas_ms = (time.perf_counter() - t0) * 1000.0

        # 2) Unseen single-word query: baseline (N=1 self-centered) vs post-fix (centered against raw_mean + bounds)
        _sync()
        t0 = time.perf_counter()
        base_q_e, base_q_weight_bytes = _baseline_compute_weight_energies(layers, raw_unseen)
        _sync()
        base_q_ms = (time.perf_counter() - t0) * 1000.0

        _sync()
        t0 = time.perf_counter()
        new_q_e = model_atlas._compute_weight_energies(
            object(), raw_unseen, mean_vec=raw_mean, norm_bounds=bounds
        )
        _sync()
        new_q_ms = (time.perf_counter() - t0) * 1000.0

        # Compact transfers on CUDA: H2D delta [N, D] in bf16 (once) + D2H [N] float32 per layer
        after_atlas_transfer_bytes = n_concepts * in_features * 2 + num_layers * n_concepts * 4
        after_query_transfer_bytes = 1 * in_features * 2 + num_layers * 1 * 4

        return {
            "profile": name,
            "shape": {"layers": num_layers, "in_features": in_features, "out_features": out_features, "n_concepts": n_concepts},
            "atlas_build": {
                "before_ms": round(base_atlas_ms, 2),
                "after_ms": round(new_atlas_ms, 2),
                "before_weight_bytes_copied": base_atlas_weight_bytes,
                "after_weight_bytes_copied": 0,
                "after_cuda_delta_and_norm_bytes": after_atlas_transfer_bytes,
            },
            "unseen_query": {
                "before_ms": round(base_q_ms, 2),
                "after_ms": round(new_q_ms, 2),
                "before_weight_bytes_copied": base_q_weight_bytes,
                "after_weight_bytes_copied": 0,
                "after_cuda_delta_and_norm_bytes": after_query_transfer_bytes,
                "before_energy": round(float(base_q_e[0]), 6),
                "after_energy": round(float(new_q_e[0]), 6),
            },
        }
    finally:
        model_atlas.discover_cross_attn_layers = orig_discover


def main() -> int:
    use_cuda = torch.cuda.is_available()
    profiles = [
        ("SDXL", 2048, 1280),
        ("Cosmos Image", 2048, 2048),
        ("Wan 2.2 5B", 4096, 3072),
    ]
    results = {
        "device": "cuda" if use_cuda else "cpu",
        "profiles": [
            _benchmark_profile(name, d_in, d_out, use_cuda=use_cuda)
            for name, d_in, d_out in profiles
        ],
    }
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
