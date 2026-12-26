"""Sandbox benchmark runner and CLI entry point for nano_flow."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

from .pipeline import NanoFlowPipeline, NanoGenerationConfig, generate_nano_image
from .tensor import NanoTensor


def run_sandbox_benchmark() -> dict[str, Any]:
    """Run deterministic pure-CPU decode and end-to-end image generation benchmarks."""
    has_numpy = sys.modules.get("numpy") is not None
    if not has_numpy:
        try:
            import numpy as _np  # noqa: F401
            has_numpy = True
        except ImportError:
            has_numpy = False

    has_torch = sys.modules.get("torch") is not None
    if not has_torch:
        try:
            import torch as _torch  # noqa: F401
            has_torch = True
        except ImportError:
            has_torch = False

    pipe = NanoFlowPipeline()

    # 1) Tiny CPU decode latency benchmark (1x16x64x64 -> 512x512)
    z16 = NanoTensor.randn((1, 16, 64, 64), seed=0)
    t0 = time.perf_counter()
    pils, tag = pipe.decoder.decode_final(z16, width=512, height=512)
    tiny_cpu_decode_ms = (time.perf_counter() - t0) * 1000.0

    # 2) End-to-end 256x256 (6 steps)
    res_256 = pipe.generate(
        NanoGenerationConfig(
            prompt="golden sunset over alpine mountains and calm lake",
            width=256,
            height=256,
            steps=6,
            cfg=4.0,
            seed=42,
            sampler="euler",
        )
    )

    # 3) End-to-end 512x512 (8 steps, Heun 2nd-order)
    res_512 = pipe.generate(
        NanoGenerationConfig(
            prompt="cyberpunk neon city skyline at night with glowing reflections",
            width=512,
            height=512,
            steps=8,
            cfg=4.5,
            seed=7,
            sampler="heun",
        )
    )

    return {
        "environment": {
            "python_version": sys.version.split()[0],
            "has_numpy": has_numpy,
            "has_torch": has_torch,
            "has_pillow": True,
        },
        "tiny_cpu_decode_512": {
            "method": "TieredTinyCPUDecoder(tier='micro').decode_final",
            "decoder_tag": tag,
            "output_size": list(pils[0].size),
            "latency_ms": round(tiny_cpu_decode_ms, 2),
            "resident_bytes": pipe.decoder.resident_bytes,
        },
        "end_to_end_256": {
            "timings_ms": res_256.timings_ms,
            "fidelity": res_256.metrics,
        },
        "end_to_end_512": {
            "timings_ms": res_512.timings_ms,
            "fidelity": res_512.metrics,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nano_flow",
        description="Zero-dependency (Python 3.12 + Pillow) end-to-end flow-matching image generator.",
    )
    parser.add_argument("prompt", nargs="?", default=None, help="Text prompt to generate")
    parser.add_argument("-n", "--negative", default="", help="Negative prompt for CFG")
    parser.add_argument("-o", "--output", default="nano_out.png", help="Output PNG path")
    parser.add_argument("--width", type=int, default=512, help="Output width in pixels")
    parser.add_argument("--height", type=int, default=512, help="Output height in pixels")
    parser.add_argument("--steps", type=int, default=8, help="Flow-matching denoising steps")
    parser.add_argument("--cfg", type=float, default=4.0, help="Classifier-Free Guidance scale")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--sampler", default="heun", choices=("euler", "heun", "dpmpp_2m"))
    parser.add_argument("--strict-latent-decode", action="store_true", help="Disable post-decode Pillow polish")
    parser.add_argument("--benchmark", action="store_true", help="Run JSON sandbox decode + end-to-end benchmark")
    args = parser.parse_args(argv)

    if args.benchmark:
        report = run_sandbox_benchmark()
        print(json.dumps(report, indent=2))
        if not args.prompt:
            return 0

    if not args.prompt:
        parser.error("Provide a text prompt, or pass --benchmark.")

    res = generate_nano_image(
        args.prompt,
        negative_prompt=args.negative,
        width=args.width,
        height=args.height,
        steps=args.steps,
        cfg=args.cfg,
        seed=args.seed,
        sampler=args.sampler,
        strict_latent_decode=args.strict_latent_decode,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res.image.save(str(out_path))
    print(
        f"Generated {res.image.width}x{res.image.height} via {res.decoder_tag} "
        f"in {res.timings_ms['total_ms']:.1f} ms "
        f"(encode {res.timings_ms['encode_ms']:.1f} ms, "
        f"sample {res.timings_ms['sample_ms']:.1f} ms, "
        f"decode {res.timings_ms['decode_ms']:.1f} ms) -> {out_path}"
    )
    return 0
