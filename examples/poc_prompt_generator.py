#!/usr/bin/env python3
"""Proof-of-concept CLI for Magic Mirror's weight-driven Prompt Generator.

Probes a local diffusion model's real cross-attention weights (W_k routing
alignment, W_v steering energy, and layer breadth), prints the weight-ranked
top options across all 10 categories, builds all 5 orthogonal style presets,
demonstrates locked-category rolling, and optionally renders real sample
outputs with the generated prompts.

Usage:
    # Probe SDXS-512-0.9 weights and render 2 proof-of-concept images:
    .\\.venv\\Scripts\\python.exe examples\\poc_prompt_generator.py --render

    # Probe Wan2.2-TI2V-5B-Q8_0.gguf (supply companion text encoder & VAE):
    .\\.venv\\Scripts\\python.exe examples\\poc_prompt_generator.py ^
        --model C:\\Users\\me\\models\\Wan2.2-TI2V-5B-Q8_0.gguf ^
        --text-encoder <path_to_umt5_xxl> --vae <path_to_wan_vae>
"""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gpu_accel import configure_gpu_env

configure_gpu_env()

import torch

from domain_types import StreamEventType
from engine import DiffusionEngine, GenerateRequest
from prompt_generator import (
    CATEGORY_LABELS,
    CATEGORY_ORDER,
    compose_prompt,
    extract_weight_prompt_bank,
    roll_weighted_combination,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Weight-driven Prompt Generator proof of concept")
    parser.add_argument(
        "--model",
        default=r"C:\Users\me\models\sdxs-512-0.9",
        help="Path to local model folder or checkpoint",
    )
    parser.add_argument("--text-encoder", default=None, help="Optional companion text encoder path")
    parser.add_argument("--vae", default=None, help="Optional companion VAE path")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--render", action="store_true", help="Render real sample images using weight-derived presets")
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "examples" / "poc_outputs"),
        help="Directory for rendered proof-of-concept outputs",
    )
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | Device: {device}")

    engine = DiffusionEngine(device=device)
    t0 = time.perf_counter()
    st = engine.load_model(
        args.model,
        offload_mode="auto",
        text_encoder_path=args.text_encoder,
        vae_path=args.vae,
        allow_online=False,
    )
    family = str(st.get("family") or "custom")
    print(f"Loaded {Path(args.model).name} in {time.perf_counter() - t0:.2f}s (family={family}, device={st.get('device')})")

    t1 = time.perf_counter()
    bank = extract_weight_prompt_bank(
        engine.pipe,
        model_id=str(st.get("model_id") or args.model),
        family=family,
        use_cache=False,
        status_cb=lambda m: print(f"  [scan] {m}"),
        device=engine.device,
    )
    print(f"\n=== WEIGHT PROMPT BANK ({time.perf_counter() - t1:.2f}s) ===")
    print(f"Cross-attention layers probed : {bank.num_layers_probed}/{bank.total_layers}")
    print(f"Weight-preferred format       : {bank.preferred_format}")
    if bank.trained_tags:
        print(f"Checkpoint metadata tags      : {', '.join(bank.trained_tags[:12])}")

    print("\n=== TOP 3 WEIGHT-RANKED OPTIONS PER CATEGORY ===")
    for cat in CATEGORY_ORDER:
        opts = bank.categories.get(cat) or []
        summary = " | ".join(
            f"[{o.score:4.1f}] {o.phrase} (k={o.k_align:.3f}, v={o.v_energy:.2f}, b={o.breadth:.2f})"
            for o in opts[:3]
        )
        print(f"- {CATEGORY_LABELS[cat]}:\n    {summary}")

    print("\n=== 5 WEIGHT-DRIVEN STYLE PRESETS ===")
    composed: dict[str, tuple[str, float, str, str]] = {}
    for preset in bank.style_presets:
        pos, neg = compose_prompt(preset.selections, bank, format_mode="auto", family=bank.family)
        composed[preset.key] = (preset.label, preset.mean_score, pos, neg)
        print(f"\n[{preset.key}] {preset.label} (mean weight score: {preset.mean_score:.1f})")
        print(f"  POS: {pos}")
        print(f"  NEG: {neg}")

    print("\n=== LOCKED-CATEGORY ORTHOGONAL ROLL EXAMPLE ===")
    top_anime = next((o.phrase for o in bank.categories["rendering_style"] if o.sub_tag == "anime"), "")
    top_env = bank.categories["environment"][0].phrase if bank.categories.get("environment") else ""
    rolled = roll_weighted_combination(
        bank,
        locked_selections={"rendering_style": top_anime, "environment": top_env},
        top_k=5,
        seed=42,
    )
    r_pos, r_neg = compose_prompt(rolled, bank, format_mode="auto", family=bank.family)
    print(f"Locked rendering_style='{top_anime}' + environment='{top_env}':")
    print(f"  POS: {r_pos}")
    print(f"  NEG: {r_neg}")

    if args.render:
        is_sdxs = "sdxs" in Path(args.model).name.lower() or family == "sdxs"
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== RENDERING REAL SAMPLES TO {out_dir} ===")
        for idx, key in enumerate(("realistic", "anime"), start=1):
            if key not in composed:
                continue
            label, _score, pos, neg = composed[key]
            tg = time.perf_counter()
            req = GenerateRequest(
                run_id=f"poc-{key}-{uuid.uuid4().hex[:6]}",
                prompt=pos,
                negative_prompt=neg,
                width=512,
                height=512,
                steps=1 if is_sdxs else 20,
                guidance_scale=0.0 if is_sdxs else 7.0,
                seed=100 + idx,
                scheduler="default",
                allow_online=False,
            )
            final_img = None
            for ev in engine.generate_stream(req):
                if ev.get("type") == StreamEventType.FINAL:
                    imgs = ev.get("images") or []
                    final_img = imgs[0] if imgs else ev.get("image")
            if final_img is not None:
                out_path = out_dir / f"poc_{Path(args.model).stem}_{key}.png"
                final_img.save(out_path)
                print(f"Saved {out_path} ({time.perf_counter() - tg:.2f}s, preset={label})")
            else:
                print(f"No final image emitted for preset={key}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
