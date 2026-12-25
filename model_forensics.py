#!/usr/bin/env python3
"""
Checkpoint Weight & Metadata Forensic Inspector (Anima, Krea 2, SDXL/Illustrious/Pony, Cosmos, Wan, FLUX).

Zero-VRAM header & metadata inspection + optional streaming per-block cross-attention weight
energy / effective-rank profiling directly from `.safetensors` files (or a live loaded `pipe`).

Usage (CLI):
    python model_forensics.py /path/to/model.safetensors
    python model_forensics.py /path/to/model.safetensors --weights
    python model_forensics.py --all --weights
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_MODEL_SCAN_DIRS = [
    Path.home() / ".comfy" / "ComfyUI" / "models" / "diffusion_models",
    Path.home() / ".comfy" / "ComfyUI" / "models" / "checkpoints",
    Path.home() / "models",
]


@dataclass
class BlockWeightStat:
    """Spectral and RMS energy statistics for a single cross-attention block."""

    block_idx: int
    name: str
    k_rms: float
    v_rms: float
    v_eff_rank: float  # effective spectral rank of W_v (higher = richer semantic diversity)
    combined_energy: float


@dataclass
class CheckpointForensics:
    """Comprehensive architecture, metadata, and recommendation report for a checkpoint."""

    path: str
    filename: str
    size_gb: float
    arch: str
    family: str
    sub_variant: str
    prediction_type: str
    num_blocks: int
    hidden_dim: int
    dtype_summary: dict[str, int] = field(default_factory=dict)
    param_count_m: float = 0.0
    quantization: str = "none"
    embedded_metadata: dict[str, Any] = field(default_factory=dict)
    top_trained_tags: list[tuple[str, int]] = field(default_factory=list)
    embedded_resolutions: list[str] = field(default_factory=list)
    recommended_resolutions: list[tuple[str, str]] = field(default_factory=list)
    resolution_multiple: int = 16
    recommended_cfg: str = ""
    recommended_sampler: str = ""
    clip_skip_advice: str = ""
    slg_advice: str = ""
    slg_candidate_blocks: list[int] = field(default_factory=list)
    prompt_strategy: str = ""
    positive_template: str = ""
    negative_template: str = ""
    block_stats: list[BlockWeightStat] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def format_report(self) -> str:
        """Render the checkpoint forensics findings as a formatted multi-line report."""
        lines: list[str] = [
            f"════════════════════════════════════════════════════════════════════",
            f"CHECKPOINT FORENSICS: {self.filename} ({self.size_gb:.2f} GB)",
            f"════════════════════════════════════════════════════════════════════",
            f"Architecture : {self.arch}  [{self.family} / {self.sub_variant}]",
            f"Parameters   : ~{self.param_count_m:.0f}M  |  Blocks: {self.num_blocks}  |  Hidden dim: {self.hidden_dim}",
            f"Prediction   : {self.prediction_type}  |  Quantization: {self.quantization}",
            f"Tensor Dtypes: " + ", ".join(f"{k}:{v}" for k, v in sorted(self.dtype_summary.items(), key=lambda kv: -kv[1])[:5]),
        ]

        if self.embedded_metadata:
            interesting = [
                k for k in (
                    "modelspec.title", "modelspec.architecture", "modelspec.resolution",
                    "modelspec.prediction_type", "ss_base_model_version", "ss_resolution",
                    "ss_clip_skip", "ss_v_parameterization", "ss_noise_offset",
                    "ss_min_snr_gamma", "ss_network_dim", "ss_network_alpha",
                )
                if k in self.embedded_metadata
            ]
            if interesting:
                lines.append("")
                lines.append("── Embedded Training Metadata (__metadata__) ──")
                for k in interesting:
                    val = str(self.embedded_metadata[k])
                    if len(val) > 120:
                        val = val[:117] + "..."
                    lines.append(f"  {k:<26}: {val}")

        if self.top_trained_tags:
            lines.append("")
            lines.append("── Top Trained Tags / Trigger Words Found in Metadata ──")
            tag_str = ", ".join(f"{t} ({c})" for t, c in self.top_trained_tags[:20])
            lines.append(f"  {tag_str}")

        lines.append("")
        lines.append(f"── Optimal Resolutions (divisible by {self.resolution_multiple}) ──")
        if self.embedded_resolutions:
            lines.append("  Trained buckets (from metadata): " + ", ".join(self.embedded_resolutions[:8]))
        for label, res in self.recommended_resolutions:
            lines.append(f"  {label:<18}: {res}")

        lines.append("")
        lines.append("── CFG, Sampler, CLIP Skip & Skip-Layer Guidance (SLG) ──")
        lines.append(f"  CFG Range    : {self.recommended_cfg}")
        lines.append(f"  Sampler/Sched: {self.recommended_sampler}")
        lines.append(f"  CLIP Skip    : {self.clip_skip_advice}")
        lines.append(f"  Skip-Layer   : {self.slg_advice}")
        if self.slg_candidate_blocks:
            lines.append(f"  SLG Blocks   : {self.slg_candidate_blocks} (lowest cross-attn sensitivity mid-blocks)")

        lines.append("")
        lines.append("── Prompting Blueprint (Plays to This Architecture's Strengths) ──")
        lines.append(f"  Style        : {self.prompt_strategy}")
        lines.append(f"  Positive Base: {self.positive_template}")
        lines.append(f"  Negative Base: {self.negative_template}")

        if self.block_stats:
            lines.append("")
            lines.append("── Per-Block Cross-Attention Weight Energy (W_k/W_v) ──")
            hi = max(b.combined_energy for b in self.block_stats) or 1.0
            top_b = sorted(self.block_stats, key=lambda b: b.combined_energy, reverse=True)[:4]
            low_b = sorted(self.block_stats, key=lambda b: b.combined_energy)[:4]
            lines.append("  Strongest semantic blocks : " + ", ".join(f"{b.name} (E={b.combined_energy:.3f}, rank={b.v_eff_rank:.0f})" for b in top_b))
            lines.append("  Weakest/most redundant    : " + ", ".join(f"{b.name} (E={b.combined_energy:.3f}, rank={b.v_eff_rank:.0f})" for b in low_b))
            for b in self.block_stats:
                bar_n = max(1, int(round(16 * (b.combined_energy / hi))))
                bar = "█" * bar_n
                lines.append(f"    {b.name:<22}  {bar:<16}  K={b.k_rms:.4f}  V={b.v_rms:.4f}  eff_rank={b.v_eff_rank:5.1f}")

        if self.warnings:
            lines.append("")
            lines.append("── Watch-Outs ──")
            for w in self.warnings:
                lines.append(f"  ⚠ {w}")

        return "\n".join(lines)


def read_safetensors_header(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Read ONLY the safetensors JSON header (<20 ms, zero weight I/O, zero VRAM)."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        if hdr_len > 128 * 1024 * 1024:
            raise ValueError(f"Suspicious safetensors header length: {hdr_len}")
        raw = json.loads(f.read(hdr_len))
    meta = raw.pop("__metadata__", {}) or {}
    return raw, meta


def _parse_tag_frequencies(meta: dict[str, Any], top_k: int = 25) -> list[tuple[str, int]]:
    raw = meta.get("ss_tag_frequency")
    if not raw:
        return []
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return []
    counts: dict[str, int] = {}
    if isinstance(parsed, dict):
        for _ds, inner in parsed.items():
            if isinstance(inner, dict):
                for tag, cnt in inner.items():
                    t = str(tag).strip()
                    if t:
                        counts[t] = counts.get(t, 0) + int(cnt)
    return sorted(counts.items(), key=lambda kv: -kv[1])[:top_k]


def _parse_bucket_resolutions(meta: dict[str, Any]) -> list[str]:
    out: list[str] = []
    if "modelspec.resolution" in meta:
        out.append(str(meta["modelspec.resolution"]))
    if "ss_resolution" in meta:
        out.append(str(meta["ss_resolution"]))
    raw_b = meta.get("ss_bucket_info")
    if raw_b:
        try:
            bi = json.loads(raw_b) if isinstance(raw_b, str) else raw_b
            buckets = bi.get("buckets", {}) if isinstance(bi, dict) else {}
            pairs: list[tuple[int, str]] = []
            for _bid, binfo in buckets.items():
                res = binfo.get("resolution") if isinstance(binfo, dict) else None
                cnt = int(binfo.get("count", 1)) if isinstance(binfo, dict) else 1
                if isinstance(res, list) and len(res) == 2:
                    pairs.append((cnt, f"{res[0]}×{res[1]}"))
            pairs.sort(key=lambda x: -x[0])
            for _, r in pairs[:6]:
                if r not in out:
                    out.append(r)
        except Exception:
            pass
    return out


def _detect_architecture(
    filename: str,
    tensors: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    family_hint: str | None = None,
) -> tuple[str, str, str, str, int, int, str]:
    """Return (arch_name, family, sub_variant, pred_type, num_blocks, hidden_dim, quantization)."""
    keys = set(tensors.keys())
    name_l = filename.lower()

    # Quantization detection
    dtypes = {info.get("dtype", "?") for info in tensors.values()}
    has_convrot = any("convrot" in k or "w4a4" in k or "hadamard" in k for k in keys) or "convrot" in name_l or "w4a4" in name_l or "int4" in name_l
    has_fp8 = any(d in ("F8_E4M3", "F8_E5M2") for d in dtypes) or "fp8" in name_l
    has_int8 = any(d in ("I8", "U8") for d in dtypes) and ("int8" in name_l or any(k.endswith(".weight_scale") for k in keys))
    if has_convrot:
        quant = "W4A4 / ConvRot INT4"
    elif has_fp8:
        quant = "FP8"
    elif has_int8:
        quant = "INT8"
    else:
        quant = "BF16/FP16 (unquantized)"

    # Strip optional prefixes for inspection
    def _find_key(suffix: str) -> str | None:
        for k in keys:
            if k == suffix or k.endswith("." + suffix):
                return k
        return None

    # 1) Anima (Cosmos Predict2 MiniTrainDIT + LLMAdapter)
    x_emb_k = _find_key("x_embedder.proj.1.weight")
    if x_emb_k and _find_key("llm_adapter.blocks.0.cross_attn.q_proj.weight"):
        dim = int(tensors[x_emb_k]["shape"][0])
        block_ids = {
            int(part)
            for k in keys
            if ".blocks." in f".{k}" and "llm_adapter" not in k
            for part in [k.split("blocks.")[1].split(".")[0]]
            if part.isdigit()
        }
        n_blk = (max(block_ids) + 1) if block_ids else 28
        size_lbl = "2.9B+" if (n_blk > 28 or dim > 2048) else "2B"
        sub = f"Anima {size_lbl} Fine-Tune"
        if "cyber" in name_l:
            sub += " (Photoreal/Cyber)"
        elif "gem" in name_l:
            sub += " (Gem 2.9B)"
        elif "cake" in name_l or "pie" in name_l or "fudge" in name_l:
            sub += " (Stylized/Detailed)"
        return ("Anima DiT (Cosmos-Predict2 + Qwen3 LLMAdapter)", "anima", sub, "FLOW (Rectified Flow, shift=3.0)", n_blk, dim, quant)

    # 2) Cosmos Predict2 Video2World
    if x_emb_k and _find_key("blocks.0.mlp.layer1.weight"):
        dim = int(tensors[x_emb_k]["shape"][0])
        block_ids = {int(k.split("blocks.")[1].split(".")[0]) for k in keys if "blocks." in k and k.split("blocks.")[1].split(".")[0].isdigit()}
        n_blk = (max(block_ids) + 1) if block_ids else 28
        return ("Cosmos-Predict2 Video2World DiT", "cosmos_video", "Video2World 2B", "FLOW (Cosmos RFlow)", n_blk, dim, quant)

    # 3) Krea 2 (single-stream MMDiT with wk/wv/wq or krea in filename)
    has_wk_wv = any(k.endswith(".wk.weight") for k in keys) and any(k.endswith(".wv.weight") for k in keys)
    if "krea" in name_l or has_wk_wv:
        block_ids = {
            int(k.split("layers.")[1].split(".")[0])
            for k in keys
            if "layers." in k and k.split("layers.")[1].split(".")[0].isdigit()
        } or {
            int(k.split("blocks.")[1].split(".")[0])
            for k in keys
            if "blocks." in k and k.split("blocks.")[1].split(".")[0].isdigit()
        }
        n_blk = (max(block_ids) + 1) if block_ids else 32
        h_dim = 3072
        for k in keys:
            if k.endswith(".wq.weight") or k.endswith(".wk.weight"):
                shp = tensors[k].get("shape", [])
                if len(shp) == 2:
                    h_dim = int(shp[1])
                    break
        sub = "Turbo / Distilled (CFG=1.0)" if ("turbo" in name_l or "realism" in name_l or "yogi" in name_l) else "Krea 2 Base"
        return ("Krea 2 Single-Stream MMDiT", "krea2", sub, "FLOW (Distilled CFG=1.0)", n_blk, h_dim, quant)

    # 4) SDXL (Full checkpoint or UNet)
    if any("conditioner.embedders.1." in k or "label_emb.0.0.weight" in k or "input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight" in k for k in keys):
        is_vpred = (
            str(meta.get("ss_v_parameterization", "")).lower() == "true"
            or "vpred" in name_l
            or "v_pred" in name_l
            or any("v_pred" in k for k in keys)
        )
        pred = "V-Prediction (v_pred)" if is_vpred else "Epsilon (eps)"
        if "illustrious" in name_l or "noob" in name_l or "prefect" in name_l:
            sub = "Illustrious / NoobAI Fine-Tune"
        elif "pony" in name_l:
            sub = "Pony Diffusion Fine-Tune"
        else:
            sub = "SDXL 1.0 Fine-Tune"
        attn2_layers = {k.rsplit(".attn2.to_k.weight", 1)[0] for k in keys if k.endswith(".attn2.to_k.weight")}
        return ("SDXL UNet + Dual CLIP (CLIP-L + OpenCLIP-G)", "sdxl", sub, pred, len(attn2_layers) or 70, 2048, quant)

    # 5) FLUX
    if any("double_blocks.0.img_attn.qkv.weight" in k for k in keys):
        n_dbl = len({k.split("double_blocks.")[1].split(".")[0] for k in keys if "double_blocks." in k})
        n_sgl = len({k.split("single_blocks.")[1].split(".")[0] for k in keys if "single_blocks." in k})
        sub = "FLUX.1 Schnell (4-step)" if "schnell" in name_l else "FLUX.1 Dev / Fine-Tune"
        return ("FLUX.1 MMDiT", "flux", sub, "FLOW (Guidance-Embedded)", n_dbl + n_sgl, 3072, quant)

    # 6) Wan 2.x
    if "wan" in name_l or any("blocks.0.cross_attn.k.weight" in k for k in keys):
        block_ids = {int(k.split("blocks.")[1].split(".")[0]) for k in keys if "blocks." in k and k.split("blocks.")[1].split(".")[0].isdigit()}
        return ("Wan 2.x Video DiT", "wan", "Wan 2.1/2.2", "FLOW", (max(block_ids) + 1) if block_ids else 30, 1536, quant)

    # 7) Fallback to caller's family_hint (e.g., live Diffusers repo ID with no local safetensors header)
    if family_hint:
        fh = family_hint.lower()
        if "anima" in fh or "cosmos_image" in fh:
            return ("Anima DiT (Loaded Pipeline)", "anima", "Anima Fine-Tune", "FLOW (Rectified Flow, shift=3.0)", 28, 2048, quant)
        if "krea" in fh:
            return ("Krea 2 Single-Stream MMDiT (Loaded Pipeline)", "krea2", "Turbo / Distilled (CFG=1.0)", "FLOW (Distilled CFG=1.0)", 32, 3072, quant)
        if "sdxl" in fh:
            return ("SDXL UNet + Dual CLIP (Loaded Pipeline)", "sdxl", "SDXL 1.0 Fine-Tune", "Epsilon (eps)", 70, 2048, quant)
        if "cosmos" in fh:
            return ("Cosmos-Predict2 Video2World DiT (Loaded Pipeline)", "cosmos_video", "Video2World 2B", "FLOW (Cosmos RFlow)", 28, 2048, quant)
        if "wan" in fh:
            return ("Wan 2.x Video DiT (Loaded Pipeline)", "wan", "Wan 2.1/2.2", "FLOW", 30, 1536, quant)
        if "flux" in fh:
            return ("FLUX.1 MMDiT (Loaded Pipeline)", "flux", "FLUX.1", "FLOW (Guidance-Embedded)", 57, 3072, quant)

    return ("Unknown / Custom Diffusion Model", "custom", "Custom", "Unknown", 0, 0, quant)


def _compute_effective_rank(w_np: np.ndarray) -> float:
    """Fast Roy-Vetterli effective spectral rank exp(H(s^2)) of a 2D weight matrix."""
    # Subsample very large matrices deterministically so CPU inspection stays <1s
    r, c = w_np.shape
    if r > 512:
        w_np = w_np[:: max(1, r // 512), :]
    if c > 512:
        w_np = w_np[:, :: max(1, c // 512)]
    s = np.linalg.svd(w_np, compute_uv=False)
    p = s * s
    tot = float(p.sum())
    if tot <= 1e-12:
        return 0.0
    p = p / tot
    p = p[p > 1e-12]
    return float(math.exp(-float((p * np.log(p)).sum())))


def profile_cross_attn_blocks_from_file(path: Path, family: str, max_blocks: int = 32) -> list[BlockWeightStat]:
    """Stream ONLY cross-attention W_k / W_v tensors from safetensors on CPU (<200 MB RAM, 0 VRAM)."""
    try:
        from safetensors import safe_open
    except Exception:
        return []

    stats: list[BlockWeightStat] = []
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        pairs: list[tuple[int, str, str, str]] = []

        if family in ("anima", "cosmos_video"):
            for k in keys:
                if "llm_adapter" in k:
                    continue
                if k.endswith("cross_attn.k_proj.weight"):
                    v_k = k.replace("cross_attn.k_proj.weight", "cross_attn.v_proj.weight")
                    if v_k in keys:
                        try:
                            bidx = int(k.split("blocks.")[1].split(".")[0])
                        except Exception:
                            bidx = len(pairs)
                        pairs.append((bidx, f"blocks.{bidx}", k, v_k))
        elif family == "sdxl":
            for k in keys:
                if k.endswith(".attn2.to_k.weight"):
                    v_k = k.replace(".attn2.to_k.weight", ".attn2.to_v.weight")
                    if v_k in keys:
                        short = k.replace("model.diffusion_model.", "").replace(".attn2.to_k.weight", "")
                        pairs.append((len(pairs), short, k, v_k))
        elif family == "krea2":
            for k in keys:
                if k.endswith(".wk.weight"):
                    v_k = k[:-len(".wk.weight")] + ".wv.weight"
                    if v_k in keys:
                        try:
                            tok = k.split("layers.")[1].split(".")[0] if "layers." in k else k.split("blocks.")[1].split(".")[0]
                            bidx = int(tok)
                        except Exception:
                            bidx = len(pairs)
                        pairs.append((bidx, f"layers.{bidx}", k, v_k))
        else:
            for k in keys:
                if any(s in k for s in ("cross_attn.k.weight", "cross_attn.k_proj.weight", "attn2.to_k.weight", "add_k_proj.weight")):
                    v_k = (
                        k.replace(".k.weight", ".v.weight")
                        .replace("k_proj.weight", "v_proj.weight")
                        .replace("to_k.weight", "to_v.weight")
                        .replace("add_k_proj.weight", "add_v_proj.weight")
                    )
                    if v_k in keys:
                        pairs.append((len(pairs), k.rsplit(".", 2)[0][-22:], k, v_k))

        pairs.sort(key=lambda x: x[0])
        if len(pairs) > max_blocks:
            idxs = sorted({int(round(i * (len(pairs) - 1) / (max_blocks - 1))) for i in range(max_blocks)})
            pairs = [pairs[i] for i in idxs]

        for bidx, name, kk, vk in pairs:
            try:
                wk = sf.get_tensor(kk).float().numpy()
                wv = sf.get_tensor(vk).float().numpy()
            except Exception:
                continue
            if wk.ndim != 2 or wv.ndim != 2:
                continue
            k_rms = float(np.sqrt(np.mean(wk * wk)))
            v_rms = float(np.sqrt(np.mean(wv * wv)))
            eff_r = _compute_effective_rank(wv)
            comb = 0.5 * (k_rms + v_rms) * math.log1p(eff_r)
            stats.append(BlockWeightStat(bidx, name, k_rms, v_rms, eff_r, comb))

    return stats


def profile_cross_attn_blocks_from_pipe(pipe: Any, max_blocks: int = 32) -> list[BlockWeightStat]:
    """Fast per-block W_k / W_v energy & effective-rank profiling from an already-loaded pipeline."""
    from xray import discover_cross_attn_layers

    layers = discover_cross_attn_layers(pipe)
    if not layers:
        return []
    if len(layers) > max_blocks:
        idxs = sorted({int(round(i * (len(layers) - 1) / (max_blocks - 1))) for i in range(max_blocks)})
        layers = [layers[i] for i in idxs]

    stats: list[BlockWeightStat] = []
    for info in layers:
        try:
            wk = info.to_k.weight.detach().float().cpu().numpy()
            wv = info.to_v.weight.detach().float().cpu().numpy()
        except Exception:
            continue
        if wk.ndim != 2 or wv.ndim != 2:
            continue
        k_rms = float(np.sqrt(np.mean(wk * wk)))
        v_rms = float(np.sqrt(np.mean(wv * wv)))
        eff_r = _compute_effective_rank(wv)
        comb = 0.5 * (k_rms + v_rms) * math.log1p(eff_r)
        short = info.name.replace("model.diffusion_model.", "")[-22:]
        stats.append(BlockWeightStat(info.index, short, k_rms, v_rms, eff_r, comb))
    return stats


def _populate_family_guidance(rep: CheckpointForensics) -> None:
    fam = rep.family
    meta = rep.embedded_metadata
    sub_l = rep.sub_variant.lower()

    if fam == "anima":
        rep.resolution_multiple = 16
        rep.recommended_resolutions = [
            ("Portrait (Sweet)", "896×1152 (1.03 MP) or 832×1216 (1.01 MP) — sharpest anatomy & fastest O(S²) attention"),
            ("Portrait (Hi-Res)", "1024×1536 (1.57 MP) — max detail, ~2.3× slower attention than 896×1152"),
            ("Square", "1024×1024 (1.05 MP)"),
            ("Landscape", "1152×896 or 1216×832 or 1344×768"),
        ]
        rep.recommended_cfg = "4.0–7.0 (Keep FULL CFG on ALL steps — dropping to 1.0 strips fine-tuned style!)"
        rep.recommended_sampler = "sa_solver / res_2m_ode / uni_pc_bh2 + simple or sgm_uniform (28–40 steps)"
        rep.clip_skip_advice = "DO NOT USE CLIP Skip (Anima feeds Qwen3 final layer into a trained 6-layer LLMAdapter; skipping breaks it)."
        rep.slg_advice = (
            "OPTIONAL: SkipLayerGuidanceDiT on mid-blocks (scale 2.5, start 0.05, end 0.25) can boost "
            "structural sharpness & contrast, at ~30% extra compute while active. Keep OFF for pure baseline look."
        )
        rep.prompt_strategy = "Hybrid Danbooru tags + concise natural-language framing/lighting phrases; front-load subject & style."
        rep.positive_template = (
            "masterpiece, best quality, score_9, score_8, highres, absurdres, "
            "<subject & pose>, <clothing & expression>, <lighting & color palette>, <camera framing>"
        )
        rep.negative_template = (
            "worst quality, low quality, score_1, score_2, score_3, blurry, lowres, "
            "bad anatomy, bad hands, extra digits, deformed face, watermark, text, jpeg artifacts"
        )
        rep.warnings.append("Keep TorchCompileModel ON without EasyCache for 100% lossless speedup (~10% on top of hipBLASLt).")

    elif fam == "krea2":
        rep.resolution_multiple = 16
        rep.recommended_resolutions = [
            ("Portrait (Sweet)", "736×1120 (0.82 MP) or 832×1216 (1.01 MP) or 896×1152 (1.03 MP)"),
            ("Square", "1024×1024 (1.05 MP)"),
            ("Landscape", "1120×736 or 1216×832 or 1344×768"),
        ]
        rep.recommended_cfg = "1.0 ONLY (Distilled flow model — CFG > 1.5 burns contrast & breaks lighting!)"
        rep.recommended_sampler = "euler + simple (16–24 steps; turbo variants converge in 8–16 steps)"
        rep.clip_skip_advice = "DO NOT USE CLIP Skip (Qwen3-VL-4B embeddings are directly aligned to Krea 2 MMDiT)."
        rep.slg_advice = (
            "DO NOT USE Skip-Layer Guidance (CFG=1.0 distilled). For negative prompt steering at CFG=1.0, "
            "use NAG (ComfyUI-Krea2-NAG, already installed) instead!"
        )
        rep.prompt_strategy = "Rich natural-language photography/lighting prose (1–3 sentences). Avoid Danbooru tag soup & score_9 tags!"
        rep.positive_template = (
            "A candid 35mm photograph of <subject and action>, wearing <clothing>, set in <environment>. "
            "Natural <lighting>, shallow depth of field, authentic skin texture, crisp focus."
        )
        rep.negative_template = (
            "(At CFG=1.0 use ConditioningZeroOut; if using NAG node): blurry, plastic skin, oversaturated, "
            "artificial CGI, deformed hands, distorted face, watermark, text"
        )
        rep.warnings.append("Avoid booru tags like 'score_9, 1girl' on Krea 2 — Qwen3-VL responds much stronger to descriptive sentences.")

    elif fam == "sdxl":
        rep.resolution_multiple = 64
        rep.recommended_resolutions = [
            ("Portrait (Gold)", "832×1216 (1.01 MP) or 896×1152 (1.03 MP) or 768×1344 (1.03 MP)"),
            ("Square", "1024×1024 (1.05 MP)"),
            ("Landscape", "1216×832 or 1152×896 or 1344×768"),
        ]
        is_anime = any(w in sub_l for w in ("illustrious", "noob", "pony"))
        meta_cs = meta.get("ss_clip_skip")
        if is_anime:
            rep.recommended_cfg = "4.0–6.0 (Illustrious/Pony fine-tunes saturate & fry quickly above CFG 7.0)"
            rep.clip_skip_advice = (
                f"USE CLIPSetLastLayer = -{meta_cs if meta_cs else 2} (CLIP Skip 2). "
                "Illustrious/Pony models are trained on the penultimate CLIP layer; -1 hurts tag adherence & colors."
            )
            rep.prompt_strategy = "Ordered Danbooru/Illustrious tags: quality prefix → count/subject → appearance → pose → setting → lighting/style."
            rep.positive_template = (
                "masterpiece, best quality, newest, absurdres, highres, "
                "<subject>, <appearance & outfit>, <pose & framing>, <lighting>, <style>"
            )
            rep.negative_template = (
                "worst quality, low quality, old, early, lowres, bad anatomy, bad hands, "
                "missing fingers, extra digits, blurry, watermark, signature, text, jpeg artifacts"
            )
        else:
            rep.recommended_cfg = "4.5–7.0 (5.0–6.0 sweet spot for photorealistic SDXL)"
            rep.clip_skip_advice = (
                f"Default -1 (or -2 for softer/painterly phrasing){f' — metadata ss_clip_skip={meta_cs}' if meta_cs else ''}."
            )
            rep.prompt_strategy = "Concise subject + medium + lighting + camera/lens modifiers (under 75 CLIP tokens per chunk)."
            rep.positive_template = (
                "raw photo, candid 35mm photography of <subject>, <environment>, "
                "natural lighting, crisp focus, realistic skin texture, shallow depth of field"
            )
            rep.negative_template = (
                "anime, cartoon, 3d render, cgi, plastic skin, blurry, lowres, "
                "bad anatomy, bad hands, deformed, watermark, text, jpeg artifacts"
            )
        rep.recommended_sampler = "dpmpp_2m_sde_gpu + karras (24–30 steps) or dpmpp_2m_sde_heun_gpu (2× slower, 60 NFEs)"
        rep.slg_advice = (
            "DO NOT USE DiT Skip-Layer Guidance (SDXL is a UNet). Optional: PerturbedAttentionGuidance (PAG, scale 1.5–2.5) "
            "improves anatomy/coherence without bloating contrast."
        )
        rep.warnings.append("Keep native SDXL single-pass near ~1.0 MP (e.g. 832×1216); >1.3 MP causes double-heads/extra limbs.")
        if "V-Prediction" in rep.prediction_type:
            rep.warnings.append("V-PREDICTION checkpoint detected: add ModelSamplingDiscrete (sampling='v_prediction', zsnr=True) in ComfyUI!")

    else:
        rep.resolution_multiple = 16
        rep.recommended_resolutions = [
            ("Portrait", "832×1216 or 896×1152"),
            ("Square", "1024×1024"),
            ("Landscape", "1216×832 or 1152×896"),
        ]
        rep.recommended_cfg = "4.0–6.5"
        rep.recommended_sampler = "euler / dpmpp_2m + simple"
        rep.clip_skip_advice = "Default (-1 / no skip)."
        rep.slg_advice = "Keep OFF unless specifically supported for this DiT architecture."
        rep.prompt_strategy = "Clear subject, setting, lighting, and camera framing."
        rep.positive_template = "<subject>, <action>, <setting>, <lighting>, sharp focus"
        rep.negative_template = "blurry, lowres, bad anatomy, deformed, artifacts, watermark, text"

    # Compute SLG candidate blocks from per-block stats if available (DiTs only)
    if rep.block_stats and fam in ("anima", "cosmos_video", "wan", "flux"):
        n = len(rep.block_stats)
        # Candidate SLG blocks live in the middle semantic region [25%..65%], choosing lowest cross-attn energy
        mid = [b for b in rep.block_stats if int(n * 0.22) <= b.block_idx <= int(n * 0.65)]
        if mid:
            mid.sort(key=lambda b: b.combined_energy)
            rep.slg_candidate_blocks = sorted(b.block_idx for b in mid[:3])


def inspect_checkpoint(
    path: str | Path,
    *,
    profile_weights: bool = False,
    pipe: Any = None,
    family_hint: str | None = None,
) -> CheckpointForensics:
    """Inspect any local `.safetensors` checkpoint and return full forensic + tuning recommendations."""
    p = Path(path)
    size_gb = p.stat().st_size / (1024**3) if p.is_file() else 0.0
    tensors: dict[str, dict[str, Any]] = {}
    meta: dict[str, Any] = {}
    if p.is_file() and p.suffix.lower() == ".safetensors":
        tensors, meta = read_safetensors_header(p)

    dtype_summary: dict[str, int] = {}
    total_params = 0
    for info in tensors.values():
        dt = str(info.get("dtype", "?"))
        dtype_summary[dt] = dtype_summary.get(dt, 0) + 1
        shp = info.get("shape", [])
        n_el = 1
        for d in shp:
            n_el *= int(d)
        total_params += n_el

    arch, fam, sub, pred, n_blk, h_dim, quant = _detect_architecture(p.name, tensors, meta, family_hint=family_hint)
    rep = CheckpointForensics(
        path=str(p),
        filename=p.name,
        size_gb=size_gb,
        arch=arch,
        family=fam,
        sub_variant=sub,
        prediction_type=pred,
        num_blocks=n_blk,
        hidden_dim=h_dim,
        dtype_summary=dtype_summary,
        param_count_m=total_params / 1e6,
        quantization=quant,
        embedded_metadata=meta,
        top_trained_tags=_parse_tag_frequencies(meta),
        embedded_resolutions=_parse_bucket_resolutions(meta),
    )

    if pipe is not None:
        rep.block_stats = profile_cross_attn_blocks_from_pipe(pipe)
    elif profile_weights and p.is_file() and p.suffix.lower() == ".safetensors":
        rep.block_stats = profile_cross_attn_blocks_from_file(p, fam)

    _populate_family_guidance(rep)
    return rep


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Inspect local diffusion .safetensors weights & generate optimal prompting/CFG/resolution sheets.")
    ap.add_argument("targets", nargs="*", help="One or more .safetensors files or directories to inspect")
    ap.add_argument("--all", action="store_true", help="Scan all default ComfyUI + Magic Mirror model folders")
    ap.add_argument("--weights", action="store_true", help="Stream cross-attention W_k/W_v weights on CPU to profile per-block energy & SLG blocks")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON instead of formatted text")
    args = ap.parse_args()

    files: list[Path] = []
    if args.all or not args.targets:
        for d in DEFAULT_MODEL_SCAN_DIRS:
            if d.is_dir():
                for f in sorted(d.iterdir()):
                    if f.is_file() and f.suffix.lower() == ".safetensors":
                        if f.name not in {x.name for x in files}:
                            files.append(f)
    for t in args.targets:
        p = Path(t)
        if p.is_dir():
            files.extend(sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".safetensors"))
        elif p.is_file():
            files.append(p)

    if not files:
        print("No .safetensors files found. Pass a file path or use --all.")
        return

    reports = [inspect_checkpoint(f, profile_weights=args.weights) for f in files]
    if args.json:
        from dataclasses import asdict
        print(json.dumps([asdict(r) for r in reports], indent=2, default=str))
    else:
        for r in reports:
            print(r.format_report())
            print()


__all__ = [
    "DEFAULT_MODEL_SCAN_DIRS",
    "BlockWeightStat",
    "CheckpointForensics",
    "read_safetensors_header",
    "profile_cross_attn_blocks_from_file",
    "profile_cross_attn_blocks_from_pipe",
    "inspect_checkpoint",
]


if __name__ == "__main__":
    _cli()
