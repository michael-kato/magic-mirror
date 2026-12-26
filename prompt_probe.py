"""
Model Text-Activation Prober, Per-Model Negative Presets & Realistic Character Motion Defaults.

Measures how strongly any loaded DiT / UNet's cross-attention weights (W_k, W_v) respond
to different prompting styles, quality boosters, motion cues, and negative anchors — then
greedily selects complementary (orthogonal in W_v space) text combinations tailored to
that exact checkpoint.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from device_config import resolve_device_name
from domain_types import (
    COSMOS_ANIMA_FAMILIES,
    WAN_FAMILIES,
    ModelFamily,
    normalize_model_family,
)
from forensics_contract import (
    UnsupportedForensicsCapabilityError,
    adapt_pipeline,
    require_capability,
)
from model_forensics import CheckpointForensics, inspect_checkpoint
from xray import (
    CrossAttnLayerInfo,
    discover_cross_attn_layers,
)


# ---------------------------------------------------------------------------
# Per-Model-Family Negative Presets & Realistic Motion Defaults
# ---------------------------------------------------------------------------

WAN_MOTION_NEG = (
    "static, frozen frame, blurry, motion blur, overexposed, jittery, flickering, "
    "morphing face, distorted limbs, extra fingers, bad anatomy, low quality, worst quality, "
    "JPEG artifacts, watermark, text, subtitle, ugly, deformed."
)

COSMOS_IMAGE_DEFAULT_NEG = (
    "worst quality, low quality, score_1, score_2, score_3, blurry, lowres, "
    "bad anatomy, bad hands, extra digits, missing fingers, fused limbs, "
    "deformed face, watermark, signature, text, jpeg artifacts."
)

SDXL_DEFAULT_NEG = (
    "lowres, blurry, bad anatomy, bad hands, extra fingers, missing limbs, "
    "deformed, disfigured, poorly drawn face, ugly, watermark, text, signature, "
    "cropped, out of frame, worst quality, low quality, jpeg artifacts."
)

KREA2_DEFAULT_NEG = (
    "blurry, out of focus, artificial, plastic skin, over-sharpened, oversaturated, "
    "deformed anatomy, extra fingers, distorted face, watermark, text, low resolution, artifacts."
)

GENERIC_DEFAULT_NEG = (
    "blurry, lowres, bad anatomy, deformed, distorted, ugly, artifacts, watermark, text."
)


PROMPT_FAMILY_PRESETS: dict[str, dict[str, Any]] = {
    ModelFamily.WAN: {
        "prompt_style": "Descriptive motion sentences combining subject appearance, action verbs, and camera framing.",
        "default_negative": WAN_MOTION_NEG,
        "recommended_video_defaults": {
            "steps": 24,
            "cfg": 5.0,
            "frames": 25,
            "fps": 24,
            "width": 832,
            "height": 480,
            "teacache": False,
            "half_step_cfg": False,
        },
        "negative_presets": [
            ("Wan Realistic Motion (Recommended)", WAN_MOTION_NEG),
            (
                "Anime Character Animation",
                "static, frozen frame, slideshow, blurry, bad anatomy, extra limbs, distorted face, "
                "low quality, worst quality, flickering, inconsistent colors, watermark, text.",
            ),
            (
                "Clean Minimal",
                "static, blurry, distorted, flickering, bad anatomy, low quality, artifacts.",
            ),
        ],
        "motion_presets": [
            (
                "Natural Character Walk (25f · 24st · CFG 5.0)",
                {
                    "group": "Human Motion",
                    "prompt": (
                        "The character walks forward smoothly with natural arm swing and fluid body weight shift, "
                        "hair and clothes moving gently with each step, stable background, crisp detail."
                    ),
                    "negative": WAN_MOTION_NEG,
                    "steps": 24,
                    "cfg": 5.0,
                    "frames": 25,
                    "fps": 24,
                },
            ),
            (
                "Expressive Turn & Gesture (25f · 24st · CFG 5.0)",
                {
                    "group": "Human Motion",
                    "prompt": (
                        "The character turns toward the camera with a lively expression, raises one hand in a smooth gesture, "
                        "and shifts weight naturally, crisp linework and lighting, steady framing."
                    ),
                    "negative": WAN_MOTION_NEG,
                    "steps": 24,
                    "cfg": 5.0,
                    "frames": 25,
                    "fps": 24,
                },
            ),
            (
                "Human Jog & Athletic Stride (25f · 24st · CFG 5.0)",
                {
                    "group": "Human Motion",
                    "prompt": (
                        "The character jogs forward with a slight forward torso lean, rhythmic arm drive and natural footstrike. "
                        "Hair and clothing bounce naturally with each stride. A steady tracking camera captures crisp detail."
                    ),
                    "negative": WAN_MOTION_NEG,
                    "steps": 24,
                    "cfg": 5.0,
                    "frames": 25,
                    "fps": 24,
                },
            ),
            (
                "Conversational Talking & Hand Gestures (25f · 24st · CFG 5.0)",
                {
                    "group": "Human Motion",
                    "prompt": (
                        "The character speaks naturally toward the camera with realistic lip and jaw motion, expressive open-hand gestures "
                        "and gentle head nods. Natural eye contact, subtle shifts in posture and crisp facial detail."
                    ),
                    "negative": WAN_MOTION_NEG,
                    "steps": 24,
                    "cfg": 5.0,
                    "frames": 25,
                    "fps": 24,
                },
            ),
            (
                "Dance Spin & Rhythmic Sway (25f · 24st · CFG 5.0)",
                {
                    "group": "Human Motion",
                    "prompt": (
                        "The dancer sways the hips and shoulders in rhythm, then turns in a smooth, graceful pirouette. "
                        "Fabric and hair follow the momentum of the turn. Balanced framing and sharp detail."
                    ),
                    "negative": WAN_MOTION_NEG,
                    "steps": 24,
                    "cfg": 5.0,
                    "frames": 25,
                    "fps": 24,
                },
            ),
            (
                "Reach, Grasp & Object Interaction (25f · 24st · CFG 5.0)",
                {
                    "group": "Human Motion",
                    "prompt": (
                        "The character reaches forward in a natural sequence from shoulder to elbow to wrist, eyes tracking the hand. "
                        "The fingers close deliberately around an object and lift it smoothly with realistic weight transfer. Steady camera."
                    ),
                    "negative": WAN_MOTION_NEG,
                    "steps": 24,
                    "cfg": 5.0,
                    "frames": 25,
                    "fps": 24,
                },
            ),
            (
                "Stand Up / Sit Down Weight Shift (25f · 24st · CFG 5.0)",
                {
                    "group": "Human Motion",
                    "prompt": (
                        "The character stands up and sits down with a grounded shift of weight, leaning the torso to counterbalance. "
                        "The knees bend smoothly and the body settles into a natural posture. Stable background and crisp anatomy."
                    ),
                    "negative": WAN_MOTION_NEG,
                    "steps": 24,
                    "cfg": 5.0,
                    "frames": 25,
                    "fps": 24,
                },
            ),
            (
                "Athletic Pivot & Follow-Through (25f · 24st · CFG 5.0)",
                {
                    "group": "Human Motion",
                    "prompt": (
                        "The athlete pivots with quick, precise footwork and crisp torso rotation. The shoulders and arms follow through "
                        "as the athlete lands in a balanced stance. Crisp 35mm motion clarity."
                    ),
                    "negative": WAN_MOTION_NEG,
                    "steps": 24,
                    "cfg": 5.0,
                    "frames": 25,
                    "fps": 24,
                },
            ),
            (
                "Emotional Reaction — Laugh & Head Tilt (21f · 22st · CFG 5.0)",
                {
                    "group": "Human Motion",
                    "prompt": (
                        "A genuine smile breaks into a soft laugh. The shoulders lift slightly, the eyes brighten and the head tilts "
                        "naturally with the rhythm of breathing. Steady medium close-up."
                    ),
                    "negative": WAN_MOTION_NEG,
                    "steps": 22,
                    "cfg": 5.0,
                    "frames": 21,
                    "fps": 24,
                },
            ),
            (
                "Subtle Breathing & Breeze Idle (21f · 22st · CFG 5.0)",
                {
                    "group": "Idle & Camera",
                    "prompt": (
                        "A sharp cinematic close-up video with natural subtle life: gentle breathing, soft eye blinks, "
                        "slight shift in posture, and light breeze moving strands of hair and fabric. "
                        "Steady tripod camera, crisp skin and fabric detail."
                    ),
                    "negative": WAN_MOTION_NEG,
                    "steps": 22,
                    "cfg": 5.0,
                    "frames": 21,
                    "fps": 24,
                },
            ),
            (
                "Slow Cinematic Push-In (25f · 24st · CFG 5.0)",
                {
                    "group": "Idle & Camera",
                    "prompt": (
                        "A cinematic slow dolly-in camera movement smoothly pushing closer toward the subject "
                        "while they subtly shift stance and look around naturally. Smooth parallax in the background, "
                        "natural daylight, crisp 35mm film clarity."
                    ),
                    "negative": WAN_MOTION_NEG,
                    "steps": 24,
                    "cfg": 5.0,
                    "frames": 25,
                    "fps": 24,
                },
            ),
        ],
    },
    ModelFamily.COSMOS_IMAGE: {
        "prompt_style": "Hybrid Danbooru tags + concise descriptive phrases (subject count, framing, lighting, style tags).",
        "default_negative": COSMOS_IMAGE_DEFAULT_NEG,
        "negative_presets": [
            ("Cosmos Image Balanced (Recommended)", COSMOS_IMAGE_DEFAULT_NEG),
            (
                "Photorealistic Portrait",
                "anime, cartoon, 3d render, plastic skin, blurry, lowres, bad anatomy, bad hands, "
                "extra fingers, deformed face, oversaturated, watermark, text.",
            ),
            (
                "Crisp Anime Illustration",
                "worst quality, low quality, 3d, photorealistic, photo, blurry, messy lines, "
                "bad anatomy, bad hands, extra digits, watermark, text, jpeg artifacts.",
            ),
            (
                "Minimal Clean",
                "blurry, lowres, deformed, bad anatomy, watermark, text.",
            ),
        ],
        "motion_presets": [],
    },
    ModelFamily.SDXL: {
        "prompt_style": "Structured subject + style/medium tags + lighting & lens modifiers.",
        "default_negative": SDXL_DEFAULT_NEG,
        "negative_presets": [
            ("SDXL General (Recommended)", SDXL_DEFAULT_NEG),
            (
                "Photorealistic",
                "anime, cartoon, illustration, painting, cgi, 3d render, plastic skin, "
                "blurry, bad anatomy, bad hands, watermark, text, lowres.",
            ),
            (
                "Minimal Clean",
                "blurry, lowres, bad anatomy, deformed, watermark, text.",
            ),
        ],
        "motion_presets": [],
    },
    ModelFamily.KREA2: {
        "prompt_style": "Rich natural-language photography & composition descriptions (avoid booru tag soup).",
        "default_negative": KREA2_DEFAULT_NEG,
        "negative_presets": [
            ("Krea 2 Photoreal (Recommended)", KREA2_DEFAULT_NEG),
            (
                "Minimal Clean",
                "blurry, distorted, artificial, plastic skin, watermark, text, artifacts.",
            ),
        ],
        "motion_presets": [],
    },
    ModelFamily.CUSTOM: {
        "prompt_style": "Clear subject + action + lighting + camera framing description.",
        "default_negative": GENERIC_DEFAULT_NEG,
        "negative_presets": [
            ("General Clean (Recommended)", GENERIC_DEFAULT_NEG),
            (
                "Video Anti-Freeze",
                "static with no motion, blurry, jittery, flickering, deformed anatomy, artifacts.",
            ),
        ],
        "motion_presets": [],
    },
}

# Backward-compatible alias for external callers; prefer PROMPT_FAMILY_PRESETS.
MODEL_PRESETS = PROMPT_FAMILY_PRESETS


def get_family_presets(family: str) -> dict[str, Any]:
    norm = normalize_model_family(family, default=ModelFamily.CUSTOM)
    if norm in PROMPT_FAMILY_PRESETS:
        return PROMPT_FAMILY_PRESETS[norm]
    if norm in COSMOS_ANIMA_FAMILIES:
        return PROMPT_FAMILY_PRESETS[ModelFamily.COSMOS_IMAGE]
    if norm in WAN_FAMILIES:
        return PROMPT_FAMILY_PRESETS[ModelFamily.WAN]
    return PROMPT_FAMILY_PRESETS[ModelFamily.CUSTOM]


# ---------------------------------------------------------------------------
# Activation Probe Banks (small, diverse, fast to evaluate on CPU or GPU)
# ---------------------------------------------------------------------------

STYLE_PROBES: list[tuple[str, str]] = [
    ("Natural Prose", "A realistic photograph of a person standing in natural daylight with clear facial detail and crisp focus."),
    ("Danbooru Tags", "1girl, solo, masterpiece, best quality, looking at viewer, detailed face, dynamic pose, sunlit outdoors"),
    ("Cinematic Camera", "35mm film still, shallow depth of field, golden hour rim lighting, steady tracking shot, high contrast"),
    ("Physical Motion", "walking briskly forward with natural arm swing, smooth human gait, hair and jacket moving in the breeze"),
]

POSITIVE_PROBES_IMAGE: list[tuple[str, str]] = [
    ("masterpiece, best quality, highres, absurdres", "quality"),
    ("score_9, score_8_up, score_7_up, newest", "booru-q"),
    ("photorealistic, 35mm raw photograph, natural daylight", "photo"),
    ("cinematic lighting, shallow depth of field, chiaroscuro", "lighting"),
    ("sharp focus, highly detailed, crisp micro-texture", "detail"),
    ("anime illustration, clean lineart, cel shading, vibrant colors", "anime"),
    ("oil painting, painterly brushwork, rich pigment", "painterly"),
    ("3d render, octane render, volumetric cgi lighting", "3d"),
    ("dynamic pose, full body, expressive face", "character"),
    ("soft rim light, volumetric sunbeams, atmospheric", "lighting"),
    ("candid portrait, authentic skin pores, subtle film grain", "photo"),
    ("1girl, solo, detailed eyes, looking at viewer", "booru"),
    ("studio photography, crisp shadows, balanced composition", "photo"),
]

POSITIVE_PROBES_VIDEO: list[tuple[str, str]] = [
    ("walking naturally forward with smooth human stride", "motion"),
    ("turning head gently and smiling toward the camera", "motion"),
    ("hair and clothes billowing softly in the breeze", "physics"),
    ("steady handheld tracking camera, smooth parallax", "camera"),
    ("natural arm swing and realistic body weight shift", "motion"),
    ("subtle breathing, natural blinking, lifelike posture", "idle"),
    ("cinematic 35mm daylight footage, crisp sharp focus", "quality"),
    ("slow smooth dolly-in camera movement", "camera"),
    ("dynamic athletic pivot with fluid follow-through", "motion"),
    ("jogging smoothly with natural athletic stride and arm drive", "motion"),
    ("speaking expressively with natural hand gestures and head nods", "motion"),
    ("graceful dance sway with fluid weight transfer and flowing fabric", "motion"),
    ("reaching forward naturally with lifelike shoulder and hand motion", "motion"),
    ("1girl, anime animation, dynamic action pose", "booru"),
]

NEGATIVE_PROBES: list[tuple[str, str]] = [
    ("static with no motion, frozen pose", "anti-freeze"),
    ("blurry, motion blur, out of focus", "sharpness"),
    ("jittery, flickering, shaky footage", "temporal"),
    ("deformed hands, extra limbs, extra fingers, bad anatomy", "anatomy"),
    ("morphing face, distorted face, melting features", "face"),
    ("low resolution, grainy, pixelation, jpeg artifacts", "quality"),
    ("worst quality, low quality, score_1, score_2, score_3", "booru-neg"),
    ("oversaturated, plastic skin, artificial cgi, 3d render", "realism"),
    ("anime, cartoon, illustration, sketch, flat shading", "anti-anime"),
    ("watermark, signature, logo, text, caption, border", "clean"),
]


@dataclass
class PhraseScore:
    phrase: str
    category: str
    score: float         # 0..100 normalized effectiveness score
    k_align: float       # mean normalized W_k alignment
    v_energy: float      # mean normalized W_v steering energy
    breadth: float       # fraction of layers responding strongly (0..1)


@dataclass
class ModelActivationReport:
    model_id: str
    family: str
    is_video: bool
    num_layers_probed: int
    best_style: str
    style_scores: list[PhraseScore] = field(default_factory=list)
    top_positive: list[PhraseScore] = field(default_factory=list)
    top_negative: list[PhraseScore] = field(default_factory=list)
    recommended_combo: list[str] = field(default_factory=list)
    recommended_negative: str = ""
    forensics: CheckpointForensics | None = None
    summary_text: str = ""


_PROBE_CACHE: dict[str, ModelActivationReport] = {}


def extract_best_positive_prompt(report: ModelActivationReport | None) -> str:
    if report is None:
        return ""
    combo = ", ".join(text.strip() for text in report.recommended_combo if text.strip())
    if combo:
        return combo
    positive = ", ".join(ps.phrase.strip() for ps in report.top_positive[:3] if ps.phrase.strip())
    if positive:
        return positive
    forensic = report.forensics
    if forensic is None:
        return ""
    return forensic.positive_template.strip() or ", ".join(tag for tag, _ in forensic.top_trained_tags[:6])


def compose_motion_preset_prompt(
    preset_cfg: dict[str, Any],
    report: ModelActivationReport | None = None,
    *,
    use_weight_prompt: bool = True,
) -> str:
    base = str(preset_cfg.get("prompt") or "").strip()
    if not use_weight_prompt or report is None:
        return base
    weight_best = extract_best_positive_prompt(report).strip()
    if not weight_best:
        return base
    if not base:
        return weight_best
    if weight_best.lower() in base.lower():
        return base
    if base.endswith((".", "!", "?")):
        return f"{base} {weight_best}"
    return f"{base}, {weight_best}"


@torch.inference_mode()
def _fast_encode_phrase(pipe: Any, text: str, device: torch.device) -> torch.Tensor:
    """
    Encode a short probe phrase -> (S_valid, C) float32 tensor on CPU, stripping trailing
    zero/pad tokens so activation scores measure real token signal rather than padding dilution.
    """
    adapter = adapt_pipeline(pipe)
    require_capability(adapter, "text_encoding")
    encoded = adapter.encode_probe_phrases([text], device=device)
    return encoded[text]


@torch.inference_mode()
def _fast_encode_phrases(pipe: Any, texts: list[str], device: torch.device) -> dict[str, torch.Tensor]:
    """
    Batched equivalent of `_fast_encode_phrase`: deduplicates `texts` in deterministic order
    and encodes them in batched passes across native Wan 2.2 UMT5-XXL, native Cosmos Image
    (Qwen3 + LLMAdapter via `encode_concept_batch`), and Diffusers pipelines.
    Returns `{phrase: (S_valid, C) float32 tensor on CPU}`.
    """
    unique_texts = list(dict.fromkeys(texts))
    if not unique_texts:
        return {}
    adapter = adapt_pipeline(pipe)
    caps = require_capability(adapter, "text_encoding")
    try:
        return adapter.encode_probe_phrases(unique_texts, device=device)
    except UnsupportedForensicsCapabilityError:
        if caps.is_hosted:
            raise
        return {text: _fast_encode_phrase(pipe, text, device) for text in unique_texts}

@torch.inference_mode()
def _score_embeddings_against_layers(
    phrase_vecs: dict[str, torch.Tensor],
    base_vec: torch.Tensor,
    layers: list[CrossAttnLayerInfo],
    probe_device: torch.device,
) -> tuple[dict[str, tuple[float, float, float]], dict[str, torch.Tensor]]:
    """
    Evaluate each phrase's mean-pooled delta embedding against sampled cross-attention
    layers (W_k for routing alignment, W_v for value-space steering energy + signature vector).
    """
    if not layers:
        return {k: (0.0, 0.0, 0.0) for k in phrase_vecs}, {}

    # Sample up to 10 evenly spaced layers across early/mid/late blocks (fast & representative)
    n_l = len(layers)
    if n_l <= 10:
        sel_idx = list(range(n_l))
    else:
        sel_idx = sorted({int(round(i * (n_l - 1) / 9.0)) for i in range(10)})
    sel_layers = [layers[i] for i in sel_idx]

    keys = list(phrase_vecs.keys())
    deltas = []
    for k in keys:
        v = phrase_vecs[k].mean(dim=0)
        d = v - base_vec
        if d.norm().item() < 1e-6:
            d = v
        deltas.append(d)
    D = torch.stack(deltas, dim=0)  # (N, C) on CPU float32
    d_norms = D.norm(dim=-1).clamp(min=1e-6)  # (N,)
    D_unit = D / d_norms.unsqueeze(-1)        # (N, C)

    n_p = len(keys)
    k_scores = torch.zeros((len(sel_layers), n_p), dtype=torch.float32)
    v_scores = torch.zeros((len(sel_layers), n_p), dtype=torch.float32)
    v_sigs: list[torch.Tensor] = []  # collect compact value signatures for orthogonal synergy

    for li, info in enumerate(sel_layers):
        wk = info.to_k.weight.detach()
        wv = info.to_v.weight.detach()
        dev = wk.device if wk.device.type == "cuda" else probe_device
        wk_f = wk.to(device=dev, dtype=torch.float32)
        wv_f = wv.to(device=dev, dtype=torch.float32)
        Du = D_unit.to(dev)
        Dr = D.to(dev)

        # Spectral calibration baseline: RMS norm of W_k / W_v per input dim
        wk_scale = (wk_f.norm() / math.sqrt(max(1, wk_f.shape[1]))).clamp(min=1e-6)
        wv_scale = (wv_f.norm() / math.sqrt(max(1, wv_f.shape[1]))).clamp(min=1e-6)

        # K-alignment: how well unit direction aligns with W_k's dominant singular subspace
        yk = Du @ wk_f.t()  # (N, out_k)
        k_scores[li] = (yk.norm(dim=-1) / wk_scale).cpu()

        # V-steering energy: blend of unit alignment + log-scaled magnitude leverage
        yv_u = Du @ wv_f.t()
        yv_r = Dr @ wv_f.t()
        v_align = yv_u.norm(dim=-1) / wv_scale
        v_mag = torch.log1p(yv_r.norm(dim=-1) / wv_scale)
        v_scores[li] = (0.65 * v_align + 0.35 * v_mag).cpu()

        # Save normalized mid/late semantic value projections for orthogonal combination selection
        if li >= len(sel_layers) // 3:
            # Project down to 64 deterministic dims via strided slicing/pooling for fast cosine math
            sig = yv_u.cpu()
            stride = max(1, sig.shape[1] // 64)
            v_sigs.append(sig[:, ::stride][:, :64])

        del wk_f, wv_f, Du, Dr, yk, yv_u, yv_r

    # Weight middle & upper semantic blocks slightly higher than block 0
    layer_w = torch.linspace(0.75, 1.25, len(sel_layers), dtype=torch.float32).unsqueeze(1)
    layer_w = layer_w / layer_w.sum()

    k_mean = (k_scores * layer_w).sum(dim=0)
    v_mean = (v_scores * layer_w).sum(dim=0)

    # Layer breadth: fraction of probed layers where phrase beats the layer median
    med_v = v_scores.median(dim=1, keepdim=True).values
    breadth = (v_scores >= med_v).float().mean(dim=0)

    sig_mat = torch.cat(v_sigs, dim=1) if v_sigs else torch.zeros((n_p, 1))
    sig_mat = sig_mat / sig_mat.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    stats = {
        keys[i]: (float(k_mean[i]), float(v_mean[i]), float(breadth[i]))
        for i in range(n_p)
    }
    sigs = {keys[i]: sig_mat[i] for i in range(n_p)}
    return stats, sigs


def _greedy_orthogonal_combo(
    ranked: list[PhraseScore],
    sigs: dict[str, torch.Tensor],
    max_items: int = 3,
) -> list[str]:
    """
    Pick up to `max_items` high-scoring phrases whose W_v steering vectors are mutually
    complementary (low cosine overlap -> maximizes distinct semantic/motion coverage).
    """
    if not ranked:
        return []
    chosen: list[PhraseScore] = [ranked[0]]
    chosen_vecs: list[torch.Tensor] = [sigs[ranked[0].phrase]] if ranked[0].phrase in sigs else []

    for _ in range(max_items - 1):
        best_cand: PhraseScore | None = None
        best_val = -1e9
        for cand in ranked:
            if any(c.phrase == cand.phrase for c in chosen):
                continue
            v = sigs.get(cand.phrase)
            if v is not None and chosen_vecs:
                max_cos = max(abs(float(torch.dot(v, cv))) for cv in chosen_vecs)
                novelty = max(0.15, 1.0 - max_cos)
            else:
                novelty = 1.0
            # Penalize duplicate categories lightly so combos mix motion + camera + quality
            cat_pen = 0.85 if any(c.category == cand.category for c in chosen) else 1.0
            val = cand.score * novelty * cat_pen
            if val > best_val:
                best_val = val
                best_cand = cand
        if best_cand is None:
            break
        chosen.append(best_cand)
        if best_cand.phrase in sigs:
            chosen_vecs.append(sigs[best_cand.phrase])
    return [c.phrase for c in chosen]


def _normalize_group(
    items: list[tuple[str, str]],
    stats: dict[str, tuple[float, float, float]],
) -> list[PhraseScore]:
    raw_vals = []
    for phrase, cat in items:
        k_a, v_e, br = stats.get(phrase, (0.0, 0.0, 0.0))
        raw = 0.45 * k_a + 0.45 * v_e + 0.10 * br
        raw_vals.append((phrase, cat, k_a, v_e, br, raw))
    if not raw_vals:
        return []
    lo = min(r[5] for r in raw_vals)
    hi = max(r[5] for r in raw_vals)
    span = max(hi - lo, 1e-6)
    out = []
    for phrase, cat, k_a, v_e, br, raw in raw_vals:
        # Map cleanly into 35..100 so even the baseline shows relative spread honestly
        norm_s = 35.0 + 65.0 * ((raw - lo) / span) if hi > 1e-5 else 0.0
        out.append(PhraseScore(phrase=phrase, category=cat, score=round(norm_s, 1), k_align=round(k_a, 3), v_energy=round(v_e, 3), breadth=round(br, 2)))
    out.sort(key=lambda p: p.score, reverse=True)
    return out


def probe_model_text_activations(
    pipe: Any,
    model_id: str = "",
    family: str = ModelFamily.CUSTOM,
    use_cache: bool = True,
    status_cb: Callable[[str], None] | None = None,
    device: str | torch.device | None = None,
) -> ModelActivationReport:
    """
    Inspect the loaded model's cross-attention weights + text encoder to discover:
      1) Which prompting style activates this checkpoint strongest
      2) Top positive boosters / motion cues & their optimal orthogonal combination
      3) Strongest negative suppression phrases + ready-to-use checkpoint negative prompt
    """
    cache_key = f"{model_id}|{family}"
    if use_cache and cache_key in _PROBE_CACHE:
        return _PROBE_CACHE[cache_key]

    adapter = adapt_pipeline(pipe)
    caps = adapter.capabilities()
    if caps.is_hosted:
        require_capability(adapter, "weight_inspection", feature="Prompt Activation Probe")

    is_video = bool(caps.is_video or normalize_model_family(family) in WAN_FAMILIES)
    presets = get_family_presets(family)

    # Check if text encoder is even present
    if not caps.supports_text_encoding:
        rep = ModelActivationReport(
            model_id=model_id,
            family=family,
            is_video=is_video,
            num_layers_probed=0,
            best_style="No text encoder loaded (conditioning is zeroed)",
            recommended_negative=presets["default_negative"],
            summary_text=(
                "⚠ No text encoder is loaded for this model, so prompts cannot be probed.\n"
                "Select or install a compatible text encoder (e.g. UMT5-XXL for Wan 2.2 or Qwen3 for Cosmos Image) and reload."
            ),
        )
        return rep

    if device is not None:
        req_dev = device.type if isinstance(device, torch.device) else str(device)
        resolved_dev = torch.device(resolve_device_name(req_dev))
    else:
        pipe_dev = adapter.get_device()
        if pipe_dev is not None:
            resolved_dev = pipe_dev
        else:
            resolved_dev = torch.device(resolve_device_name(None))
    device = resolved_dev
    pos_bank = POSITIVE_PROBES_VIDEO if is_video else POSITIVE_PROBES_IMAGE

    all_items = (
        [(p, lbl) for lbl, p in STYLE_PROBES]
        + list(pos_bank)
        + list(NEGATIVE_PROBES)
    )
    unique_phrases = list(dict.fromkeys(["", *(phrase for phrase, _cat in all_items)]))

    if status_cb:
        status_cb(f"Encoding text-activation probe bank ({len(unique_phrases)} phrases)…")

    encoded = _fast_encode_phrases(pipe, unique_phrases, device)
    base_ctx = encoded[""]
    base_vec = base_ctx.mean(dim=0)

    all_phrases: dict[str, torch.Tensor] = {}
    for phrase, _cat in all_items:
        if phrase not in all_phrases:
            all_phrases[phrase] = encoded[phrase]

    if status_cb:
        status_cb("Scoring cross-attention W_k / W_v alignment across DiT layers…")

    text_dim = int(base_vec.shape[-1])
    layers = discover_cross_attn_layers(pipe, text_dim=text_dim)
    stats, sigs = _score_embeddings_against_layers(all_phrases, base_vec, layers, device)

    style_scores = _normalize_group([(p, lbl) for lbl, p in STYLE_PROBES], stats)
    # Replace phrase text with readable style label for style_scores
    style_named = [
        PhraseScore(phrase=ps.category, category="style", score=ps.score, k_align=ps.k_align, v_energy=ps.v_energy, breadth=ps.breadth)
        for ps in style_scores
    ]
    pos_scores = _normalize_group(pos_bank, stats)
    neg_scores = _normalize_group(NEGATIVE_PROBES, stats)

    best_style = style_named[0].phrase if style_named else "Natural Prose"
    combo = _greedy_orthogonal_combo(pos_scores, sigs, max_items=3)

    # Compose a checkpoint-tuned negative prompt: family preset base + top 3 probed negative anchors
    top_neg_anchors = [n.phrase for n in neg_scores[:4]]
    rec_neg = presets["default_negative"]

    # Format human-readable report
    lines = [
        f"Model: {model_id or 'Active Model'}  ({family} · {'Video' if is_video else 'Image'})",
        f"Cross-Attention Layers Probed: {min(10, len(layers))} of {len(layers)}",
        f"Best Prompt Style: {best_style}  —  {presets['prompt_style']}",
        "",
        "── Prompt Style Receptivity (W_k routing + W_v steering) ──",
    ]
    for s in style_named:
        bar = "█" * int(round(s.score / 10.0))
        lines.append(f"  {s.score:5.1f}  {bar:<10}  {s.phrase:<18}  (K={s.k_align:.2f}, V={s.v_energy:.2f}, breadth={int(s.breadth*100)}%)")

    lines.append("")
    lines.append("── Top-Activating Positive / Motion Phrases ──")
    for p in pos_scores[:6]:
        lines.append(f"  {p.score:5.1f}  [{p.category:<9}]  {p.phrase}")

    lines.append("")
    lines.append("── Optimal Complementary Combination (Orthogonal in W_v Space) ──")
    lines.append("  " + "; ".join(combo))

    lines.append("")
    lines.append("── Strongest Negative Anchors (Highest Cross-Attn Leverage) ──")
    for n in neg_scores[:5]:
        lines.append(f"  {n.score:5.1f}  [{n.category:<11}]  {n.phrase}")
    lines.append("")
    lines.append("── Recommended Negative Prompt for This Model ──")
    lines.append(f"  {rec_neg}")

    if top_neg_anchors:
        lines.append("")
        lines.append("── Compact High-Leverage Negative (Top Probed Anchors) ──")
        lines.append("  " + ", ".join(top_neg_anchors))

    # Append checkpoint forensics (safetensors metadata, resolutions, CFG, CLIP Skip & SLG guidance)
    forensics: CheckpointForensics | None = None
    try:
        if status_cb:
            status_cb("Inspecting checkpoint metadata, resolutions, CFG & prompting guidance…")
        forensics = inspect_checkpoint(model_id or "active_model", profile_weights=False, pipe=pipe, family_hint=family)
        lines.append("")
        lines.append(forensics.format_report())
    except Exception:
        forensics = None

    report = ModelActivationReport(
        model_id=model_id,
        family=family,
        is_video=is_video,
        num_layers_probed=min(10, len(layers)),
        best_style=best_style,
        style_scores=style_named,
        top_positive=pos_scores,
        top_negative=neg_scores,
        recommended_combo=combo,
        recommended_negative=rec_neg,
        forensics=forensics,
        summary_text="\n".join(lines),
    )
    if use_cache and cache_key:
        _PROBE_CACHE[cache_key] = report
    return report
