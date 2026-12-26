"""
Weight-Driven Prompt Generator for Magic Mirror.

Extracts real cross-attention (W_k routing + W_v steering) activation scores from any
loaded local diffusion model across 10 structured prompt categories:
  1. Rendering Style (anime, photorealistic, painterly, 3D, film, etc.)
  2. Character Preset
  3. Look & Features
  4. Age
  5. Pose & Action
  6. Clothes & Wardrobe
  7. Environment
  8. Camera Angle
  9. Camera & Lens Quality
 10. Lighting

Zero faking: every option score, ranking, and orthogonal style preset is computed directly
from the active checkpoint's text encoder embeddings and cross-attention W_k / W_v matrices.
"""
from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from device_config import resolve_device_name
from domain_types import ModelFamily, normalize_model_family
from forensics_contract import adapt_pipeline, require_capability
from model_forensics import inspect_checkpoint
from prompt_probe import (
    _fast_encode_phrases,
    _normalize_group,
    _score_embeddings_against_layers,
    get_family_presets,
)
from xray import discover_cross_attn_layers


# ---------------------------------------------------------------------------
# Structured Category Definitions & Candidate Pools
# ---------------------------------------------------------------------------

CATEGORY_ORDER: tuple[tuple[str, str], ...] = (
    ("rendering_style", "Rendering Style"),
    ("character", "Character Preset"),
    ("look", "Look & Features"),
    ("age", "Age"),
    ("pose", "Pose & Action"),
    ("clothes", "Clothes & Wardrobe"),
    ("environment", "Environment"),
    ("camera_angle", "Camera Angle"),
    ("camera_quality", "Camera & Lens Quality"),
    ("lighting", "Lighting"),
)

CATEGORY_LABELS: dict[str, str] = dict(CATEGORY_ORDER)

# Each candidate entry is (phrase, sub_tag). Sub-tags allow style-preset filtering
# (e.g. "anime", "realistic", "painterly", "3d") without hardcoding model preferences.
PROMPT_CATEGORY_POOLS: dict[str, list[tuple[str, str]]] = {
    "rendering_style": [
        ("anime illustration, clean lineart, cel shading, vibrant colors", "anime"),
        ("high-detail modern anime key visual, crisp shading", "anime"),
        ("photorealistic raw photograph, authentic textures, natural colors", "realistic"),
        ("cinematic live-action film still, realistic skin and lighting", "realistic"),
        ("oil painting, expressive painterly brushwork, rich canvas pigment", "painterly"),
        ("digital concept art, painterly illustration, atmospheric detail", "painterly"),
        ("delicate watercolor painting, soft pigment washes, textured paper", "painterly"),
        ("ink and wash illustration, crisp linework, crosshatched shadows", "anime"),
        ("stylized 3D CGI render, subsurface scattering, volumetric shading", "3d"),
        ("hyper-detailed Unreal Engine 5 cinematic 3D render", "3d"),
        ("graphic novel comic book art, bold ink outlines, halftone shading", "anime"),
        ("vintage 1990s analog film photography, organic grain", "realistic"),
        ("charcoal and graphite fine art sketch, dramatic tonal contrast", "painterly"),
        ("retro cel-animated 1980s OVA anime aesthetic", "anime"),
    ],
    "character": [
        ("solo young woman", "character"),
        ("solo young man", "character"),
        ("weathered veteran explorer", "character"),
        ("armored fantasy knight", "character"),
        ("cyberpunk street hacker", "character"),
        ("arcane scholar mage", "character"),
        ("urban street skater", "character"),
        ("sci-fi starfighter pilot", "character"),
        ("noir city detective", "character"),
        ("woodland fantasy elf", "character"),
        ("graceful contemporary dancer", "character"),
        ("wandering samurai warrior", "character"),
    ],
    "look": [
        ("long flowing hair, expressive detailed eyes", "look"),
        ("short tousled hair, confident sharp gaze", "look"),
        ("natural freckles, warm genuine smile", "look"),
        ("windswept hair, serene contemplative expression", "look"),
        ("sharp jawline, intense focused eyes", "look"),
        ("braided hair, subtle editorial makeup", "look"),
        ("glowing vibrant irises, striking facial symmetry", "look"),
        ("playful confident smirk, expressive brows", "look"),
        ("weathered face with subtle battle scars", "look"),
        ("silver-streaked hair, wise calm expression", "look"),
    ],
    "age": [
        ("child", "age"),
        ("teenager", "age"),
        ("young adult in early 20s", "age"),
        ("adult in 30s", "age"),
        ("middle-aged adult in 40s", "age"),
        ("elderly with silver hair", "age"),
        ("timeless ageless appearance", "age"),
    ],
    "pose": [
        ("standing confidently, natural weight shift", "pose"),
        ("dynamic mid-action leap, energetic motion", "pose"),
        ("looking back over shoulder toward viewer", "pose"),
        ("seated in a relaxed candid posture", "pose"),
        ("walking forward naturally toward camera", "pose"),
        ("classic contrapposto stance, poised posture", "pose"),
        ("casual stance with hands in pockets", "pose"),
        ("mid-turn motion with flowing hair and fabric", "pose"),
        ("thoughtful three-quarter side profile", "pose"),
        ("arms crossed, assertive grounded stance", "pose"),
        ("leaning casually against a railing", "pose"),
    ],
    "clothes": [
        ("tactical urban streetwear jacket, layered straps", "clothes"),
        ("tailored wool trench coat, minimalist scarf", "clothes"),
        ("engraved medieval steel plate armor, weathered cape", "clothes"),
        ("flowing embroidered silk evening gown", "clothes"),
        ("vintage washed denim jacket, casual tee", "clothes"),
        ("crisp pleated school uniform, blazer and tie", "clothes"),
        ("cyberpunk techwear cloak, matte utility pockets", "clothes"),
        ("cozy oversized knit sweater, relaxed trousers", "clothes"),
        ("weathered black leather moto jacket", "clothes"),
        ("traditional patterned silk kimono, obi sash", "clothes"),
        ("rugged field explorer gear, canvas satchel", "clothes"),
        ("structured high-fashion minimalist blazer", "clothes"),
    ],
    "environment": [
        ("rain-slicked neon cyberpunk city street at night", "environment"),
        ("misty evergreen pine forest with mossy trails", "environment"),
        ("sunlit rocky coastal cliffs overlooking crashing waves", "environment"),
        ("cozy cluttered antique library with tall bookshelves", "environment"),
        ("ancient overgrown stone temple ruins", "environment"),
        ("clean minimalist photography studio backdrop", "environment"),
        ("futuristic orbital spacecraft observation deck", "environment"),
        ("sweeping golden desert sand dunes", "environment"),
        ("bustling Tokyo lantern alley at dusk", "environment"),
        ("high alpine snowy mountain ridge", "environment"),
        ("lush glass-domed botanical conservatory", "environment"),
        ("rainy cobblestone European plaza", "environment"),
    ],
    "camera_angle": [
        ("close-up portrait framing", "camera_angle"),
        ("medium waist-up shot", "camera_angle"),
        ("full-body wide shot", "camera_angle"),
        ("low-angle heroic perspective", "camera_angle"),
        ("high-angle overhead view", "camera_angle"),
        ("dynamic Dutch tilt angle", "camera_angle"),
        ("over-the-shoulder cinematic framing", "camera_angle"),
        ("sweeping wide establishing shot", "camera_angle"),
        ("intimate macro detail shot", "camera_angle"),
        ("candid three-quarter view", "camera_angle"),
    ],
    "camera_quality": [
        ("35mm prime lens, crisp natural optics", "camera_quality"),
        ("85mm f/1.4 portrait lens, creamy background bokeh", "camera_quality"),
        ("shallow depth of field, sharp subject separation", "camera_quality"),
        ("anamorphic widescreen lens, subtle optical flare", "camera_quality"),
        ("razor-sharp focus, intricate micro-detail", "camera_quality"),
        ("subtle authentic 35mm film grain, organic halation", "camera_quality"),
        ("Kodak Portra 400 color palette, soft highlight rolloff", "camera_quality"),
        ("clean high-contrast editorial studio clarity", "camera_quality"),
        ("200mm telephoto lens compression, dreamy background", "camera_quality"),
    ],
    "lighting": [
        ("golden hour warm rim lighting, long soft shadows", "lighting"),
        ("moody chiaroscuro lighting, deep dramatic contrast", "lighting"),
        ("vibrant neon magenta and cyan bounce lighting", "lighting"),
        ("soft overcast natural diffused daylight", "lighting"),
        ("dramatic volumetric god rays cutting through mist", "lighting"),
        ("classic studio Rembrandt key light, soft fill", "lighting"),
        ("warm intimate candlelit tungsten glow", "lighting"),
        ("ethereal cool bioluminescent rim light", "lighting"),
        ("cool blue hour twilight atmosphere", "lighting"),
        ("crisp sunlit dappled shadows through foliage", "lighting"),
    ],
}

# Negative prompt additions matched to rendering style families
STYLE_NEGATIVE_HINTS: dict[str, str] = {
    "anime": "3d render, photorealistic, photo, plastic skin, messy lines",
    "realistic": "anime, cartoon, illustration, painting, cgi, 3d render, plastic skin",
    "painterly": "photo, raw photograph, 3d render, flat digital vector, sterile",
    "3d": "flat 2d sketch, messy doodle, low-poly artifacts, grainy noise",
}


# ---------------------------------------------------------------------------
# Dataclasses & Cache
# ---------------------------------------------------------------------------

@dataclass
class WeightedOption:
    phrase: str
    category: str
    sub_tag: str
    score: float       # 0..100 normalized within its category
    k_align: float
    v_energy: float
    breadth: float
    from_metadata: bool = False


@dataclass
class WeightStylePreset:
    key: str
    label: str
    style_tag: str
    selections: dict[str, str]
    mean_score: float


@dataclass
class WeightPromptBank:
    model_id: str
    family: str
    num_layers_probed: int
    total_layers: int
    preferred_format: str  # "tags" | "prose"
    categories: dict[str, list[WeightedOption]] = field(default_factory=dict)
    style_presets: list[WeightStylePreset] = field(default_factory=list)
    trained_tags: list[str] = field(default_factory=list)
    # Compact normalized W_v signature vectors keyed by phrase (for live orthogonal randomization)
    v_sigs: dict[str, list[float]] = field(default_factory=dict)

    def top_option(self, category: str) -> WeightedOption | None:
        opts = self.categories.get(category) or []
        return opts[0] if opts else None


_BANK_CACHE: dict[str, WeightPromptBank] = {}


def clear_prompt_bank_cache() -> None:
    _BANK_CACHE.clear()


# ---------------------------------------------------------------------------
# Orthogonal Synergy & Preset Builders
# ---------------------------------------------------------------------------

def _cosine_list(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=True))


def _pick_orthogonal_best(
    options: list[WeightedOption],
    chosen_sigs: list[list[float]],
    v_sigs: dict[str, list[float]],
    *,
    top_pool: int | None = None,
    rng: random.Random | None = None,
) -> WeightedOption | None:
    """Pick the highest-scoring option that is complementary (low cosine overlap) in W_v space."""
    if not options:
        return None
    pool = options[:top_pool] if top_pool is not None else options
    scored: list[tuple[float, WeightedOption]] = []
    for opt in pool:
        sig = v_sigs.get(opt.phrase)
        if sig and chosen_sigs:
            max_cos = max(abs(_cosine_list(sig, cs)) for cs in chosen_sigs)
            novelty = max(0.20, 1.0 - max_cos)
        else:
            novelty = 1.0
        val = opt.score * novelty
        if rng is not None:
            # Mild jitter among top-weighted options so randomize explores genuine weight peaks
            val *= rng.uniform(0.82, 1.18)
        scored.append((val, opt))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[0][1]


def _build_style_preset(
    key: str,
    label: str,
    style_tag: str,
    categories: dict[str, list[WeightedOption]],
    v_sigs: dict[str, list[float]],
) -> WeightStylePreset:
    selections: dict[str, str] = {}
    chosen_sigs: list[list[float]] = []
    picked_scores: list[float] = []

    # 1) Rendering style: pick the strongest weight-activated style matching `style_tag` (or overall top for "auto")
    style_opts = categories.get("rendering_style") or []
    if style_tag != "auto":
        filtered = [o for o in style_opts if o.sub_tag == style_tag]
        style_choice = filtered[0] if filtered else (style_opts[0] if style_opts else None)
    else:
        style_choice = style_opts[0] if style_opts else None

    if style_choice is not None:
        selections["rendering_style"] = style_choice.phrase
        picked_scores.append(style_choice.score)
        sig = v_sigs.get(style_choice.phrase)
        if sig:
            chosen_sigs.append(sig)

    # 2) Greedily select orthogonal top-scoring options across the remaining categories
    for cat_key, _cat_label in CATEGORY_ORDER:
        if cat_key == "rendering_style":
            continue
        opts = categories.get(cat_key) or []
        choice = _pick_orthogonal_best(opts, chosen_sigs, v_sigs)
        if choice is not None:
            selections[cat_key] = choice.phrase
            picked_scores.append(choice.score)
            sig = v_sigs.get(choice.phrase)
            if sig:
                chosen_sigs.append(sig)

    mean_score = round(sum(picked_scores) / max(1, len(picked_scores)), 1)
    return WeightStylePreset(
        key=key,
        label=label,
        style_tag=style_tag,
        selections=selections,
        mean_score=mean_score,
    )


def roll_weighted_combination(
    bank: WeightPromptBank,
    locked_selections: dict[str, str] | None = None,
    *,
    top_k: int = 5,
    seed: int | None = None,
) -> dict[str, str]:
    """
    Generate a fresh prompt combination drawn from each category's top-K weight-ranked
    options, maximizing W_v orthogonality while preserving any user-locked categories.
    """
    rng = random.Random(seed)
    locked = dict(locked_selections or {})
    selections: dict[str, str] = {}
    chosen_sigs: list[list[float]] = []

    # Seed orthogonality vectors with locked choices first
    for cat_key, phrase in locked.items():
        if phrase:
            selections[cat_key] = phrase
            sig = bank.v_sigs.get(phrase)
            if sig:
                chosen_sigs.append(sig)

    for cat_key, _cat_label in CATEGORY_ORDER:
        if cat_key in selections:
            continue
        opts = bank.categories.get(cat_key) or []
        choice = _pick_orthogonal_best(opts, chosen_sigs, bank.v_sigs, top_pool=max(1, top_k), rng=rng)
        if choice is not None:
            selections[cat_key] = choice.phrase
            sig = bank.v_sigs.get(choice.phrase)
            if sig:
                chosen_sigs.append(sig)

    return selections


# ---------------------------------------------------------------------------
# Prompt Composition (Tags vs. Natural Prose + Style-Aware Negative)
# ---------------------------------------------------------------------------

def _detect_style_tag(style_phrase: str, bank: WeightPromptBank | None) -> str:
    if bank is not None:
        for opt in bank.categories.get("rendering_style") or []:
            if opt.phrase == style_phrase:
                return opt.sub_tag
    low = style_phrase.lower()
    if any(k in low for k in ("anime", "cel", "comic", "lineart", "ink")):
        return "anime"
    if any(k in low for k in ("photo", "film", "realistic", "live-action")):
        return "realistic"
    if any(k in low for k in ("paint", "oil", "watercolor", "charcoal", "concept art")):
        return "painterly"
    if any(k in low for k in ("3d", "cgi", "unreal")):
        return "3d"
    return "auto"


def compose_prompt(
    selections: dict[str, str],
    bank: WeightPromptBank | None = None,
    *,
    format_mode: str = "auto",
    family: str = ModelFamily.CUSTOM,
) -> tuple[str, str]:
    """
    Assemble `(positive_prompt, negative_prompt)` from category selections.

    `format_mode`:
      - `"auto"`: uses `bank.preferred_format` (or `"tags"` for SD15/SDXL/Cosmos, `"prose"` for DiT/Wan/Krea2)
      - `"tags"`: compact comma-separated prompt
      - `"prose"`: natural descriptive sentence flow
    """
    eff_family = bank.family if bank is not None else family
    norm_fam = normalize_model_family(eff_family, default=ModelFamily.CUSTOM)
    if format_mode == "auto":
        if bank is not None:
            fmt = bank.preferred_format
        elif norm_fam in (ModelFamily.WAN, ModelFamily.KREA2, ModelFamily.FLUX, ModelFamily.PIXART, ModelFamily.SANA):
            fmt = "prose"
        else:
            fmt = "tags"
    else:
        fmt = format_mode

    clean = {k: str(v or "").strip() for k, v in selections.items() if str(v or "").strip()}
    if not clean:
        neg = get_family_presets(eff_family)["default_negative"]
        return "", neg

    if fmt == "prose":
        # Natural descriptive sentence grouping: Style + Subject/Age/Look + Pose/Clothes + Environment + Camera/Lighting
        clauses: list[str] = []
        style = clean.get("rendering_style", "")
        char_parts = [clean.get("age", ""), clean.get("character", "")]
        subject = " ".join(p for p in char_parts if p).strip()
        look = clean.get("look", "")
        pose = clean.get("pose", "")
        clothes = clean.get("clothes", "")
        env = clean.get("environment", "")
        angle = clean.get("camera_angle", "")
        qual = clean.get("camera_quality", "")
        light = clean.get("lighting", "")

        lead_parts = [p for p in (style, angle) if p]
        if subject:
            subj_str = f"of a {subject}"
            if look:
                subj_str += f" with {look}"
            lead_parts.append(subj_str)
        elif look:
            lead_parts.append(f"featuring {look}")
        if lead_parts:
            clauses.append(", ".join(lead_parts))

        action_parts: list[str] = []
        if pose:
            action_parts.append(pose)
        if clothes:
            action_parts.append(f"wearing {clothes}")
        if env:
            action_parts.append(f"in a {env}")
        if action_parts:
            clauses.append(", ".join(action_parts))

        tech_parts = [p for p in (light, qual) if p]
        if tech_parts:
            clauses.append(", ".join(tech_parts))

        positive = ". ".join(c[0].upper() + c[1:] if c else c for c in clauses) + "."
    else:
        ordered_keys = (
            "rendering_style",
            "character",
            "age",
            "look",
            "pose",
            "clothes",
            "environment",
            "camera_angle",
            "lighting",
            "camera_quality",
        )
        positive = ", ".join(clean[k] for k in ordered_keys if k in clean)

    # Build style-matched negative prompt
    base_neg = str(get_family_presets(eff_family)["default_negative"] or "").strip()
    style_tag = _detect_style_tag(clean.get("rendering_style", ""), bank)
    style_hint = STYLE_NEGATIVE_HINTS.get(style_tag, "")
    if style_hint:
        base_low = base_neg.lower()
        extra_terms = [t.strip() for t in style_hint.split(",") if t.strip() and t.strip().lower() not in base_low]
        negative = f"{', '.join(extra_terms)}, {base_neg}" if extra_terms else base_neg
    else:
        negative = base_neg

    return positive, negative


# ---------------------------------------------------------------------------
# Live Cross-Attention Weight Extraction
# ---------------------------------------------------------------------------

def extract_weight_prompt_bank(
    pipe: Any,
    model_id: str = "",
    family: str = ModelFamily.CUSTOM,
    *,
    use_cache: bool = True,
    status_cb: Callable[[str], None] | None = None,
    device: str | torch.device | None = None,
) -> WeightPromptBank:
    """
    Probe the active loaded model's cross-attention weights (W_k & W_v) across all 10
    prompt-generator categories and return a weight-ranked `WeightPromptBank`.
    """
    cache_key = f"{model_id}|{family}"
    if use_cache and cache_key in _BANK_CACHE:
        return _BANK_CACHE[cache_key]

    adapter = adapt_pipeline(pipe)
    caps = adapter.capabilities()
    if caps.is_hosted:
        require_capability(adapter, "weight_inspection", feature="Weight Prompt Generator")
    if not caps.supports_text_encoding:
        raise RuntimeError(
            "No text encoder is loaded for this model, so prompt weights cannot be probed. "
            "Load a local diffusion model with a text encoder first."
        )

    if device is not None:
        req_dev = device.type if isinstance(device, torch.device) else str(device)
        resolved_dev = torch.device(resolve_device_name(req_dev))
    else:
        pipe_dev = adapter.get_device()
        resolved_dev = pipe_dev if pipe_dev is not None else torch.device(resolve_device_name(None))

    # Optional: pull top trained tags from .safetensors metadata if this is a local checkpoint file
    trained_tags: list[str] = []
    if model_id:
        p = Path(model_id)
        if p.is_file() and p.suffix.lower() == ".safetensors":
            try:
                forensics = inspect_checkpoint(str(p), profile_weights=False)
                trained_tags = [str(tag) for tag, _cnt in (forensics.top_trained_tags or [])[:12]]
            except Exception:
                trained_tags = []

    # Gather all unique phrases across all 10 categories + style-format probes
    format_tag_probe = "1girl, solo, masterpiece, best quality, detailed face, sunlit outdoors"
    format_prose_probe = "A realistic photograph of a person standing in natural daylight with clear facial detail."

    unique_phrases: list[str] = ["", format_tag_probe, format_prose_probe]
    seen: set[str] = set(unique_phrases)
    for cat_key, _cat_label in CATEGORY_ORDER:
        for phrase, _sub in PROMPT_CATEGORY_POOLS[cat_key]:
            if phrase not in seen:
                seen.add(phrase)
                unique_phrases.append(phrase)

    if status_cb:
        status_cb(f"Encoding {len(unique_phrases)} prompt candidates through model text encoder…")

    encoded = _fast_encode_phrases(pipe, unique_phrases, resolved_dev)
    base_vec = encoded[""].mean(dim=0)
    phrase_vecs = {k: encoded[k] for k in unique_phrases if k != ""}

    if status_cb:
        status_cb("Scoring cross-attention W_k / W_v weights across all 10 prompt categories…")

    text_dim = int(base_vec.shape[-1])
    layers = discover_cross_attn_layers(pipe, text_dim=text_dim)
    if not layers:
        raise RuntimeError(
            "No text cross-attention layers (W_k / W_v) were found in this model — "
            "cannot extract weight-driven prompt presets."
        )

    stats, sig_tensors = _score_embeddings_against_layers(phrase_vecs, base_vec, layers, resolved_dev)
    v_sigs: dict[str, list[float]] = {
        k: [float(x) for x in t.tolist()] for k, t in sig_tensors.items()
    }

    # Determine preferred prompt format (tags vs prose) directly from W_k/W_v response
    fmt_scores = _normalize_group([(format_tag_probe, "tags"), (format_prose_probe, "prose")], stats)
    preferred_format = fmt_scores[0].category if fmt_scores else "tags"

    # Normalize & rank every category independently into 0..100
    categories: dict[str, list[WeightedOption]] = {}
    for cat_key, _cat_label in CATEGORY_ORDER:
        pool = PROMPT_CATEGORY_POOLS[cat_key]
        ranked = _normalize_group(pool, stats)
        categories[cat_key] = [
            WeightedOption(
                phrase=ps.phrase,
                category=cat_key,
                sub_tag=ps.category,
                score=ps.score,
                k_align=ps.k_align,
                v_energy=ps.v_energy,
                breadth=ps.breadth,
            )
            for ps in ranked
        ]

    # Build weight-driven multi-category style presets
    style_presets = [
        _build_style_preset("auto_synergy", "✨ Best Weight Synergy", "auto", categories, v_sigs),
        _build_style_preset("anime", "🎨 Anime / Illustration", "anime", categories, v_sigs),
        _build_style_preset("realistic", "📷 Photorealistic", "realistic", categories, v_sigs),
        _build_style_preset("painterly", "🖌 Painterly / Concept", "painterly", categories, v_sigs),
        _build_style_preset("cinematic_3d", "🎬 Cinematic 3D", "3d", categories, v_sigs),
    ]

    bank = WeightPromptBank(
        model_id=model_id,
        family=family,
        num_layers_probed=min(10, len(layers)),
        total_layers=len(layers),
        preferred_format=preferred_format,
        categories=categories,
        style_presets=style_presets,
        trained_tags=trained_tags,
        v_sigs=v_sigs,
    )
    _BANK_CACHE[cache_key] = bank
    return bank
