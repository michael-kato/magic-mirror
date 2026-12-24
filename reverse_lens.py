from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from xray import discover_cross_attn_layers, encode_text_embeddings

# Broad, balanced visual concept atlas (objects, colors, materials, lighting, moods,
# styles, environments, camera/composition, and common unwanted artifacts) encoded through
# the model's own text encoder so weight axes map cleanly into the exact output space of W_K/W_V.
VISUAL_CONCEPT_ATLAS: list[str] = [
    # Colors & palettes
    "red", "crimson", "orange", "amber", "yellow", "gold", "green", "emerald", "lime",
    "teal", "cyan", "blue", "cobalt", "indigo", "purple", "violet", "magenta", "pink",
    "white", "ivory", "silver", "gray", "charcoal", "black", "brown", "ochre", "sepia",
    "pastel", "neon", "monochrome", "iridescent", "rainbow", "saturated", "desaturated",
    # Lighting & atmosphere
    "sunlight", "moonlight", "starlight", "candlelight", "firelight", "bioluminescence",
    "fluorescent", "backlit", "silhouette", "chiaroscuro", "volumetric", "godrays", "glow",
    "shadow", "darkness", "overexposed", "fog", "mist", "haze", "smoke", "steam", "dust",
    "rain", "storm", "lightning", "snow", "frost", "aurora", "sunset", "sunrise", "night",
    "twilight", "daylight", "overcast", "underwater", "bokeh", "lens flare", "bloom",
    # Materials & textures
    "glass", "crystal", "ice", "water", "liquid", "mercury", "chrome", "steel", "brass",
    "copper", "rust", "stone", "marble", "granite", "concrete", "brick", "clay", "ceramic",
    "porcelain", "wood", "bark", "moss", "paper", "parchment", "fabric", "silk", "velvet",
    "wool", "leather", "fur", "feathers", "scales", "skin", "bone", "plastic",
    "rubber", "wax", "sand", "mud", "ash", "lava", "magma", "plasma", "lace", "wireframe",
    # Nature & organisms
    "forest", "jungle", "tree", "leaf", "flower", "petal", "rose", "lotus", "mushroom",
    "fungi", "coral", "seaweed", "vine", "cactus", "grass", "meadow", "mountain", "volcano",
    "canyon", "cliff", "cave", "glacier", "desert", "dune", "ocean", "wave", "river",
    "waterfall", "lake", "island", "cloud", "sky", "galaxy", "nebula", "planet", "moon",
    "sun", "fire", "flame", "ember", "explosion",
    "human", "face", "portrait", "eyes", "hands", "crowd", "child", "woman", "man", "skull",
    "skeleton", "cat", "dog", "wolf", "fox", "lion", "tiger", "bear", "deer", "horse",
    "bird", "owl", "eagle", "crow", "flamingo", "fish", "whale", "shark", "octopus",
    "jellyfish", "butterfly", "moth", "beetle", "spider", "snake", "dragon", "angel",
    "monster", "robot", "cyborg", "statue",
    # Architecture, spaces & objects
    "city", "skyline", "street", "alley", "village", "castle", "cathedral", "temple",
    "church", "mosque", "ruins", "pyramid", "tower", "bridge", "lighthouse", "house",
    "cabin", "room", "interior", "hallway", "library", "laboratory", "factory", "stage",
    "corridor", "window", "door", "archway", "stairs", "column", "dome", "garden",
    "car", "train", "ship", "boat", "airplane", "spaceship", "bicycle", "clockwork",
    "gear", "machine", "computer", "screen", "lamp", "lantern", "mirror", "crown",
    "sword", "armor", "book", "scroll", "bottle", "cup", "chair", "table", "bed",
    "umbrella", "hat", "glasses", "mask", "jewelry", "gemstone", "origami", "balloon",
    "food", "fruit", "bread", "coffee", "flower vase", "musical instrument",
    # Art styles & mediums
    "photograph", "candid", "35mm film", "polaroid", "macro", "wide angle", "fisheye",
    "aerial", "isometric", "close up", "long exposure", "cinematic", "documentary",
    "oil painting", "watercolor", "gouache", "acrylic", "pastel drawing", "charcoal sketch",
    "pencil drawing", "ink wash", "line art", "woodcut", "engraving", "etching", "mosaic",
    "stained glass", "fresco", "graffiti", "collage", "origami art", "claymation",
    "3d render", "cgi", "low poly", "voxel", "pixel art", "vector", "minimalist",
    "abstract", "geometric", "fractal", "surreal", "psychedelic", "baroque", "gothic",
    "art nouveau", "art deco", "cyberpunk", "steampunk", "vaporwave", "noir", "anime",
    "manga", "comic book", "cartoon", "chibi", "illustration", "concept art", "fantasy",
    "sci-fi", "horror", "vintage", "retro", "futuristic", "brutalist", "impressionist",
    "expressionist", "cubist", "photorealistic", "hyperrealistic", "sculptural",
    # Quality, framing & common unwanted artifacts (prime negative-sculpting targets!)
    "text", "watermark", "logo", "signature", "caption", "border", "frame", "grid",
    "collage grid", "blurry", "out of focus", "noisy", "grainy", "pixelated", "jpeg artifact",
    "distorted", "deformed", "ugly", "cluttered", "chaotic", "flat", "cartoonish",
    "plastic skin", "oversaturated", "washed out", "vignette", "lens distortion",
    "symmetry", "centered", "diagonal", "spiral", "pattern", "stripes", "polka dots",
    "checkerboard", "glossy", "matte", "metallic", "translucent", "transparent", "rough",
    "smooth", "wet", "dry", "cracked", "melted", "frozen", "floating", "flying",
]


@dataclass
class AxisDecoding:
    axis_idx: int
    singular_value: float
    energy_fraction: float
    pos_words: list[tuple[str, float]]  # (word, cosine_sim)
    neg_words: list[tuple[str, float]]
    vector: np.ndarray  # unit vector in text_dim space [D] — can be carved directly into Negative LoRA!


@dataclass
class HeadDictionaryEntry:
    layer_idx: int
    layer_name: str
    head_idx: int
    total_energy: float
    axes: list[AxisDecoding]

    def summary_label(self) -> str:
        if not self.axes:
            return "(empty)"
        top_pos = ", ".join(w for w, _ in self.axes[0].pos_words[:4])
        top_neg = ", ".join(w for w, _ in self.axes[0].neg_words[:3])
        return f"+[{top_pos}]  ↔  -[{top_neg}]"


@dataclass
class ModelDictionaryResult:
    mode: str  # "concept_atlas" | "raw_vocab"
    vocab_size: int
    text_dim: int
    layer_names: list[str]
    layer_heads: list[int]
    entries: list[HeadDictionaryEntry]  # one per (layer_idx, head_idx)
    entry_map: dict[tuple[int, int], HeadDictionaryEntry]


_CLEAN_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z\-']{2,20}$")


def _extract_raw_vocab_embeddings(pipe: Any, target_dim: int) -> tuple[list[str], torch.Tensor] | None:
    """
    Pull the text encoder's native input token embedding table (e.g. 49k CLIP or 151k Qwen tokens)
    when its dimensionality matches `target_dim`.
    """
    te = getattr(pipe, "text_encoder", None)
    tok = getattr(pipe, "tokenizer", None)

    # Also check ComfyUI facade clip
    if te is None and hasattr(pipe, "clip") and pipe.clip is not None:
        csm = getattr(pipe.clip, "cond_stage_model", None)
        if csm is not None:
            for sub in csm.modules():
                if hasattr(sub, "get_input_embeddings"):
                    te = sub
                    break

    if te is None or tok is None or not hasattr(te, "get_input_embeddings"):
        return None

    emb_layer = te.get_input_embeddings()
    if emb_layer is None or not hasattr(emb_layer, "weight"):
        return None

    W_emb = emb_layer.weight.detach().float().cpu()  # [V, D]
    if W_emb.ndim != 2 or W_emb.shape[1] != target_dim:
        return None

    try:
        vocab = tok.get_vocab()  # token_str -> id
    except Exception:
        return None

    seen_lower: set[str] = set()
    words: list[str] = []
    indices: list[int] = []
    for raw_tok, tid in vocab.items():
        if tid < 0 or tid >= W_emb.shape[0]:
            continue
        s = str(raw_tok)
        # Prefer whole-word tokens (CLIP end-of-word </w> or SentencePiece/Qwen leading ▁/Ġ)
        is_whole = s.endswith("</w>") or s.startswith("▁") or s.startswith("Ġ")
        clean = s.replace("</w>", "").replace("▁", "").replace("Ġ", "").strip()
        if not is_whole or not _CLEAN_WORD_RE.match(clean):
            continue
        low = clean.lower()
        if low in seen_lower:
            continue
        seen_lower.add(low)
        words.append(low)
        indices.append(int(tid))

    if len(words) < 64:
        return None

    mat = W_emb[torch.tensor(indices, dtype=torch.long)]  # [N, D]
    mat = mat - mat.mean(dim=0, keepdim=True)
    mat = mat / mat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return words, mat


@torch.inference_mode()
def _build_concept_atlas_embeddings(
    pipe: Any,
    device: str = "cuda",
    extra_words: list[str] | None = None,
) -> tuple[list[str], torch.Tensor]:
    """
    Encode the curated Visual Concept Atlas (+ optional user words) through the model's own
    text encoder so the resulting embeddings live in the exact output space read by W_K and W_V.
    """
    words = list(dict.fromkeys([w.strip() for w in (VISUAL_CONCEPT_ATLAS + (extra_words or [])) if w.strip()]))

    # Fast batched path when pipe has standard tokenizer + text_encoder (SD 1.5 / CLIP)
    tok = getattr(pipe, "tokenizer", None)
    te = getattr(pipe, "text_encoder", None)
    te2 = getattr(pipe, "text_encoder_2", None)

    vecs: list[torch.Tensor] = []
    used_fast = False

    if tok is not None and te is not None and te2 is None and hasattr(te, "device"):
        try:
            te_dev = next(te.parameters()).device
            batch_sz = 64
            all_pooled: list[torch.Tensor] = []
            special_ids = set(getattr(tok, "all_special_ids", []) or [])
            for start in range(0, len(words), batch_sz):
                chunk = words[start : start + batch_sz]
                enc = tok(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=min(getattr(tok, "model_max_length", 77), 32),
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(te_dev)
                out = te(input_ids=input_ids)
                hidden = out[0].float()  # [B, L, D]
                ids_cpu = enc["input_ids"]
                for bi in range(hidden.shape[0]):
                    valid = [j for j, tid in enumerate(ids_cpu[bi].tolist()) if tid not in special_ids]
                    if not valid:
                        valid = [min(1, hidden.shape[1] - 1)]
                    all_pooled.append(hidden[bi, valid, :].mean(dim=0).cpu())
            vecs = all_pooled
            used_fast = True
        except Exception:
            used_fast = False

    if not used_fast and hasattr(pipe, "encode_concept_batch") and not getattr(pipe, "is_video_model", False):
        try:
            mat_b, _ = pipe.encode_concept_batch(words)
            if isinstance(mat_b, torch.Tensor) and mat_b.ndim == 2 and mat_b.shape[0] == len(words):
                mat = mat_b.detach().float().cpu()
                mat = mat - mat.mean(dim=0, keepdim=True)
                mat = mat / mat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                return words, mat
        except Exception:
            used_fast = False

    if not used_fast:
        # Universal fallback using pipe.encode_prompt (works for SDXL, Wan, Cosmos, Krea2, PixArt, Sana, FLUX!).
        # Pick 64 diverse core concepts spanning all 7 visual categories so slow CPU T5 encoders
        # finish quickly instead of stalling for minutes.
        if len(words) > 64:
            step = max(1, len(words) // 64)
            words = words[::step][:64]
        for w in words:
            emb, _, mask = encode_text_embeddings(pipe, w, device=device)
            valid = [i for i, ok in enumerate(mask) if ok]
            if not valid:
                valid = [min(1, emb.shape[1] - 1)]
            vecs.append(emb[0, valid, :].float().mean(dim=0).cpu())

    mat = torch.stack(vecs, dim=0)  # [N, D]
    mat = mat - mat.mean(dim=0, keepdim=True)
    mat = mat / mat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return words, mat


class ReverseLensCache:
    """Caches encoded vocabulary / concept atlas matrices per loaded model so reverse scans are instant."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], tuple[list[str], torch.Tensor]] = {}

    def clear(self) -> None:
        self._cache.clear()

    def get_matrix(
        self,
        pipe: Any,
        model_key: str,
        mode: str,
        target_dim: int,
        device: str = "cuda",
    ) -> tuple[str, list[str], torch.Tensor]:
        ck = (model_key, mode)
        if ck in self._cache:
            words, mat = self._cache[ck]
            if mat.shape[1] == target_dim:
                return mode, words, mat

        if mode == "raw_vocab":
            raw = _extract_raw_vocab_embeddings(pipe, target_dim)
            if raw is not None:
                self._cache[ck] = raw
                return "raw_vocab", raw[0], raw[1]
            # Fallback to concept_atlas if raw token table dims don't match cross-attn input
            mode = "concept_atlas"

        words, mat = _build_concept_atlas_embeddings(pipe, device=device)
        if mat.shape[1] != target_dim:
            raise ValueError(
                f"Text embedding dim ({mat.shape[1]}) does not match cross-attention input dim ({target_dim})."
            )
        self._cache[(model_key, mode)] = (words, mat)
        return mode, words, mat


_LENS_CACHE = ReverseLensCache()


@torch.inference_mode()
def decode_model_dictionary(
    pipe: Any,
    model_key: str,
    mode: str = "concept_atlas",
    top_axes: int = 3,
    top_words: int = 6,
    device: str = "cuda",
) -> ModelDictionaryResult:
    """
    Reverse-map the model's internal attention heads & weights back into vocabulary words
    (what each head knows, in the model's own language — no prompt required!).
    """
    layers = discover_cross_attn_layers(pipe)
    if not layers:
        raise ValueError(f"No cross-attention layers discovered in {pipe.__class__.__name__}.")

    target_dim = layers[0].in_features
    actual_mode, words, vocab_mat = _LENS_CACHE.get_matrix(
        pipe, model_key=model_key, mode=mode, target_dim=target_dim, device=device
    )
    vocab_mat_t = vocab_mat.T.contiguous()  # [D, V]

    entries: list[HeadDictionaryEntry] = []
    entry_map: dict[tuple[int, int], HeadDictionaryEntry] = {}

    for layer in layers:
        if layer.in_features != target_dim:
            continue
        Wk = layer.to_k.weight.detach().float().cpu()  # [H*d_h, D]
        Wv = layer.to_v.weight.detach().float().cpu()  # [H*d_h, D]

        for hi in range(layer.num_heads):
            r0 = hi * layer.head_dim
            r1 = (hi + 1) * layer.head_dim
            # Stack K and V weight rows for this head -> [2*d_h, D]
            M = torch.cat([Wk[r0:r1, :], Wv[r0:r1, :]], dim=0)
            # SVD: right singular vectors Vh[:k] live directly in text-embedding space R^D!
            _, S, Vh = torch.linalg.svd(M, full_matrices=False)
            total_energy = float((S**2).sum().item()) + 1e-8
            k = min(top_axes, Vh.shape[0])

            axes: list[AxisDecoding] = []
            for ai in range(k):
                v = Vh[ai]  # unit vector [D]
                v_unit = v / v.norm().clamp(min=1e-6)
                sims = torch.matmul(v_unit, vocab_mat_t)  # [V]

                pos_vals, pos_idx = torch.topk(sims, k=min(top_words, sims.shape[0]), largest=True)
                neg_vals, neg_idx = torch.topk(sims, k=min(top_words, sims.shape[0]), largest=False)

                pos_list = [(words[int(i)], float(val)) for i, val in zip(pos_idx, pos_vals)]
                neg_list = [(words[int(i)], float(-val)) for i, val in zip(neg_idx, neg_vals)]

                axes.append(
                    AxisDecoding(
                        axis_idx=ai,
                        singular_value=float(S[ai].item()),
                        energy_fraction=float((S[ai].item() ** 2) / total_energy),
                        pos_words=pos_list,
                        neg_words=neg_list,
                        vector=v_unit.numpy().astype(np.float32),
                    )
                )

            entry = HeadDictionaryEntry(
                layer_idx=layer.index,
                layer_name=layer.name,
                head_idx=hi,
                total_energy=math.sqrt(total_energy),
                axes=axes,
            )
            entries.append(entry)
            entry_map[(layer.index, hi)] = entry

    return ModelDictionaryResult(
        mode=actual_mode,
        vocab_size=len(words),
        text_dim=target_dim,
        layer_names=[l.name for l in layers if l.in_features == target_dim],
        layer_heads=[l.num_heads for l in layers if l.in_features == target_dim],
        entries=entries,
        entry_map=entry_map,
    )


# ---------------------------------------------------------------------------
# 3D Concept Galaxy Layout (PCA in the model's own embedding space)
# ---------------------------------------------------------------------------

_CATEGORY_WORDS: dict[str, set[str]] = {
    "color": {
        "red", "crimson", "orange", "amber", "yellow", "gold", "green", "emerald", "lime",
        "teal", "cyan", "blue", "cobalt", "indigo", "purple", "violet", "magenta", "pink",
        "white", "ivory", "silver", "gray", "charcoal", "black", "brown", "ochre", "sepia",
        "pastel", "neon", "monochrome", "iridescent", "rainbow", "saturated", "desaturated",
    },
    "light": {
        "sunlight", "moonlight", "starlight", "candlelight", "firelight", "bioluminescence",
        "fluorescent", "backlit", "silhouette", "chiaroscuro", "volumetric", "godrays", "glow",
        "shadow", "darkness", "overexposed", "fog", "mist", "haze", "smoke", "steam", "dust",
        "rain", "storm", "lightning", "snow", "frost", "aurora", "sunset", "sunrise", "night",
        "twilight", "daylight", "overcast", "underwater", "bokeh", "lens flare", "bloom",
    },
    "material": {
        "glass", "crystal", "ice", "water", "liquid", "mercury", "chrome", "steel", "brass",
        "copper", "rust", "stone", "marble", "granite", "concrete", "brick", "clay", "ceramic",
        "porcelain", "wood", "bark", "moss", "paper", "parchment", "fabric", "silk", "velvet",
        "wool", "leather", "fur", "feathers", "scales", "skin", "bone", "plastic", "rubber",
        "wax", "sand", "mud", "ash", "lava", "magma", "plasma", "lace", "wireframe",
        "glossy", "matte", "metallic", "translucent", "transparent", "rough", "smooth", "wet",
        "dry", "cracked", "melted", "frozen",
    },
    "nature": {
        "forest", "jungle", "tree", "leaf", "flower", "petal", "rose", "lotus", "mushroom",
        "fungi", "coral", "seaweed", "vine", "cactus", "grass", "meadow", "mountain", "volcano",
        "canyon", "cliff", "cave", "glacier", "desert", "dune", "ocean", "wave", "river",
        "waterfall", "lake", "island", "cloud", "sky", "galaxy", "nebula", "planet", "moon",
        "sun", "fire", "flame", "ember", "explosion", "human", "face", "portrait", "eyes",
        "hands", "crowd", "child", "woman", "man", "skull", "skeleton", "cat", "dog", "wolf",
        "fox", "lion", "tiger", "bear", "deer", "horse", "bird", "owl", "eagle", "crow",
        "flamingo", "fish", "whale", "shark", "octopus", "jellyfish", "butterfly", "moth",
        "beetle", "spider", "snake", "dragon", "angel", "monster", "floating", "flying",
    },
    "place": {
        "city", "skyline", "street", "alley", "village", "castle", "cathedral", "temple",
        "church", "mosque", "ruins", "pyramid", "tower", "bridge", "lighthouse", "house",
        "cabin", "room", "interior", "hallway", "library", "laboratory", "factory", "stage",
        "corridor", "window", "door", "archway", "stairs", "column", "dome", "garden",
        "car", "train", "ship", "boat", "airplane", "spaceship", "bicycle", "clockwork",
        "gear", "machine", "computer", "screen", "lamp", "lantern", "mirror", "crown",
        "sword", "armor", "book", "scroll", "bottle", "cup", "chair", "table", "bed",
        "umbrella", "hat", "glasses", "mask", "jewelry", "gemstone", "origami", "balloon",
        "food", "fruit", "bread", "coffee", "flower vase", "musical instrument",
        "robot", "cyborg", "statue",
    },
    "style": {
        "photograph", "candid", "35mm film", "polaroid", "macro", "wide angle", "fisheye",
        "aerial", "isometric", "close up", "long exposure", "cinematic", "documentary",
        "oil painting", "watercolor", "gouache", "acrylic", "pastel drawing", "charcoal sketch",
        "pencil drawing", "ink wash", "line art", "woodcut", "engraving", "etching", "mosaic",
        "stained glass", "fresco", "graffiti", "collage", "origami art", "claymation",
        "3d render", "cgi", "low poly", "voxel", "pixel art", "vector", "minimalist",
        "abstract", "geometric", "fractal", "surreal", "psychedelic", "baroque", "gothic",
        "art nouveau", "art deco", "cyberpunk", "steampunk", "vaporwave", "noir", "anime",
        "manga", "comic book", "cartoon", "chibi", "illustration", "concept art", "fantasy",
        "sci-fi", "horror", "vintage", "retro", "futuristic", "brutalist", "impressionist",
        "expressionist", "cubist", "photorealistic", "hyperrealistic", "sculptural",
    },
    "artifact": {
        "text", "watermark", "logo", "signature", "caption", "border", "frame", "grid",
        "collage grid", "blurry", "out of focus", "noisy", "grainy", "pixelated", "jpeg artifact",
        "distorted", "deformed", "ugly", "cluttered", "chaotic", "flat", "cartoonish",
        "plastic skin", "oversaturated", "washed out", "vignette", "lens distortion",
        "symmetry", "centered", "diagonal", "spiral", "pattern", "stripes", "polka dots",
        "checkerboard",
    },
}


def categorize_concept_word(word: str) -> str:
    wl = word.strip().lower()
    for cat, wset in _CATEGORY_WORDS.items():
        if wl in wset:
            return cat
    return "other"


@dataclass
class ConceptStar3D:
    word: str
    category: str
    pos: tuple[float, float, float]


@dataclass
class HeadNode3D:
    layer_idx: int
    layer_name: str
    head_idx: int
    energy: float
    pos: tuple[float, float, float]
    linked_words: list[str]


@dataclass
class ConceptGalaxyLayout:
    stars: list[ConceptStar3D]
    heads: list[HeadNode3D]
    word_to_pos: dict[str, tuple[float, float, float]]


def compute_3d_galaxy_layout(
    pipe: Any,
    dict_res: ModelDictionaryResult,
    model_key: str,
    device: str = "cuda",
    max_stars: int = 180,
) -> ConceptGalaxyLayout:
    """
    Project the model's Concept Atlas word embeddings AND every attention head's primary
    SVD axis into a single shared 3D PCA coordinate space in [-1, 1]^3.
    """
    _, words, vocab_mat = _LENS_CACHE.get_matrix(
        pipe,
        model_key=model_key,
        mode="concept_atlas",
        target_dim=dict_res.text_dim,
        device=device,
    )
    W = vocab_mat.detach().float().cpu()  # [N, D]

    # Sample evenly if huge so the 3D starfield stays crisp and readable
    if W.shape[0] > max_stars:
        step = max(1, W.shape[0] // max_stars)
        idx = list(range(0, W.shape[0], step))[:max_stars]
        words_sub = [words[i] for i in idx]
        W_sub = W[idx]
    else:
        words_sub = list(words)
        W_sub = W

    # Stack head primary axes so words and heads live in the exact same 3D space
    head_vecs = []
    for entry in dict_res.entries:
        if entry.axes:
            head_vecs.append(torch.from_numpy(entry.axes[0].vector).float())
        else:
            head_vecs.append(torch.zeros(dict_res.text_dim, dtype=torch.float32))
    H_mat = torch.stack(head_vecs, dim=0) if head_vecs else torch.zeros((0, dict_res.text_dim))

    combined = torch.cat([W_sub, H_mat], dim=0)
    mean = combined.mean(dim=0, keepdim=True)
    centered = combined - mean
    # Fast top-3 PCA via SVD
    _, _, Vh = torch.linalg.svd(centered, full_matrices=False)
    basis = Vh[:3, :].T  # [D, 3]
    coords = (centered @ basis).numpy()  # [N+M, 3]

    # Normalize each axis gently so the 3D cloud fills a balanced sphere
    scales = np.percentile(np.abs(coords), 97, axis=0)
    scales = np.where(scales < 1e-5, 1.0, scales)
    coords = np.clip(coords / scales, -1.35, 1.35)

    n_words = len(words_sub)
    word_coords = coords[:n_words]
    head_coords = coords[n_words:]

    stars: list[ConceptStar3D] = []
    word_to_pos: dict[str, tuple[float, float, float]] = {}
    for w, xyz in zip(words_sub, word_coords):
        p = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        stars.append(ConceptStar3D(word=w, category=categorize_concept_word(w), pos=p))
        word_to_pos[w.lower()] = p

    heads: list[HeadNode3D] = []
    for entry, xyz in zip(dict_res.entries, head_coords):
        # Slightly pull head position toward its top linked positive words for visual clarity
        linked = [w for w, _ in (entry.axes[0].pos_words[:3] if entry.axes else [])]
        p = np.array(xyz, dtype=np.float32) * 0.75
        matched_pts = [np.array(word_to_pos[w.lower()], dtype=np.float32) for w in linked if w.lower() in word_to_pos]
        if matched_pts:
            anchor = np.mean(matched_pts, axis=0)
            p = 0.45 * p + 0.55 * anchor
        heads.append(
            HeadNode3D(
                layer_idx=entry.layer_idx,
                layer_name=entry.layer_name,
                head_idx=entry.head_idx,
                energy=float(entry.total_energy),
                pos=(float(p[0]), float(p[1]), float(p[2])),
                linked_words=linked,
            )
        )

    return ConceptGalaxyLayout(stars=stars, heads=heads, word_to_pos=word_to_pos)

