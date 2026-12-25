"""
3D Embedding Atlas, Word-Search Heatmap & Progressive Image Snippet Resolver.

Powers the Model Viewer tab:
  1) Builds (and disk-caches) a dense semantic concept embedding bank in the loaded
     model's exact text-encoder / cross-attention input space.
  2) Measures each concept's real denoiser weight response energy across W_K / W_V.
  3) Computes instant (<5 ms) word-search heatmaps (Text Similarity, Weight Energy, or Combined)
     and dynamic Search-Centered 3D Neighborhood layouts.
  4) Resolves glowing 3D heatmap nodes (and interpolated points between words!) into
     real progressive image snippets:
       - Tier "glimpse": fast 2-step 256px visual impression (~150-400 ms)
       - Tier "crisp":   6-step 256px sharp preview (~0.6-1.5 s), cached per model on disk
"""
from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from reverse_lens import (
    VISUAL_CONCEPT_ATLAS,
    categorize_concept_word,
)
from xray import discover_cross_attn_layers, encode_text_embeddings

CACHE_ROOT = Path(__file__).resolve().parent / ".cache"
ATLAS_CACHE_DIR = CACHE_ROOT / "atlas"
SNIPPET_CACHE_DIR = CACHE_ROOT / "snippets"

# Additional rich visual concepts extending VISUAL_CONCEPT_ATLAS for denser 3D exploration
_EXTRA_VISUAL_CONCEPTS: list[str] = [
    # Weather, sky & cosmos
    "eclipse", "constellation", "meteor", "supernova", "black hole", "milky way", "comet",
    "rainbow sky", "thundercloud", "blizzard", "sandstorm", "tornado", "hurricane", "sunbeam",
    "golden hour", "blue hour", "dusk", "dawn", "midnight", "solstice",
    # Landscapes & ecosystems
    "tundra", "savanna", "swamp", "marsh", "bayou", "fjord", "lagoon", "atoll", "reef",
    "geyser", "hot spring", "oasis", "badlands", "mesa", "plateau", "valley", "ravine",
    "bamboo forest", "redwood", "cherry blossom", "autumn leaves", "pine forest", "kelp forest",
    "iceberg", "aurora borealis", "lava field", "salt flat", "rice terrace", "vineyard",
    # Creatures & flora
    "phoenix", "griffin", "unicorn", "mermaid", "pegasus", "kraken", "leviathan", "golem",
    "fox spirit", "koi fish", "seahorse", "starfish", "nautilus", "mantis", "dragonfly",
    "firefly", "hummingbird", "peacock", "swan", "raven", "falcon", "penguin", "panther",
    "lynx", "snow leopard", "elephant", "giraffe", "octopus tentacles", "orchid", "sunflower",
    "dandelion", "bonsai", "fern", "ivy", "succulent", "bioluminescent mushroom",
    # Architecture & worlds
    "observatory", "greenhouse", "conservatory", "aquarium", "museum", "colosseum", "amphitheater",
    "pagoda", "shrine", "monastery", "citadel", "fortress", "bunker", "space station", "moon base",
    "floating island", "underwater city", "cyberpunk street", "neon market", "night market",
    "train station", "subway", "harbor", "lighthouse cliff", "windmill", "watermill", "clock tower",
    "spiral staircase", "stained glass window", "balcony", "courtyard", "fountain", "greenhouse dome",
    # Objects, tech & fashion
    "telescope", "microscope", "compass", "hourglass", "astrolabe", "prism", "kaleidoscope",
    "lantern glow", "chandelier", "neon sign", "hologram", "laser", "portal", "vortex", "orb",
    "crystal ball", "chalice", "potion bottle", "katana", "shield", "helmet", "crown jewels",
    "violin", "piano", "cello", "electric guitar", "synthesizer", "vinyl record", "cassette",
    "vintage camera", "typewriter", "pocket watch", "chessboard", "tarot card", "origami crane",
    "kimono", "cloak", "hoodie", "trench coat", "evening gown", "spacesuit", "mech suit",
    # Materials, patterns & optical effects
    "opalescent", "holographic", "prismatic", "crystalline", "molten gold", "brushed metal",
    "patina", "stained wood", "woven", "embroidered", "knitted", "quilted", "origami paper",
    "frosted glass", "amber resin", "obsidian", "jade", "turquoise", "amethyst", "sapphire", "ruby",
    "caustics", "refraction", "reflection", "chromatic aberration", "halftone", "double exposure",
    "motion blur", "long shutter", "tilt shift", "infrared", "thermal", "x-ray",
    # Moods, aesthetics & compositions
    "serene", "ethereal", "mystical", "dreamy", "whimsical", "cozy", "melancholic", "eerie",
    "ominous", "dramatic", "epic", "heroic", "tranquil", "vibrant", "moody", "minimal",
    "ornate", "intricate", "baroque detail", "cybernetic", "biopunk", "solarpunk", "dieselpunk",
    "synthwave", "lofi", "ukiyo-e", "sumi-e", "stained mosaic", "paper craft", "diorama",
    "miniature", "cutaway", "blueprint", "schematic", "botanical illustration", "tarot art",
    "film noir", "technicolor", "cyanotype", "daguerreotype", "risograph", "screenprint",
]


def build_extended_concept_list() -> list[str]:
    return list(dict.fromkeys([w.strip() for w in (VISUAL_CONCEPT_ATLAS + _EXTRA_VISUAL_CONCEPTS) if w.strip()]))


def _safe_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")
    return (cleaned[:36] or "item") + "_" + _safe_hash(text.strip().lower())[:8]


def _pca_3d(vectors: torch.Tensor) -> np.ndarray:
    """Fast deterministic top-3 PCA projection normalized to roughly [-1.25, 1.25]^3."""
    if vectors.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if vectors.shape[0] < 3:
        out = np.zeros((vectors.shape[0], 3), dtype=np.float32)
        for i in range(vectors.shape[0]):
            out[i, 0] = (i - 0.5) * 0.8
        return out
    centered = vectors.float() - vectors.float().mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    k = min(3, vh.shape[0])
    basis = vh[:k, :].T
    coords = (centered @ basis).cpu().numpy().astype(np.float32)
    if k < 3:
        pad = np.zeros((coords.shape[0], 3 - k), dtype=np.float32)
        coords = np.concatenate([coords, pad], axis=1)
    scales = np.percentile(np.abs(coords), 96, axis=0)
    scales = np.where(scales < 1e-5, 1.0, scales)
    return np.clip(coords / scales, -1.35, 1.35).astype(np.float32)


@dataclass
class EmbeddingAtlas:
    model_key: str
    words: list[str]
    categories: list[str]
    embeddings: torch.Tensor        # [N, D] centered & L2-normalized float32 CPU
    raw_mean: torch.Tensor          # [1, D] mean used for centering new live queries
    weight_energy: np.ndarray       # [N] in [0, 1] denoiser W_K/W_V sensitivity
    global_coords: np.ndarray       # [N, 3] float32
    pca_basis: torch.Tensor         # [D, 3] for projecting live custom queries into global 3D
    pca_scales: np.ndarray          # [3]
    word_to_idx: dict[str, int] = field(default_factory=dict)
    custom_cache: dict[str, torch.Tensor] = field(default_factory=dict)
    energy_bounds: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        self.words = list(self.words)
        self.categories = list(self.categories)
        if not self.word_to_idx:
            self.word_to_idx = {w.lower(): i for i, w in enumerate(self.words)}

    def project_vector_global(self, unit_vec: torch.Tensor) -> tuple[float, float, float]:
        v = unit_vec.float().view(1, -1)
        c = (v @ self.pca_basis).squeeze(0).cpu().numpy()
        c = np.clip(c / np.where(self.pca_scales < 1e-5, 1.0, self.pca_scales), -1.35, 1.35)
        return (float(c[0]), float(c[1]), float(c[2]))

    def add_live_word(self, word: str, raw_vec: torch.Tensor, energy: float = 0.75) -> int:
        wl = word.strip().lower()
        if wl in self.word_to_idx:
            return self.word_to_idx[wl]
        v = raw_vec.detach().float().cpu().view(1, -1)
        v_c = v - self.raw_mean
        v_u = v_c / v_c.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        idx = len(self.words)
        self.words.append(word.strip())
        self.categories.append(categorize_concept_word(word))
        self.embeddings = torch.cat([self.embeddings, v_u], dim=0)
        self.weight_energy = np.concatenate([self.weight_energy, np.array([float(energy)], dtype=np.float32)])
        p = np.array([self.project_vector_global(v_u[0])], dtype=np.float32)
        self.global_coords = np.concatenate([self.global_coords, p], axis=0)
        self.word_to_idx[wl] = idx
        return idx

    def compute_heatmap(
        self,
        query_vec: torch.Tensor | None,
        mode: str = "combined",
    ) -> tuple[np.ndarray, list[tuple[int, str, float]]]:
        """
        Compute normalized heatmap in [0, 1] across all concepts.
        mode: "combined" | "text" | "weights"
        Returns (heat_array [N], ranked_top_matches [(idx, word, score), ...]).
        """
        n = len(self.words)
        if n == 0:
            return np.zeros((0,), dtype=np.float32), []

        w_e = np.clip(self.weight_energy.astype(np.float32), 0.0, 1.0)
        if query_vec is None or mode == "weights":
            heat = w_e.copy()
        else:
            q = query_vec.detach().float().cpu().view(-1)
            q = q / q.norm().clamp(min=1e-6)
            sims = (self.embeddings @ q).numpy().astype(np.float32)  # [-1, 1]
            # Robust stretching so semantic neighborhoods pop clearly in Inferno colormap
            lo = float(np.percentile(sims, 20))
            hi = float(np.max(sims))
            sem = np.clip((sims - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
            sem = np.power(sem, 1.35)
            if mode == "text":
                heat = sem
            else:
                heat = np.clip(0.76 * sem + 0.24 * (sem * (0.4 + 0.6 * w_e) + 0.22 * w_e), 0.0, 1.0)
                if heat.max() > 1e-5:
                    heat = heat / float(heat.max())

        order = np.argsort(-heat)
        top = [(int(i), self.words[int(i)], float(heat[int(i)])) for i in order[:36]]
        return heat.astype(np.float32), top

    def build_neighborhood_layout(
        self,
        center_vec: torch.Tensor,
        top_k: int = 110,
    ) -> tuple[list[int], np.ndarray]:
        """
        Select the top_k nearest concepts to `center_vec` and compute a clean local 3D PCA
        layout centered around the query (closest concept sits near the origin!).
        """
        q = center_vec.detach().float().cpu().view(-1)
        q = q / q.norm().clamp(min=1e-6)
        sims = (self.embeddings @ q).numpy()
        k = min(int(top_k), len(self.words))
        top_idx = [int(i) for i in np.argsort(-sims)[:k]]
        sub_vecs = self.embeddings[top_idx]
        # Shift so query direction maps to the origin, with radial distance = 1 - cosine_sim
        local_coords = _pca_3d(sub_vecs)
        if len(top_idx) > 0:
            origin = local_coords[0].copy()
            local_coords = local_coords - origin[None, :]
            # Scale radial distances smoothly by semantic distance from query
            sub_sims = np.clip(sims[top_idx], -1.0, 1.0)
            max_s = float(sub_sims[0]) if len(sub_sims) else 1.0
            min_s = float(sub_sims[-1]) if len(sub_sims) else 0.0
            span = max(max_s - min_s, 1e-4)
            norms = np.linalg.norm(local_coords, axis=1, keepdims=True)
            dirs = np.where(norms > 1e-5, local_coords / np.maximum(norms, 1e-5), 0.0)
            radii = 0.14 + 1.18 * np.power(np.clip((max_s - sub_sims) / span, 0.0, 1.0), 0.72)
            radii[0] = 0.0
            local_coords = (dirs * radii[:, None]).astype(np.float32)
        return top_idx, local_coords

    def blend_3d_point(
        self,
        world_pos: tuple[float, float, float],
        active_indices: list[int] | None = None,
        active_coords: np.ndarray | None = None,
        k: int = 4,
    ) -> list[tuple[str, float]]:
        """Compute inverse-distance semantic recipe [(word, weight), ...] for any 3D point."""
        coords = active_coords if active_coords is not None else self.global_coords
        indices = active_indices if active_indices is not None else list(range(len(self.words)))
        if len(indices) == 0 or coords.shape[0] == 0:
            return []
        pt = np.array(world_pos, dtype=np.float32).reshape(1, 3)
        dists = np.linalg.norm(coords - pt, axis=1)
        kk = min(k, len(indices))
        nearest = np.argsort(dists)[:kk]
        inv = 1.0 / (dists[nearest] + 0.08)
        weights = inv / float(inv.sum())
        return [(self.words[indices[int(j)]], float(w)) for j, w in zip(nearest, weights)]


@torch.inference_mode()
def _compute_weight_energies(
    pipe: Any,
    raw_mat: torch.Tensor,
    *,
    mean_vec: torch.Tensor | None = None,
    norm_bounds: tuple[float, float] | None = None,
    return_bounds: bool = False,
) -> np.ndarray | tuple[np.ndarray, tuple[float, float] | None]:
    """Measure how strongly the denoiser's cross-attention W_K/W_V react to each concept vector."""
    n, d = raw_mat.shape
    if n == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return (empty, None) if return_bounds else empty

    # Single-row call without a reference mean has an identically zero self-centered delta;
    # return neutral fallback immediately without reading denoiser weights.
    if n == 1 and mean_vec is None:
        neutral = np.full((n,), 0.5, dtype=np.float32)
        return (neutral, None) if return_bounds else neutral

    raw_cpu = raw_mat.detach().float().cpu()
    if mean_vec is not None:
        ref_mean = mean_vec.detach().float().cpu().reshape(1, -1)
        if ref_mean.shape[1] != d:
            neutral = np.full((n,), 0.5, dtype=np.float32)
            return (neutral, None) if return_bounds else neutral
    else:
        ref_mean = raw_cpu.mean(dim=0, keepdim=True)

    layers = discover_cross_attn_layers(pipe, text_dim=d)
    if not layers:
        neutral = np.full((n,), 0.5, dtype=np.float32)
        return (neutral, None) if return_bounds else neutral

    # Sample up to 8 evenly spaced layers across early/mid/late blocks for fast (<50 ms) scoring
    if len(layers) > 8:
        stride = max(1, len(layers) // 8)
        chosen = layers[::stride][:8]
    else:
        chosen = layers

    delta_cpu = (raw_cpu - ref_mean).float()  # [N, D] on CPU float32
    acc = torch.zeros(n, dtype=torch.float32)
    used = 0
    delta_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def _get_delta(dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if dev.type == "cpu" and dtype == torch.float32:
            return delta_cpu
        key = (dev, dtype)
        cached = delta_cache.get(key)
        if cached is None:
            cached = delta_cpu.to(device=dev, dtype=dtype)
            delta_cache[key] = cached
        return cached

    for layer in chosen:
        if layer.in_features != d:
            continue
        wk = layer.to_k.weight.detach()
        wv = layer.to_v.weight.detach()

        if wk.device.type == "cpu":
            wk_f = wk if wk.dtype == torch.float32 else wk.float()
            ek = (delta_cpu @ wk_f.T).norm(dim=-1)
        else:
            dk = _get_delta(wk.device, wk.dtype)
            ek = (dk @ wk.T).float().norm(dim=-1)

        if wv.device.type == "cpu":
            wv_f = wv if wv.dtype == torch.float32 else wv.float()
            ev = (delta_cpu @ wv_f.T).norm(dim=-1)
        else:
            dv = _get_delta(wv.device, wv.dtype)
            ev = (dv @ wv.T).float().norm(dim=-1)

        if ek.device == ev.device:
            layer_e = ek + ev
            acc += layer_e if layer_e.device.type == "cpu" else layer_e.cpu()
        else:
            ek_cpu = ek if ek.device.type == "cpu" else ek.cpu()
            ev_cpu = ev if ev.device.type == "cpu" else ev.cpu()
            acc += ek_cpu + ev_cpu
        used += 1

    delta_cache.clear()

    if used == 0:
        neutral = np.full((n,), 0.5, dtype=np.float32)
        return (neutral, None) if return_bounds else neutral

    raw_e = (acc / float(used)).numpy().astype(np.float32)
    bounds: tuple[float, float] | None
    if norm_bounds is not None:
        lo, hi = float(norm_bounds[0]), float(norm_bounds[1])
        bounds = (lo, hi)
        norm_e = np.clip((raw_e - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)
    elif n > 1:
        lo = float(np.percentile(raw_e, 5))
        hi = float(np.percentile(raw_e, 98))
        bounds = (lo, hi)
        norm_e = np.clip((raw_e - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)
    else:
        # Single-row centered query without stored atlas bounds (e.g., legacy cache file):
        # map positive raw energy smoothly into (0, 1) instead of collapsing to 0.0.
        bounds = None
        norm_e = np.where(raw_e > 0.0, raw_e / (raw_e + 1.0), 0.0).astype(np.float32)

    return (norm_e, bounds) if return_bounds else norm_e


@torch.inference_mode()
def _encode_single_word_raw(pipe: Any, word: str, device: str = "cuda") -> torch.Tensor:
    if hasattr(pipe, "encode_concept_batch") and not getattr(pipe, "is_video_model", False):
        mat, _ = pipe.encode_concept_batch([word])
        return mat[0].detach().float().cpu()
    emb, _, mask = encode_text_embeddings(pipe, word, device=device)
    valid = [i for i, ok in enumerate(mask) if ok]
    if not valid:
        valid = [min(1, emb.shape[1] - 1)]
    return emb[0, valid, :].float().mean(dim=0).cpu()


@torch.inference_mode()
def _encode_concept_bank_raw(
    pipe: Any,
    words: list[str],
    device: str = "cuda",
    status_cb: Callable[[str], None] | None = None,
) -> tuple[list[str], torch.Tensor]:
    """Encode concept list in the model's real text-encoder / cross-attention space."""
    # Path 1: Native Cosmos fast batched encoder (encodes all ~480 concepts cleanly!)
    if hasattr(pipe, "encode_concept_batch") and not getattr(pipe, "is_video_model", False):
        if status_cb:
            status_cb(f"Encoding {len(words)} visual concepts through model text encoder…")
        mat, _ = pipe.encode_concept_batch(words)
        return words, mat.detach().float().cpu()

    # Path 2: Standard diffusers CLIP / single text encoder
    tok = getattr(pipe, "tokenizer", None)
    te = getattr(pipe, "text_encoder", None)
    te2 = getattr(pipe, "text_encoder_2", None)
    if tok is not None and te is not None and te2 is None and hasattr(te, "parameters"):
        try:
            te_dev = next(te.parameters()).device
            batch_sz = 64
            pooled: list[torch.Tensor] = []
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
                out = te(input_ids=enc["input_ids"].to(te_dev))
                hidden = out[0].float()
                ids_cpu = enc["input_ids"]
                for bi in range(hidden.shape[0]):
                    valid = [j for j, tid in enumerate(ids_cpu[bi].tolist()) if tid not in special_ids]
                    if not valid:
                        valid = [min(1, hidden.shape[1] - 1)]
                    pooled.append(hidden[bi, valid, :].mean(dim=0).cpu())
            return words, torch.stack(pooled, dim=0)
        except Exception:
            pass

    # Path 3: Universal fallback (SDXL, FLUX, Wan UMT5-XXL on CPU)
    # Keep count brisk for very heavy CPU encoders like UMT5-XXL
    cap = 72 if getattr(pipe, "is_video_model", False) else 128
    if len(words) > cap:
        step = max(1, len(words) // cap)
        words = words[::step][:cap]
    vecs: list[torch.Tensor] = []
    for idx, w in enumerate(words):
        if status_cb and idx % 16 == 0:
            status_cb(f"Encoding concepts ({idx + 1}/{len(words)})…")
        vecs.append(_encode_single_word_raw(pipe, w, device=device))
    return words, torch.stack(vecs, dim=0)


def _atlas_cache_path(model_key: str, vocab_count: int) -> Path:
    ATLAS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return ATLAS_CACHE_DIR / f"atlas_{_safe_hash(f'{model_key}|v2|{vocab_count}')}.pt"


@torch.inference_mode()
def build_or_load_embedding_atlas(
    pipe: Any,
    model_key: str,
    device: str = "cuda",
    status_cb: Callable[[str], None] | None = None,
) -> EmbeddingAtlas:
    """Build or load cached 3D EmbeddingAtlas for the currently loaded model."""
    words_full = build_extended_concept_list()
    cpath = _atlas_cache_path(model_key, len(words_full))

    if cpath.is_file():
        try:
            blob = torch.load(str(cpath), map_location="cpu", weights_only=False)
            words = list(blob["words"])
            raw_mat = blob["raw_mat"].float()
            raw_mean = raw_mat.mean(dim=0, keepdim=True)
            centered = raw_mat - raw_mean
            emb = centered / centered.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            weight_energy = blob["weight_energy"]
            raw_bounds = blob.get("energy_bounds")
            energy_bounds: tuple[float, float] | None = None
            if raw_bounds is not None and len(raw_bounds) == 2:
                energy_bounds = (float(raw_bounds[0]), float(raw_bounds[1]))
            _, _, vh = torch.linalg.svd(emb - emb.mean(dim=0, keepdim=True), full_matrices=False)
            pca_basis = vh[:3, :].T.contiguous()
            raw_coords = ((emb - emb.mean(dim=0, keepdim=True)) @ pca_basis).numpy().astype(np.float32)
            scales = np.percentile(np.abs(raw_coords), 96, axis=0)
            scales = np.where(scales < 1e-5, 1.0, scales).astype(np.float32)
            global_coords = np.clip(raw_coords / scales, -1.35, 1.35).astype(np.float32)
            return EmbeddingAtlas(
                model_key=model_key,
                words=words,
                categories=[categorize_concept_word(w) for w in words],
                embeddings=emb,
                raw_mean=raw_mean,
                weight_energy=np.asarray(weight_energy, dtype=np.float32),
                global_coords=global_coords,
                pca_basis=pca_basis,
                pca_scales=scales,
                energy_bounds=energy_bounds,
            )
        except Exception:
            pass

    words, raw_mat = _encode_concept_bank_raw(pipe, words_full, device=device, status_cb=status_cb)
    if status_cb:
        status_cb("Measuring denoiser weight sensitivity across layers…")
    weight_energy, energy_bounds = _compute_weight_energies(pipe, raw_mat, return_bounds=True)

    raw_mean = raw_mat.mean(dim=0, keepdim=True)
    centered = raw_mat - raw_mean
    emb = centered / centered.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    emb_c = emb - emb.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(emb_c, full_matrices=False)
    k = min(3, vh.shape[0])
    pca_basis = vh[:k, :].T.contiguous()
    if k < 3:
        pca_basis = torch.cat([pca_basis, torch.zeros((emb.shape[1], 3 - k))], dim=1)
    raw_coords = (emb_c @ pca_basis).numpy().astype(np.float32)
    scales = np.percentile(np.abs(raw_coords), 96, axis=0)
    scales = np.where(scales < 1e-5, 1.0, scales).astype(np.float32)
    global_coords = np.clip(raw_coords / scales, -1.35, 1.35).astype(np.float32)

    try:
        cache_blob: dict[str, Any] = {
            "model_key": model_key,
            "words": words,
            "raw_mat": raw_mat.half(),
            "weight_energy": weight_energy,
        }
        if energy_bounds is not None:
            cache_blob["energy_bounds"] = (float(energy_bounds[0]), float(energy_bounds[1]))
        torch.save(cache_blob, str(cpath))
    except Exception:
        pass

    return EmbeddingAtlas(
        model_key=model_key,
        words=words,
        categories=[categorize_concept_word(w) for w in words],
        embeddings=emb,
        raw_mean=raw_mean,
        weight_energy=weight_energy,
        global_coords=global_coords,
        pca_basis=pca_basis,
        pca_scales=scales,
        energy_bounds=energy_bounds,
    )


@torch.inference_mode()
def query_embedding_atlas(
    pipe: Any,
    atlas: EmbeddingAtlas,
    query: str,
    mode: str = "combined",
    device: str = "cuda",
) -> dict[str, Any]:
    """
    Search any word or phrase in the 3D embedding space!
    Encodes unseen words live, injects them into the atlas, and returns:
      - query, query_idx, query_vec, heat [N], top_matches, neighborhood_indices, neighborhood_coords
    """
    q_clean = query.strip()
    if not q_clean:
        heat, top = atlas.compute_heatmap(None, mode="weights")
        return {
            "query": "",
            "query_idx": None,
            "heat": heat,
            "top_matches": top,
            "nbr_indices": list(range(min(110, len(atlas.words)))),
            "nbr_coords": atlas.global_coords[: min(110, len(atlas.words))].copy(),
        }

    ql = q_clean.lower()
    if ql in atlas.word_to_idx:
        q_idx = atlas.word_to_idx[ql]
        q_vec = atlas.embeddings[q_idx]
    else:
        raw_v = _encode_single_word_raw(pipe, q_clean, device=device)
        e_arr = _compute_weight_energies(
            pipe,
            raw_v.unsqueeze(0),
            mean_vec=atlas.raw_mean,
            norm_bounds=atlas.energy_bounds,
        )
        q_idx = atlas.add_live_word(q_clean, raw_v, energy=float(e_arr[0]) if e_arr.size else 0.7)
        q_vec = atlas.embeddings[q_idx]

    heat, top = atlas.compute_heatmap(q_vec, mode=mode)
    nbr_indices, nbr_coords = atlas.build_neighborhood_layout(q_vec, top_k=110)
    return {
        "query": q_clean,
        "query_idx": q_idx,
        "heat": heat,
        "top_matches": top,
        "nbr_indices": nbr_indices,
        "nbr_coords": nbr_coords,
    }


# ---------------------------------------------------------------------------
# Fast Progressive Image Snippet Resolver (Disk + Memory Cached)
# ---------------------------------------------------------------------------

def snippet_cache_dir_for_model(model_key: str) -> Path:
    d = SNIPPET_CACHE_DIR / _safe_hash(model_key or "default")
    d.mkdir(parents=True, exist_ok=True)
    return d


def clear_snippet_cache(model_key: str | None = None) -> int:
    removed = 0
    target = snippet_cache_dir_for_model(model_key) if model_key else SNIPPET_CACHE_DIR
    if not target.exists():
        return 0
    for p in target.rglob("*.png"):
        try:
            p.unlink()
            removed += 1
        except Exception:
            pass
    return removed


def get_cache_stats() -> dict[str, Any]:
    atlas_files = list(ATLAS_CACHE_DIR.glob("*.pt")) if ATLAS_CACHE_DIR.is_dir() else []
    snippet_files = list(SNIPPET_CACHE_DIR.rglob("*.png")) if SNIPPET_CACHE_DIR.is_dir() else []
    total_bytes = sum(p.stat().st_size for p in atlas_files + snippet_files if p.is_file())
    return {
        "atlas_count": len(atlas_files),
        "snippet_count": len(snippet_files),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
    }


class SnippetResolver:
    """
    Resolves 3D concept nodes and interpolated 3D space probes into real PIL image snippets
    using the loaded model's fastest native path (or diffusers fallback), with disk caching.
    """

    def __init__(self) -> None:
        self._mem_cache: dict[tuple[str, str], tuple[str, Image.Image]] = {}  # (model_key, key) -> (tier, PIL)

    def get_cached(self, model_key: str, item_key: str, want_tier: str = "glimpse") -> tuple[str, Image.Image] | None:
        hit = self._mem_cache.get((model_key, item_key))
        if hit is not None:
            tier, img = hit
            if want_tier == "glimpse" or tier == "crisp":
                return tier, img
        cdir = snippet_cache_dir_for_model(model_key)
        slug = _slug(item_key)
        for check_tier in (("crisp", "glimpse") if want_tier == "glimpse" else ("crisp",)):
            p = cdir / f"{slug}_{check_tier}.png"
            if p.is_file():
                try:
                    im = Image.open(p).convert("RGB")
                    self._mem_cache[(model_key, item_key)] = (check_tier, im)
                    return check_tier, im
                except Exception:
                    pass
        return None

    def load_all_cached_for_model(self, model_key: str, words: list[str]) -> dict[str, tuple[str, Image.Image]]:
        found: dict[str, tuple[str, Image.Image]] = {}
        for w in words:
            hit = self.get_cached(model_key, w.lower(), want_tier="glimpse")
            if hit is not None:
                found[w.lower()] = hit
        return found

    def _store(self, model_key: str, item_key: str, tier: str, img: Image.Image) -> None:
        self._mem_cache[(model_key, item_key)] = (tier, img)
        try:
            cdir = snippet_cache_dir_for_model(model_key)
            p = cdir / f"{_slug(item_key)}_{tier}.png"
            img.save(p, format="PNG", compress_level=2)
        except Exception:
            pass

    @torch.inference_mode()
    def resolve_items(
        self,
        engine: Any,
        items: list[dict[str, Any]],
        tier: str = "glimpse",
        cancel_event: Any = None,
        on_snippet: Callable[[str, str, Image.Image, int], None] | None = None,
        guard: Any = None,
    ) -> list[tuple[str, str, Image.Image]]:
        """
        Resolve a list of items: [{"key": str, "prompt": str, "blend": list[(word, weight)] | None}]
        into real model image snippets. Emits each snippet via `on_snippet(key, tier, pil, elapsed_ms)`.
        """
        pipe = getattr(engine, "pipe", None)
        model_key = str(getattr(engine, "model_id", "") or "model")
        if pipe is None or not items:
            return []

        results: list[tuple[str, str, Image.Image]] = []
        todo: list[dict[str, Any]] = []

        for it in items:
            key = str(it["key"]).lower()
            cached = self.get_cached(model_key, key, want_tier=tier)
            if cached is not None:
                c_tier, c_img = cached
                results.append((key, c_tier, c_img))
                if on_snippet:
                    on_snippet(key, c_tier, c_img, 0)
            else:
                todo.append(it)

        if not todo:
            return results

        if getattr(pipe, "is_native_local", False):
            generated = self._resolve_native(pipe, model_key, todo, tier, cancel_event, on_snippet, guard=guard)
            results.extend(generated)
            return results

        generated = self._resolve_diffusers(engine, model_key, todo, tier, cancel_event, on_snippet, guard=guard)
        results.extend(generated)
        return results

    @torch.inference_mode()
    def _resolve_native(
        self,
        facade: Any,
        model_key: str,
        items: list[dict[str, Any]],
        tier: str,
        cancel_event: Any,
        on_snippet: Callable[[str, str, Image.Image, int], None] | None,
        guard: Any = None,
    ) -> list[tuple[str, str, Image.Image]]:
        from native_runtime.sampler import build_flow_sigmas
        from native_runtime.wan_vae import latent_to_rgb_pils

        device = facade.device
        dtype = facade.dtype
        is_video = bool(getattr(facade, "is_video_model", False))

        # ROCm-safe micro-denoise parameters (low peak VRAM!)
        if tier == "crisp":
            side = 256
            steps = 6
            cfg = 3.6
            batch_max = 1
        else:
            side = 256
            steps = 2
            cfg = 1.0 if is_video else 1.8
            batch_max = 2 if not is_video else 1

        sigmas = build_flow_sigmas(steps, shift=3.0, schedule="simple")
        neg_cpu = facade.encode_prompt_cached("") if cfg > 1.05 else None

        # Pre-encode all conditioning tensors while TE is hot (minimizes GPU/CPU swaps!)
        conds: list[tuple[dict[str, Any], torch.Tensor]] = []
        for it in items:
            if cancel_event is not None and cancel_event.is_set():
                return []
            blend = it.get("blend")
            if blend and len(blend) >= 2:
                # True high-dimensional text-embedding interpolation for 3D space probes!
                acc: torch.Tensor | None = None
                w_sum = 0.0
                for b_word, b_w in blend:
                    c_i = facade.encode_prompt_cached(str(b_word)).float()
                    acc = c_i * float(b_w) if acc is None else (acc + c_i * float(b_w))
                    w_sum += float(b_w)
                assert acc is not None
                c_pos = (acc / max(w_sum, 1e-5)).to(dtype=dtype)
            else:
                c_pos = facade.encode_prompt_cached(str(it["prompt"]))
            conds.append((it, c_pos))

        # Keep DiT (+ tiny TAEW2.1) resident on GPU
        if device.type == "cuda" and facade._module_on_gpu(facade.text_encoder):
            facade.text_encoder.to("cpu")
            torch.cuda.empty_cache()
        facade._move_only("dit")

        out_all: list[tuple[str, str, Image.Image]] = []
        lh, lw = side // 8, side // 8
        use_two_phase_vae = facade.tae is None and tier == "crisp" and facade.vae is not None
        staged: list[tuple[list[tuple[dict[str, Any], torch.Tensor]], torch.Tensor, float]] = []

        def _should_stop() -> bool:
            return (cancel_event is not None and cancel_event.is_set()) or (
                guard is not None and guard.is_emergency()
            )

        for start in range(0, len(conds), batch_max):
            if _should_stop():
                break
            chunk = conds[start : start + batch_max]
            t0 = time.perf_counter()
            b = len(chunk)

            # Match sequence length across batch if needed
            max_s = max(c.shape[1] for _, c in chunk)
            padded = []
            for _, c in chunk:
                if c.shape[1] < max_s:
                    pad = torch.zeros((1, max_s - c.shape[1], c.shape[2]), dtype=c.dtype)
                    c = torch.cat([c, pad], dim=1)
                padded.append(c)
            cond_pos = torch.cat(padded, dim=0).to(device=device, dtype=dtype)
            cond_neg = None
            if neg_cpu is not None:
                cn = neg_cpu
                if cn.shape[1] < max_s:
                    cn = torch.cat([cn, torch.zeros((1, max_s - cn.shape[1], cn.shape[2]), dtype=cn.dtype)], dim=1)
                elif cn.shape[1] > max_s:
                    cn = cn[:, :max_s, :]
                cond_neg = cn.repeat(b, 1, 1).to(device=device, dtype=dtype)

            # Deterministic seed per concept word so revisiting produces consistent visuals
            noises = []
            for it, _ in chunk:
                seed = int(hashlib.sha1(str(it["key"]).encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
                g = torch.Generator(device="cpu").manual_seed(seed)
                noises.append(torch.randn((1, 16, 1, lh, lw), dtype=torch.float32, generator=g))
            x = torch.cat(noises, dim=0).to(device=device, dtype=torch.float32)

            last_x0 = x
            aborted = False
            t_vec = v_pos = v_neg = v = None
            for si in range(steps):
                if _should_stop():
                    aborted = True
                    break
                sigma = float(sigmas[si])
                sigma_next = float(sigmas[si + 1])
                if is_video:
                    t_vec = torch.full((b, 1), sigma, device=device, dtype=torch.float32)
                else:
                    t_vec = torch.full((b,), sigma, device=device, dtype=torch.float32)

                v_pos = facade.dit(x.to(dtype=dtype), t_vec, cond_pos).float()
                if cond_neg is not None and cfg > 1.05:
                    v_neg = facade.dit(x.to(dtype=dtype), t_vec, cond_neg).float()
                    v = v_neg + cfg * (v_pos - v_neg)
                else:
                    v = v_pos
                last_x0 = x - sigma * v
                x = x + (sigma_next - sigma) * v

            if aborted or _should_stop():
                del cond_pos, cond_neg, x, last_x0, t_vec, v_pos, v_neg, v
                break

            # Two-phase full-VAE crisp path: stage finished CPU latents while DiT stays resident
            if use_two_phase_vae:
                denoise_s = time.perf_counter() - t0
                staged.append((chunk, last_x0.detach().cpu(), denoise_s))
                del cond_pos, cond_neg, x, last_x0, t_vec, v_pos, v_neg, v
                continue

            # Decode with fast TAEW2.1 (6-20ms!) or LatentRGB fallback
            if facade.tae is not None:
                u8 = facade.tae.decode_to_uint8_gpu(last_x0.to(device=device, dtype=dtype)).cpu().numpy()
                pils = [Image.fromarray(u8[i]) for i in range(b)]
            else:
                pils = latent_to_rgb_pils(last_x0, side, side, max_preview_side=256)

            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            for (it, _), im in zip(chunk, pils):
                key = str(it["key"]).lower()
                self._store(model_key, key, tier, im)
                out_all.append((key, tier, im))
                if on_snippet:
                    on_snippet(key, tier, im, elapsed_ms)

        # Phase 2: switch to VAE once and decode all staged crisp latents in input order
        if use_two_phase_vae and staged and not _should_stop():
            facade._move_only("vae")
            for chunk, x0_cpu, denoise_s in staged:
                if _should_stop():
                    break
                t_dec0 = time.perf_counter()
                z_out = facade.latent_fmt.process_out(x0_cpu).to(device=device, dtype=dtype)
                dec = facade.vae.decode_2d(z_out.squeeze(2))
                arr = ((dec.float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                pils = [Image.fromarray(arr[i]) for i in range(len(chunk))]
                del z_out, dec
                elapsed_ms = int((denoise_s + (time.perf_counter() - t_dec0)) * 1000)
                for (it, _), im in zip(chunk, pils):
                    key = str(it["key"]).lower()
                    self._store(model_key, key, tier, im)
                    out_all.append((key, tier, im))
                    if on_snippet:
                        on_snippet(key, tier, im, elapsed_ms)

        return out_all

    def _resolve_diffusers(
        self,
        engine: Any,
        model_key: str,
        items: list[dict[str, Any]],
        tier: str,
        cancel_event: Any,
        on_snippet: Callable[[str, str, Image.Image, int], None] | None,
        guard: Any = None,
    ) -> list[tuple[str, str, Image.Image]]:
        """Universal fallback using engine.generate_stream for any HF diffusers model."""
        from engine import GenerateRequest

        out_all: list[tuple[str, str, Image.Image]] = []
        steps = 6 if tier == "crisp" else 2
        cfg = 4.0 if tier == "crisp" else 1.5
        if any(k in model_key.lower() for k in ("turbo", "schnell")):
            steps = 3 if tier == "crisp" else 1
            cfg = 0.0

        for it in items:
            if (cancel_event is not None and cancel_event.is_set()) or (guard is not None and guard.is_emergency()):
                break
            t0 = time.perf_counter()
            key = str(it["key"]).lower()
            seed = int(hashlib.sha1(key.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
            last_img: list[Image.Image] = []

            def _cap(ev: dict[str, Any]) -> None:
                if ev.get("type") == "step":
                    imgs = ev.get("pil_images") or []
                    if imgs:
                        last_img[:] = [imgs[0]]
                    elif ev.get("pil_videos") and ev["pil_videos"][0]:
                        v0 = ev["pil_videos"][0]
                        last_img[:] = [v0[0]]

            req = GenerateRequest(
                run_id=f"snip_{seed}",
                prompt=str(it["prompt"]),
                grid=1,
                steps=steps,
                guidance_scale=cfg,
                width=256,
                height=256,
                num_frames=5,
                seed=seed,
                preview_decoder="taesd" if getattr(engine, "taesd", None) else "latent_rgb",
                preview_stage="x0",
                model_id=model_key,
                capture_spatial_attn=False,
                half_step_cfg=False,
                teacache=False,
                crisp_stages=False,
            )
            try:
                engine.generate_stream(req, emit=_cap)
            except Exception:
                continue
            if last_img:
                im = last_img[0]
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                self._store(model_key, key, tier, im)
                out_all.append((key, tier, im))
                if on_snippet:
                    on_snippet(key, tier, im, elapsed_ms)

        return out_all
