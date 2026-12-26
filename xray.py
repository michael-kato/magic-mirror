"""Cross-attention interpretability and negative concept sculpting utilities providing Brain X-Ray head/layer scanning (`scan_concept_xray`), live spatial cross-attention capture (`SpatialAttentionCapture`), and closed-form negative concept LoRA sculpting (`NegativeLoRASculptor`)."""

from __future__ import annotations

import inspect
import json
import math
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import safetensors
import torch
from safetensors.torch import save_file as save_safetensors


@dataclass
class CrossAttnLayerInfo:
    index: int
    name: str
    module: torch.nn.Module
    to_q: torch.nn.Linear | None
    to_k: torch.nn.Linear
    to_v: torch.nn.Linear
    to_k_path: str
    to_v_path: str
    num_heads: int
    head_dim: int
    in_features: int
    out_features: int


@dataclass
class ConceptXRayResult:
    search_word: str
    baseline_word: str
    layer_names: list[str]
    layer_heads: list[int]
    scores_norm: np.ndarray  # [num_layers, max_heads] in [0, 1]
    scores_raw: np.ndarray  # [num_layers, max_heads]
    layer_scores: np.ndarray  # [num_layers] in [0, 1]
    top_regions: list[dict[str, Any]]


@dataclass
class SuppressionRule:
    erase: str = ""  # comma-separated unwanted word(s) / concept(s)
    target: str = ""  # neutral "" or safe neighbor concept to smooth toward
    preserve: str = ""  # optional comma-separated concepts to lock in place
    strength: float = 1.0  # 0.0 .. 1.5
    rank: int = 8
    regularization: float = 0.25
    target_layers: list[int] | None = None  # None = all cross-attn layers
    enabled: bool = True
    axis_vector: list[float] | None = None  # optional raw SVD unit vector from reverse_lens.py
    label: str = ""  # human-readable label for raw axis rules


def _get_denoiser(pipe: Any) -> torch.nn.Module | None:
    return getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)


def _get_module_device_and_dtype(mod: torch.nn.Module) -> tuple[torch.device, torch.dtype]:
    for p in mod.parameters():
        return p.device, p.dtype
    return torch.device("cpu"), torch.float32


def _svd_lowrank_to_lora(
    mat: torch.Tensor,
    max_rank: int,
    q: int | None = None,
    niter: int = 4,
    min_norm: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute rank-<=max_rank (lora_A, lora_B) via torch.svd_lowrank on mat.device."""
    if mat.numel() == 0:
        return None
    mat_f = mat.float()
    if float(mat_f.abs().max().item()) < min_norm:
        return None
    d_out, d_in = mat_f.shape
    min_dim = min(d_out, d_in)
    if min_dim == 0:
        return None
    q_eff = min(min_dim, q if q is not None else max(48, int(max_rank) + 16))
    U, S, V = torch.svd_lowrank(mat_f, q=q_eff, niter=niter)
    if S.numel() == 0 or not torch.isfinite(S[0]) or float(S[0].item()) < min_norm:
        return None
    r = min(max(1, int(max_rank)), int((S > 1e-5 * S[0]).sum().item()) or 1, S.shape[0])
    sqrt_S = torch.sqrt(S[:r])
    lora_B = (U[:, :r] * sqrt_S.unsqueeze(0)).float().cpu().contiguous()
    lora_A = (sqrt_S.unsqueeze(1) * V[:, :r].T).float().cpu().contiguous()
    return lora_A, lora_B


def _svd_from_factors(
    left: torch.Tensor,
    right: torch.Tensor,
    max_rank: int,
    min_norm: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """
    Compute exact truncated SVD factors (lora_A, lora_B) for M = left @ right.T
    without materializing dense [d_out, d_in] matrices when K < min(d_out, d_in).
    Falls back to torch.svd_lowrank if K >= min(d_out, d_in).
    """
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError(f"Expected 2D factor tensors, got {left.shape} and {right.shape}.")
    d_out, k = left.shape
    d_in, k_r = right.shape
    if k != k_r:
        raise ValueError(f"Factor inner dimensions mismatch: {k} vs {k_r}.")
    if k == 0 or d_out == 0 or d_in == 0:
        return None

    left_f = left.float()
    right_f = right.to(device=left_f.device, dtype=torch.float32)

    if k >= min(d_out, d_in):
        dense = torch.matmul(left_f, right_f.T)
        return _svd_lowrank_to_lora(dense, max_rank=max_rank, niter=4, min_norm=min_norm)

    if left_f.device.type == "cpu":
        # Float64 Gram eigendecomposition avoids unblocked LAPACK GEQRF bottlenecks on CPU
        # while maintaining full float32 precision and exact cancellation of opposing columns.
        def _orthonormalize_cpu(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            xd = mat.double()
            gram = torch.matmul(xd.T, xd)
            evals, evecs = torch.linalg.eigh(gram)
            mx = float(evals[-1].item()) if evals.numel() else 0.0
            if not math.isfinite(mx) or mx <= 0.0:
                return xd[:, :0], xd[:0, :]
            keep = evals > (1e-12 * mx)
            if not bool(keep.any().item()):
                return xd[:, :0], xd[:0, :]
            s = torch.sqrt(evals[keep])
            vk = evecs[:, keep]
            q = torch.matmul(xd, vk) / s.unsqueeze(0)
            r_mat = s.unsqueeze(1) * vk.T
            return q, r_mat

        Q_l, R_l = _orthonormalize_cpu(left_f)
        Q_r, R_r = _orthonormalize_cpu(right_f)
        if Q_l.shape[1] == 0 or Q_r.shape[1] == 0:
            return None
        core = torch.matmul(R_l, R_r.T)
        U_c, S, Vh_c = torch.linalg.svd(core, full_matrices=False)
        scale_ref = float(R_l.norm().item()) * float(R_r.norm().item())
        eff_min_norm = max(min_norm, 1e-6 * scale_ref)
        if S.numel() == 0 or not torch.isfinite(S[0]) or float(S[0].item()) < eff_min_norm:
            return None
    else:
        Q_l, R_l = torch.linalg.qr(left_f, mode="reduced")
        Q_r, R_r = torch.linalg.qr(right_f, mode="reduced")
        core = torch.matmul(R_l, R_r.T)
        U_c, S, Vh_c = torch.linalg.svd(core, full_matrices=False)
        scale_ref = float(R_l.norm().item()) * float(R_r.norm().item())
        eff_min_norm = max(min_norm, 1e-6 * scale_ref)
        if S.numel() == 0 or not torch.isfinite(S[0]) or float(S[0].item()) < eff_min_norm:
            return None

    r = min(max(1, int(max_rank)), int((S > 1e-5 * S[0]).sum().item()) or 1, S.shape[0])
    sqrt_S = torch.sqrt(S[:r])
    U = torch.matmul(Q_l, U_c[:, :r])
    Vh = torch.matmul(Vh_c[:r, :], Q_r.T)
    lora_B = (U * sqrt_S.unsqueeze(0)).float().cpu().contiguous()
    lora_A = (sqrt_S.unsqueeze(1) * Vh).float().cpu().contiguous()
    return lora_A, lora_B


def _extract_tokens(pipe: Any, text: str) -> tuple[list[str], list[bool]]:
    tokenizer = getattr(pipe, "tokenizer", None)
    if tokenizer is None:
        words = text.split() or ["<empty>"]
        return words, [True] * len(words)
    try:
        enc = tokenizer(
            text,
            padding="max_length",
            max_length=min(getattr(tokenizer, "model_max_length", 77), 256),
            truncation=True,
            return_tensors="pt",
        )
        ids = enc["input_ids"][0].tolist()
        special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
        raw_tokens = tokenizer.convert_ids_to_tokens(ids)
        clean_tokens: list[str] = []
        valid_mask: list[bool] = []
        for tid, tok in zip(ids, raw_tokens):
            tok_str = str(tok).replace("</w>", "").replace("▁", "").strip()
            is_special = tid in special_ids or tok_str in ("", "<|endoftext|>", "<|startoftext|>", "<pad>", "</s>", "<s>")
            clean_tokens.append(tok_str if tok_str else str(tok))
            valid_mask.append(not is_special)
        return clean_tokens, valid_mask
    except Exception:
        words = text.split() or ["<empty>"]
        return words, [True] * len(words)


def _extract_tokens_batch(pipe: Any, texts: list[str]) -> list[tuple[list[str], list[bool]]]:
    if not texts:
        return []
    tokenizer = getattr(pipe, "tokenizer", None)
    if tokenizer is None:
        return [
            (words, [True] * len(words))
            for words in (t.split() or ["<empty>"] for t in texts)
        ]
    try:
        enc = tokenizer(
            texts,
            padding="max_length",
            max_length=min(getattr(tokenizer, "model_max_length", 77), 256),
            truncation=True,
            return_tensors="pt",
        )
        batch_ids = enc["input_ids"]
        if batch_ids.ndim == 1:
            batch_ids = batch_ids.unsqueeze(0)
        if batch_ids.shape[0] != len(texts):
            raise ValueError("Tokenizer batch output size mismatch")
        special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
        results: list[tuple[list[str], list[bool]]] = []
        for row in batch_ids:
            ids = row.tolist()
            raw_tokens = tokenizer.convert_ids_to_tokens(ids)
            clean_tokens: list[str] = []
            valid_mask: list[bool] = []
            for tid, tok in zip(ids, raw_tokens):
                tok_str = str(tok).replace("</w>", "").replace("▁", "").strip()
                is_special = tid in special_ids or tok_str in ("", "<|endoftext|>", "<|startoftext|>", "<pad>", "</s>", "<s>")
                clean_tokens.append(tok_str if tok_str else str(tok))
                valid_mask.append(not is_special)
            results.append((clean_tokens, valid_mask))
        return results
    except Exception:
        return [_extract_tokens(pipe, t) for t in texts]


@torch.inference_mode()
def encode_text_embeddings(
    pipe: Any,
    text: str,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, list[str], list[bool]]:
    """Universally encode a text string across SD 1.5, SDXL, Wan 2.x, PixArt, Sana, SD3, FLUX."""
    if not hasattr(pipe, "encode_prompt"):
        raise ValueError(f"{pipe.__class__.__name__} has no text encoder (encode_prompt).")

    sig = inspect.signature(pipe.encode_prompt).parameters
    kwargs: dict[str, Any] = {"prompt": text}
    if "device" in sig and device is not None:
        kwargs["device"] = torch.device(device)
    if "num_images_per_prompt" in sig:
        kwargs["num_images_per_prompt"] = 1
    if "num_videos_per_prompt" in sig:
        kwargs["num_videos_per_prompt"] = 1
    if "do_classifier_free_guidance" in sig:
        kwargs["do_classifier_free_guidance"] = False
    if "max_sequence_length" in sig:
        kwargs["max_sequence_length"] = min(256, int(sig["max_sequence_length"].default or 256))

    out = pipe.encode_prompt(**kwargs)
    embeds = out[0] if isinstance(out, tuple) else out
    if embeds.ndim == 2:
        embeds = embeds.unsqueeze(0)

    tokens, valid_mask = _extract_tokens(pipe, text)
    seq_len = embeds.shape[1]
    if len(tokens) < seq_len:
        tokens = tokens + [""] * (seq_len - len(tokens))
        valid_mask = valid_mask + [False] * (seq_len - len(valid_mask))
    else:
        tokens = tokens[:seq_len]
        valid_mask = valid_mask[:seq_len]
    return embeds.detach(), tokens, valid_mask


@torch.inference_mode()
def encode_text_embeddings_batch(
    pipe: Any,
    texts: list[str],
    device: torch.device | str | None = None,
    max_batch_size: int = 16,
    progress_cb: Callable[[int, int], None] | None = None,
) -> list[tuple[torch.Tensor, list[str], list[bool]]]:
    """
    Universally encode a list of text strings in bounded chunks across Diffusers pipelines,
    inspecting `pipe.encode_prompt` once and falling back cleanly to `encode_text_embeddings`
    if a custom pipeline rejects list prompts or raises a runtime error.
    """
    if not texts:
        return []
    if not hasattr(pipe, "encode_prompt"):
        raise ValueError(f"{pipe.__class__.__name__} has no text encoder (encode_prompt).")

    sig = inspect.signature(pipe.encode_prompt).parameters
    base_kwargs: dict[str, Any] = {}
    if "device" in sig and device is not None:
        base_kwargs["device"] = torch.device(device)
    if "num_images_per_prompt" in sig:
        base_kwargs["num_images_per_prompt"] = 1
    if "num_videos_per_prompt" in sig:
        base_kwargs["num_videos_per_prompt"] = 1
    if "do_classifier_free_guidance" in sig:
        base_kwargs["do_classifier_free_guidance"] = False
    if "max_sequence_length" in sig:
        default_msl = sig["max_sequence_length"].default
        if default_msl is inspect.Parameter.empty or default_msl is None:
            default_msl = 256
        base_kwargs["max_sequence_length"] = min(256, int(default_msl))

    chunk_size = max(1, int(max_batch_size))
    results: list[tuple[torch.Tensor, list[str], list[bool]]] = []
    batched_ok = True

    for start in range(0, len(texts), chunk_size):
        if progress_cb is not None:
            progress_cb(start, len(texts))
        chunk = texts[start : start + chunk_size]
        if batched_ok:
            try:
                out = pipe.encode_prompt(prompt=chunk, **base_kwargs)
                embeds = out[0] if isinstance(out, tuple) else out
                if isinstance(embeds, torch.Tensor) and embeds.ndim == 2 and len(chunk) == 1:
                    embeds = embeds.unsqueeze(0)
                if not isinstance(embeds, torch.Tensor) or embeds.ndim != 3 or embeds.shape[0] != len(chunk):
                    raise RuntimeError(
                        f"Unexpected batched encode_prompt output shape for batch size {len(chunk)}"
                    )
                embeds = embeds.detach()
                tok_batch = _extract_tokens_batch(pipe, chunk)
                seq_len = embeds.shape[1]
                for i, (tokens, valid_mask) in enumerate(tok_batch):
                    if len(tokens) < seq_len:
                        tokens = tokens + [""] * (seq_len - len(tokens))
                        valid_mask = valid_mask + [False] * (seq_len - len(valid_mask))
                    else:
                        tokens = tokens[:seq_len]
                        valid_mask = valid_mask[:seq_len]
                    results.append((embeds[i : i + 1], tokens, valid_mask))
                continue
            except Exception:
                batched_ok = False

        for text in chunk:
            results.append(encode_text_embeddings(pipe, text, device=device))

    return results


@torch.inference_mode()
def encode_concept_vectors_batch(
    pipe: Any,
    words: list[str],
    device: torch.device | str | None = "cuda",
    *,
    max_batch_size: int = 16,
    clip_batch_size: int = 64,
    status_cb: Callable[[str], None] | None = None,
) -> tuple[list[str], torch.Tensor]:
    """
    Shared batched concept-vector encoder used by both `model_atlas` and `reverse_lens`.

    Routing order:
      1. Native pipelines (Cosmos Image and Wan 2.2) via `pipe.encode_concept_batch`.
      2. Single-encoder CLIP Diffusers pipelines via batched tokenizer + `text_encoder`.
      3. Multi-encoder Diffusers pipelines (SDXL, FLUX, SD3, PixArt, Sana) and custom
         pipelines via `encode_text_embeddings_batch` (bounded chunks of `max_batch_size=16`
         with automatic per-word fallback).

    Returns `(words, raw_mat)` where `raw_mat` is an uncentered `(N, D)` float32 CPU tensor.
    """
    word_list = list(words)
    if not word_list:
        return [], torch.empty((0, 0), dtype=torch.float32)

    # Path 1: Native pipelines (Cosmos Image & Wan 2.2) exposing encode_concept_batch
    if hasattr(pipe, "encode_concept_batch"):
        try:
            if status_cb is not None:
                status_cb(f"Encoding {len(word_list)} visual concepts through model text encoder…")
            mat_b, _ = pipe.encode_concept_batch(word_list)
            if isinstance(mat_b, torch.Tensor) and mat_b.ndim == 2 and mat_b.shape[0] == len(word_list):
                return word_list, mat_b.detach().float().cpu()
        except Exception:
            pass

    # Path 2: Single-encoder CLIP Diffusers pipeline (batched tokenizer + text_encoder)
    tok = getattr(pipe, "tokenizer", None)
    te = getattr(pipe, "text_encoder", None)
    te2 = getattr(pipe, "text_encoder_2", None)
    if tok is not None and callable(tok) and te is not None and te2 is None and hasattr(te, "parameters"):
        try:
            te_param = next(te.parameters(), None)
            if te_param is not None:
                te_dev = te_param.device
                batch_sz = max(1, int(clip_batch_size))
                pooled: list[torch.Tensor] = []
                special_ids = set(getattr(tok, "all_special_ids", []) or [])
                for start in range(0, len(word_list), batch_sz):
                    if status_cb is not None:
                        status_cb(f"Encoding concepts ({start + 1}/{len(word_list)})…")
                    chunk = word_list[start : start + batch_sz]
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
                return word_list, torch.stack(pooled, dim=0)
        except Exception:
            pass

    # Path 3: Multi-encoder Diffusers pipelines (SDXL, FLUX, SD3, PixArt, Sana) & fallback
    def _on_progress(done: int, total: int) -> None:
        if status_cb is not None:
            status_cb(f"Encoding concepts ({done + 1}/{total})…")

    batch_results = encode_text_embeddings_batch(
        pipe,
        word_list,
        device=device,
        max_batch_size=max_batch_size,
        progress_cb=_on_progress if status_cb is not None else None,
    )
    vecs: list[torch.Tensor] = []
    for emb, _toks, mask in batch_results:
        valid = [i for i, ok in enumerate(mask) if ok]
        if not valid:
            valid = [min(1, emb.shape[1] - 1)]
        vecs.append(emb[0, valid, :].float().mean(dim=0).cpu())
    return word_list, torch.stack(vecs, dim=0)


def discover_cross_attn_layers(pipe: Any, text_dim: int | None = None) -> list[CrossAttnLayerInfo]:
    """Find every text cross-attention block (UNet attn2, Wan/PixArt/Sana attn2, MMDiT add_k/v_proj)."""
    denoiser = _get_denoiser(pipe)
    if denoiser is None:
        return []

    found: list[CrossAttnLayerInfo] = []
    for name, mod in denoiser.named_modules():
        # Case A: Classic cross-attention (SD 1.5, SDXL, Wan 2.1/2.2, PixArt, Sana, AuraFlow, Hunyuan)
        # Case B: MMDiT (SD3 / FLUX) joint attention (add_k_proj, add_v_proj)
        # Case C: Cosmos DiT cross_attn (k_proj, v_proj, q_proj, n_heads)
        # Case D: Krea 2 single-stream MMDiT (wk, wv, wq, kvheads/heads)
        leaf = name.split(".")[-1]
        is_explicit_cross = leaf in ("attn2", "cross_attn") or ".attn2" in leaf
        to_k = getattr(mod, "to_k", None)
        to_v = getattr(mod, "to_v", None)
        to_q = getattr(mod, "to_q", None)
        add_k = getattr(mod, "add_k_proj", None)
        add_v = getattr(mod, "add_v_proj", None)
        k_proj = getattr(mod, "k_proj", None)
        v_proj = getattr(mod, "v_proj", None)
        q_proj = getattr(mod, "q_proj", None)
        wk = getattr(mod, "wk", None)
        wv = getattr(mod, "wv", None)
        wq = getattr(mod, "wq", None)

        k_mod: torch.nn.Linear | None = None
        v_mod: torch.nn.Linear | None = None
        q_mod: torch.nn.Linear | None = to_q if isinstance(to_q, torch.nn.Linear) else None
        k_suffix = ""
        v_suffix = ""

        if isinstance(add_k, torch.nn.Linear) and isinstance(add_v, torch.nn.Linear):
            if text_dim is None or add_k.in_features == text_dim:
                k_mod, v_mod = add_k, add_v
                k_suffix, v_suffix = "add_k_proj", "add_v_proj"
        elif isinstance(to_k, torch.nn.Linear) and isinstance(to_v, torch.nn.Linear):
            if is_explicit_cross or (text_dim is not None and to_k.in_features == text_dim and getattr(mod, "is_cross_attention", False)):
                if text_dim is None or to_k.in_features == text_dim:
                    k_mod, v_mod = to_k, to_v
                    k_suffix, v_suffix = "to_k", "to_v"
        elif is_explicit_cross and isinstance(k_proj, torch.nn.Linear) and isinstance(v_proj, torch.nn.Linear):
            if text_dim is None or k_proj.in_features == text_dim:
                k_mod, v_mod = k_proj, v_proj
                q_mod = q_proj if isinstance(q_proj, torch.nn.Linear) else None
                k_suffix, v_suffix = "k_proj", "v_proj"
        elif isinstance(wk, torch.nn.Linear) and isinstance(wv, torch.nn.Linear):
            if text_dim is None or wk.in_features == text_dim:
                k_mod, v_mod = wk, wv
                q_mod = wq if isinstance(wq, torch.nn.Linear) else None
                k_suffix, v_suffix = "wk", "wv"

        if k_mod is None or v_mod is None:
            continue

        num_heads = int(getattr(mod, "kvheads", None) or getattr(mod, "n_heads", None) or getattr(mod, "heads", None) or 8)
        out_f = int(k_mod.out_features)
        if out_f % num_heads != 0:
            num_heads = 8 if out_f % 8 == 0 else 4 if out_f % 4 == 0 else 1
        head_dim = out_f // num_heads

        short = name.replace("transformer_blocks.", "B").replace("blocks.", "B").replace("down_blocks.", "D").replace("mid_block.", "M.").replace("up_blocks.", "U")
        found.append(
            CrossAttnLayerInfo(
                index=len(found),
                name=short,
                module=mod,
                to_q=q_mod,
                to_k=k_mod,
                to_v=v_mod,
                to_k_path=f"{name}.{k_suffix}",
                to_v_path=f"{name}.{v_suffix}",
                num_heads=num_heads,
                head_dim=head_dim,
                in_features=int(k_mod.in_features),
                out_features=out_f,
            )
        )
    return found


@torch.inference_mode()
def scan_concept_xray(
    pipe: Any,
    search_word: str,
    baseline_word: str = "",
    device: str = "cuda",
) -> ConceptXRayResult:
    """
    Visually search inside the loaded diffusion model to see which layers and attention heads
    respond most strongly to `search_word` relative to `baseline_word`.
    """
    search_word = search_word.strip()
    if not search_word:
        raise ValueError("Enter a search word to X-Ray inside the model.")

    emb_word, _, mask_word = encode_text_embeddings(pipe, search_word, device=device)
    emb_base, _, mask_base = encode_text_embeddings(pipe, baseline_word, device=device)

    text_dim = int(emb_word.shape[-1])
    layers = discover_cross_attn_layers(pipe, text_dim=text_dim)
    if not layers:
        raise ValueError(f"No text cross-attention layers found in {pipe.__class__.__name__}.")

    # Pool meaningful content tokens for the search word; align baseline length
    idx_word = [i for i, ok in enumerate(mask_word) if ok]
    if not idx_word:
        idx_word = [min(1, emb_word.shape[1] - 1)]
    c_word = emb_word[0, idx_word, :].float()  # [m, D]

    idx_base = [i for i, ok in enumerate(mask_base) if ok]
    if idx_base:
        c_base_pool = emb_base[0, idx_base, :].float().mean(dim=0, keepdim=True).expand_as(c_word)
    else:
        # Compare against the same positions in the unconditional/empty prompt embedding
        c_base_pool = emb_base[0, idx_word, :].float()

    max_heads = max(layer.num_heads for layer in layers)
    scores_raw = np.zeros((len(layers), max_heads), dtype=np.float32)

    for li, layer in enumerate(layers):
        k_dev, k_dtype = _get_module_device_and_dtype(layer.to_k)
        cw = c_word.to(device=k_dev, dtype=k_dtype)
        cb = c_base_pool.to(device=k_dev, dtype=k_dtype)

        kw = layer.to_k(cw).float().view(-1, layer.num_heads, layer.head_dim)
        kb = layer.to_k(cb).float().view(-1, layer.num_heads, layer.head_dim)

        v_dev, v_dtype = _get_module_device_and_dtype(layer.to_v)
        cw_v = c_word.to(device=v_dev, dtype=v_dtype)
        cb_v = c_base_pool.to(device=v_dev, dtype=v_dtype)
        vw = layer.to_v(cw_v).float().view(-1, layer.num_heads, layer.head_dim)
        vb = layer.to_v(cb_v).float().view(-1, layer.num_heads, layer.head_dim)

        # Normalized concept delta energy per head
        dk = (kw - kb).norm(dim=-1).mean(dim=0)  # [H]
        dv = (vw - vb).norm(dim=-1).mean(dim=0)  # [H]
        bk = kb.norm(dim=-1).mean(dim=0) + 1e-4
        bv = vb.norm(dim=-1).mean(dim=0) + 1e-4
        head_energy = ((dk / bk) + (dv / bv)).cpu().numpy()
        scores_raw[li, : layer.num_heads] = head_energy

    # Robust 5th–99th percentile normalization so hot spots pop visually
    nonzero = scores_raw[scores_raw > 0]
    if nonzero.size > 0:
        lo = float(np.percentile(nonzero, 5))
        hi = float(np.percentile(nonzero, 99))
        denom = max(hi - lo, 1e-6)
        scores_norm = np.clip((scores_raw - lo) / denom, 0.0, 1.0)
    else:
        scores_norm = np.zeros_like(scores_raw)

    layer_scores = np.array(
        [float(scores_norm[i, : layers[i].num_heads].mean()) for i in range(len(layers))],
        dtype=np.float32,
    )

    flat_regions: list[dict[str, Any]] = []
    for li, layer in enumerate(layers):
        for hi_idx in range(layer.num_heads):
            flat_regions.append(
                {
                    "layer_idx": li,
                    "layer_name": layer.name,
                    "head_idx": hi_idx,
                    "score": float(scores_norm[li, hi_idx]),
                    "raw": float(scores_raw[li, hi_idx]),
                }
            )
    flat_regions.sort(key=lambda r: r["score"], reverse=True)

    return ConceptXRayResult(
        search_word=search_word,
        baseline_word=baseline_word,
        layer_names=[l.name for l in layers],
        layer_heads=[l.num_heads for l in layers],
        scores_norm=scores_norm,
        scores_raw=scores_raw,
        layer_scores=layer_scores,
        top_regions=flat_regions[:24],
    )


class SpatialAttentionCapture:
    """
    Lightweight DAAM-style cross-attention attribution hook.
    Captures word-to-pixel spatial heatmaps for each token in the active prompt during generation.
    """

    def __init__(self, pipe: Any, prompt: str, batch_size: int = 1, map_size: int = 32) -> None:
        self.pipe = pipe
        self.prompt = prompt
        self.batch_size = max(1, batch_size)
        self.map_size = map_size
        self.tokens, self.valid_mask = _extract_tokens(pipe, prompt)
        self._handles: list[Any] = []
        self._q_cache: dict[int, torch.Tensor] = {}
        self._accum: torch.Tensor | None = None  # [batch, seq_k, map_size, map_size]
        self._count: int = 0

    def __enter__(self) -> SpatialAttentionCapture:
        layers = discover_cross_attn_layers(self.pipe)
        # Sample up to 10 middle/representative layers to keep overhead negligible
        if len(layers) > 10:
            step = max(1, len(layers) // 10)
            chosen = layers[::step][:10]
        else:
            chosen = layers

        for layer in chosen:
            if layer.to_q is None:
                continue
            li = layer.index
            num_heads = layer.num_heads
            head_dim = layer.head_dim

            def make_q_hook(idx: int):
                def _q_hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
                    if isinstance(out, torch.Tensor) and out.ndim == 3:
                        # Take conditional slice if CFG doubled batch
                        b = out.shape[0]
                        q_cond = out[b - self.batch_size :] if b >= self.batch_size else out
                        self._q_cache[idx] = q_cond.detach()
                return _q_hook

            def make_k_hook(idx: int, n_h: int, d_h: int):
                def _k_hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
                    q_cond = self._q_cache.pop(idx, None)
                    if q_cond is None or not isinstance(out, torch.Tensor) or out.ndim != 3:
                        return
                    try:
                        with torch.no_grad():
                            b = out.shape[0]
                            k_cond = out[b - self.batch_size :] if b >= self.batch_size else out
                            if q_cond.shape[0] != k_cond.shape[0]:
                                return
                            bs, seq_q, dim = q_cond.shape
                            seq_k = k_cond.shape[1]
                            if dim != n_h * d_h or seq_q < 4:
                                return
                            # Skip huge video sequences (>16k tokens) to keep GPU memory tiny
                            if seq_q * seq_k > 16384 * 128:
                                return

                            qh = q_cond.float().view(bs, seq_q, n_h, d_h).transpose(1, 2)
                            kh = k_cond.float().view(bs, seq_k, n_h, d_h).transpose(1, 2)
                            scale = 1.0 / math.sqrt(d_h)
                            logits = torch.matmul(qh, kh.transpose(-1, -2)) * scale
                            probs = torch.softmax(logits, dim=-1).mean(dim=1)  # [bs, seq_q, seq_k]

                            side = int(round(math.sqrt(seq_q)))
                            if side * side != seq_q:
                                return
                            # [bs, seq_k, side, side] -> interpolate to [bs, seq_k, map_size, map_size]
                            maps = probs.transpose(1, 2).reshape(bs, seq_k, side, side)
                            maps = torch.nn.functional.interpolate(
                                maps,
                                size=(self.map_size, self.map_size),
                                mode="bilinear",
                                align_corners=False,
                            )
                            maps = maps.detach()
                            if self._accum is None:
                                self._accum = maps
                                self._count += 1
                            elif self._accum.shape == maps.shape:
                                if maps.device != self._accum.device:
                                    maps = maps.to(self._accum.device)
                                self._accum.add_(maps)
                                self._count += 1
                    except Exception:
                        pass
                return _k_hook

            self._handles.append(layer.to_q.register_forward_hook(make_q_hook(li)))
            self._handles.append(layer.to_k.register_forward_hook(make_k_hook(li, num_heads, head_dim)))
        return self

    def __exit__(self, *exc: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._q_cache.clear()
        if exc and exc[0] is not None:
            self._accum = None
            self._count = 0

    def build_token_maps(self) -> list[dict[str, Any]]:
        """Return list of {token, token_idx, maps: [batch, H, W] normalized 0..1}."""
        if self._accum is None or self._count == 0:
            return []
        avg = (self._accum / float(self._count)).detach().cpu().numpy()  # [B, seq_k, H, W]
        seq_k = avg.shape[1]
        out: list[dict[str, Any]] = []
        for ti in range(min(seq_k, len(self.tokens))):
            if not self.valid_mask[ti]:
                continue
            word = self.tokens[ti]
            m = avg[:, ti, :, :]  # [B, H, W]
            # Normalize per tile for clean overlay rendering
            normed = np.zeros_like(m, dtype=np.float32)
            for bi in range(m.shape[0]):
                lo = float(m[bi].min())
                hi = float(m[bi].max())
                normed[bi] = (m[bi] - lo) / max(hi - lo, 1e-6)
            out.append({"token": word, "token_idx": ti, "maps": normed})
        return out


class NegativeLoRASculptor:
    """
    Combines:
      1) Closed-form Woodbury UCE Negative Concept LoRA (ΔW = B @ A, exportable as .safetensors)
      2) Interactive Strictly-Negative Head/Region Dampening (scale in [0, 1], zero or smooth-to-neighbors)
    Attached non-destructively via PyTorch forward hooks so base weights are never corrupted.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.rules: list[SuppressionRule] = []
        self.lora_weights: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}  # module_path -> (A [r, in], B [out, r])
        self.global_lora_scale: float = 1.0
        self.lora_enabled: bool = True

        # Strictly negative head dampening: (layer_idx, head_idx) -> scale in [0.0, 1.0]
        self.head_scales: dict[tuple[int, int], float] = {}
        self.dampen_mode: str = "neighbors"  # "neighbors" (smooth toward sibling heads) | "zero"
        self.dampen_enabled: bool = True

        self._attached_pipe: Any = None
        self._handles: list[Any] = []
        self._layers_cache: list[CrossAttnLayerInfo] = []

    def add_rule(self, rule: SuppressionRule) -> None:
        with self._lock:
            self.rules.append(rule)

    def remove_rule(self, index: int) -> SuppressionRule | None:
        with self._lock:
            if 0 <= index < len(self.rules):
                return self.rules.pop(index)
            return None

    def pop_last_rule(self) -> SuppressionRule | None:
        with self._lock:
            if self.rules:
                return self.rules.pop()
            return None

    def clear_rules(self) -> int:
        with self._lock:
            count = len(self.rules)
            self.rules.clear()
            return count

    def clear_lora_weights(self) -> None:
        with self._lock:
            self.lora_weights.clear()

    def set_global_lora_scale(self, scale: float) -> float:
        with self._lock:
            self.global_lora_scale = float(scale)
            return self.global_lora_scale

    def set_dampen_settings(self, *, mode: str | None = None, enabled: bool | None = None) -> None:
        with self._lock:
            if mode is not None and mode in ("neighbors", "zero"):
                self.dampen_mode = str(mode)
            if enabled is not None:
                self.dampen_enabled = bool(enabled)

    def set_enabled_flags(
        self,
        *,
        lora_enabled: bool | None = None,
        dampen_enabled: bool | None = None,
    ) -> tuple[bool, bool]:
        with self._lock:
            prev = (self.lora_enabled, self.dampen_enabled)
            if lora_enabled is not None:
                self.lora_enabled = bool(lora_enabled)
            if dampen_enabled is not None:
                self.dampen_enabled = bool(dampen_enabled)
            return prev

    def has_attached_hooks(self) -> bool:
        with self._lock:
            return bool(self._handles)

    def get_rules(self) -> list[SuppressionRule]:
        with self._lock:
            return list(self.rules)

    def get_head_scales(self) -> dict[tuple[int, int], float]:
        with self._lock:
            return dict(self.head_scales)

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "rules": list(self.rules),
                "head_scales": dict(self.head_scales),
                "dampen_mode": self.dampen_mode,
                "dampen_enabled": self.dampen_enabled,
                "global_lora_scale": self.global_lora_scale,
                "lora_enabled": self.lora_enabled,
                "has_hooks": bool(self._handles),
                "num_lora_modules": len(self.lora_weights),
            }

    def clear_hooks(self) -> None:
        with self._lock:
            for h in self._handles:
                h.remove()
            self._handles.clear()
            self._attached_pipe = None
            self._layers_cache.clear()

    def set_head_scale(self, layer_idx: int, head_idx: int, scale: float) -> None:
        # Strictly negative enforcement: clamp to [0.0, 1.0]
        s = max(0.0, min(1.0, float(scale)))
        with self._lock:
            if s >= 0.999:
                self.head_scales.pop((layer_idx, head_idx), None)
            else:
                self.head_scales[(layer_idx, head_idx)] = s

    def reset_head_scales(self, *, reattach: bool = True) -> None:
        with self._lock:
            self.head_scales.clear()
            if reattach and self._attached_pipe is not None and self._handles:
                self.attach(self._attached_pipe)

    def auto_shrink_hot_regions(self, xray: ConceptXRayResult, top_percent: float = 12.0, target_scale: float = 0.2) -> int:
        """Strictly shrink the hottest X-Ray heads to `target_scale` in [0, 1]."""
        target_scale = max(0.0, min(1.0, float(target_scale)))
        all_cells: list[tuple[float, int, int]] = []
        for li, n_h in enumerate(xray.layer_heads):
            for hi in range(n_h):
                all_cells.append((float(xray.scores_norm[li, hi]), li, hi))
        all_cells.sort(reverse=True)
        k = max(1, int(round(len(all_cells) * (top_percent / 100.0))))
        with self._lock:
            for _, li, hi in all_cells[:k]:
                self.set_head_scale(li, hi, target_scale)
        return k

    @torch.inference_mode()
    def rebuild_negative_lora(self, pipe: Any, device: str = "cuda") -> dict[str, Any]:
        """
        Compute exact closed-form low-rank Negative LoRA via orthogonal concept subspace projection.
        Guarantees zero distortion on BOS/EOS, neutral language anchors, and user-preserved concepts:
          - Neutral erasure (target == ""): ΔW = -α (W U) U^T  (strictly negative rank-r contraction)
          - Neighbor smooth (target != ""): ΔW =  α (W (c_tgt - c_bad)) u^T / (u^T c_bad)
        Runs in < 1 second with zero training loop.
        """
        with self._lock:
            return self._rebuild_negative_lora_locked(pipe, device=device)

    def _rebuild_negative_lora_locked(self, pipe: Any, device: str = "cuda") -> dict[str, Any]:
        self.lora_weights.clear()
        active_rules = [r for r in self.rules if r.enabled and (r.erase.strip() or r.axis_vector is not None)]
        if not active_rules:
            self.attach(pipe)
            return {"num_layers": 0, "num_tensors": 0, "active_rules": 0}

        # Build default neutral anchor bank so BOS/EOS and general language stay in the nullspace of ΔW
        neutral_prompts = ["", "a", "the", "photo", "image", "object", "scene", "background", "light", "texture"]
        anchor_vecs: list[torch.Tensor] = []
        text_dim: int | None = None
        for nprompt in neutral_prompts:
            emb_n, _, mask_n = encode_text_embeddings(pipe, nprompt, device=device)
            text_dim = int(emb_n.shape[-1])
            if nprompt == "":
                # Include BOS (idx 0) and EOS/pad (idx 1 and last) of empty prompt
                anchor_vecs.append(emb_n[0, 0:2, :].float().cpu())
                anchor_vecs.append(emb_n[0, -1:, :].float().cpu())
            else:
                idx_n = [i for i, ok in enumerate(mask_n) if ok]
                if idx_n:
                    anchor_vecs.append(emb_n[0, idx_n, :].float().cpu())
                # Also include EOS summary token of neutral prompt
                eos_i = min(emb_n.shape[1] - 1, (idx_n[-1] + 1) if idx_n else 1)
                anchor_vecs.append(emb_n[0, eos_i : eos_i + 1, :].float().cpu())
        base_anchors = torch.cat(anchor_vecs, dim=0)  # [M_anchor, D]

        encoded_rules: list[dict[str, Any]] = []
        for rule in active_rules:
            erase_terms = [t.strip() for t in rule.erase.split(",") if t.strip()]
            preserve_terms = [t.strip() for t in rule.preserve.split(",") if t.strip()]
            target_text = rule.target.strip()

            pres_vecs = [base_anchors]
            for pterm in preserve_terms:
                emb_p, _, mask_p = encode_text_embeddings(pipe, pterm, device=device)
                idx_p = [i for i, ok in enumerate(mask_p) if ok]
                if idx_p:
                    pres_vecs.append(emb_p[0, idx_p, :].float().cpu())
                    eos_p = min(emb_p.shape[1] - 1, idx_p[-1] + 1)
                    pres_vecs.append(emb_p[0, eos_p : eos_p + 1, :].float().cpu())
            P_mat = torch.cat(pres_vecs, dim=0)  # [N_p, D]
            # Orthonormal basis Q_pres [D, k_p] spanning preserved + neutral subspace
            _, s_p, vh_p = torch.linalg.svd(P_mat, full_matrices=False)
            keep_p = int((s_p > 1e-3 * s_p[0]).sum().item()) or 1
            Q_pres = vh_p[:keep_p, :].T  # [D, k_p]

            if rule.axis_vector is not None:
                raw_ax = torch.tensor(rule.axis_vector, dtype=torch.float32).view(1, -1).cpu()
                if text_dim is not None and raw_ax.shape[1] != text_dim:
                    continue
                ax_perp = raw_ax - (raw_ax @ Q_pres) @ Q_pres.T
                ax_norm = ax_perp.norm()
                if float(ax_norm.item()) < 1e-5:
                    ax_perp = raw_ax
                    ax_norm = ax_perp.norm().clamp(min=1e-6)
                u_bad = (ax_perp / ax_norm).T  # [D, 1]
                encoded_rules.append(
                    {
                        "rule": rule,
                        "U_bad": u_bad,
                        "C_bad_mean": u_bad.T,
                        "tgt_vec": None,
                    }
                )
                continue

            tgt_vec: torch.Tensor | None = None
            if target_text:
                emb_t, _, mask_t = encode_text_embeddings(pipe, target_text, device=device)
                idx_t = [i for i, ok in enumerate(mask_t) if ok]
                tgt_vec = (
                    emb_t[0, idx_t, :].float().cpu().mean(dim=0, keepdim=True)
                    if idx_t
                    else emb_t[0, 1:2, :].float().cpu()
                )  # [1, D]

            bad_vecs: list[torch.Tensor] = []
            for term in erase_terms:
                emb_e, _, mask_e = encode_text_embeddings(pipe, term, device=device)
                idx_e = [i for i, ok in enumerate(mask_e) if ok]
                if not idx_e:
                    idx_e = [min(1, emb_e.shape[1] - 1)]
                bad_vecs.append(emb_e[0, idx_e, :].float().cpu())
                # Include EOS summary vector of the erased concept (orthogonalized against neutral EOS)
                eos_e = min(emb_e.shape[1] - 1, idx_e[-1] + 1)
                bad_vecs.append(emb_e[0, eos_e : eos_e + 1, :].float().cpu())
            C_bad = torch.cat(bad_vecs, dim=0)  # [m, D]

            # Project C_bad orthogonal to Q_pres so preserved/neutral tokens are completely untouched
            C_perp = C_bad - (C_bad @ Q_pres) @ Q_pres.T  # [m, D]
            _, s_b, vh_b = torch.linalg.svd(C_perp, full_matrices=False)
            keep_b = min(int(rule.rank), int((s_b > 1e-2 * s_b[0]).sum().item()) or 1, vh_b.shape[0])
            U_bad = vh_b[:keep_b, :].T  # [D, r_b] orthonormal columns, U_bad^T Q_pres == 0

            encoded_rules.append(
                {
                    "rule": rule,
                    "U_bad": U_bad,  # [D, r_b]
                    "C_bad_mean": C_bad.mean(dim=0, keepdim=True),  # [1, D]
                    "tgt_vec": tgt_vec,  # [1, D] or None
                }
            )

        layers = discover_cross_attn_layers(pipe, text_dim=text_dim)
        if not layers:
            raise ValueError(f"No cross-attention projections found in {pipe.__class__.__name__}.")

        for layer in layers:
            for proj_mod, proj_path in ((layer.to_k, layer.to_k_path), (layer.to_v, layer.to_v_path)):
                matching = [
                    er
                    for er in encoded_rules
                    if er["rule"].target_layers is None or layer.index in er["rule"].target_layers
                ]
                if not matching:
                    continue

                W = proj_mod.weight.detach()  # [d_out, d_in] on weight device
                if not W.is_floating_point():
                    W = W.float()
                d_out, d_in = W.shape
                w_dev = W.device
                w_dtype = W.dtype
                left_blocks: list[torch.Tensor] = []
                right_blocks: list[torch.Tensor] = []
                max_rank = 4

                for er in matching:
                    rule: SuppressionRule = er["rule"]
                    max_rank = max(max_rank, int(rule.rank))
                    U_bad: torch.Tensor = er["U_bad"]  # [d_in, r_b]
                    if U_bad.shape[0] != d_in:
                        continue
                    alpha = float(rule.strength)
                    if abs(alpha) < 1e-12:
                        continue
                    tgt_vec = er["tgt_vec"]

                    if tgt_vec is None:
                        # Strictly negative contraction on the orthogonal concept subspace:
                        # (W + ΔW) u = (1 - α) W u, while (W + ΔW) c_pres = W c_pres identically!
                        u_dev = U_bad.to(device=w_dev, dtype=w_dtype)
                        wu = torch.matmul(W, u_dev).float()  # [d_out, r_b]
                        left_blocks.append(-alpha * wu)
                        right_blocks.append(U_bad.to(device=w_dev, dtype=torch.float32))
                    else:
                        # Smooth neighbor steering: push the unique orthogonal concept direction toward target
                        u0 = U_bad[:, 0:1]  # primary orthogonal direction [d_in, 1]
                        c_mean = er["C_bad_mean"]  # [1, d_in]
                        proj_mag = float((c_mean @ u0).item())
                        if abs(proj_mag) < 1e-4:
                            proj_mag = 1.0 if proj_mag >= 0 else -1.0
                        diff_in = (tgt_vec - c_mean).T.to(device=w_dev, dtype=w_dtype)  # [d_in, 1]
                        diff_out = torch.matmul(W, diff_in).float()  # [d_out, 1]
                        # Clamp step scale so it stays well-conditioned and smooth
                        denom = math.copysign(max(abs(proj_mag), 1.0), proj_mag)
                        left_blocks.append(alpha * diff_out)
                        right_blocks.append((u0 / denom).to(device=w_dev, dtype=torch.float32))

                if not left_blocks:
                    continue
                left = torch.cat(left_blocks, dim=1)  # [d_out, K]
                right = torch.cat(right_blocks, dim=1)  # [d_in, K]
                factors = _svd_from_factors(left, right, max_rank=max_rank, min_norm=1e-7)
                if factors is None:
                    continue
                self.lora_weights[proj_path] = factors

        self.attach(pipe)
        return {
            "num_layers": len(layers),
            "num_tensors": len(self.lora_weights),
            "active_rules": len(active_rules),
        }

    def attach(self, pipe: Any) -> None:
        """Attach non-destructive forward hooks for Negative LoRA + Head Dampening when active."""
        with self._lock:
            self.clear_hooks()
            if pipe is None:
                return
            self._attached_pipe = pipe

            has_active_lora = (
                bool(self.lora_weights)
                and self.lora_enabled
                and abs(self.global_lora_scale) >= 1e-6
            )
            active_dampen_layers = (
                {li for (li, _h), s in self.head_scales.items() if s < 0.999}
                if (self.dampen_enabled and self.head_scales)
                else set()
            )
            has_active_dampen = bool(active_dampen_layers)

            if not has_active_lora and not has_active_dampen:
                return

            denoiser = _get_denoiser(pipe)
            if denoiser is None:
                return

            # 1) Negative Concept LoRA hooks on every targeted Linear projection
            if has_active_lora:
                mod_by_path = dict(denoiser.named_modules())
                for path, (lora_A, lora_B) in self.lora_weights.items():
                    mod = mod_by_path.get(path)
                    if mod is None:
                        continue

                    cached_ab: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

                    def make_lora_hook(a_cpu: torch.Tensor, b_cpu: torch.Tensor, cache: dict[str, Any]):
                        def _hook(_m: Any, inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
                            with self._lock:
                                lora_enabled = self.lora_enabled
                                scale = self.global_lora_scale
                            if not lora_enabled or abs(scale) < 1e-6 or not inp:
                                return out
                            x = inp[0]
                            if not isinstance(x, torch.Tensor):
                                return out
                            key = f"{x.device}_{x.dtype}"
                            pair = cache.get(key)
                            if pair is None:
                                pair = (
                                    a_cpu.to(device=x.device, dtype=x.dtype),
                                    b_cpu.to(device=x.device, dtype=x.dtype),
                                )
                                cache[key] = pair
                            a_d, b_d = pair
                            delta = torch.matmul(torch.matmul(x, a_d.T), b_d.T)
                            return out + (scale * delta)
                        return _hook

                    self._handles.append(mod.register_forward_hook(make_lora_hook(lora_A, lora_B, cached_ab)))

            # 2) Strictly-Negative Head Dampening hooks only on cross-attn `to_v` layers with active scales
            if has_active_dampen:
                self._layers_cache = discover_cross_attn_layers(pipe)
                for layer in self._layers_cache:
                    li = layer.index
                    if li not in active_dampen_layers:
                        continue
                    n_h = layer.num_heads
                    d_h = layer.head_dim

                    def make_dampen_hook(layer_i: int, num_h: int, head_d: int):
                        def _dh(_m: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                            with self._lock:
                                if not self.dampen_enabled or not self.head_scales:
                                    return out
                                scales_for_layer = [self.head_scales.get((layer_i, h), 1.0) for h in range(num_h)]
                                dampen_mode = self.dampen_mode
                            if all(s >= 0.999 for s in scales_for_layer):
                                return out
                            if not isinstance(out, torch.Tensor) or out.shape[-1] != num_h * head_d:
                                return out
                            orig_shape = out.shape
                            v = out.view(*orig_shape[:-1], num_h, head_d)
                            s_vec = torch.tensor(scales_for_layer, device=v.device, dtype=v.dtype).view(
                                *([1] * (v.ndim - 2)), num_h, 1
                            )
                            if dampen_mode == "neighbors":
                                # Smooth shrunk heads toward the weighted mean of healthy sibling heads in the same layer
                                weights = s_vec.clamp(min=0.05)
                                neighbor_mean = (v * weights).sum(dim=-2, keepdim=True) / weights.sum(dim=-2, keepdim=True)
                                v_new = v * s_vec + neighbor_mean * (1.0 - s_vec)
                            else:
                                v_new = v * s_vec
                            return v_new.reshape(orig_shape)
                        return _dh

                    self._handles.append(layer.to_v.register_forward_hook(make_dampen_hook(li, n_h, d_h)))

    def save_lora(self, path: str | Path, model_id: str = "", bake_head_dampening: bool = True) -> Path:
        """Export the active Negative Concept LoRA (+ optional baked head dampening) as .safetensors."""
        with self._lock:
            return self._save_lora_locked(path, model_id=model_id, bake_head_dampening=bake_head_dampening)

    def _save_lora_locked(self, path: str | Path, model_id: str = "", bake_head_dampening: bool = True) -> Path:
        out_path = Path(path)
        if out_path.suffix.lower() != ".safetensors":
            out_path = out_path.with_suffix(".safetensors")

        tensors: dict[str, torch.Tensor] = {}
        for mod_path, (a, b) in self.lora_weights.items():
            tensors[f"{mod_path}.lora_A.weight"] = a.float().cpu().contiguous()
            tensors[f"{mod_path}.lora_B.weight"] = (b.float() * self.global_lora_scale).cpu().contiguous()

        # Optionally bake strictly-negative head shrinkage into low-rank to_v LoRA matrices
        if bake_head_dampening and self.head_scales:
            if not self._layers_cache and self._attached_pipe is not None:
                self._layers_cache = discover_cross_attn_layers(self._attached_pipe)
            with torch.inference_mode():
                for layer in self._layers_cache:
                    scales = [self.head_scales.get((layer.index, h), 1.0) for h in range(layer.num_heads)]
                    dampened_heads = [(h, s) for h, s in enumerate(scales) if s < 0.999]
                    if not dampened_heads:
                        continue

                    W_v = layer.to_v.weight.detach()  # [H*d_h, d_in] on weight device
                    d_out, d_in = W_v.shape
                    w_dev = W_v.device
                    k_a = f"{layer.to_v_path}.lora_A.weight"
                    k_b = f"{layer.to_v_path}.lora_B.weight"
                    has_existing = k_a in tensors and k_b in tensors
                    existing_rank = int(tensors[k_a].shape[0]) if has_existing else 0
                    m_damp = len(dampened_heads) * layer.head_dim

                    factors: tuple[torch.Tensor, torch.Tensor] | None
                    if m_damp + existing_rank <= 256:
                        row_slices: list[torch.Tensor] = []
                        row_indices_list: list[torch.Tensor] = []
                        for h, s in dampened_heads:
                            r0, r1 = h * layer.head_dim, (h + 1) * layer.head_dim
                            row_slices.append(-(1.0 - s) * W_v[r0:r1, :].float())
                            row_indices_list.append(torch.arange(r0, r1, device=w_dev, dtype=torch.long))
                        M_damp = torch.cat(row_slices, dim=0)  # [m_damp, d_in]
                        row_idx = torch.cat(row_indices_list, dim=0)  # [m_damp]

                        if not has_existing:
                            U_c, S, Vh = torch.linalg.svd(M_damp, full_matrices=False)
                            if S.numel() == 0 or not torch.isfinite(S[0]) or float(S[0].item()) < 1e-7:
                                factors = None
                            else:
                                r = min(32, int((S > 1e-5 * S[0]).sum().item()) or 1, S.shape[0])
                                sq = torch.sqrt(S[:r])
                                lora_B = torch.zeros((d_out, r), dtype=torch.float32, device=w_dev)
                                lora_B[row_idx, :] = U_c[:, :r] * sq.unsqueeze(0)
                                lora_A = sq.unsqueeze(1) * Vh[:r, :]
                                factors = (
                                    lora_A.float().cpu().contiguous(),
                                    lora_B.float().cpu().contiguous(),
                                )
                        else:
                            E_damp = torch.zeros((d_out, m_damp), dtype=torch.float32, device=w_dev)
                            E_damp[row_idx, torch.arange(m_damp, device=w_dev, dtype=torch.long)] = 1.0
                            a_exist = tensors[k_a].to(device=w_dev, dtype=torch.float32)
                            b_exist = tensors[k_b].to(device=w_dev, dtype=torch.float32)
                            left = torch.cat([E_damp, b_exist], dim=1)  # [d_out, m_damp + existing_rank]
                            right = torch.cat([M_damp.T, a_exist.T], dim=1)  # [d_in, m_damp + existing_rank]
                            factors = _svd_from_factors(left, right, max_rank=32, min_norm=1e-7)
                    else:
                        shrink = torch.zeros((d_out, d_in), dtype=torch.float32, device=w_dev)
                        for h, s in dampened_heads:
                            r0, r1 = h * layer.head_dim, (h + 1) * layer.head_dim
                            shrink[r0:r1, :] = -(1.0 - s) * W_v[r0:r1, :].float()
                        if has_existing:
                            a_exist = tensors[k_a].to(device=w_dev, dtype=torch.float32)
                            b_exist = tensors[k_b].to(device=w_dev, dtype=torch.float32)
                            shrink.addmm_(b_exist, a_exist)
                        factors = _svd_lowrank_to_lora(
                            shrink,
                            max_rank=32,
                            q=min(48, min(d_out, d_in)),
                            niter=4,
                            min_norm=1e-7,
                        )

                    if factors is None:
                        tensors.pop(k_a, None)
                        tensors.pop(k_b, None)
                    else:
                        tensors[k_a], tensors[k_b] = factors

        if not tensors:
            raise ValueError("No active Negative LoRA rules or shrunk X-Ray regions to export.")

        metadata = {
            "format": "magic-mirror-negative-lora-v1",
            "model_id": model_id,
            "rules": json.dumps([asdict(r) for r in self.rules]),
            "dampen_mode": self.dampen_mode,
            "head_scales": json.dumps({f"{k[0]}:{k[1]}": v for k, v in self.head_scales.items()}),
        }
        save_safetensors(tensors, str(out_path), metadata=metadata)
        return out_path

    def load_lora(self, path: str | Path, pipe: Any) -> dict[str, Any]:
        """Load a previously exported Negative Concept LoRA .safetensors file and attach it."""
        in_path = Path(path)
        tensors: dict[str, torch.Tensor] = {}
        metadata: dict[str, str] = {}
        with safetensors.safe_open(str(in_path), framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
            for key in f.keys():
                tensors[key] = f.get_tensor(key)

        with self._lock:
            self.lora_weights.clear()
            self.rules.clear()
            self.head_scales.clear()

            pairs: dict[str, dict[str, torch.Tensor]] = {}
            for key, tensor in tensors.items():
                if key.endswith(".lora_A.weight"):
                    base = key[: -len(".lora_A.weight")]
                    pairs.setdefault(base, {})["A"] = tensor.float().cpu()
                elif key.endswith(".lora_B.weight"):
                    base = key[: -len(".lora_B.weight")]
                    pairs.setdefault(base, {})["B"] = tensor.float().cpu()
            for base, d in pairs.items():
                if "A" in d and "B" in d:
                    self.lora_weights[base] = (d["A"], d["B"])

            if "rules" in metadata:
                try:
                    raw_rules = json.loads(metadata["rules"])
                    if isinstance(raw_rules, list):
                        valid_fields = {f.name for f in fields(SuppressionRule)}
                        for item in raw_rules:
                            if isinstance(item, dict):
                                filtered = {k: v for k, v in item.items() if k in valid_fields}
                                self.rules.append(SuppressionRule(**filtered))
                except (ValueError, TypeError, json.JSONDecodeError):
                    pass

            dampen_mode = metadata.get("dampen_mode")
            if dampen_mode in ("neighbors", "zero"):
                self.dampen_mode = str(dampen_mode)

            if "head_scales" in metadata:
                try:
                    raw_scales = json.loads(metadata["head_scales"])
                    if isinstance(raw_scales, dict):
                        for key_str, val in raw_scales.items():
                            parts = str(key_str).split(":")
                            if len(parts) != 2:
                                continue
                            try:
                                li, hi = int(parts[0]), int(parts[1])
                                self.set_head_scale(li, hi, float(val))
                            except (ValueError, TypeError):
                                continue
                except (ValueError, TypeError, json.JSONDecodeError):
                    pass

            self.global_lora_scale = 1.0
            self.lora_enabled = True
            self.attach(pipe)
            return {
                "loaded_modules": len(self.lora_weights),
                "loaded_rules": len(self.rules),
                "loaded_head_scales": len(self.head_scales),
                "path": str(in_path),
            }
