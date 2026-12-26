"""Cross-attention interpretability and negative concept sculpting utilities providing Brain X-Ray head/layer scanning (`scan_concept_xray`), live spatial cross-attention capture (`SpatialAttentionCapture`), and closed-form negative concept LoRA sculpting (`NegativeLoRASculptor`)."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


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


from lora_sculptor import NegativeLoRASculptor  # noqa: E402, F401
