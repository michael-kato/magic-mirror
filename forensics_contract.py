"""Typed forensics capability descriptor, backend adapter protocol, and Diffusers adapter.

Establishes a single introspection boundary between forensics tools (`xray.py`,
`model_atlas.py`, `reverse_lens.py`, `prompt_probe.py`, `model_forensics.py`,
and UI guards in `magic_mirror.py`) and all model backends (`NativeLocalPipelineFacade`,
`ExternalPipelineFacade`, `HostedPipelineFacade`, and Hugging Face `diffusers`
pipelines).
"""
from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import torch
    from PIL import Image


_CLEAN_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z\-']{2,20}$")


class UnsupportedForensicsCapabilityError(RuntimeError):
    """Raised when a backend does not support a requested forensics capability."""

    def __init__(
        self,
        capability: str,
        backend: str,
        message: str | None = None,
    ) -> None:
        self.capability = capability
        self.backend = backend
        if message:
            full_msg = message
        else:
            full_msg = f"{backend} does not support forensics capability '{capability}'."
        super().__init__(full_msg)


@dataclass
class CrossAttnLayerInfo:
    index: int
    name: str
    module: Any  # torch.nn.Module
    to_q: Any  # torch.nn.Linear | None
    to_k: Any  # torch.nn.Linear
    to_v: Any  # torch.nn.Linear
    to_k_path: str
    to_v_path: str
    num_heads: int
    head_dim: int
    in_features: int
    out_features: int


@dataclass(frozen=True)
class ForensicsCapabilities:
    """Explicit capability flags and latent geometry metadata for a loaded backend."""

    supports_weight_inspection: bool = False
    supports_text_encoding: bool = False
    supports_vocab_embeddings: bool = False
    supports_native_snippets: bool = False
    supports_concept_batch: bool = False
    is_video: bool = False
    is_hosted: bool = False
    latent_channels: int = 0
    latent_downsample: int = 8
    backend_name: str = ""
    unavailable_reason: str = ""


_CAPABILITY_ATTR_MAP: dict[str, tuple[str, str]] = {
    "weight_inspection": ("supports_weight_inspection", "local weight inspection"),
    "text_encoding": ("supports_text_encoding", "text encoding"),
    "vocab_embeddings": ("supports_vocab_embeddings", "raw vocabulary embeddings"),
    "native_snippets": ("supports_native_snippets", "native snippet rendering"),
    "concept_batch": ("supports_concept_batch", "batched concept encoding"),
}


@runtime_checkable
class ForensicsBackendAdapter(Protocol):
    """Typed introspection and micro-rendering protocol implemented by backend adapters."""

    def capabilities(self) -> ForensicsCapabilities: ...

    def get_device(self) -> torch.device | None: ...

    def get_denoiser(self) -> torch.nn.Module | None: ...

    def discover_cross_attn_layers(
        self, text_dim: int | None = None
    ) -> list[CrossAttnLayerInfo]: ...

    def extract_tokens(self, text: str) -> tuple[list[str], list[bool]]: ...

    def extract_tokens_batch(
        self, texts: list[str]
    ) -> list[tuple[list[str], list[bool]]]: ...

    def encode_text(
        self,
        text: str,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, list[str], list[bool]]: ...

    def encode_text_batch(
        self,
        texts: list[str],
        device: torch.device | str | None = None,
        max_batch_size: int = 16,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> list[tuple[torch.Tensor, list[str], list[bool]]]: ...

    def encode_concepts(
        self,
        words: list[str],
        *,
        device: torch.device | str | None = None,
        max_fallback_words: int | None = None,
        max_batch_size: int = 16,
        clip_batch_size: int = 64,
        status_cb: Callable[[str], None] | None = None,
    ) -> tuple[list[str], torch.Tensor]: ...

    def encode_probe_phrases(
        self,
        texts: list[str],
        *,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]: ...

    def extract_raw_vocab_embeddings(
        self, target_dim: int
    ) -> tuple[list[str], torch.Tensor] | None: ...

    def render_snippets(
        self,
        items: list[dict[str, Any]],
        *,
        tier: str = "glimpse",
        cancel_event: Any = None,
        on_snippet: Callable[[str, str, Image.Image, int], None] | None = None,
        guard: Any = None,
    ) -> list[tuple[str, str, Image.Image]]: ...


def require_capability(
    adapter: ForensicsBackendAdapter,
    capability: str,
    *,
    feature: str | None = None,
) -> ForensicsCapabilities:
    """Validate that `adapter` supports `capability` or raise `UnsupportedForensicsCapabilityError`."""
    caps = adapter.capabilities()
    if capability not in _CAPABILITY_ATTR_MAP:
        raise ValueError(f"Unknown forensics capability: {capability!r}")
    attr_name, label = _CAPABILITY_ATTR_MAP[capability]
    if getattr(caps, attr_name, False):
        return caps

    backend = caps.backend_name or adapter.__class__.__name__
    prefix = f"{feature}: " if feature else ""
    if caps.unavailable_reason:
        msg = f"{prefix}{caps.unavailable_reason}"
    elif caps.is_hosted:
        msg = (
            f"{prefix}{backend} does not support {label} because it runs remotely without local weights. "
            "Download a free local model via '⬇ Get Models' to inspect its weights."
        )
    else:
        msg = f"{prefix}{backend} does not support {label}."
    raise UnsupportedForensicsCapabilityError(capability, backend, msg)


# ---------------------------------------------------------------------------
# Shared introspection helpers used by concrete adapters
# ---------------------------------------------------------------------------


def discover_cross_attn_layers_from_module(
    denoiser: Any,
    text_dim: int | None = None,
) -> list[CrossAttnLayerInfo]:
    """Find every text cross-attention block (UNet attn2, Wan/PixArt/Sana attn2, MMDiT add_k/v_proj, Cosmos, Krea 2)."""
    if denoiser is None:
        return []

    import torch

    found: list[CrossAttnLayerInfo] = []
    for name, mod in denoiser.named_modules():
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
            if is_explicit_cross or (
                text_dim is not None
                and to_k.in_features == text_dim
                and getattr(mod, "is_cross_attention", False)
            ):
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

        num_heads = int(
            getattr(mod, "kvheads", None)
            or getattr(mod, "n_heads", None)
            or getattr(mod, "heads", None)
            or 8
        )
        out_f = int(k_mod.out_features)
        if out_f % num_heads != 0:
            num_heads = 8 if out_f % 8 == 0 else 4 if out_f % 4 == 0 else 1
        head_dim = out_f // num_heads

        short = (
            name.replace("transformer_blocks.", "B")
            .replace("blocks.", "B")
            .replace("down_blocks.", "D")
            .replace("mid_block.", "M.")
            .replace("up_blocks.", "U")
        )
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


def extract_tokens_from_tokenizer(tokenizer: Any, text: str) -> tuple[list[str], list[bool]]:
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
            is_special = tid in special_ids or tok_str in (
                "",
                "<|endoftext|>",
                "<|startoftext|>",
                "<pad>",
                "</s>",
                "<s>",
            )
            clean_tokens.append(tok_str if tok_str else str(tok))
            valid_mask.append(not is_special)
        return clean_tokens, valid_mask
    except Exception:
        words = text.split() or ["<empty>"]
        return words, [True] * len(words)


def extract_tokens_batch_from_tokenizer(
    tokenizer: Any, texts: list[str]
) -> list[tuple[list[str], list[bool]]]:
    if not texts:
        return []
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
                is_special = tid in special_ids or tok_str in (
                    "",
                    "<|endoftext|>",
                    "<|startoftext|>",
                    "<pad>",
                    "</s>",
                    "<s>",
                )
                clean_tokens.append(tok_str if tok_str else str(tok))
                valid_mask.append(not is_special)
            results.append((clean_tokens, valid_mask))
        return results
    except Exception:
        return [extract_tokens_from_tokenizer(tokenizer, t) for t in texts]


def align_tokens_to_seq_len(
    tokens: list[str],
    valid_mask: list[bool],
    seq_len: int,
) -> tuple[list[str], list[bool]]:
    if len(tokens) < seq_len:
        tokens = tokens + [""] * (seq_len - len(tokens))
        valid_mask = valid_mask + [False] * (seq_len - len(valid_mask))
    else:
        tokens = tokens[:seq_len]
        valid_mask = valid_mask[:seq_len]
    return tokens, valid_mask


def extract_raw_vocab_from_encoder(
    text_encoder: Any,
    tokenizer: Any,
    target_dim: int,
) -> tuple[list[str], torch.Tensor] | None:
    """Extract normalized whole-word embeddings from a text encoder's input embedding table."""
    if text_encoder is None or tokenizer is None or not hasattr(text_encoder, "get_input_embeddings"):
        return None

    emb_layer = text_encoder.get_input_embeddings()
    if emb_layer is None or not hasattr(emb_layer, "weight"):
        return None

    import torch

    W_emb = emb_layer.weight.detach().float().cpu()  # [V, D]
    if W_emb.ndim != 2 or W_emb.shape[1] != target_dim:
        return None

    try:
        vocab = tokenizer.get_vocab()
    except Exception:
        return None

    seen_lower: set[str] = set()
    words: list[str] = []
    indices: list[int] = []
    for raw_tok, tid in vocab.items():
        if tid < 0 or tid >= W_emb.shape[0]:
            continue
        s = str(raw_tok)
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


# ---------------------------------------------------------------------------
# DiffusersForensicsAdapter & adapt_pipeline factory
# ---------------------------------------------------------------------------


class DiffusersForensicsAdapter:
    """Forensics adapter wrapping Hugging Face `diffusers` pipelines (and compatible pipes)."""

    def __init__(self, pipe: Any) -> None:
        self._pipe = pipe

    def capabilities(self) -> ForensicsCapabilities:
        pipe = self._pipe
        denoiser = self.get_denoiser()
        is_hosted = bool(getattr(pipe, "is_hosted", False))
        is_video = bool(getattr(pipe, "is_video_model", False))
        te = getattr(pipe, "text_encoder", None)
        tok = getattr(pipe, "tokenizer", None)
        has_encode_prompt = hasattr(pipe, "encode_prompt")
        has_concept_batch = hasattr(pipe, "encode_concept_batch")
        has_text_encoder = has_encode_prompt or has_concept_batch or te is not None
        has_vocab = bool(
            tok is not None
            and te is not None
            and hasattr(te, "get_input_embeddings")
            and hasattr(tok, "get_vocab")
        )
        vae_scale = int(getattr(pipe, "vae_scale_factor", 8) or 8)
        lat_ch = 0
        if denoiser is not None:
            cfg = getattr(denoiser, "config", None)
            lat_ch = int(getattr(cfg, "in_channels", 0) or 0)

        return ForensicsCapabilities(
            supports_weight_inspection=bool(denoiser is not None and not is_hosted),
            supports_text_encoding=bool(has_text_encoder and not is_hosted),
            supports_vocab_embeddings=bool(has_vocab and not is_hosted),
            supports_native_snippets=False,
            supports_concept_batch=bool(has_concept_batch and not is_hosted),
            is_video=is_video,
            is_hosted=is_hosted,
            latent_channels=lat_ch,
            latent_downsample=vae_scale,
            backend_name=pipe.__class__.__name__,
        )

    def get_device(self) -> torch.device | None:
        import torch

        dev = getattr(self._pipe, "device", None)
        if isinstance(dev, torch.device):
            return dev
        if isinstance(dev, str) and dev.strip():
            return torch.device(dev)
        return None

    def get_denoiser(self) -> torch.nn.Module | None:
        return getattr(self._pipe, "transformer", None) or getattr(self._pipe, "unet", None)

    def discover_cross_attn_layers(
        self, text_dim: int | None = None
    ) -> list[CrossAttnLayerInfo]:
        return discover_cross_attn_layers_from_module(self.get_denoiser(), text_dim=text_dim)

    def extract_tokens(self, text: str) -> tuple[list[str], list[bool]]:
        return extract_tokens_from_tokenizer(getattr(self._pipe, "tokenizer", None), text)

    def extract_tokens_batch(
        self, texts: list[str]
    ) -> list[tuple[list[str], list[bool]]]:
        return extract_tokens_batch_from_tokenizer(getattr(self._pipe, "tokenizer", None), texts)

    def encode_text(
        self,
        text: str,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, list[str], list[bool]]:
        import torch

        pipe = self._pipe
        if not hasattr(pipe, "encode_prompt"):
            raise UnsupportedForensicsCapabilityError(
                "text_encoding",
                pipe.__class__.__name__,
                f"{pipe.__class__.__name__} has no text encoder (encode_prompt).",
            )

        with torch.inference_mode():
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
                default_msl = sig["max_sequence_length"].default
                if default_msl is inspect.Parameter.empty or default_msl is None:
                    default_msl = 256
                kwargs["max_sequence_length"] = min(256, int(default_msl))

            out = pipe.encode_prompt(**kwargs)
            embeds = out[0] if isinstance(out, tuple) else out
            if embeds.ndim == 2:
                embeds = embeds.unsqueeze(0)

            tokens, valid_mask = self.extract_tokens(text)
            tokens, valid_mask = align_tokens_to_seq_len(tokens, valid_mask, embeds.shape[1])
            return embeds.detach(), tokens, valid_mask

    def encode_text_batch(
        self,
        texts: list[str],
        device: torch.device | str | None = None,
        max_batch_size: int = 16,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> list[tuple[torch.Tensor, list[str], list[bool]]]:
        import torch

        if not texts:
            return []
        pipe = self._pipe
        if not hasattr(pipe, "encode_prompt"):
            raise UnsupportedForensicsCapabilityError(
                "text_encoding",
                pipe.__class__.__name__,
                f"{pipe.__class__.__name__} has no text encoder (encode_prompt).",
            )

        with torch.inference_mode():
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
                        if (
                            not isinstance(embeds, torch.Tensor)
                            or embeds.ndim != 3
                            or embeds.shape[0] != len(chunk)
                        ):
                            raise RuntimeError(
                                f"Unexpected batched encode_prompt output shape for batch size {len(chunk)}"
                            )
                        embeds = embeds.detach()
                        tok_batch = self.extract_tokens_batch(chunk)
                        seq_len = embeds.shape[1]
                        for i, (tokens, valid_mask) in enumerate(tok_batch):
                            tokens, valid_mask = align_tokens_to_seq_len(tokens, valid_mask, seq_len)
                            results.append((embeds[i : i + 1], tokens, valid_mask))
                        continue
                    except Exception:
                        batched_ok = False

                for text in chunk:
                    results.append(self.encode_text(text, device=device))

            return results

    def encode_concepts(
        self,
        words: list[str],
        *,
        device: torch.device | str | None = None,
        max_fallback_words: int | None = None,
        max_batch_size: int = 16,
        clip_batch_size: int = 64,
        status_cb: Callable[[str], None] | None = None,
    ) -> tuple[list[str], torch.Tensor]:
        import torch

        word_list = list(words)
        if not word_list:
            return [], torch.empty((0, 0), dtype=torch.float32)

        pipe = self._pipe
        caps = self.capabilities()

        with torch.inference_mode():
            # Path 1: Fast batched concept path if pipeline exposes encode_concept_batch
            if caps.supports_concept_batch and hasattr(pipe, "encode_concept_batch"):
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
                                valid = [
                                    j for j, tid in enumerate(ids_cpu[bi].tolist()) if tid not in special_ids
                                ]
                                if not valid:
                                    valid = [min(1, hidden.shape[1] - 1)]
                                pooled.append(hidden[bi, valid, :].mean(dim=0).cpu())
                        return word_list, torch.stack(pooled, dim=0)
                except Exception:
                    pass

            # Path 3: Multi-encoder Diffusers pipelines (SDXL, FLUX, SD3, PixArt, Sana) & fallback
            selected = list(word_list)
            if max_fallback_words is not None and len(selected) > max_fallback_words:
                step = max(1, len(selected) // max_fallback_words)
                selected = selected[::step][:max_fallback_words]

            def _on_progress(done: int, total: int) -> None:
                if status_cb is not None:
                    status_cb(f"Encoding concepts ({done + 1}/{total})…")

            batch_results = self.encode_text_batch(
                selected,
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
            return selected, torch.stack(vecs, dim=0)

    def encode_probe_phrases(
        self,
        texts: list[str],
        *,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        unique_texts = list(dict.fromkeys(texts))
        if not unique_texts:
            return {}
        batch_results = self.encode_text_batch(unique_texts, device=device, max_batch_size=16)
        out: dict[str, torch.Tensor] = {}
        for text, (emb, _toks, valid_mask) in zip(unique_texts, batch_results):
            ctx = emb.float().detach().cpu()[0]
            if valid_mask and len(valid_mask) == ctx.shape[0] and any(valid_mask):
                idx = [i for i, ok in enumerate(valid_mask) if ok]
                ctx = ctx[idx]
            out[text] = ctx
        return out

    def extract_raw_vocab_embeddings(
        self, target_dim: int
    ) -> tuple[list[str], torch.Tensor] | None:
        if not self.capabilities().supports_vocab_embeddings:
            return None
        return extract_raw_vocab_from_encoder(
            getattr(self._pipe, "text_encoder", None),
            getattr(self._pipe, "tokenizer", None),
            target_dim,
        )

    def render_snippets(
        self,
        items: list[dict[str, Any]],
        *,
        tier: str = "glimpse",
        cancel_event: Any = None,
        on_snippet: Callable[[str, str, Image.Image, int], None] | None = None,
        guard: Any = None,
    ) -> list[tuple[str, str, Image.Image]]:
        raise UnsupportedForensicsCapabilityError(
            "native_snippets",
            self._pipe.__class__.__name__,
            f"{self._pipe.__class__.__name__} does not support native micro-denoise snippet rendering.",
        )


def adapt_pipeline(pipe: Any) -> ForensicsBackendAdapter:
    """Return `pipe` as a `ForensicsBackendAdapter` (native/external/hosted facades implement it directly; diffusers pipelines are wrapped)."""
    if isinstance(pipe, ForensicsBackendAdapter):
        return pipe
    return DiffusersForensicsAdapter(pipe)
