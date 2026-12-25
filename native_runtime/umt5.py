"""
Standalone pure-PyTorch UMT5-XXL text encoder for Wan 2.x video generation.

Supports `umt5_xxl_fp8_e4m3fn_scaled.safetensors` and `umt5_xxl_fp16.safetensors`:
  - Reads the embedded `spiece_model` SentencePiece protobuf directly out of the safetensors file
    (100% offline, zero external tokenizer files required!).
  - Keeps FP8 weights compact in CPU RAM (~6.7 GB) and dequantizes on-the-fly during encoding
    (0 GB VRAM overlap!).
  - Matches official Wan 2.2 UMT5-XXL: 24 layers, per-layer relative attention bias,
    gated-GELU (gelu_pytorch_tanh) FFN, 4096-dim output, 512-token zero-padded embeddings.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

try:
    import ftfy as _ftfy
except ImportError:  # pragma: no cover
    _ftfy = None
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .t5_common import FP8Linear, T5Stack, load_t5_fp8_checkpoint


def _clean_wan_prompt(text: str) -> str:
    """Official Wan 2.x prompt whitespace/HTML normalization."""
    if _ftfy is not None:
        text = _ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return re.sub(r"\s+", " ", text).strip()


class UMT5DenseGatedActDense(nn.Module):
    """UMT5 / T5 v1.1 gated-GELU FFN: wo(gelu_tanh(wi_0(x)) * wi_1(x))."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.wi_0 = FP8Linear(d_model, d_ff)
        self.wi_1 = FP8Linear(d_model, d_ff)
        self.wo = FP8Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wo(F.gelu(self.wi_0(x), approximate="tanh") * self.wi_1(x))


class _SPieceTokenizerAdapter:
    """Thin tokenizer wrapper over SentencePieceProcessor matching `tokenize()` used by UI/X-Ray."""

    def __init__(self, sp: spm.SentencePieceProcessor) -> None:
        self.sp = sp
        self.eos_token_id: int = int(sp.eos_id()) if sp.eos_id() >= 0 else 1
        self.pad_token_id: int = int(sp.pad_id()) if sp.pad_id() >= 0 else 0

    def encode_ids(self, text: str, max_len: int = 512) -> list[int]:
        cleaned = _clean_wan_prompt(text)
        ids = list(self.sp.EncodeAsIds(cleaned))
        if len(ids) >= max_len:
            ids = ids[: max_len - 1]
        ids.append(self.eos_token_id)
        return ids

    def tokenize(self, text: str) -> list[str]:
        return list(self.sp.EncodeAsPieces(_clean_wan_prompt(text)))


class UMT5XXLEncoder(nn.Module):
    """Standalone UMT5-XXL text encoder for Wan 2.x (4096-dim output, 512-token zero-padded)."""

    def __init__(
        self,
        d_model: int = 4096,
        inner_dim: int = 4096,
        d_ff: int = 10240,
        num_heads: int = 64,
        num_layers: int = 24,
        vocab_size: int = 256384,
        sp_processor: spm.SentencePieceProcessor | None = None,
    ) -> None:
        super().__init__()
        self.shared = nn.Embedding(vocab_size, d_model)
        self.encoder = T5Stack(
            num_layers,
            d_model,
            inner_dim,
            d_ff,
            num_heads,
            ff_cls=UMT5DenseGatedActDense,
            per_layer_rel_bias=True,
        )
        self.tokenizer: _SPieceTokenizerAdapter | None = _SPieceTokenizerAdapter(sp_processor) if sp_processor is not None else None

    @torch.inference_mode()
    def encode_prompt(
        self,
        text: str,
        max_len: int = 512,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """
        Encode prompt -> `(1, max_len, 4096)` where active tokens `[0:s]` (including EOS)
        are encoded without pad-token contamination and trailing `[s:max_len]` are zero-padded.
        """
        dev = device or torch.device("cpu")
        if max_len <= 0:
            return torch.zeros((1, 0, self.shared.embedding_dim), device=dev, dtype=dtype)
        if self.tokenizer is None:
            raise RuntimeError("UMT5XXLEncoder has no SentencePiece tokenizer loaded.")

        id_list = self.tokenizer.encode_ids(text, max_len=max_len)
        ids = torch.tensor([id_list], dtype=torch.long, device=dev)
        s = ids.shape[1]
        x = self.shared(ids).to(device=dev, dtype=dtype)
        x = torch.nan_to_num(x)
        out = self.encoder(x, attention_mask=None)
        if s < max_len:
            out = F.pad(out, (0, 0, 0, max_len - s))
        return out


def find_umt5_path(te_dirs: list[Path], scanned_files: list[Path] | None = None) -> str | None:
    """Locate `umt5_xxl_fp8_e4m3fn_scaled.safetensors` or `umt5_xxl_fp16.safetensors`."""
    candidates: list[Path] = []
    if scanned_files is not None:
        candidates = [f for f in scanned_files if f.suffix.lower() == ".safetensors" and "umt5" in f.name.lower()]
    else:
        for d in te_dirs:
            if not d.is_dir():
                continue
            for f in sorted(d.iterdir()):
                if f.is_file() and f.suffix.lower() == ".safetensors" and "umt5" in f.name.lower():
                    candidates.append(f)

    # Prefer fp8_e4m3fn_scaled, then fp16/bf16, avoid convrot int8
    for pref in ("fp8_e4m3fn_scaled", "fp8", "fp16", "bf16"):
        for f in candidates:
            nl = f.name.lower()
            if pref in nl and "convrot" not in nl:
                return str(f)
    for f in candidates:
        if "convrot" not in f.name.lower():
            return str(f)
    return None


def load_umt5_xxl(path: str | Path, dtype: torch.dtype = torch.bfloat16) -> UMT5XXLEncoder:
    """Load `umt5_xxl_fp8_e4m3fn_scaled.safetensors` (or `umt5_xxl_fp16.safetensors`) directly on CPU RAM."""
    sp: spm.SentencePieceProcessor | None = None

    def _extract_spiece(extracted: dict[str, torch.Tensor], checkpoint_path: Path) -> None:
        nonlocal sp
        sp_tensor = extracted.get("spiece_model")
        if sp_tensor is None:
            raise RuntimeError(f"UMT5 checkpoint '{checkpoint_path.name}' does not contain embedded `spiece_model` tokenizer.")
        sp_proto = bytes(sp_tensor.cpu().numpy().tobytes())
        sp = spm.SentencePieceProcessor()
        sp.LoadFromSerializedProto(sp_proto)

    def _attach_tokenizer(model: UMT5XXLEncoder) -> None:
        assert sp is not None
        model.tokenizer = _SPieceTokenizerAdapter(sp)

    return load_t5_fp8_checkpoint(
        path,
        caller_name="load_umt5_xxl",
        ff_weight_key="encoder.block.0.layer.1.DenseReluDense.wi_0.weight",
        build_model=lambda d_model, inner_dim, d_ff, num_heads, num_layers, vocab_size: UMT5XXLEncoder(
            d_model, inner_dim, d_ff, num_heads, num_layers, vocab_size, sp_processor=None
        ),
        dtype=dtype,
        extra_keys=("spiece_model",),
        on_extracted=_extract_spiece,
        post_meta_init=_attach_tokenizer,
    )
