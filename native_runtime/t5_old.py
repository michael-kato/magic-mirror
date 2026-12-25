"""
Stripped pure-PyTorch Old T5-XXL v1.0 encoder (oldt5_xxl_fp8_e4m3fn_scaled.safetensors)
for NVIDIA Cosmos-Predict2 Video2World.
Supports FP8 scaled weights & BF16/FP16, runs cleanly on CPU RAM (0 GB VRAM overlap!)
or temporary GPU, using our bundled offline T5 tokenizer.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5TokenizerFast

from .t5_common import (
    FP8Linear,
    T5Attention,
    T5LayerNorm,
    T5Stack,
    load_t5_fp8_checkpoint,
)

TOKENIZER_ROOT = Path(__file__).resolve().parent / "tokenizers"


class T5DenseReluDense(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.wi = FP8Linear(d_model, d_ff)
        self.wo = FP8Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wo(F.relu(self.wi(x)))


class OldT5XXLEncoder(nn.Module):
    """Standalone Old T5-XXL v1.0 text encoder for Cosmos-Predict2 (1024-dim output, 512 tokens)."""

    def __init__(self, d_model: int = 1024, inner_dim: int = 16384, d_ff: int = 65536, num_heads: int = 128, num_layers: int = 24, vocab_size: int = 32128) -> None:
        super().__init__()
        self.shared = nn.Embedding(vocab_size, d_model)
        self.encoder = T5Stack(
            num_layers,
            d_model,
            inner_dim,
            d_ff,
            num_heads,
            ff_cls=T5DenseReluDense,
            per_layer_rel_bias=False,
        )
        self.tokenizer = T5TokenizerFast.from_pretrained(str(TOKENIZER_ROOT / "t5_tokenizer"), local_files_only=True)

    @torch.inference_mode()
    def encode_prompt(self, text: str, max_len: int = 512, device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        dev = device or torch.device("cpu")
        if max_len <= 0:
            return torch.zeros((1, 0, self.shared.embedding_dim), device=dev, dtype=dtype)
        toks = self.tokenizer(
            text,
            padding=False,
            max_length=max_len,
            truncation=True,
            return_tensors="pt",
        )
        ids = toks["input_ids"].to(dev)
        s = ids.shape[1]
        if s == 0:
            return torch.zeros((1, max_len, self.shared.embedding_dim), device=dev, dtype=dtype)
        x = self.shared(ids).to(device=dev, dtype=dtype)
        x = torch.nan_to_num(x)
        out = self.encoder(x, attention_mask=None)
        if s < max_len:
            out = F.pad(out, (0, 0, 0, max_len - s))
        return out


def find_oldt5_path(te_dirs: list[Path], scanned_files: list[Path] | None = None) -> str | None:
    if scanned_files is not None:
        for f in scanned_files:
            if f.suffix.lower() == ".safetensors":
                nl = f.name.lower()
                if "oldt5" in nl or ("t5" in nl and "xxl" in nl and "umt5" not in nl):
                    return str(f)
        return None
    for d in te_dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix.lower() == ".safetensors":
                nl = f.name.lower()
                if "oldt5" in nl or ("t5" in nl and "xxl" in nl and "umt5" not in nl):
                    return str(f)
    return None


def load_oldt5_xxl(path: str | Path, dtype: torch.dtype = torch.bfloat16) -> OldT5XXLEncoder:
    """Load oldt5_xxl_fp8_e4m3fn_scaled.safetensors (or bf16) directly on CPU RAM."""
    return load_t5_fp8_checkpoint(
        path,
        caller_name="load_oldt5_xxl",
        ff_weight_key="encoder.block.0.layer.1.DenseReluDense.wi.weight",
        build_model=OldT5XXLEncoder,
        dtype=dtype,
    )
