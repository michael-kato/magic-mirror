"""
Stripped pure-PyTorch Old T5-XXL v1.0 encoder (oldt5_xxl_fp8_e4m3fn_scaled.safetensors)
for NVIDIA Cosmos-Predict2 Video2World.
Supports FP8 scaled weights & BF16/FP16, runs cleanly on CPU RAM (0 GB VRAM overlap!)
or temporary GPU, using our bundled offline T5 tokenizer.
"""
from __future__ import annotations

import gc
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from transformers import T5TokenizerFast

from resource_guard import assert_ram_for_file

TOKENIZER_ROOT = Path(__file__).resolve().parent / "tokenizers"


class FP8Linear(nn.Module):
    """Lightweight Linear that stores FP8 (or BF16) weights compactly and dequantizes on-the-fly."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.bfloat16), requires_grad=False)
        self.register_buffer("scale_weight", None, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Dequantize weights on the fly and apply a bias-free linear projection."""
        w = self.weight.to(device=x.device, dtype=x.dtype)
        if self.scale_weight is not None:
            w = w * self.scale_weight.to(device=x.device, dtype=x.dtype)
        return F.linear(x, w)


class T5LayerNorm(nn.Module):
    """RMS layer normalization without mean subtraction or bias for T5 blocks."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize hidden states x by their root-mean-square magnitude."""
        var = x.float().pow(2).mean(-1, keepdim=True)
        xn = x.float() * torch.rsqrt(var + self.variance_epsilon)
        return (self.weight.to(device=x.device, dtype=torch.float32) * xn).to(x.dtype)


class T5DenseReluDense(nn.Module):
    """Two-layer ReLU feed-forward block used in Old T5-XXL v1.0."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.wi = FP8Linear(d_model, d_ff)
        self.wo = FP8Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project x through the ReLU-activated hidden layer and back to d_model."""
        return self.wo(F.relu(self.wi(x)))


class T5LayerFF(nn.Module):
    """Pre-norm residual wrapper around T5DenseReluDense."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.DenseReluDense = T5DenseReluDense(d_model, d_ff)
        self.layer_norm = T5LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply layer normalization, feed-forward projection, and residual addition."""
        return x + self.DenseReluDense(self.layer_norm(x))


class T5Attention(nn.Module):
    """Multi-head T5 v1.0 self-attention with shared relative position bias."""

    def __init__(self, d_model: int, inner_dim: int, num_heads: int, has_rel_bias: bool) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = inner_dim // num_heads
        self.q = FP8Linear(d_model, inner_dim)
        self.k = FP8Linear(d_model, inner_dim)
        self.v = FP8Linear(d_model, inner_dim)
        self.o = FP8Linear(inner_dim, d_model)
        self.relative_attention_bias = nn.Embedding(32, num_heads) if has_rel_bias else None

    @staticmethod
    def _relative_position_bucket(rel_pos: torch.Tensor, num_buckets: int = 32, max_distance: int = 128) -> torch.Tensor:
        half = num_buckets // 2
        buckets = (rel_pos > 0).to(torch.long) * half
        rp = torch.abs(rel_pos)
        max_exact = half // 2
        is_small = rp < max_exact
        large = max_exact + (
            torch.log(rp.float().clamp(min=1.0) / max_exact) / math.log(max_distance / max_exact) * (half - max_exact)
        ).to(torch.long)
        large = torch.clamp(large, max=half - 1)
        return buckets + torch.where(is_small, rp, large)

    def compute_bias(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Compute the relative position attention bias tensor for length seq_len."""
        assert self.relative_attention_bias is not None
        pos = torch.arange(seq_len, dtype=torch.long, device=device)
        rel = pos[None, :] - pos[:, None]
        buckets = self._relative_position_bucket(rel)
        vals = self.relative_attention_bias(buckets).to(dtype=dtype)  # (S, S, H)
        return vals.permute(2, 0, 1).unsqueeze(0).contiguous()  # (1, H, S, S)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        past_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute unscaled T5 v1.0 self-attention and return (output, position_bias)."""
        b, s, _ = x.shape
        q = self.q(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        if self.relative_attention_bias is not None:
            past_bias = self.compute_bias(s, x.device, x.dtype)

        attn_bias = past_bias
        if mask is not None:
            attn_bias = mask if attn_bias is None else (attn_bias + mask)

        # T5 v1.0 does NOT divide QK by sqrt(head_dim); compensate for SDPA's 1/sqrt(head_dim)
        k_scaled = k * (self.head_dim**0.5)
        out = F.scaled_dot_product_attention(q, k_scaled, v, attn_mask=attn_bias)
        out = out.transpose(1, 2).reshape(b, s, self.num_heads * self.head_dim)
        return self.o(out), attn_bias


class T5LayerSelfAttention(nn.Module):
    """Pre-norm residual wrapper around T5Attention."""

    def __init__(self, d_model: int, inner_dim: int, num_heads: int, has_rel_bias: bool) -> None:
        super().__init__()
        self.SelfAttention = T5Attention(d_model, inner_dim, num_heads, has_rel_bias)
        self.layer_norm = T5LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None, past_bias: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply layer normalization, self-attention, and residual addition."""
        out, past_bias = self.SelfAttention(self.layer_norm(x), mask=mask, past_bias=past_bias)
        return x + out, past_bias


class T5Block(nn.Module):
    """Single T5 encoder block combining self-attention and feed-forward sublayers."""

    def __init__(self, d_model: int, inner_dim: int, d_ff: int, num_heads: int, has_rel_bias: bool) -> None:
        super().__init__()
        self.layer = nn.ModuleList(
            [
                T5LayerSelfAttention(d_model, inner_dim, num_heads, has_rel_bias),
                T5LayerFF(d_model, d_ff),
            ]
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None, past_bias: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run self-attention and feed-forward sublayers on x."""
        x, past_bias = self.layer[0](x, mask, past_bias)
        x = self.layer[1](x)
        return x, past_bias


class T5Stack(nn.Module):
    """Stack of T5 encoder blocks followed by final RMS layer normalization."""

    def __init__(self, num_layers: int = 24, d_model: int = 1024, inner_dim: int = 16384, d_ff: int = 65536, num_heads: int = 128) -> None:
        super().__init__()
        self.block = nn.ModuleList(
            [T5Block(d_model, inner_dim, d_ff, num_heads, has_rel_bias=(i == 0)) for i in range(num_layers)]
        )
        self.final_layer_norm = T5LayerNorm(d_model)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Encode input embeddings through all T5 blocks and final normalization."""
        mask: torch.Tensor | None = None
        if attention_mask is not None and not bool(attention_mask.bool().all()):
            b, s = attention_mask.shape
            mask = torch.zeros((b, 1, 1, s), device=x.device, dtype=x.dtype)
            mask.masked_fill_(~attention_mask.to(device=x.device, dtype=torch.bool).view(b, 1, 1, s), -1e9)
        past_bias = None
        for idx, blk in enumerate(self.block):
            x, past_bias = blk(x, mask if idx == 0 else None, past_bias)
        return self.final_layer_norm(x)


class OldT5XXLEncoder(nn.Module):
    """Standalone Old T5-XXL v1.0 text encoder for Cosmos-Predict2 (1024-dim output, 512 tokens)."""

    def __init__(self, d_model: int = 1024, inner_dim: int = 16384, d_ff: int = 65536, num_heads: int = 128, num_layers: int = 24, vocab_size: int = 32128) -> None:
        super().__init__()
        self.shared = nn.Embedding(vocab_size, d_model)
        self.encoder = T5Stack(num_layers, d_model, inner_dim, d_ff, num_heads)
        self.tokenizer = T5TokenizerFast.from_pretrained(str(TOKENIZER_ROOT / "t5_tokenizer"), local_files_only=True)

    @torch.inference_mode()
    def encode_prompt(self, text: str, max_len: int = 512, device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Encode a text prompt into zero-padded Old T5-XXL hidden states of length max_len."""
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
    """Locate a local Old T5-XXL safetensors checkpoint in te_dirs or scanned_files."""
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


def load_oldt5_xxl(path: str, dtype: torch.dtype = torch.bfloat16) -> OldT5XXLEncoder:
    """Load oldt5_xxl_fp8_e4m3fn_scaled.safetensors (or bf16) directly on CPU RAM."""
    assert_ram_for_file(path, "load_oldt5_xxl", multiplier=1.5)
    sd = safetensors_load_file(path, device="cpu")
    clean_sd: dict[str, torch.Tensor] = {}
    scales: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k
        for pref in ("transformer.", "t5xxl.transformer.", "encoder.transformer."):
            if nk.startswith(pref):
                nk = nk[len(pref) :]
        if nk.endswith(".scale_weight"):
            scales[nk[: -len(".scale_weight")]] = v
        elif nk.endswith(".scale_input"):
            continue
        else:
            clean_sd[nk] = v

    vocab_size, d_model = clean_sd["shared.weight"].shape
    d_ff = clean_sd["encoder.block.0.layer.1.DenseReluDense.wi.weight"].shape[0]
    inner_dim = clean_sd["encoder.block.0.layer.0.SelfAttention.q.weight"].shape[0]
    num_heads = clean_sd["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"].shape[1]
    blk_ids = {int(k.split(".")[2]) for k in clean_sd if k.startswith("encoder.block.")}
    num_layers = max(blk_ids) + 1 if blk_ids else 24

    with torch.device("meta"):
        model = OldT5XXLEncoder(d_model, inner_dim, d_ff, num_heads, num_layers, vocab_size)
    model.load_state_dict(clean_sd, strict=False, assign=True)
    # Attach FP8 scale buffers cleanly without converting FP8 weights (keeps RAM footprint ~5 GB!)
    mod_map = dict(model.named_modules())
    for mod_name, sc in scales.items():
        m = mod_map.get(mod_name)
        if isinstance(m, FP8Linear):
            m.register_buffer("scale_weight", sc.to(dtype=torch.float32), persistent=False)
    # Ensure non-FP8 params (norms, embeddings) are in target dtype
    for name, p in model.named_parameters():
        if p.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            p.data = p.data.to(dtype=dtype)
    del sd, clean_sd, scales
    gc.collect()
    model.eval()
    return model


__all__ = [
    "TOKENIZER_ROOT",
    "FP8Linear",
    "T5LayerNorm",
    "T5DenseReluDense",
    "T5LayerFF",
    "T5Attention",
    "T5LayerSelfAttention",
    "T5Block",
    "T5Stack",
    "OldT5XXLEncoder",
    "find_oldt5_path",
    "load_oldt5_xxl",
]

