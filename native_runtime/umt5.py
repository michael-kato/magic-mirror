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

import gc
import html
import math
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
from safetensors.torch import load_file as safetensors_load_file

from resource_guard import assert_ram_for_file

from .t5_old import FP8Linear, T5LayerNorm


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
        """Apply gated-GELU feed-forward projection to hidden states x."""
        return self.wo(F.gelu(self.wi_0(x), approximate="tanh") * self.wi_1(x))


class UMT5LayerFF(nn.Module):
    """Pre-norm residual wrapper around UMT5DenseGatedActDense."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.DenseReluDense = UMT5DenseGatedActDense(d_model, d_ff)
        self.layer_norm = T5LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply layer normalization, gated feed-forward projection, and residual addition."""
        return x + self.DenseReluDense(self.layer_norm(x))


class UMT5Attention(nn.Module):
    """UMT5 self-attention with per-layer relative position bias (every layer has its own table)."""

    def __init__(self, d_model: int, inner_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = inner_dim // num_heads
        self.q = FP8Linear(d_model, inner_dim)
        self.k = FP8Linear(d_model, inner_dim)
        self.v = FP8Linear(d_model, inner_dim)
        self.o = FP8Linear(inner_dim, d_model)
        self.relative_attention_bias = nn.Embedding(32, num_heads)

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
        """Compute per-layer relative position attention bias for length seq_len."""
        pos = torch.arange(seq_len, dtype=torch.long, device=device)
        rel = pos[None, :] - pos[:, None]
        buckets = self._relative_position_bucket(rel)
        vals = self.relative_attention_bias(buckets).to(dtype=dtype)  # (S, S, H)
        return vals.permute(2, 0, 1).unsqueeze(0).contiguous()  # (1, H, S, S)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply unscaled UMT5 multi-head self-attention with relative position bias."""
        b, s, _ = x.shape
        q = self.q(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        attn_bias = self.compute_bias(s, x.device, x.dtype)
        if mask is not None:
            attn_bias = attn_bias + mask
        # UMT5 does NOT divide QK by sqrt(head_dim); compensate for SDPA's 1/sqrt(head_dim)
        k_scaled = k * (self.head_dim**0.5)
        out = F.scaled_dot_product_attention(q, k_scaled, v, attn_mask=attn_bias)
        out = out.transpose(1, 2).reshape(b, s, self.num_heads * self.head_dim)
        return self.o(out)


class UMT5LayerSelfAttention(nn.Module):
    """Pre-norm residual wrapper around UMT5Attention."""

    def __init__(self, d_model: int, inner_dim: int, num_heads: int) -> None:
        super().__init__()
        self.SelfAttention = UMT5Attention(d_model, inner_dim, num_heads)
        self.layer_norm = T5LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Apply layer normalization, self-attention, and residual addition."""
        return x + self.SelfAttention(self.layer_norm(x), mask=mask)


class UMT5Block(nn.Module):
    """Single UMT5 encoder block combining self-attention and gated feed-forward layers."""

    def __init__(self, d_model: int, inner_dim: int, d_ff: int, num_heads: int) -> None:
        super().__init__()
        self.layer = nn.ModuleList(
            [
                UMT5LayerSelfAttention(d_model, inner_dim, num_heads),
                UMT5LayerFF(d_model, d_ff),
            ]
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Run self-attention and feed-forward sublayers on hidden states x."""
        x = self.layer[0](x, mask=mask)
        x = self.layer[1](x)
        return x


class UMT5Stack(nn.Module):
    """Stack of UMT5 encoder blocks followed by final RMS layer normalization."""

    def __init__(self, num_layers: int = 24, d_model: int = 4096, inner_dim: int = 4096, d_ff: int = 10240, num_heads: int = 64) -> None:
        super().__init__()
        self.block = nn.ModuleList([UMT5Block(d_model, inner_dim, d_ff, num_heads) for _ in range(num_layers)])
        self.final_layer_norm = T5LayerNorm(d_model)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Encode token embeddings through all UMT5 blocks and final normalization."""
        mask: torch.Tensor | None = None
        if attention_mask is not None and not bool(attention_mask.bool().all()):
            b, s = attention_mask.shape
            mask = torch.zeros((b, 1, 1, s), device=x.device, dtype=x.dtype)
            mask.masked_fill_(~attention_mask.to(device=x.device, dtype=torch.bool).view(b, 1, 1, s), -1e9)
        for blk in self.block:
            x = blk(x, mask=mask)
        return self.final_layer_norm(x)


class _SPieceTokenizerAdapter:
    """Thin tokenizer wrapper over SentencePieceProcessor matching `tokenize()` used by UI/X-Ray."""

    def __init__(self, sp: spm.SentencePieceProcessor) -> None:
        self.sp = sp
        self.eos_token_id: int = int(sp.eos_id()) if sp.eos_id() >= 0 else 1
        self.pad_token_id: int = int(sp.pad_id()) if sp.pad_id() >= 0 else 0

    def encode_ids(self, text: str, max_len: int = 512) -> list[int]:
        """Clean and encode text into SentencePiece token IDs with a trailing EOS token."""
        cleaned = _clean_wan_prompt(text)
        ids = list(self.sp.EncodeAsIds(cleaned))
        if len(ids) >= max_len:
            ids = ids[: max_len - 1]
        ids.append(self.eos_token_id)
        return ids

    def tokenize(self, text: str) -> list[str]:
        """Clean and split text into SentencePiece subword piece strings."""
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
        self.encoder = UMT5Stack(num_layers, d_model, inner_dim, d_ff, num_heads)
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
    p = Path(path)
    assert_ram_for_file(str(p), "load_umt5_xxl", multiplier=1.5)
    sd = safetensors_load_file(str(p), device="cpu")

    sp_proto: bytes | None = None
    clean_sd: dict[str, torch.Tensor] = {}
    scales: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k == "spiece_model":
            sp_proto = bytes(v.cpu().numpy().tobytes())
            continue
        if k == "scaled_fp8":
            continue
        nk = k
        for pref in ("transformer.", "umt5xxl.transformer.", "t5xxl.transformer.", "encoder.transformer."):
            if nk.startswith(pref):
                nk = nk[len(pref) :]
        if nk.endswith(".scale_weight"):
            scales[nk[: -len(".scale_weight")]] = v
        elif nk.endswith(".scale_input"):
            continue
        else:
            clean_sd[nk] = v

    if sp_proto is None:
        raise RuntimeError(f"UMT5 checkpoint '{p.name}' does not contain embedded `spiece_model` tokenizer.")

    sp = spm.SentencePieceProcessor()
    sp.LoadFromSerializedProto(sp_proto)

    vocab_size, d_model = clean_sd["shared.weight"].shape
    d_ff = clean_sd["encoder.block.0.layer.1.DenseReluDense.wi_0.weight"].shape[0]
    inner_dim = clean_sd["encoder.block.0.layer.0.SelfAttention.q.weight"].shape[0]
    num_heads = clean_sd["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"].shape[1]
    blk_ids = {int(k.split(".")[2]) for k in clean_sd if k.startswith("encoder.block.")}
    num_layers = max(blk_ids) + 1 if blk_ids else 24

    with torch.device("meta"):
        model = UMT5XXLEncoder(d_model, inner_dim, d_ff, num_heads, num_layers, vocab_size, sp_processor=None)
    model.tokenizer = _SPieceTokenizerAdapter(sp)
    model.load_state_dict(clean_sd, strict=False, assign=True)

    mod_map = dict(model.named_modules())
    for mod_name, sc in scales.items():
        m = mod_map.get(mod_name)
        if isinstance(m, FP8Linear):
            m.register_buffer("scale_weight", sc.to(dtype=torch.float32), persistent=False)

    for _name, param in model.named_parameters():
        if param.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            param.data = param.data.to(dtype=dtype)

    del sd, clean_sd, scales
    gc.collect()
    model.eval()
    return model


__all__ = [
    "UMT5DenseGatedActDense",
    "UMT5LayerFF",
    "UMT5Attention",
    "UMT5LayerSelfAttention",
    "UMT5Block",
    "UMT5Stack",
    "UMT5XXLEncoder",
    "find_umt5_path",
    "load_umt5_xxl",
]

