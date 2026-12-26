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


class FP8Linear(nn.Module):
    """Lightweight Linear that stores FP8 (or BF16) weights compactly and dequantizes on-the-fly."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.bfloat16), requires_grad=False)
        self.register_buffer("scale_weight", None, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(device=x.device, dtype=x.dtype)
        if self.scale_weight is None:
            return F.linear(x, w)

        scale = self.scale_weight.to(device=x.device, dtype=x.dtype)
        # For high-dynamic-range dtypes (bf16/fp32/fp64), applying scalar or per-output-channel
        # scale_weight to the small linear output avoids a second full weight allocation and pass.
        # For fp16, scale the weight first to prevent overflow from unscaled FP8 weights (up to 448).
        if x.dtype in (torch.bfloat16, torch.float32, torch.float64):
            if scale.numel() == 1:
                return F.linear(x, w) * scale.reshape(())
            if scale.ndim == 2 and scale.shape == (self.out_features, 1):
                return F.linear(x, w) * scale.squeeze(1)

        if (
            w is self.weight
            or w.data_ptr() == self.weight.data_ptr()
            or w.shape != torch.broadcast_shapes(w.shape, scale.shape)
        ):
            w = w * scale
        else:
            w.mul_(scale)
        return F.linear(x, w)


class T5LayerNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(-1, keepdim=True)
        xn = x.float() * torch.rsqrt(var + self.variance_epsilon)
        return (self.weight.to(device=x.device, dtype=torch.float32) * xn).to(x.dtype)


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


class UMT5LayerFF(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.DenseReluDense = UMT5DenseGatedActDense(d_model, d_ff)
        self.layer_norm = T5LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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

    def compute_bias(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        position_buckets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if position_buckets is None:
            pos = torch.arange(seq_len, dtype=torch.long, device=device)
            rel = pos[None, :] - pos[:, None]
            position_buckets = self._relative_position_bucket(rel)
        vals = self.relative_attention_bias(position_buckets).to(dtype=dtype)  # (S, S, H)
        return vals.permute(2, 0, 1).unsqueeze(0).contiguous()  # (1, H, S, S)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        position_buckets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        attn_bias = self.compute_bias(s, x.device, x.dtype, position_buckets=position_buckets)
        if mask is not None:
            attn_bias = attn_bias + mask
        # UMT5 does NOT divide QK by sqrt(head_dim); compensate for SDPA's 1/sqrt(head_dim)
        k_scaled = k * (self.head_dim**0.5)
        out = F.scaled_dot_product_attention(q, k_scaled, v, attn_mask=attn_bias)
        out = out.transpose(1, 2).reshape(b, s, self.num_heads * self.head_dim)
        return self.o(out)


class UMT5LayerSelfAttention(nn.Module):
    def __init__(self, d_model: int, inner_dim: int, num_heads: int) -> None:
        super().__init__()
        self.SelfAttention = UMT5Attention(d_model, inner_dim, num_heads)
        self.layer_norm = T5LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        position_buckets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return x + self.SelfAttention(self.layer_norm(x), mask=mask, position_buckets=position_buckets)


class UMT5Block(nn.Module):
    def __init__(self, d_model: int, inner_dim: int, d_ff: int, num_heads: int) -> None:
        super().__init__()
        self.layer = nn.ModuleList(
            [
                UMT5LayerSelfAttention(d_model, inner_dim, num_heads),
                UMT5LayerFF(d_model, d_ff),
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        position_buckets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.layer[0](x, mask=mask, position_buckets=position_buckets)
        x = self.layer[1](x)
        return x


class UMT5Stack(nn.Module):
    def __init__(self, num_layers: int = 24, d_model: int = 4096, inner_dim: int = 4096, d_ff: int = 10240, num_heads: int = 64) -> None:
        super().__init__()
        self.block = nn.ModuleList([UMT5Block(d_model, inner_dim, d_ff, num_heads) for _ in range(num_layers)])
        self.final_layer_norm = T5LayerNorm(d_model)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        mask: torch.Tensor | None = None
        if attention_mask is not None and not bool(attention_mask.bool().all()):
            b, s = attention_mask.shape
            mask = torch.zeros((b, 1, 1, s), device=x.device, dtype=x.dtype)
            mask_val = torch.finfo(x.dtype).min if x.dtype.is_floating_point else -1e9
            mask.masked_fill_(~attention_mask.to(device=x.device, dtype=torch.bool).view(b, 1, 1, s), mask_val)
        position_buckets: torch.Tensor | None = None
        if len(self.block) > 0:
            pos = torch.arange(x.shape[1], dtype=torch.long, device=x.device)
            rel = pos[None, :] - pos[:, None]
            position_buckets = UMT5Attention._relative_position_bucket(rel)
        for blk in self.block:
            x = blk(x, mask=mask, position_buckets=position_buckets)
        return self.final_layer_norm(x)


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

    @torch.inference_mode()
    def encode_prompt_batch(
        self,
        texts: list[str],
        max_len: int = 64,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        max_batch_size: int = 32,
    ) -> list[torch.Tensor]:
        """
        Encode a batch of prompts -> list of `(s_i, d_model)` active-token embeddings on `device`
        with `dtype`. Pads each chunk only to the chunk's max active length (capped at `max_len`),
        passes a boolean `attention_mask` to prevent pad leakage in self-attention, and masks out
        padded positions before returning per-phrase active slices.
        """
        if not texts:
            return []
        dev = device or torch.device("cpu")
        if max_len <= 0:
            return [torch.zeros((0, self.shared.embedding_dim), device=dev, dtype=dtype) for _ in texts]
        if self.tokenizer is None:
            raise RuntimeError("UMT5XXLEncoder has no SentencePiece tokenizer loaded.")

        chunk_size = max(1, int(max_batch_size))
        pad_id = self.tokenizer.pad_token_id
        emb_dev = self.shared.weight.device
        results: list[torch.Tensor] = []

        for start in range(0, len(texts), chunk_size):
            chunk = texts[start : start + chunk_size]
            id_lists = [self.tokenizer.encode_ids(t, max_len=max_len) for t in chunk]
            lengths = [len(ids) for ids in id_lists]
            seq_len = max(lengths)

            ids = torch.full((len(chunk), seq_len), pad_id, dtype=torch.long, device=emb_dev)
            attention_mask = torch.zeros((len(chunk), seq_len), dtype=torch.bool, device=dev)
            for i, id_list in enumerate(id_lists):
                n_tok = len(id_list)
                ids[i, :n_tok] = torch.tensor(id_list, dtype=torch.long, device=emb_dev)
                attention_mask[i, :n_tok] = True

            x = self.shared(ids).to(device=dev, dtype=dtype)
            x = torch.nan_to_num(x)
            out = self.encoder(x, attention_mask=attention_mask)
            out = out * attention_mask.unsqueeze(-1).to(dtype=out.dtype)
            for i, n_tok in enumerate(lengths):
                results.append(out[i, :n_tok].contiguous())

        return results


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
