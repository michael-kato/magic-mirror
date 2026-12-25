"""
Shared pure-PyTorch T5 / UMT5 encoder primitives and FP8 safetensors checkpoint loader.

Used by both `native_runtime.t5_old` (OldT5-XXL v1.0 for Cosmos-Predict2) and
`native_runtime.umt5` (UMT5-XXL for Wan 2.x).
"""
from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Callable, TypeVar

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file

from resource_guard import assert_ram_for_file

T = TypeVar("T", bound=nn.Module)

DEFAULT_T5_KEY_PREFIXES: tuple[str, ...] = (
    "transformer.",
    "umt5xxl.transformer.",
    "t5xxl.transformer.",
    "encoder.transformer.",
)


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
        if self.scale_weight is not None:
            w = w * self.scale_weight.to(device=x.device, dtype=x.dtype)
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


class T5LayerFF(nn.Module):
    def __init__(self, d_model: int, d_ff: int, ff_cls: type[nn.Module]) -> None:
        super().__init__()
        self.DenseReluDense = ff_cls(d_model, d_ff)
        self.layer_norm = T5LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.DenseReluDense(self.layer_norm(x))


class T5Attention(nn.Module):
    def __init__(self, d_model: int, inner_dim: int, num_heads: int, has_rel_bias: bool = True) -> None:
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
        b, s, _ = x.shape
        q = self.q(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        if self.relative_attention_bias is not None:
            past_bias = self.compute_bias(s, x.device, x.dtype)

        attn_bias = past_bias
        if mask is not None:
            attn_bias = mask if attn_bias is None else (attn_bias + mask)

        # T5 / UMT5 does NOT divide QK by sqrt(head_dim); compensate for SDPA's 1/sqrt(head_dim)
        k_scaled = k * (self.head_dim**0.5)
        out = F.scaled_dot_product_attention(q, k_scaled, v, attn_mask=attn_bias)
        out = out.transpose(1, 2).reshape(b, s, self.num_heads * self.head_dim)
        return self.o(out), attn_bias


class T5LayerSelfAttention(nn.Module):
    def __init__(self, d_model: int, inner_dim: int, num_heads: int, has_rel_bias: bool) -> None:
        super().__init__()
        self.SelfAttention = T5Attention(d_model, inner_dim, num_heads, has_rel_bias)
        self.layer_norm = T5LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        past_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        out, past_bias = self.SelfAttention(self.layer_norm(x), mask=mask, past_bias=past_bias)
        return x + out, past_bias


class T5Block(nn.Module):
    def __init__(
        self,
        d_model: int,
        inner_dim: int,
        d_ff: int,
        num_heads: int,
        has_rel_bias: bool,
        ff_cls: type[nn.Module],
    ) -> None:
        super().__init__()
        self.layer = nn.ModuleList(
            [
                T5LayerSelfAttention(d_model, inner_dim, num_heads, has_rel_bias),
                T5LayerFF(d_model, d_ff, ff_cls=ff_cls),
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        past_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x, past_bias = self.layer[0](x, mask, past_bias)
        x = self.layer[1](x)
        return x, past_bias


class T5Stack(nn.Module):
    def __init__(
        self,
        num_layers: int = 24,
        d_model: int = 1024,
        inner_dim: int = 16384,
        d_ff: int = 65536,
        num_heads: int = 128,
        ff_cls: type[nn.Module] | None = None,
        per_layer_rel_bias: bool = False,
    ) -> None:
        super().__init__()
        if ff_cls is None:
            raise ValueError("T5Stack requires an explicit feed-forward class `ff_cls`.")
        self.per_layer_rel_bias = per_layer_rel_bias
        self.block = nn.ModuleList(
            [
                T5Block(
                    d_model,
                    inner_dim,
                    d_ff,
                    num_heads,
                    has_rel_bias=(per_layer_rel_bias or i == 0),
                    ff_cls=ff_cls,
                )
                for i in range(num_layers)
            ]
        )
        self.final_layer_norm = T5LayerNorm(d_model)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        mask: torch.Tensor | None = None
        if attention_mask is not None and not bool(attention_mask.bool().all()):
            b, s = attention_mask.shape
            mask = torch.zeros((b, 1, 1, s), device=x.device, dtype=x.dtype)
            mask.masked_fill_(~attention_mask.to(device=x.device, dtype=torch.bool).view(b, 1, 1, s), -1e9)
        past_bias: torch.Tensor | None = None
        for idx, blk in enumerate(self.block):
            layer_mask = mask if (self.per_layer_rel_bias or idx == 0) else None
            x, past_bias = blk(x, layer_mask, None if self.per_layer_rel_bias else past_bias)
        return self.final_layer_norm(x)


def load_t5_fp8_checkpoint(
    path: str | Path,
    *,
    caller_name: str,
    ff_weight_key: str,
    build_model: Callable[[int, int, int, int, int, int], T],
    dtype: torch.dtype = torch.bfloat16,
    extra_keys: tuple[str, ...] = (),
    key_prefixes: tuple[str, ...] = DEFAULT_T5_KEY_PREFIXES,
    on_extracted: Callable[[dict[str, torch.Tensor], Path], None] | None = None,
    post_meta_init: Callable[[T], None] | None = None,
) -> T:
    """Load an FP8-scaled or BF16/FP16 T5/UMT5 safetensors checkpoint directly on CPU RAM."""
    p = Path(path)
    assert_ram_for_file(str(p), caller_name, multiplier=1.5)
    sd = safetensors_load_file(str(p), device="cpu")

    extracted: dict[str, torch.Tensor] = {}
    clean_sd: dict[str, torch.Tensor] = {}
    scales: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k in extra_keys:
            extracted[k] = v
            continue
        if k == "scaled_fp8":
            continue
        nk = k
        for pref in key_prefixes:
            if nk.startswith(pref):
                nk = nk[len(pref) :]
        if nk.endswith(".scale_weight"):
            scales[nk[: -len(".scale_weight")]] = v
        elif nk.endswith(".scale_input"):
            continue
        else:
            clean_sd[nk] = v

    if on_extracted is not None:
        on_extracted(extracted, p)

    vocab_size, d_model = clean_sd["shared.weight"].shape
    d_ff = clean_sd[ff_weight_key].shape[0]
    inner_dim = clean_sd["encoder.block.0.layer.0.SelfAttention.q.weight"].shape[0]
    num_heads = clean_sd["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"].shape[1]
    blk_ids = {int(k.split(".")[2]) for k in clean_sd if k.startswith("encoder.block.")}
    num_layers = max(blk_ids) + 1 if blk_ids else 24

    with torch.device("meta"):
        model = build_model(d_model, inner_dim, d_ff, num_heads, num_layers, vocab_size)
    if post_meta_init is not None:
        post_meta_init(model)
    model.load_state_dict(clean_sd, strict=False, assign=True)

    # Attach FP8 scale buffers cleanly without converting FP8 weights (keeps RAM footprint compact!)
    mod_map = dict(model.named_modules())
    for mod_name, sc in scales.items():
        m = mod_map.get(mod_name)
        if isinstance(m, FP8Linear):
            m.register_buffer("scale_weight", sc.to(dtype=torch.float32), persistent=False)

    # Ensure non-FP8 params (norms, embeddings) are in target dtype
    for _name, param in model.named_parameters():
        if param.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            param.data = param.data.to(dtype=dtype)

    del sd, clean_sd, scales, extracted
    gc.collect()
    model.eval()
    return model
