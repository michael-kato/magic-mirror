"""
Standalone pure-PyTorch Qwen3-0.6B text encoder + local Qwen2.5 & T5 tokenizers for Cosmos DiT.
100% offline.
"""
from __future__ import annotations

import gc
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from transformers import Qwen2Tokenizer, T5TokenizerFast

from resource_guard import assert_ram_for_file

TOKENIZER_ROOT = Path(__file__).resolve().parent / "tokenizers"


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)


def _apply_split_half_rope(
    xq: torch.Tensor,
    xk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # xq, xk: (B, H, S, D); cos, sin: (1, 1, S, D//2)
    def _rot(x: torch.Tensor) -> torch.Tensor:
        d2 = x.shape[-1] // 2
        x0 = x[..., :d2].float()
        x1 = x[..., d2:].float()
        out0 = x0 * cos - x1 * sin
        out1 = x0 * sin + x1 * cos
        return torch.cat([out0, out1], dim=-1).to(x.dtype)

    return _rot(xq), _rot(xk)


class Qwen3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int = 1024,
        num_heads: int = 16,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = _apply_split_half_rope(q, k, cos, sin)
        if self.num_heads != self.num_kv_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=(attn_mask is None))
        out = out.transpose(1, 2).reshape(b, s, self.num_heads * self.head_dim)
        return self.o_proj(out)


class Qwen3MLP(nn.Module):
    def __init__(self, hidden_size: int = 1024, intermediate_size: int = 3072) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3Layer(nn.Module):
    def __init__(
        self,
        hidden_size: int = 1024,
        intermediate_size: int = 3072,
        num_heads: int = 16,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = Qwen3Attention(hidden_size, num_heads, num_kv_heads, head_dim, rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = Qwen3MLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, attn_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3Backbone(nn.Module):
    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 1024,
        intermediate_size: int = 3072,
        num_layers: int = 28,
        num_heads: int = 16,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        rope_theta: float = 1000000.0,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                Qwen3Layer(hidden_size, intermediate_size, num_heads, num_kv_heads, head_dim, rms_norm_eps)
                for _ in range(num_layers)
            ]
        )
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self._rope_inv_freq: torch.Tensor | None = None
        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._rope_cos is None
            or self._rope_sin is None
            or self._rope_cos.device != device
            or seq_len > self._rope_cos.shape[2]
        ):
            if self._rope_inv_freq is None or self._rope_inv_freq.device != device:
                self._rope_inv_freq = 1.0 / (
                    self.rope_theta
                    ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim)
                )
            cache_len = max(seq_len, 512)
            if self._rope_cos is not None and self._rope_cos.device == device:
                cache_len = max(cache_len, self._rope_cos.shape[2] * 2)
            pos = torch.arange(cache_len, device=device, dtype=torch.float32)
            freqs = torch.outer(pos, self._rope_inv_freq)  # (cache_len, D//2)
            self._rope_cos = freqs.cos().view(1, 1, cache_len, -1)
            self._rope_sin = freqs.sin().view(1, 1, cache_len, -1)
        return self._rope_cos[:, :, :seq_len, :], self._rope_sin[:, :, :seq_len, :]

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, s = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = self._get_rope(s, x.device)

        causal_mask: torch.Tensor | None = None
        if attention_mask is not None and not bool(attention_mask.all()):
            # Build combined causal + padding mask: (B, 1, S, S)
            tri = torch.full((s, s), float("-inf"), device=x.device, dtype=x.dtype).triu(1)
            pad = (1.0 - attention_mask.to(dtype=x.dtype)).view(b, 1, 1, s) * (-1e9)
            causal_mask = tri.view(1, 1, s, s) + pad

        for layer in self.layers:
            x = layer(x, cos, sin, causal_mask)
        return self.norm(x)


class Qwen3TextEncoder(nn.Module):
    """Loads qwen_3_06b_base.safetensors directly and exposes Cosmos dual-tokenization (Qwen3 + T5)."""

    def __init__(self, model: Qwen3Backbone) -> None:
        super().__init__()
        self.model = model
        qwen_dir = TOKENIZER_ROOT / "qwen25_tokenizer"
        t5_dir = TOKENIZER_ROOT / "t5_tokenizer"
        self.qwen_tokenizer = Qwen2Tokenizer.from_pretrained(str(qwen_dir), local_files_only=True)
        self.t5_tokenizer = T5TokenizerFast.from_pretrained(str(t5_dir), local_files_only=True)
        self.pad_token_id = 151643

    def tokenize_cosmos_dual(self, text: str) -> tuple[list[int], list[int]]:
        q_ids = self.qwen_tokenizer(text, add_special_tokens=False)["input_ids"]
        if not q_ids:
            q_ids = [self.pad_token_id]
        t5_ids = self.t5_tokenizer(text, add_special_tokens=True)["input_ids"]
        if not t5_ids:
            t5_ids = [1]  # T5 EOS
        return q_ids, t5_ids

    def tokenize_cosmos_dual_batch(self, texts: list[str]) -> tuple[list[list[int]], list[list[int]]]:
        if not texts:
            return [], []
        q_raw = self.qwen_tokenizer(texts, add_special_tokens=False)["input_ids"]
        t5_raw = self.t5_tokenizer(texts, add_special_tokens=True)["input_ids"]
        q_ids_list = [ids if ids else [self.pad_token_id] for ids in q_raw]
        t5_ids_list = [ids if ids else [1] for ids in t5_raw]
        return q_ids_list, t5_ids_list

    @torch.inference_mode()
    def encode_cosmos_dual(
        self,
        text: str,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_ids, t5_ids = self.tokenize_cosmos_dual(text)
        q_t = torch.tensor([q_ids], dtype=torch.long, device=device)
        t5_t = torch.tensor([t5_ids], dtype=torch.long, device=device)
        t5_w = torch.ones((1, len(t5_ids), 1), dtype=dtype, device=device)
        hidden = self.model(q_t).to(dtype=dtype)
        return hidden, t5_t, t5_w

    @torch.inference_mode()
    def encode_cosmos_dual_batch(
        self,
        texts: list[str],
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_batch_size: int = 64,
    ) -> tuple[list[torch.Tensor], list[list[int]]]:
        if not texts:
            return [], []
        q_ids_list, t5_ids_list = self.tokenize_cosmos_dual_batch(texts)
        buckets: dict[int, list[int]] = {}
        for idx, q_ids in enumerate(q_ids_list):
            buckets.setdefault(len(q_ids), []).append(idx)

        hiddens: list[torch.Tensor | None] = [None] * len(texts)
        for _q_len, idxs in buckets.items():
            for start in range(0, len(idxs), max_batch_size):
                chunk_idxs = idxs[start : start + max_batch_size]
                q_t = torch.tensor([q_ids_list[i] for i in chunk_idxs], dtype=torch.long, device=device)
                h_chunk = self.model(q_t).to(dtype=dtype)
                for local_i, orig_i in enumerate(chunk_idxs):
                    hiddens[orig_i] = h_chunk[local_i]

        return [h for h in hiddens if h is not None], t5_ids_list


def load_qwen3_encoder(path: str, dtype: torch.dtype = torch.bfloat16) -> Qwen3TextEncoder:
    assert_ram_for_file(path, "load_qwen3_encoder")
    sd = safetensors_load_file(path, device="cpu")
    # Strip optional prefix (handles both "model.*" and bare keys)
    clean_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("model."):
            clean_sd[k[len("model.") :]] = v
        else:
            clean_sd[k] = v

    vocab_size, hidden_size = clean_sd["embed_tokens.weight"].shape
    intermediate_size = clean_sd["layers.0.mlp.gate_proj.weight"].shape[0]
    head_dim = clean_sd["layers.0.self_attn.q_norm.weight"].shape[0]
    num_heads = clean_sd["layers.0.self_attn.q_proj.weight"].shape[0] // head_dim
    num_kv_heads = clean_sd["layers.0.self_attn.k_proj.weight"].shape[0] // head_dim
    layer_ids = {int(k.split(".")[1]) for k in clean_sd if k.startswith("layers.")}
    num_layers = max(layer_ids) + 1 if layer_ids else 28

    with torch.device("meta"):
        backbone = Qwen3Backbone(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_layers=num_layers,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
    backbone.load_state_dict(clean_sd, strict=False, assign=True)
    backbone.to(dtype=dtype).eval()
    del sd, clean_sd
    gc.collect()
    return Qwen3TextEncoder(backbone)
