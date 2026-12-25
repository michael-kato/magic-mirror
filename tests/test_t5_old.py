"""CPU equivalence, regression, edge-case, and benchmark tests for native_runtime.t5_old."""
from __future__ import annotations

import time
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from native_runtime.t5_old import FP8Linear, OldT5XXLEncoder, T5Attention, T5Stack


def _make_small_encoder(
    num_layers: int = 4,
    d_model: int = 32,
    inner_dim: int = 32,
    d_ff: int = 64,
    num_heads: int = 4,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> OldT5XXLEncoder:
    """Create a deterministic, small synthetic OldT5XXLEncoder on CPU."""
    gen = torch.Generator().manual_seed(seed)
    enc = OldT5XXLEncoder(
        d_model=d_model,
        inner_dim=inner_dim,
        d_ff=d_ff,
        num_heads=num_heads,
        num_layers=num_layers,
    )
    with torch.no_grad():
        for mod in enc.modules():
            if isinstance(mod, FP8Linear):
                w = torch.randn(mod.weight.shape, generator=gen, dtype=torch.float32) * 0.05
                mod.weight.data = w.to(dtype=dtype)
            elif isinstance(mod, torch.nn.Embedding):
                w = torch.randn(mod.weight.shape, generator=gen, dtype=torch.float32) * 0.1
                mod.weight.data = w.to(dtype=dtype)
        for p in enc.parameters():
            if p.dtype != dtype:
                p.data = p.data.to(dtype=dtype)
    enc.eval()
    return enc


@torch.inference_mode()
def _baseline_stack_forward(
    stack: T5Stack,
    x: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Reference baseline matching the previous T5Stack + T5Attention behavior.

    Returns (output, bias_alloc_bytes) where bias_alloc_bytes counts the transient
    mask and per-layer (past_bias + mask) allocations.
    """
    bias_alloc_bytes = 0
    mask: torch.Tensor | None = None
    if attention_mask is not None:
        b, s = attention_mask.shape
        m = (1.0 - attention_mask.to(dtype=x.dtype)).view(b, 1, 1, s).expand(b, 1, s, s)
        mask = m.masked_fill(m.bool(), -1e9)
        bias_alloc_bytes += mask.numel() * mask.element_size()

    past_bias: torch.Tensor | None = None
    for blk in stack.block:
        sa: T5Attention = blk.layer[0].SelfAttention
        h = blk.layer[0].layer_norm(x)
        b, s, _ = h.shape
        q = sa.q(h).view(b, s, sa.num_heads, sa.head_dim).transpose(1, 2)
        k = sa.k(h).view(b, s, sa.num_heads, sa.head_dim).transpose(1, 2)
        v = sa.v(h).view(b, s, sa.num_heads, sa.head_dim).transpose(1, 2)
        if sa.relative_attention_bias is not None:
            past_bias = sa.compute_bias(s, h.device, h.dtype)
            bias_alloc_bytes += past_bias.numel() * past_bias.element_size()
        attn_bias = past_bias
        if mask is not None:
            attn_bias = mask if attn_bias is None else (attn_bias + mask)
            bias_alloc_bytes += attn_bias.numel() * attn_bias.element_size()
        k_scaled = k * (sa.head_dim**0.5)
        out = F.scaled_dot_product_attention(q, k_scaled, v, attn_mask=attn_bias)
        out = out.transpose(1, 2).reshape(b, s, sa.num_heads * sa.head_dim)
        x = x + sa.o(out)
        x = blk.layer[1](x)
    return stack.final_layer_norm(x), bias_alloc_bytes


@torch.inference_mode()
def _baseline_encode_prompt(
    enc: OldT5XXLEncoder,
    text: str,
    max_len: int = 512,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, int]:
    """Reference baseline matching the previous padded OldT5XXLEncoder.encode_prompt."""
    dev = torch.device("cpu")
    toks = enc.tokenizer(
        text,
        padding="max_length",
        max_length=max_len,
        truncation=True,
        return_tensors="pt",
    )
    ids = toks["input_ids"].to(dev)
    attn_mask = toks["attention_mask"].to(dev)
    x = enc.shared(ids).to(device=dev, dtype=dtype)
    x = torch.nan_to_num(x)
    out, bias_alloc_bytes = _baseline_stack_forward(enc.encoder, x, attention_mask=attn_mask)
    out = out * attn_mask.unsqueeze(-1).to(dtype=out.dtype)
    return out, bias_alloc_bytes


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "case_name,prompt,max_len",
    [
        ("empty", "", 64),
        ("short", "a cinematic wide shot of a glowing lantern in rain", 64),
        ("max_len", " ".join(f"token{i}" for i in range(120)), 64),
    ],
)
def test_encode_prompt_parity_and_exact_zero_padding(
    dtype: torch.dtype,
    case_name: str,
    prompt: str,
    max_len: int,
) -> None:
    enc = _make_small_encoder(num_layers=4, d_model=32, inner_dim=32, d_ff=64, num_heads=4, dtype=dtype)
    expected, _ = _baseline_encode_prompt(enc, prompt, max_len=max_len, dtype=dtype)
    actual = enc.encode_prompt(prompt, max_len=max_len, device=torch.device("cpu"), dtype=dtype)

    assert actual.shape == (1, max_len, 32)
    assert actual.dtype == dtype
    assert actual.device == torch.device("cpu")

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    assert torch.allclose(actual, expected, atol=atol, rtol=rtol), (
        f"Parity mismatch for {case_name} ({dtype}): max_abs={(actual - expected).abs().max().item()}"
    )

    active_len = enc.tokenizer(prompt, padding=False, max_length=max_len, truncation=True, return_tensors="pt")[
        "input_ids"
    ].shape[1]
    if active_len < max_len:
        padded_slice = actual[:, active_len:, :]
        assert torch.equal(padded_slice, torch.zeros_like(padded_slice)), (
            f"Padded positions must be exact zeros for {case_name}"
        )


def test_encode_prompt_zero_token_guard() -> None:
    enc = _make_small_encoder(num_layers=2, d_model=32, inner_dim=32, d_ff=64, num_heads=4, dtype=torch.float32)

    encoder_called = False
    orig_encoder_forward = enc.encoder.forward

    def _fail_if_called(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal encoder_called
        encoder_called = True
        return orig_encoder_forward(*args, **kwargs)

    enc.encoder.forward = _fail_if_called  # type: ignore[method-assign]
    enc.tokenizer = lambda *args, **kwargs: {"input_ids": torch.empty((1, 0), dtype=torch.long)}  # type: ignore[assignment]

    out = enc.encode_prompt("", max_len=16, device=torch.device("cpu"), dtype=torch.bfloat16)
    assert not encoder_called
    assert out.shape == (1, 16, 32)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, torch.zeros((1, 16, 32), dtype=torch.bfloat16))


def test_encode_prompt_max_len_zero_guard() -> None:
    enc = _make_small_encoder(num_layers=2, d_model=32, inner_dim=32, d_ff=64, num_heads=4, dtype=torch.float32)
    out = enc.encode_prompt("hello", max_len=0, device=torch.device("cpu"), dtype=torch.float32)
    assert out.shape == (1, 0, 32)
    assert out.dtype == torch.float32


def test_t5stack_adds_mask_to_past_bias_at_most_once() -> None:
    enc = _make_small_encoder(num_layers=6, d_model=32, inner_dim=32, d_ff=64, num_heads=4, dtype=torch.float32)
    stack = enc.encoder

    mask_received_layers: list[int] = []
    mask_shapes: list[tuple[int, ...]] = []

    for idx, blk in enumerate(stack.block):
        sa = blk.layer[0].SelfAttention
        orig_fwd = sa.forward

        def _make_wrapped(layer_idx: int, fn: Any) -> Any:
            def _wrapped(x: torch.Tensor, mask: torch.Tensor | None = None, past_bias: torch.Tensor | None = None):
                if mask is not None:
                    mask_received_layers.append(layer_idx)
                    mask_shapes.append(tuple(mask.shape))
                return fn(x, mask=mask, past_bias=past_bias)

            return _wrapped

        sa.forward = _make_wrapped(idx, orig_fwd)  # type: ignore[method-assign]

    gen = torch.Generator().manual_seed(123)
    x = torch.randn((2, 12, 32), generator=gen, dtype=torch.float32)

    # 1) attention_mask=None -> 0 mask additions
    mask_received_layers.clear()
    out_none = stack(x, attention_mask=None)
    assert mask_received_layers == []

    # 2) all-ones attention_mask -> 0 mask additions and exact match with None
    mask_received_layers.clear()
    out_ones = stack(x, attention_mask=torch.ones((2, 12), dtype=torch.long))
    assert mask_received_layers == []
    assert torch.equal(out_ones, out_none)

    # 3) padded batched attention_mask -> exactly 1 mask addition (layer 0), shape (b, 1, 1, s)
    mask_received_layers.clear()
    mask_shapes.clear()
    padded_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    out_padded = stack(x, attention_mask=padded_mask)
    expected_padded, _ = _baseline_stack_forward(stack, x, attention_mask=padded_mask)
    assert mask_received_layers == [0]
    assert mask_shapes == [(2, 1, 1, 12)]
    assert torch.allclose(out_padded, expected_padded, atol=1e-5, rtol=1e-4)


def test_t5attention_does_not_mutate_caller_past_bias() -> None:
    sa = T5Attention(d_model=16, inner_dim=16, num_heads=4, has_rel_bias=False)
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for mod in sa.modules():
            if isinstance(mod, FP8Linear):
                mod.weight.data = torch.randn(mod.weight.shape, generator=gen, dtype=torch.float32) * 0.1

    x = torch.randn((2, 6, 16), generator=gen, dtype=torch.float32)
    past_bias = torch.randn((1, 4, 6, 6), generator=gen, dtype=torch.float32)
    past_bias_orig = past_bias.clone()
    mask = torch.zeros((2, 1, 1, 6), dtype=torch.float32)
    mask[0, :, :, 4:] = -1e9
    mask[1, :, :, 3:] = -1e9

    _, returned_bias = sa(x, mask=mask, past_bias=past_bias)
    assert torch.equal(past_bias, past_bias_orig), "Caller-owned past_bias must not be mutated in place"
    assert returned_bias is not None
    assert returned_bias.shape == (2, 4, 6, 6)
    assert torch.allclose(returned_bias, past_bias_orig + mask)


def test_benchmark_latency_and_bias_allocations() -> None:
    """Record before-and-after CPU wall-clock latency and bias allocation bytes."""
    enc = _make_small_encoder(
        num_layers=24,
        d_model=64,
        inner_dim=64,
        d_ff=128,
        num_heads=16,
        seed=99,
        dtype=torch.float32,
    )
    max_len = 512

    # Construct prompts with exact token counts: 1 (empty), 32 (short), 512 (full)
    empty_prompt = ""
    short_words = ["cat"] * 31
    short_prompt = " ".join(short_words)
    full_prompt = " ".join(["cat"] * 600)

    def _tok_len(text: str) -> int:
        return enc.tokenizer(text, padding=False, max_length=max_len, truncation=True, return_tensors="pt")[
            "input_ids"
        ].shape[1]

    assert _tok_len(empty_prompt) == 1
    assert _tok_len(short_prompt) == 32
    assert _tok_len(full_prompt) == 512

    # Measure optimized bias allocations via lightweight wrapper on layer 0 compute_bias
    alloc_tracker = {"bytes": 0}
    orig_compute_bias = enc.encoder.block[0].layer[0].SelfAttention.compute_bias

    def _tracked_compute_bias(seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        t = orig_compute_bias(seq_len, device, dtype)
        alloc_tracker["bytes"] += t.numel() * t.element_size()
        return t

    enc.encoder.block[0].layer[0].SelfAttention.compute_bias = _tracked_compute_bias  # type: ignore[method-assign]

    cases = [
        ("empty (1 tok)", empty_prompt),
        ("short (32 tok)", short_prompt),
        ("full (512 tok)", full_prompt),
    ]

    results: list[tuple[str, float, float, int, int]] = []
    for label, prompt in cases:
        # Warmup
        _ = enc.encode_prompt(prompt, max_len=max_len, device=torch.device("cpu"), dtype=torch.float32)

        t0 = time.perf_counter()
        base_out, base_bias_bytes = _baseline_encode_prompt(enc, prompt, max_len=max_len, dtype=torch.float32)
        base_ms = (time.perf_counter() - t0) * 1000.0

        alloc_tracker["bytes"] = 0
        t1 = time.perf_counter()
        opt_out = enc.encode_prompt(prompt, max_len=max_len, device=torch.device("cpu"), dtype=torch.float32)
        opt_ms = (time.perf_counter() - t1) * 1000.0
        opt_bias_bytes = alloc_tracker["bytes"]

        assert torch.allclose(opt_out, base_out, atol=1e-4, rtol=1e-4)
        # Optimized path allocates only 1 relative_bias tensor of size (1, H, s, s) and 0 mask/add tensors
        assert opt_bias_bytes < base_bias_bytes / 20
        results.append((label, base_ms, opt_ms, base_bias_bytes, opt_bias_bytes))

    print("\nT5 CPU Benchmark (24 layers, H=16, max_len=512, fp32):")
    for label, base_ms, opt_ms, base_b, opt_b in results:
        speedup = base_ms / max(opt_ms, 1e-6)
        print(
            f"  {label:15s} | baseline: {base_ms:7.2f} ms, {base_b / (1024**2):6.2f} MiB bias"
            f" | optimized: {opt_ms:7.2f} ms, {opt_b / (1024**2):6.4f} MiB bias"
            f" | speedup: {speedup:5.1f}x"
        )
