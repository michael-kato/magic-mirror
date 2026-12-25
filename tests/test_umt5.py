"""CPU unit tests for shared T5/UMT5 stack parity, per-layer bias, and FP8 checkpoint loading."""
from __future__ import annotations

import ast
import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sentencepiece as spm
import torch
import torch.nn.functional as F
from safetensors.torch import save_file as safetensors_save_file

from native_runtime import t5_common, t5_old, umt5
from native_runtime.t5_common import FP8Linear, T5Attention, T5LayerNorm, T5Stack
from native_runtime.t5_old import OldT5XXLEncoder, load_oldt5_xxl
from native_runtime.umt5 import UMT5DenseGatedActDense, UMT5XXLEncoder, load_umt5_xxl


def _make_small_umt5(
    num_layers: int = 4,
    d_model: int = 32,
    inner_dim: int = 32,
    d_ff: int = 64,
    num_heads: int = 4,
    vocab_size: int = 64,
    seed: int = 123,
    dtype: torch.dtype = torch.float32,
) -> UMT5XXLEncoder:
    gen = torch.Generator().manual_seed(seed)
    enc = UMT5XXLEncoder(
        d_model=d_model,
        inner_dim=inner_dim,
        d_ff=d_ff,
        num_heads=num_heads,
        num_layers=num_layers,
        vocab_size=vocab_size,
        sp_processor=None,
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
def _reference_umt5_stack_forward(
    stack: T5Stack,
    x: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent reference matching UMT5 per-layer relative bias and gated-GELU FFN."""
    mask: torch.Tensor | None = None
    if attention_mask is not None and not bool(attention_mask.bool().all()):
        b, s = attention_mask.shape
        mask = torch.zeros((b, 1, 1, s), device=x.device, dtype=x.dtype)
        mask.masked_fill_(~attention_mask.to(device=x.device, dtype=torch.bool).view(b, 1, 1, s), -1e9)

    for blk in stack.block:
        sa: T5Attention = blk.layer[0].SelfAttention
        h = blk.layer[0].layer_norm(x)
        b, s, _ = h.shape
        q = sa.q(h).view(b, s, sa.num_heads, sa.head_dim).transpose(1, 2)
        k = sa.k(h).view(b, s, sa.num_heads, sa.head_dim).transpose(1, 2)
        v = sa.v(h).view(b, s, sa.num_heads, sa.head_dim).transpose(1, 2)
        attn_bias = sa.compute_bias(s, h.device, h.dtype)
        if mask is not None:
            attn_bias = attn_bias + mask
        k_scaled = k * (sa.head_dim**0.5)
        out = F.scaled_dot_product_attention(q, k_scaled, v, attn_mask=attn_bias)
        out = out.transpose(1, 2).reshape(b, s, sa.num_heads * sa.head_dim)
        x = x + sa.o(out)

        ff_layer = blk.layer[1]
        ff_h = ff_layer.layer_norm(x)
        ff = ff_layer.DenseReluDense
        assert isinstance(ff, UMT5DenseGatedActDense)
        x = x + ff.wo(F.gelu(ff.wi_0(ff_h), approximate="tanh") * ff.wi_1(ff_h))

    return stack.final_layer_norm(x)


def _train_tiny_spiece_proto(vocab_size: int = 32) -> bytes:
    buf = io.BytesIO()
    corpus = [
        "hello world",
        "a cinematic wide shot of a glowing lantern",
        "cats and dogs run fast",
        "the quick brown fox jumps over the lazy dog",
    ]
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(corpus),
        model_writer=buf,
        vocab_size=vocab_size,
        model_type="unigram",
        pad_id=0,
        eos_id=1,
        unk_id=2,
        bos_id=-1,
        minloglevel=2,
    )
    return buf.getvalue()


def _build_fp8_checkpoint_tensors(
    model: torch.nn.Module,
    *,
    prefix: str = "",
    include_scaled_fp8: bool = True,
    spiece_proto: bytes | None = None,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(77)
    tensors: dict[str, torch.Tensor] = {}
    fp8_modules = {name for name, m in model.named_modules() if isinstance(m, FP8Linear)}

    for name, param in model.named_parameters():
        mod_name = name.rsplit(".", 1)[0] if "." in name else ""
        key = f"{prefix}{name}"
        if name.endswith(".weight") and mod_name in fp8_modules:
            raw = (torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.25).to(torch.float8_e4m3fn)
            tensors[key] = raw
            tensors[f"{prefix}{mod_name}.scale_weight"] = torch.tensor(0.5, dtype=torch.float32)
            tensors[f"{prefix}{mod_name}.scale_input"] = torch.tensor(1.0, dtype=torch.float32)
        else:
            tensors[key] = (torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.1).to(torch.float32)

    if include_scaled_fp8:
        tensors["scaled_fp8"] = torch.empty((2,), dtype=torch.float8_e4m3fn)
    if spiece_proto is not None:
        tensors["spiece_model"] = torch.from_numpy(np.frombuffer(spiece_proto, dtype=np.uint8).copy())
    return tensors


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mask_mode", ["none", "all_ones", "padded"])
def test_umt5_stack_forward_parity(dtype: torch.dtype, mask_mode: str) -> None:
    enc = _make_small_umt5(num_layers=4, d_model=32, inner_dim=32, d_ff=64, num_heads=4, dtype=dtype)
    gen = torch.Generator().manual_seed(321)
    x = torch.randn((2, 10, 32), generator=gen, dtype=torch.float32).to(dtype=dtype)

    if mask_mode == "none":
        attn_mask = None
    elif mask_mode == "all_ones":
        attn_mask = torch.ones((2, 10), dtype=torch.long)
    else:
        attn_mask = torch.tensor(
            [
                [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
            ],
            dtype=torch.long,
        )

    expected = _reference_umt5_stack_forward(enc.encoder, x, attention_mask=attn_mask)
    actual = enc.encoder(x, attention_mask=attn_mask)

    assert actual.shape == expected.shape
    assert actual.dtype == dtype
    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    assert torch.allclose(actual, expected, atol=atol, rtol=rtol)

    if mask_mode == "all_ones":
        assert torch.equal(actual, enc.encoder(x, attention_mask=None))


def test_umt5_per_layer_rel_bias_and_mask_application() -> None:
    enc = _make_small_umt5(num_layers=4, d_model=32, inner_dim=32, d_ff=64, num_heads=4, dtype=torch.float32)
    stack = enc.encoder
    assert stack.per_layer_rel_bias is True
    assert all(blk.layer[0].SelfAttention.relative_attention_bias is not None for blk in stack.block)

    mask_received_layers: list[int] = []
    mask_shapes: list[tuple[int, ...]] = []
    past_bias_was_none: list[bool] = []

    for idx, blk in enumerate(stack.block):
        sa = blk.layer[0].SelfAttention
        orig_fwd = sa.forward

        def _make_wrapped(layer_idx: int, fn: Any) -> Any:
            def _wrapped(x: torch.Tensor, mask: torch.Tensor | None = None, past_bias: torch.Tensor | None = None):
                past_bias_was_none.append(past_bias is None)
                if mask is not None:
                    mask_received_layers.append(layer_idx)
                    mask_shapes.append(tuple(mask.shape))
                return fn(x, mask=mask, past_bias=past_bias)

            return _wrapped

        sa.forward = _make_wrapped(idx, orig_fwd)  # type: ignore[method-assign]

    gen = torch.Generator().manual_seed(555)
    x = torch.randn((2, 8, 32), generator=gen, dtype=torch.float32)

    # 1) attention_mask=None -> no layer receives mask
    stack(x, attention_mask=None)
    assert mask_received_layers == []
    assert all(past_bias_was_none)

    # 2) all-ones attention_mask -> no layer receives mask
    mask_received_layers.clear()
    past_bias_was_none.clear()
    stack(x, attention_mask=torch.ones((2, 8), dtype=torch.long))
    assert mask_received_layers == []
    assert all(past_bias_was_none)

    # 3) padded attention_mask -> every layer receives mask of shape (2, 1, 1, 8)
    mask_received_layers.clear()
    mask_shapes.clear()
    past_bias_was_none.clear()
    padded_mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.long)
    out_before = stack(x, attention_mask=padded_mask)
    assert mask_received_layers == [0, 1, 2, 3]
    assert mask_shapes == [(2, 1, 1, 8)] * 4
    assert all(past_bias_was_none)

    # 4) Modifying layer 1's relative_attention_bias (non-constant shift) must affect output
    with torch.no_grad():
        stack.block[1].layer[0].SelfAttention.relative_attention_bias.weight[0].add_(5.0)
    out_after = stack(x, attention_mask=padded_mask)
    assert not torch.allclose(out_before, out_after)


def test_state_dict_keys_preserved_for_oldt5_and_umt5() -> None:
    old_enc = OldT5XXLEncoder(d_model=16, inner_dim=16, d_ff=32, num_heads=4, num_layers=2, vocab_size=32)
    old_keys = set(old_enc.state_dict().keys())
    assert "shared.weight" in old_keys
    assert "encoder.final_layer_norm.weight" in old_keys
    assert "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight" in old_keys
    assert "encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight" not in old_keys
    assert "encoder.block.0.layer.1.DenseReluDense.wi.weight" in old_keys
    assert "encoder.block.0.layer.1.DenseReluDense.wo.weight" in old_keys

    umt5_enc = UMT5XXLEncoder(d_model=16, inner_dim=16, d_ff=32, num_heads=4, num_layers=2, vocab_size=32)
    umt5_keys = set(umt5_enc.state_dict().keys())
    assert "shared.weight" in umt5_keys
    assert "encoder.final_layer_norm.weight" in umt5_keys
    assert "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight" in umt5_keys
    assert "encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight" in umt5_keys
    assert "encoder.block.0.layer.1.DenseReluDense.wi_0.weight" in umt5_keys
    assert "encoder.block.0.layer.1.DenseReluDense.wi_1.weight" in umt5_keys
    assert "encoder.block.0.layer.1.DenseReluDense.wo.weight" in umt5_keys


@pytest.mark.parametrize("use_path", [True, False])
def test_load_oldt5_xxl_path_fp8_and_scaled_fp8_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_path: bool,
) -> None:
    ram_calls: list[tuple[str, str, float]] = []
    monkeypatch.setattr(
        t5_common,
        "assert_ram_for_file",
        lambda path, context, multiplier=1.5: ram_calls.append((path, context, multiplier)),
    )

    template = OldT5XXLEncoder(d_model=16, inner_dim=16, d_ff=32, num_heads=4, num_layers=2, vocab_size=64)
    tensors = _build_fp8_checkpoint_tensors(template, prefix="transformer.", include_scaled_fp8=True)
    ckpt = tmp_path / "oldt5_tiny_fp8.safetensors"
    safetensors_save_file(tensors, str(ckpt))

    arg: str | Path = ckpt if use_path else str(ckpt)
    loaded = load_oldt5_xxl(arg, dtype=torch.bfloat16)

    assert ram_calls == [(str(ckpt), "load_oldt5_xxl", 1.5)]
    assert isinstance(loaded, OldT5XXLEncoder)
    assert not loaded.training
    assert loaded.shared.weight.shape == (64, 16)
    assert loaded.shared.weight.dtype == torch.bfloat16
    assert len(loaded.encoder.block) == 2

    q_mod = loaded.encoder.block[0].layer[0].SelfAttention.q
    assert isinstance(q_mod, FP8Linear)
    assert q_mod.weight.dtype == torch.float8_e4m3fn
    assert q_mod.scale_weight is not None
    assert q_mod.scale_weight.dtype == torch.float32
    assert torch.allclose(q_mod.scale_weight, torch.tensor(0.5, dtype=torch.float32))

    # Non-FP8 norm & bias weights are cast to target dtype
    assert loaded.encoder.final_layer_norm.weight.dtype == torch.bfloat16
    assert loaded.encoder.block[0].layer[0].SelfAttention.relative_attention_bias.weight.dtype == torch.bfloat16

    x = torch.randn((1, 5, 16), dtype=torch.bfloat16)
    out = loaded.encoder(x)
    assert out.shape == (1, 5, 16)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("use_path", [True, False])
def test_load_umt5_xxl_path_fp8_scaled_fp8_and_spiece_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_path: bool,
) -> None:
    ram_calls: list[tuple[str, str, float]] = []
    monkeypatch.setattr(
        t5_common,
        "assert_ram_for_file",
        lambda path, context, multiplier=1.5: ram_calls.append((path, context, multiplier)),
    )

    vocab_size = 32
    sp_proto = _train_tiny_spiece_proto(vocab_size=vocab_size)
    template = UMT5XXLEncoder(d_model=16, inner_dim=16, d_ff=32, num_heads=4, num_layers=2, vocab_size=vocab_size)
    tensors = _build_fp8_checkpoint_tensors(
        template,
        prefix="umt5xxl.transformer.",
        include_scaled_fp8=True,
        spiece_proto=sp_proto,
    )
    ckpt = tmp_path / "umt5_tiny_fp8.safetensors"
    safetensors_save_file(tensors, str(ckpt))

    arg: str | Path = ckpt if use_path else str(ckpt)
    loaded = load_umt5_xxl(arg, dtype=torch.bfloat16)

    assert ram_calls == [(str(ckpt), "load_umt5_xxl", 1.5)]
    assert isinstance(loaded, UMT5XXLEncoder)
    assert not loaded.training
    assert loaded.tokenizer is not None
    assert loaded.shared.weight.shape == (vocab_size, 16)
    assert loaded.shared.weight.dtype == torch.bfloat16
    assert len(loaded.encoder.block) == 2

    wi0 = loaded.encoder.block[0].layer[1].DenseReluDense.wi_0
    assert isinstance(wi0, FP8Linear)
    assert wi0.weight.dtype == torch.float8_e4m3fn
    assert wi0.scale_weight is not None
    assert wi0.scale_weight.dtype == torch.float32

    emb = loaded.encode_prompt("hello world", max_len=16, device=torch.device("cpu"), dtype=torch.float32)
    assert emb.shape == (1, 16, 16)
    assert torch.isfinite(emb).all()
    active_len = len(loaded.tokenizer.encode_ids("hello world", max_len=16))
    assert active_len < 16
    assert torch.equal(emb[:, active_len:, :], torch.zeros((1, 16 - active_len, 16), dtype=torch.float32))


def test_load_umt5_xxl_missing_spiece_model_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(t5_common, "assert_ram_for_file", lambda *args, **kwargs: None)
    ckpt = tmp_path / "umt5_no_spiece.safetensors"
    safetensors_save_file({"scaled_fp8": torch.empty((2,), dtype=torch.float8_e4m3fn)}, str(ckpt))
    with pytest.raises(RuntimeError, match="umt5_no_spiece\\.safetensors.*spiece_model"):
        load_umt5_xxl(ckpt)


def test_umt5_has_no_t5_old_imports_and_t5_old_reexports() -> None:
    umt5_path = Path(umt5.__file__)
    tree = ast.parse(umt5_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "t5_old" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert node.module is None or "t5_old" not in node.module

    assert t5_old.FP8Linear is t5_common.FP8Linear
    assert t5_old.T5LayerNorm is t5_common.T5LayerNorm
    assert t5_old.T5Attention is t5_common.T5Attention
    assert t5_old.T5Stack is t5_common.T5Stack
