"""Unit and regression tests for batched phrase encoding across UMT5-XXL, Cosmos Image, and Diffusers."""
from __future__ import annotations

import inspect
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import forensics_contract
import prompt_probe
import xray
from native_runtime.backend import NativeLocalPipelineFacade
from native_runtime.cosmos_dit import LLMAdapter
from native_runtime.qwen3 import Qwen3Backbone, Qwen3TextEncoder
from native_runtime.umt5 import FP8Linear, UMT5XXLEncoder


class _FakeWordTokenizer:
    """Deterministic lightweight tokenizer matching _SPieceTokenizerAdapter.encode_ids interface."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 1
        self.pad_token_id = 0

    def encode_ids(self, text: str, max_len: int = 512) -> list[int]:
        words = [w for w in text.strip().split() if w]
        ids = [2 + (sum(ord(ch) * (i + 1) for i, ch in enumerate(w)) % (self.vocab_size - 2)) for w in words]
        if len(ids) >= max_len:
            ids = ids[: max_len - 1]
        ids.append(self.eos_token_id)
        return ids

    def tokenize(self, text: str) -> list[str]:
        return [w for w in text.strip().split() if w]


def _make_toy_umt5(
    *,
    d_model: int = 32,
    inner_dim: int = 32,
    d_ff: int = 64,
    num_heads: int = 4,
    num_layers: int = 2,
    vocab_size: int = 256,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> UMT5XXLEncoder:
    torch.manual_seed(seed)
    enc = UMT5XXLEncoder(
        d_model=d_model,
        inner_dim=inner_dim,
        d_ff=d_ff,
        num_heads=num_heads,
        num_layers=num_layers,
        vocab_size=vocab_size,
        sp_processor=None,
    )
    enc.tokenizer = _FakeWordTokenizer(vocab_size=vocab_size)  # type: ignore[assignment]
    with torch.no_grad():
        nn.init.normal_(enc.shared.weight, mean=0.0, std=0.1)
        for mod in enc.modules():
            if isinstance(mod, FP8Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.05)
        enc.to(dtype=dtype)
    enc.eval()
    return enc


class _ToyCrossAttnBlock(nn.Module):
    def __init__(self, text_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.heads = 4
        self.to_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_k = nn.Linear(text_dim, hidden_dim, bias=False)
        self.to_v = nn.Linear(text_dim, hidden_dim, bias=False)


class _ToyDenoiser(nn.Module):
    def __init__(self, text_dim: int, num_layers: int = 3, hidden_dim: int = 32, seed: int = 7) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.blocks = nn.ModuleList(
            [types.SimpleNamespace() for _ in range(0)]  # unused; populate below
        )
        for _ in range(num_layers):
            blk = nn.Module()
            blk.attn2 = _ToyCrossAttnBlock(text_dim=text_dim, hidden_dim=hidden_dim)
            self.blocks.append(blk)


@pytest.mark.parametrize(
    ("dtype", "atol"),
    [
        (torch.float32, 1e-4),
        (torch.bfloat16, 2e-2),
        (torch.float16, 1e-2),
    ],
)
def test_umt5_encode_prompt_batch_matches_single_phrase(dtype: torch.dtype, atol: float) -> None:
    enc = _make_toy_umt5(dtype=dtype, seed=101)
    phrases = [
        "",
        "walking",
        "walking naturally forward with smooth human stride",
        "blurry, motion blur, out of focus",
        "a very long prompt with many different words to test padding and attention mask isolation cleanly",
        "",
    ]

    batched = enc.encode_prompt_batch(phrases, max_len=64, device=torch.device("cpu"), dtype=dtype)
    assert len(batched) == len(phrases)

    for text, batch_emb in zip(phrases, batched, strict=True):
        expected_len = len(enc.tokenizer.encode_ids(text, max_len=64))  # type: ignore[union-attr]
        single_padded = enc.encode_prompt(text, max_len=64, device=torch.device("cpu"), dtype=dtype)
        single_active = single_padded[0, :expected_len]

        assert batch_emb.shape == (expected_len, 32)
        assert batch_emb.dtype == dtype
        assert torch.isfinite(batch_emb).all()
        assert torch.allclose(batch_emb.float(), single_active.float(), atol=atol, rtol=0.0), (
            f"Mismatch for {text!r} ({dtype}): max diff={(batch_emb.float() - single_active.float()).abs().max().item():.6e}"
        )


def test_umt5_encode_prompt_batch_chunking_and_edge_cases() -> None:
    enc = _make_toy_umt5(dtype=torch.float32, seed=202)
    assert enc.encode_prompt_batch([], max_len=64) == []

    zero_out = enc.encode_prompt_batch(["hello", "world"], max_len=0, dtype=torch.float32)
    assert [t.shape for t in zero_out] == [(0, 32), (0, 32)]

    phrases = [f"phrase number {i} extra" for i in range(7)]
    batch_sizes: list[int] = []
    orig_fwd = enc.encoder.forward

    def spy_fwd(x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch_sizes.append(int(x.shape[0]))
        return orig_fwd(x, attention_mask=attention_mask)

    enc.encoder.forward = spy_fwd  # type: ignore[method-assign]
    out = enc.encode_prompt_batch(phrases, max_len=64, dtype=torch.float32, max_batch_size=3)
    assert len(out) == 7
    assert batch_sizes == [3, 3, 1]


def test_probe_wan22_invokes_umt5_stack_once_for_25_phrases() -> None:
    enc = _make_toy_umt5(d_model=32, inner_dim=32, d_ff=64, num_heads=4, num_layers=2, dtype=torch.float32, seed=303)
    denoiser = _ToyDenoiser(text_dim=32, num_layers=3, hidden_dim=32, seed=304).eval()
    pipe = NativeLocalPipelineFacade.__new__(NativeLocalPipelineFacade)
    pipe.is_native_local = True
    pipe.is_video_model = True
    pipe.is_wan22_video = True
    pipe.text_encoder = enc
    pipe.tokenizer = enc.tokenizer  # type: ignore[assignment]
    pipe.dit = denoiser  # type: ignore[assignment]
    pipe.transformer = denoiser  # type: ignore[assignment]
    pipe.unet = None
    pipe.vae = None
    pipe.device = torch.device("cpu")
    pipe.dtype = torch.float32

    # First compute reference report using sequential single-phrase encoding
    all_items = (
        [(p, lbl) for lbl, p in prompt_probe.STYLE_PROBES]
        + list(prompt_probe.POSITIVE_PROBES_VIDEO)
        + list(prompt_probe.NEGATIVE_PROBES)
    )
    ref_base = prompt_probe._fast_encode_phrase(pipe, "", torch.device("cpu")).mean(dim=0)
    ref_phrases = {
        phrase: prompt_probe._fast_encode_phrase(pipe, phrase, torch.device("cpu"))
        for phrase, _cat in all_items
    }
    layers = xray.discover_cross_attn_layers(pipe, text_dim=32)
    ref_stats, ref_sigs = prompt_probe._score_embeddings_against_layers(
        ref_phrases, ref_base, layers, torch.device("cpu")
    )
    ref_pos = prompt_probe._normalize_group(prompt_probe.POSITIVE_PROBES_VIDEO, ref_stats)
    ref_combo = prompt_probe._greedy_orthogonal_combo(ref_pos, ref_sigs, max_items=3)

    # Now spy on UMT5Stack.forward and run probe_model_text_activations
    stack_batch_sizes: list[int] = []
    orig_stack_fwd = enc.encoder.forward

    def spy_stack(x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        stack_batch_sizes.append(int(x.shape[0]))
        return orig_stack_fwd(x, attention_mask=attention_mask)

    enc.encoder.forward = spy_stack  # type: ignore[method-assign]

    report = prompt_probe.probe_model_text_activations(
        pipe,
        model_id="wan22_test",
        family="wan",
        use_cache=False,
    )

    assert stack_batch_sizes == [25], f"Expected 1 batched forward of 25 phrases, got {stack_batch_sizes}"
    assert report.num_layers_probed == 3
    assert [p.phrase for p in report.top_positive] == [p.phrase for p in ref_pos]
    assert report.recommended_combo == ref_combo


def test_probe_cosmos_image_invokes_encode_concept_batch_once_for_28_phrases() -> None:
    torch.manual_seed(404)
    hidden_size = 32
    backbone = Qwen3Backbone(
        vocab_size=151936,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_layers=1,
        num_heads=4,
        num_kv_heads=2,
        head_dim=hidden_size // 4,
    ).to(dtype=torch.float32).eval()
    te = Qwen3TextEncoder(backbone)
    adapter = LLMAdapter(
        source_dim=hidden_size,
        target_dim=hidden_size,
        model_dim=hidden_size,
        num_layers=1,
        num_heads=4,
    ).to(dtype=torch.float32).eval()
    denoiser = _ToyDenoiser(text_dim=hidden_size, num_layers=3, hidden_dim=hidden_size, seed=405).eval()
    denoiser.llm_adapter = adapter

    facade = NativeLocalPipelineFacade.__new__(NativeLocalPipelineFacade)
    facade.text_encoder = te
    facade.dit = denoiser
    facade.transformer = denoiser
    facade.unet = None
    facade.vae = None
    facade.device = torch.device("cpu")
    facade.dtype = torch.float32
    facade.is_native_local = True
    facade.is_video_model = False
    facade.is_wan22_video = False

    batch_calls: list[int] = []
    move_calls: list[str] = []
    orig_batch = facade.encode_concept_batch
    orig_move = facade._move_only

    def spy_batch(words: list[str], device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        batch_calls.append(len(words))
        return orig_batch(words, device=device)

    def spy_move(active: str) -> None:
        move_calls.append(active)
        orig_move(active)

    facade.encode_concept_batch = spy_batch  # type: ignore[method-assign]
    facade._move_only = spy_move  # type: ignore[method-assign]

    report = prompt_probe.probe_model_text_activations(
        facade,
        model_id="cosmos_test",
        family="cosmos_image",
        use_cache=False,
    )

    assert batch_calls == [28], f"Expected 1 encode_concept_batch call of 28 phrases, got {batch_calls}"
    assert move_calls == ["te"], f"Expected 1 _move_only('te') call, got {move_calls}"
    assert report.num_layers_probed >= 3
    assert len(report.style_scores) == len(prompt_probe.STYLE_PROBES)
    assert len(report.top_positive) == len(prompt_probe.POSITIVE_PROBES_IMAGE)
    assert len(report.top_negative) == len(prompt_probe.NEGATIVE_PROBES)
    assert all(p.score >= 0.0 for p in report.top_positive)
    assert len(report.recommended_combo) == 3


class _MockDiffusersTokenizer:
    model_max_length = 8
    all_special_ids = [0, 1]

    def __call__(
        self,
        text: str | list[str],
        padding: str = "max_length",
        max_length: int = 8,
        truncation: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        items = [text] if isinstance(text, str) else list(text)
        rows: list[list[int]] = []
        for item in items:
            words = item.split()
            ids = [1] + [2 + (sum(ord(c) for c in w) % 50) for w in words[: max_length - 2]] + [0]
            ids = ids[:max_length] + [0] * max(0, max_length - len(ids))
            rows.append(ids)
        return {"input_ids": torch.tensor(rows, dtype=torch.long)}

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        out: list[str] = []
        for tid in ids:
            if tid == 0:
                out.append("<|endoftext|>")
            elif tid == 1:
                out.append("<|startoftext|>")
            else:
                out.append(f"tok{tid}</w>")
        return out


class _MockListCapableDiffusersPipe:
    def __init__(self, embed_dim: int = 16, seq_len: int = 8) -> None:
        self.tokenizer = _MockDiffusersTokenizer()
        self.embed_dim = embed_dim
        self.seq_len = seq_len
        self.calls: list[Any] = []

    def encode_prompt(
        self,
        prompt: str | list[str],
        device: torch.device | None = None,
        num_images_per_prompt: int = 1,
        do_classifier_free_guidance: bool = False,
    ) -> tuple[torch.Tensor]:
        self.calls.append(prompt)
        items = [prompt] if isinstance(prompt, str) else list(prompt)
        enc = self.tokenizer(items, max_length=self.seq_len)
        ids = enc["input_ids"].float()  # (B, seq_len)
        base = torch.arange(1, self.embed_dim + 1, dtype=torch.float32).view(1, 1, self.embed_dim)
        embeds = (ids.unsqueeze(-1) + 0.5) * (base / float(self.embed_dim))
        return (embeds,)


class _MockStringOnlyDiffusersPipe(_MockListCapableDiffusersPipe):
    def encode_prompt(
        self,
        prompt: str | list[str],
        device: torch.device | None = None,
        num_images_per_prompt: int = 1,
        do_classifier_free_guidance: bool = False,
    ) -> tuple[torch.Tensor]:
        if isinstance(prompt, list):
            raise TypeError("Custom pipeline only accepts a single string prompt")
        return super().encode_prompt(
            prompt=prompt,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            do_classifier_free_guidance=do_classifier_free_guidance,
        )


def test_encode_text_embeddings_batch_batched_and_signature_once() -> None:
    pipe = _MockListCapableDiffusersPipe(embed_dim=16, seq_len=8)
    phrases = [f"prompt {i} cinematic light" for i in range(10)]

    sig_calls = 0
    orig_sig = inspect.signature

    def spy_sig(obj: Any, *args: Any, **kwargs: Any) -> inspect.Signature:
        nonlocal sig_calls
        sig_calls += 1
        return orig_sig(obj, *args, **kwargs)

    with patch.object(forensics_contract.inspect, "signature", side_effect=spy_sig):
        batched = xray.encode_text_embeddings_batch(pipe, phrases, device="cpu", max_batch_size=4)

    assert sig_calls == 1, f"Expected inspect.signature once, got {sig_calls}"
    assert [len(c) for c in pipe.calls] == [4, 4, 2]
    assert len(batched) == len(phrases)

    for text, (b_emb, b_toks, b_mask) in zip(phrases, batched, strict=True):
        s_emb, s_toks, s_mask = xray.encode_text_embeddings(pipe, text, device="cpu")
        assert torch.equal(b_emb, s_emb)
        assert b_toks == s_toks
        assert b_mask == s_mask


def test_encode_text_embeddings_batch_falls_back_on_list_rejection() -> None:
    pipe = _MockStringOnlyDiffusersPipe(embed_dim=16, seq_len=8)
    phrases = ["", "masterpiece portrait", "cinematic lighting", "blurry lowres", "sharp focus"]

    batched = xray.encode_text_embeddings_batch(pipe, phrases, device="cpu", max_batch_size=2)
    assert len(batched) == len(phrases)
    # Only the first chunk attempts list input; subsequent chunks fall back directly to string calls
    assert all(isinstance(c, str) for c in pipe.calls)
    assert len(pipe.calls) == len(phrases)

    for text, (b_emb, b_toks, b_mask) in zip(phrases, batched, strict=True):
        s_emb, s_toks, s_mask = xray.encode_text_embeddings(pipe, text, device="cpu")
        assert torch.equal(b_emb, s_emb)
        assert b_toks == s_toks
        assert b_mask == s_mask


def test_probe_model_text_activations_calls_batched_encoder_once_regression() -> None:
    pipe = _MockListCapableDiffusersPipe(embed_dim=16, seq_len=8)
    pipe.transformer = _ToyDenoiser(text_dim=16, num_layers=2, hidden_dim=16, seed=505).eval()  # type: ignore[attr-defined]
    pipe.unet = None  # type: ignore[attr-defined]

    batch_invocations: list[list[str]] = []
    orig_batch_fn = prompt_probe._fast_encode_phrases

    def spy_batch_fn(p: Any, texts: list[str], device: torch.device) -> dict[str, torch.Tensor]:
        batch_invocations.append(list(texts))
        return orig_batch_fn(p, texts, device)

    def fail_single_phrase(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise AssertionError("_fast_encode_phrase should not be called by probe_model_text_activations")

    with (
        patch.object(prompt_probe, "_fast_encode_phrases", side_effect=spy_batch_fn),
        patch.object(prompt_probe, "_fast_encode_phrase", side_effect=fail_single_phrase),
    ):
        report = prompt_probe.probe_model_text_activations(
            pipe,
            model_id="diffusers_test",
            family="sdxl",
            use_cache=False,
        )

    assert len(batch_invocations) == 1
    assert batch_invocations[0][0] == ""
    assert len(batch_invocations[0]) == 28
    assert len(set(batch_invocations[0])) == 28
    # 28 phrases with max_batch_size=16 -> 2 batched encode_prompt calls (16 + 12)
    assert [len(c) for c in pipe.calls] == [16, 12]
    assert report.num_layers_probed == 2
    assert len(report.top_positive) == len(prompt_probe.POSITIVE_PROBES_IMAGE)
