"""Unit, regression, and benchmark tests for unified batched concept encoding and cross-stage 3D scan reuse."""
from __future__ import annotations

import math
import sys
import time
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import model_atlas
import reverse_lens
import xray
from native_runtime.backend import NativeLocalPipelineFacade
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


class _ToyCrossAttnBlock(nn.Module):
    def __init__(self, text_dim: int, hidden_dim: int = 32, num_heads: int = 4) -> None:
        super().__init__()
        self.heads = num_heads
        self.to_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.to_k = nn.Linear(text_dim, hidden_dim, bias=False)
        self.to_v = nn.Linear(text_dim, hidden_dim, bias=False)


class _ToyDenoiser(nn.Module):
    def __init__(self, text_dim: int, num_layers: int = 2, hidden_dim: int = 32, seed: int = 7) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.blocks = nn.ModuleList()
        for _ in range(num_layers):
            blk = nn.Module()
            blk.attn2 = _ToyCrossAttnBlock(text_dim=text_dim, hidden_dim=hidden_dim)
            self.blocks.append(blk)


def _make_toy_wan22_facade(
    *,
    d_model: int = 32,
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> tuple[NativeLocalPipelineFacade, UMT5XXLEncoder]:
    torch.manual_seed(seed)
    enc = UMT5XXLEncoder(
        d_model=d_model,
        inner_dim=d_model,
        d_ff=d_model * 2,
        num_heads=4,
        num_layers=2,
        vocab_size=256,
        sp_processor=None,
    )
    enc.tokenizer = _FakeWordTokenizer(vocab_size=256)  # type: ignore[assignment]
    with torch.no_grad():
        nn.init.normal_(enc.shared.weight, mean=0.0, std=0.1)
        for mod in enc.modules():
            if isinstance(mod, FP8Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.05)
        enc.to(dtype=dtype)
    enc.eval()

    denoiser = _ToyDenoiser(text_dim=d_model, num_layers=2, hidden_dim=d_model, seed=seed + 1).eval()
    facade = NativeLocalPipelineFacade.__new__(NativeLocalPipelineFacade)
    facade.dit = denoiser  # type: ignore[assignment]
    facade.transformer = denoiser  # type: ignore[assignment]
    facade.unet = None
    facade.text_encoder = enc
    facade.tokenizer = enc.tokenizer  # type: ignore[assignment]
    facade.vae = None
    facade.device = torch.device("cpu")
    facade.dtype = dtype
    facade.is_native_local = True
    facade.is_video_model = True
    facade.is_wan22_video = True
    return facade, enc


class _MockDiffusersTokenizer:
    model_max_length = 16
    all_special_ids = [0, 1]

    def __call__(
        self,
        text: str | list[str],
        padding: str | bool = "max_length",
        max_length: int = 16,
        truncation: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        items = [text] if isinstance(text, str) else list(text)
        rows: list[list[int]] = []
        for item in items:
            words = item.split()
            ids = [1] + [2 + (sum(ord(c) * (idx + 1) for idx, c in enumerate(w)) % 60) for w in words[: max_length - 2]] + [0]
            rows.append(ids)
        target_len = max_length if padding == "max_length" else max(len(r) for r in rows)
        padded = [r[:target_len] + [0] * max(0, target_len - len(r)) for r in rows]
        return {"input_ids": torch.tensor(padded, dtype=torch.long)}

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [
            "<|endoftext|>" if tid == 0 else ("<|startoftext|>" if tid == 1 else f"tok{tid}</w>")
            for tid in ids
        ]


class _MockMultiEncoderDiffusersPipe:
    """Mock SDXL / FLUX multi-encoder Diffusers pipeline with text_encoder_2."""

    def __init__(self, embed_dim: int = 32, seq_len: int = 16, seed: int = 101, per_call_delay_s: float = 0.0) -> None:
        self.tokenizer = _MockDiffusersTokenizer()
        self.text_encoder = nn.Embedding(64, embed_dim)
        self.text_encoder_2 = nn.Embedding(64, embed_dim)
        self.transformer = _ToyDenoiser(text_dim=embed_dim, num_layers=2, hidden_dim=embed_dim, seed=seed).eval()
        self.unet = None
        self.embed_dim = embed_dim
        self.seq_len = seq_len
        self.per_call_delay_s = per_call_delay_s
        self.calls: list[Any] = []
        g = torch.Generator().manual_seed(seed + 11)
        with torch.no_grad():
            self.text_encoder.weight.copy_(torch.randn(64, embed_dim, generator=g))
            self.text_encoder_2.weight.copy_(torch.randn(64, embed_dim, generator=g))

    def encode_prompt(
        self,
        prompt: str | list[str],
        device: torch.device | None = None,
        num_images_per_prompt: int = 1,
        do_classifier_free_guidance: bool = False,
        max_sequence_length: int = 256,
    ) -> tuple[torch.Tensor]:
        if self.per_call_delay_s > 0.0:
            time.sleep(self.per_call_delay_s)
        self.calls.append(prompt)
        items = [prompt] if isinstance(prompt, str) else list(prompt)
        enc = self.tokenizer(items, padding="max_length", max_length=self.seq_len)
        ids = enc["input_ids"]
        embeds = 0.5 * (self.text_encoder(ids) + self.text_encoder_2(ids))
        return (embeds,)


class _MockSingleEncoderClipPipe:
    """Mock single-encoder CLIP Diffusers pipeline (text_encoder_2 is None)."""

    def __init__(self, embed_dim: int = 32, seed: int = 202) -> None:
        self.tokenizer = _MockDiffusersTokenizer()
        self.text_encoder_2 = None
        self.transformer = _ToyDenoiser(text_dim=embed_dim, num_layers=2, hidden_dim=embed_dim, seed=seed).eval()
        self.unet = None
        self.forward_batch_sizes: list[int] = []
        parent = self

        class _ClipTE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(64, embed_dim)
                g = torch.Generator().manual_seed(seed + 7)
                with torch.no_grad():
                    self.emb.weight.copy_(torch.randn(64, embed_dim, generator=g))

            def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor]:
                parent.forward_batch_sizes.append(int(input_ids.shape[0]))
                return (self.emb(input_ids),)

        self.text_encoder = _ClipTE().eval()


class _MockStringOnlyDiffusersPipe(_MockMultiEncoderDiffusersPipe):
    """Custom/legacy pipeline whose encode_prompt rejects list prompts."""

    def encode_prompt(
        self,
        prompt: str | list[str],
        device: torch.device | None = None,
        num_images_per_prompt: int = 1,
        do_classifier_free_guidance: bool = False,
        max_sequence_length: int = 256,
    ) -> tuple[torch.Tensor]:
        if isinstance(prompt, list):
            raise TypeError("Legacy pipeline only accepts a single string prompt")
        return super().encode_prompt(
            prompt=prompt,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            do_classifier_free_guidance=do_classifier_free_guidance,
            max_sequence_length=max_sequence_length,
        )


@pytest.fixture(autouse=True)
def _isolate_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reverse_lens._LENS_CACHE.clear()
    monkeypatch.setattr(model_atlas, "ATLAS_CACHE_DIR", tmp_path / "atlas_cache")


@pytest.mark.parametrize(
    ("dtype", "atol", "min_cosine"),
    [
        (torch.float32, 1e-4, 0.99999),
        (torch.bfloat16, 2e-2, 0.999),
    ],
)
def test_wan22_encode_concept_batch_matches_encode_prompt_512(
    dtype: torch.dtype,
    atol: float,
    min_cosine: float,
) -> None:
    facade, enc = _make_toy_wan22_facade(d_model=32, dtype=dtype, seed=42)
    words = [
        "cat",
        "golden hour sunset",
        "neon cyberpunk skyline",
        "bioluminescent mushroom",
        "",
        "red",
        "oil painting",
    ]

    # Single-word reference using encode_prompt at max_len=512 (active tokens only)
    ref_vecs: list[torch.Tensor] = []
    for w in words:
        ctx_512 = enc.encode_prompt(w, max_len=512, device=torch.device("cpu"), dtype=dtype).float()[0]
        valid = ctx_512.norm(dim=-1) > 1e-4
        active = ctx_512[valid] if valid.any() else ctx_512[:1]
        ref_vecs.append(active.mean(dim=0))
    ref = torch.stack(ref_vecs, dim=0)

    stack_batch_sizes: list[int] = []
    orig_fwd = enc.encoder.forward

    def spy_fwd(x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        stack_batch_sizes.append(int(x.shape[0]))
        return orig_fwd(x, attention_mask=attention_mask)

    enc.encoder.forward = spy_fwd  # type: ignore[method-assign]

    mat, mat_seq = facade.encode_concept_batch(words)

    assert stack_batch_sizes == [len(words)]
    assert mat.device.type == "cpu"
    assert mat.dtype == torch.float32
    assert mat.shape == (len(words), 32)
    assert mat_seq.shape == (len(words), 1, 32)
    assert torch.equal(mat_seq, mat.unsqueeze(1))
    assert torch.allclose(mat, ref, atol=atol, rtol=0.0)
    cos = F.cosine_similarity(mat, ref, dim=-1)
    assert float(cos.min().item()) >= min_cosine, f"Min cosine similarity {cos.min().item():.6f} < {min_cosine}"


def test_wan22_encode_concept_batch_empty_and_chunked_max_32() -> None:
    facade, enc = _make_toy_wan22_facade(d_model=32, dtype=torch.float32, seed=43)

    mat_empty, seq_empty = facade.encode_concept_batch([])
    assert mat_empty.shape == (0, 32)
    assert seq_empty.shape == (0, 1, 32)
    assert mat_empty.dtype == torch.float32

    words = [f"concept {i}" for i in range(70)]
    batch_sizes: list[int] = []
    orig_fwd = enc.encoder.forward

    def spy_fwd(x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        assert x.device.type == "cpu"
        assert x.shape[1] <= 64
        batch_sizes.append(int(x.shape[0]))
        return orig_fwd(x, attention_mask=attention_mask)

    enc.encoder.forward = spy_fwd  # type: ignore[method-assign]

    mat, _ = facade.encode_concept_batch(words)
    assert mat.shape == (70, 32)
    assert batch_sizes == [32, 32, 6]


def test_shared_batched_encoder_used_by_model_atlas_and_reverse_lens_wan22_and_diffusers() -> None:
    # 1) Wan 2.2: both model_atlas and reverse_lens route through pipe.encode_concept_batch (no single-word loop)
    wan_pipe, wan_enc = _make_toy_wan22_facade(d_model=32, dtype=torch.float32, seed=51)
    wan_batches: list[int] = []
    orig_wan_fwd = wan_enc.encoder.forward

    def spy_wan(x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        wan_batches.append(int(x.shape[0]))
        return orig_wan_fwd(x, attention_mask=attention_mask)

    wan_enc.encoder.forward = spy_wan  # type: ignore[method-assign]

    def _forbid_single(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("encode_text_embeddings must not be called for Wan 2.2 or batched SDXL/FLUX")

    with patch.object(xray, "encode_text_embeddings", side_effect=_forbid_single):
        sample_words = reverse_lens.VISUAL_CONCEPT_ATLAS[:40]
        w_atlas, mat_atlas = model_atlas._encode_concept_bank_raw(wan_pipe, sample_words, device="cpu")
        assert w_atlas == sample_words
        assert mat_atlas.shape == (40, 32)
        assert wan_batches == [32, 8]

        wan_batches.clear()
        w_rev, mat_rev = reverse_lens._build_concept_atlas_embeddings(wan_pipe, device="cpu")
        assert len(w_rev) == len(dict.fromkeys(w.strip() for w in reverse_lens.VISUAL_CONCEPT_ATLAS if w.strip()))
        assert mat_rev.shape == (len(w_rev), 32)
        assert max(wan_batches) == 32
        assert len(wan_batches) == math.ceil(len(w_rev) / 32)

    # 2) Multi-encoder Diffusers (SDXL / FLUX): bounded chunks of 16 via encode_text_embeddings_batch
    sdxl_pipe = _MockMultiEncoderDiffusersPipe(embed_dim=32, seq_len=16, seed=61)
    with patch.object(xray, "encode_text_embeddings", side_effect=_forbid_single):
        status_msgs: list[str] = []
        w_a, m_a = model_atlas._encode_concept_bank_raw(
            sdxl_pipe, sample_words, device="cpu", status_cb=status_msgs.append
        )
        assert w_a == sample_words
        assert m_a.shape == (40, 32)
        assert [len(c) for c in sdxl_pipe.calls] == [16, 16, 8]
        assert len(status_msgs) == 3

        sdxl_pipe.calls.clear()
        w_r, m_r = reverse_lens._build_concept_atlas_embeddings(sdxl_pipe, device="cpu")
        assert m_r.shape == (len(w_r), 32)
        assert all(isinstance(c, list) and len(c) <= 16 for c in sdxl_pipe.calls)
        assert len(sdxl_pipe.calls) == math.ceil(len(w_r) / 16)

    # 3) Single-encoder CLIP Diffusers: batched tokenizer path (batch_sz=64)
    clip_pipe = _MockSingleEncoderClipPipe(embed_dim=32, seed=71)
    w_c, m_c = model_atlas._encode_concept_bank_raw(clip_pipe, sample_words, device="cpu")
    assert w_c == sample_words
    assert m_c.shape == (40, 32)
    assert clip_pipe.forward_batch_sizes == [40]


def test_custom_pipeline_rejecting_list_prompts_falls_back_cleanly() -> None:
    pipe = _MockStringOnlyDiffusersPipe(embed_dim=32, seq_len=16, seed=81)
    words = ["cat", "dog", "sunset", "ocean", "forest"]
    out_words, mat = model_atlas._encode_concept_bank_raw(pipe, words, device="cpu")
    assert out_words == words
    assert mat.shape == (len(words), 32)
    assert all(isinstance(c, str) for c in pipe.calls)
    assert len(pipe.calls) == len(words)


def test_cold_scan3d_reuses_atlas_embeddings_without_second_encoder_pass() -> None:
    # Verify both Wan 2.2 and multi-encoder Diffusers (SDXL/FLUX) encode overlapping words ONCE across scan_3d
    wan_pipe, wan_enc = _make_toy_wan22_facade(d_model=32, dtype=torch.float32, seed=91)
    wan_calls: list[int] = []
    orig_wan_fwd = wan_enc.encoder.forward

    def spy_wan(x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        wan_calls.append(int(x.shape[0]))
        return orig_wan_fwd(x, attention_mask=attention_mask)

    wan_enc.encoder.forward = spy_wan  # type: ignore[method-assign]

    status_updates: list[str] = []
    atlas = model_atlas.build_or_load_embedding_atlas(
        wan_pipe,
        model_key="wan22_cold_test",
        device="cpu",
        status_cb=status_updates.append,
    )
    assert atlas.raw_embeddings is not None
    assert atlas.raw_embeddings.shape == (len(atlas.words), 32)
    stage1_calls = len(wan_calls)
    assert stage1_calls == math.ceil(len(atlas.words) / 32)
    assert len(status_updates) >= 2

    # Stage 2: decode_model_dictionary + compute_3d_galaxy_layout with precomputed atlas embeddings
    dict_res = reverse_lens.decode_model_dictionary(
        wan_pipe,
        model_key="wan22_cold_test",
        mode="concept_atlas",
        top_axes=3,
        top_words=5,
        device="cpu",
        precomputed_embeddings=(atlas.words, atlas.raw_embeddings),
    )
    galaxy = reverse_lens.compute_3d_galaxy_layout(
        wan_pipe, dict_res, model_key="wan22_cold_test", device="cpu", max_stars=32
    )
    assert len(wan_calls) == stage1_calls, (
        f"Expected 0 extra encoder passes in reverse-lens stage, got {len(wan_calls) - stage1_calls}"
    )
    assert dict_res.vocab_size == len(dict.fromkeys(w.strip() for w in reverse_lens.VISUAL_CONCEPT_ATLAS if w.strip()))
    assert len(galaxy.stars) > 0

    # Verify independent centering and L2 normalization match standalone ReverseLensCache matrix
    _, cached_words, reused_mat = reverse_lens._LENS_CACHE.get_matrix(
        wan_pipe, model_key="wan22_cold_test", mode="concept_atlas", target_dim=32, device="cpu"
    )
    reverse_lens._LENS_CACHE.clear()
    _, standalone_words, standalone_mat = reverse_lens._LENS_CACHE.get_matrix(
        wan_pipe, model_key="wan22_cold_test", mode="concept_atlas", target_dim=32, device="cpu"
    )
    assert cached_words == standalone_words
    assert torch.allclose(reused_mat, standalone_mat, atol=1e-5, rtol=0.0)
    # Row norms are unit-length (L2 normalized)
    row_norms = reused_mat.norm(dim=-1)
    assert torch.allclose(row_norms, torch.ones_like(row_norms), atol=1e-5)

    # Verify target_dim validation still rejects mismatched dimensions
    reverse_lens._LENS_CACHE.clear()
    with pytest.raises(ValueError, match="does not match cross-attention input dim"):
        reverse_lens._LENS_CACHE.get_matrix(
            wan_pipe,
            model_key="wan22_cold_test",
            mode="concept_atlas",
            target_dim=64,
            device="cpu",
            precomputed_embeddings=(atlas.words, atlas.raw_embeddings),
        )


def test_standalone_decode_model_dictionary_and_model_switch_isolation() -> None:
    pipe_a = _MockMultiEncoderDiffusersPipe(embed_dim=32, seq_len=16, seed=111)
    pipe_b = _MockMultiEncoderDiffusersPipe(embed_dim=32, seq_len=16, seed=222)

    res_a = reverse_lens.decode_model_dictionary(
        pipe_a, model_key="model_a", mode="concept_atlas", top_axes=2, top_words=4, device="cpu"
    )
    assert len(pipe_a.calls) == math.ceil(res_a.vocab_size / 16)
    assert all(isinstance(c, list) and len(c) <= 16 for c in pipe_a.calls)

    # Second call for same model_key hits cache (0 new calls)
    calls_before = len(pipe_a.calls)
    reverse_lens.decode_model_dictionary(
        pipe_a, model_key="model_a", mode="concept_atlas", top_axes=2, top_words=4, device="cpu"
    )
    assert len(pipe_a.calls) == calls_before

    # Switching to model_b encodes fresh for model_b (no cross-model leakage)
    res_b = reverse_lens.decode_model_dictionary(
        pipe_b, model_key="model_b", mode="concept_atlas", top_axes=2, top_words=4, device="cpu"
    )
    assert len(pipe_b.calls) == math.ceil(res_b.vocab_size / 16)
    _, _, mat_a = reverse_lens._LENS_CACHE.get_matrix(pipe_a, "model_a", "concept_atlas", 32, device="cpu")
    _, _, mat_b = reverse_lens._LENS_CACHE.get_matrix(pipe_b, "model_b", "concept_atlas", 32, device="cpu")
    assert not torch.allclose(mat_a, mat_b)


def test_magic_mirror_worker_scan_3d_reuses_embeddings() -> None:
    from PySide6.QtCore import QCoreApplication

    import magic_mirror

    _app = QCoreApplication.instance() or QCoreApplication([])
    pipe = _MockMultiEncoderDiffusersPipe(embed_dim=32, seq_len=16, seed=333)
    engine = types.SimpleNamespace(pipe=pipe, model_id="sdxl_worker_test", device="cpu")
    guard = types.SimpleNamespace()
    worker = magic_mirror.MirrorWorker(engine, guard)  # type: ignore[arg-type]
    worker.resolver = types.SimpleNamespace(load_all_cached_for_model=lambda _k, _w: {})  # type: ignore[assignment]

    statuses: list[str] = []
    done_payloads: list[tuple[Any, Any, Any, Any]] = []
    errors: list[Any] = []
    busy_done_count: list[int] = []

    worker.status_msg.connect(statuses.append)
    worker.scan_3d_done.connect(lambda *args: done_payloads.append(args))
    worker.busy_done.connect(lambda: busy_done_count.append(1))
    worker.error.connect(errors.append)

    worker.scan_3d()

    assert not errors, f"scan_3d emitted error: {errors}"
    assert busy_done_count == [1]
    assert len(done_payloads) == 1
    atlas, dict_res, galaxy, _cached = done_payloads[0]
    assert atlas is not None and dict_res is not None and galaxy is not None
    expected_atlas_batches = math.ceil(len(atlas.words) / 16)
    assert len(pipe.calls) == expected_atlas_batches, (
        f"Expected {expected_atlas_batches} batched calls total across scan_3d, got {len(pipe.calls)}"
    )
    assert any("Building 3D embedding" in s for s in statuses)
    assert any("Mapping cross-attention layers" in s for s in statuses)


def run_scan3d_benchmark() -> dict[str, dict[str, float]]:
    """
    Repeatable before-and-after benchmark comparing legacy sequential per-word cold scan_3d
    (72+64=136 passes for Wan 2.2; 128+64=192 passes for SDXL/FLUX) against unified batched
    concept encoding with cross-stage embedding reuse.
    """
    all_words = model_atlas.build_extended_concept_list()
    atlas_words_only = list(dict.fromkeys(w.strip() for w in reverse_lens.VISUAL_CONCEPT_ATLAS if w.strip()))

    # --- 1. Wan 2.2 UMT5-XXL mock benchmark ---
    wan_pipe, wan_enc = _make_toy_wan22_facade(d_model=64, dtype=torch.float32, seed=700)
    wan_fwd_count = 0
    orig_wan_fwd = wan_enc.encoder.forward

    def count_wan(x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        nonlocal wan_fwd_count
        wan_fwd_count += 1
        return orig_wan_fwd(x, attention_mask=attention_mask)

    wan_enc.encoder.forward = count_wan  # type: ignore[method-assign]

    # Legacy baseline: 72 serial encode_prompt(max_len=512) + 64 serial encode_prompt(max_len=512) = 136 passes
    wan_atlas_cap = all_words[:: max(1, len(all_words) // 72)][:72]
    wan_rev_cap = atlas_words_only[:: max(1, len(atlas_words_only) // 64)][:64]
    wan_fwd_count = 0
    t0 = time.perf_counter()
    for w in wan_atlas_cap:
        xray.encode_text_embeddings(wan_pipe, w, device="cpu")
    for w in wan_rev_cap:
        xray.encode_text_embeddings(wan_pipe, w, device="cpu")
    wan_baseline_s = time.perf_counter() - t0
    wan_baseline_passes = wan_fwd_count

    # Post-fix: batched encode_concept_batch (max_batch_size=32, max_len=64) + shared embeddings
    reverse_lens._LENS_CACHE.clear()
    wan_fwd_count = 0
    t0 = time.perf_counter()
    atlas = model_atlas.build_or_load_embedding_atlas(wan_pipe, model_key="bench_wan22", device="cpu")
    reverse_lens.decode_model_dictionary(
        wan_pipe,
        model_key="bench_wan22",
        mode="concept_atlas",
        top_axes=3,
        top_words=5,
        device="cpu",
        precomputed_embeddings=(atlas.words, atlas.raw_embeddings) if atlas.raw_embeddings is not None else None,
    )
    wan_post_s = time.perf_counter() - t0
    wan_post_passes = wan_fwd_count

    # --- 2. Multi-encoder Diffusers (SDXL / FLUX) mock benchmark ---
    # Include a small realistic per-forward dispatch overhead (0.5 ms) to model GPU kernel launch latency
    sdxl_pipe = _MockMultiEncoderDiffusersPipe(embed_dim=64, seq_len=16, seed=701, per_call_delay_s=0.0005)
    sdxl_atlas_cap = all_words[:: max(1, len(all_words) // 128)][:128]
    sdxl_rev_cap = atlas_words_only[:: max(1, len(atlas_words_only) // 64)][:64]

    sdxl_pipe.calls.clear()
    t0 = time.perf_counter()
    for w in sdxl_atlas_cap:
        xray.encode_text_embeddings(sdxl_pipe, w, device="cpu")
    for w in sdxl_rev_cap:
        xray.encode_text_embeddings(sdxl_pipe, w, device="cpu")
    sdxl_baseline_s = time.perf_counter() - t0
    sdxl_baseline_passes = len(sdxl_pipe.calls)

    reverse_lens._LENS_CACHE.clear()
    sdxl_pipe.calls.clear()
    t0 = time.perf_counter()
    atlas_sdxl = model_atlas.build_or_load_embedding_atlas(sdxl_pipe, model_key="bench_sdxl", device="cpu")
    reverse_lens.decode_model_dictionary(
        sdxl_pipe,
        model_key="bench_sdxl",
        mode="concept_atlas",
        top_axes=3,
        top_words=5,
        device="cpu",
        precomputed_embeddings=(atlas_sdxl.words, atlas_sdxl.raw_embeddings)
        if atlas_sdxl.raw_embeddings is not None
        else None,
    )
    sdxl_post_s = time.perf_counter() - t0
    sdxl_post_passes = len(sdxl_pipe.calls)

    return {
        "wan22": {
            "baseline_passes": float(wan_baseline_passes),
            "post_fix_passes": float(wan_post_passes),
            "pass_reduction_x": wan_baseline_passes / max(wan_post_passes, 1),
            "baseline_wall_s": wan_baseline_s,
            "post_fix_wall_s": wan_post_s,
            "wall_speedup_x": wan_baseline_s / max(wan_post_s, 1e-9),
        },
        "multi_encoder_diffusers": {
            "baseline_passes": float(sdxl_baseline_passes),
            "post_fix_passes": float(sdxl_post_passes),
            "pass_reduction_x": sdxl_baseline_passes / max(sdxl_post_passes, 1),
            "baseline_wall_s": sdxl_baseline_s,
            "post_fix_wall_s": sdxl_post_s,
            "wall_speedup_x": sdxl_baseline_s / max(sdxl_post_s, 1e-9),
        },
    }


def test_benchmark_scan3d_reduces_passes_and_wall_time() -> None:
    metrics = run_scan3d_benchmark()
    assert metrics["wan22"]["post_fix_passes"] < metrics["wan22"]["baseline_passes"] / 5
    assert metrics["multi_encoder_diffusers"]["post_fix_passes"] < metrics["multi_encoder_diffusers"]["baseline_passes"] / 4
    assert metrics["multi_encoder_diffusers"]["post_fix_wall_s"] < metrics["multi_encoder_diffusers"]["baseline_wall_s"]


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        model_atlas.ATLAS_CACHE_DIR = Path(td) / "atlas_cache"
        stats = run_scan3d_benchmark()
    for name, vals in stats.items():
        print(f"[{name}]")
        for k, v in vals.items():
            print(f"  {k}: {v:.4f}")
