from __future__ import annotations

import math
import types
from collections import Counter

import pytest
import torch

from model_atlas import build_extended_concept_list
from native_runtime.backend import NativeLocalPipelineFacade
from native_runtime.cosmos_dit import LLMAdapter
from native_runtime.qwen3 import Qwen3Backbone, Qwen3TextEncoder


def _make_test_facade(
    dtype: torch.dtype = torch.float32,
    hidden_size: int = 64,
    num_layers: int = 2,
    seed: int = 42,
) -> tuple[NativeLocalPipelineFacade, Qwen3Backbone, LLMAdapter]:
    torch.manual_seed(seed)
    backbone = Qwen3Backbone(
        vocab_size=151936,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_layers=num_layers,
        num_heads=4,
        num_kv_heads=2,
        head_dim=hidden_size // 4,
    ).to(dtype=dtype).eval()
    te = Qwen3TextEncoder(backbone)
    adapter = LLMAdapter(
        source_dim=hidden_size,
        target_dim=hidden_size,
        model_dim=hidden_size,
        num_layers=2,
        num_heads=4,
    ).to(dtype=dtype).eval()
    dit = types.SimpleNamespace(llm_adapter=adapter)

    facade = NativeLocalPipelineFacade.__new__(NativeLocalPipelineFacade)
    facade.text_encoder = te
    facade.dit = dit
    facade.vae = None
    facade.device = torch.device("cpu")
    facade.dtype = dtype
    facade.is_video_model = False
    facade.is_wan22_video = False
    return facade, backbone, adapter


@torch.inference_mode()
def _single_item_reference(
    facade: NativeLocalPipelineFacade,
    words: list[str],
) -> torch.Tensor:
    vecs: list[torch.Tensor] = []
    for w in words:
        h, ids, _wt = facade.text_encoder.encode_cosmos_dual(
            w, device=facade.device, dtype=facade.dtype
        )
        ctx = facade.dit.llm_adapter(
            h.to(facade.device, dtype=facade.dtype),
            ids.to(facade.device),
        ).float()
        n_tok = ctx.shape[1]
        v = ctx[0, : max(1, n_tok - 1)].mean(dim=0) if n_tok > 1 else ctx[0, 0]
        vecs.append(v.detach().cpu())
    return torch.stack(vecs, dim=0)


@pytest.mark.parametrize(
    ("dtype", "atol"),
    [
        (torch.float32, 1e-5),
        (torch.bfloat16, 1e-3),
    ],
)
def test_encode_concept_batch_matches_single_item_baseline(dtype: torch.dtype, atol: float) -> None:
    facade, _backbone, _adapter = _make_test_facade(dtype=dtype, seed=7)
    # Mixed single-word, multi-word, hyphenated, and empty-string inputs spanning multiple buckets
    words = [
        "cat",
        "golden hour sunset",
        "neon cyberpunk skyline",
        "dog",
        "bioluminescent jellyfish",
        "oil painting",
        "",
        "cat",
        "cinematic volumetric fog",
        "red",
    ]
    ref = _single_item_reference(facade, words)
    mat, mat_seq = facade.encode_concept_batch(words)

    assert mat.device.type == "cpu"
    assert mat.dtype == torch.float32
    assert mat.shape == (len(words), 64)
    assert mat_seq.shape == (len(words), 1, 64)
    assert torch.equal(mat_seq, mat.unsqueeze(1))
    assert torch.allclose(mat, ref, atol=atol, rtol=0.0), (
        f"Max abs diff: {(mat - ref).abs().max().item():.6e} > {atol}"
    )


def test_encode_concept_batch_preserves_unsorted_order_across_buckets() -> None:
    facade, _backbone, _adapter = _make_test_facade(dtype=torch.float32, seed=11)
    # Intentionally unsorted mix of lengths across multiple (qwen_len, t5_len) buckets
    words = [
        "cinematic dramatic backlighting portrait",
        "sky",
        "watercolor botanical illustration",
        "moon",
        "hyperrealistic macro photography dewdrop",
        "fire",
        "ancient gothic cathedral interior",
        "ice",
        "retro synthwave neon grid",
    ]
    q_ids_list, t5_ids_list = facade.text_encoder.tokenize_cosmos_dual_batch(words)
    bucket_keys = {(len(q), len(t)) for q, t in zip(q_ids_list, t5_ids_list, strict=True)}
    assert len(bucket_keys) >= 4, "Test inputs should span multiple (qwen_len, t5_len) buckets"

    ref = _single_item_reference(facade, words)
    mat, _ = facade.encode_concept_batch(words)

    for idx in range(len(words)):
        assert torch.allclose(mat[idx], ref[idx], atol=1e-5, rtol=0.0), f"Mismatch at row {idx} ({words[idx]!r})"


def test_encode_concept_batch_calls_forward_once_per_bucket_chunk() -> None:
    facade, backbone, adapter = _make_test_facade(dtype=torch.float32, seed=13)
    words = build_extended_concept_list()[:150]
    facade._CONCEPT_MAX_BATCH_SIZE = 32

    q_ids_list, t5_ids_list = facade.text_encoder.tokenize_cosmos_dual_batch(words)
    qwen_bucket_counts = Counter(len(q) for q in q_ids_list)
    adapter_bucket_counts = Counter((len(q), len(t)) for q, t in zip(q_ids_list, t5_ids_list, strict=True))

    expected_qwen_calls = sum(math.ceil(cnt / 32) for cnt in qwen_bucket_counts.values())
    expected_adapter_calls = sum(math.ceil(cnt / 32) for cnt in adapter_bucket_counts.values())
    assert expected_qwen_calls < len(words) // 5
    assert expected_adapter_calls < len(words) // 3

    qwen_batch_sizes: list[int] = []
    adapter_batch_sizes: list[int] = []
    orig_qwen_fwd = backbone.forward
    orig_adapter_fwd = adapter.forward

    def spy_qwen(input_ids: torch.Tensor, *args, **kwargs):
        qwen_batch_sizes.append(int(input_ids.shape[0]))
        return orig_qwen_fwd(input_ids, *args, **kwargs)

    def spy_adapter(source_hidden: torch.Tensor, target_ids: torch.Tensor, *args, **kwargs):
        adapter_batch_sizes.append(int(source_hidden.shape[0]))
        return orig_adapter_fwd(source_hidden, target_ids, *args, **kwargs)

    backbone.forward = spy_qwen  # type: ignore[method-assign]
    adapter.forward = spy_adapter  # type: ignore[method-assign]

    mat, mat_seq = facade.encode_concept_batch(words)
    assert mat.shape == (len(words), 64)
    assert mat_seq.shape == (len(words), 1, 64)
    assert len(qwen_batch_sizes) == expected_qwen_calls
    assert len(adapter_batch_sizes) == expected_adapter_calls
    assert max(qwen_batch_sizes) <= 32
    assert max(adapter_batch_sizes) <= 32
    assert sum(qwen_batch_sizes) == len(words)
    assert sum(adapter_batch_sizes) == len(words)


def test_encode_concept_batch_empty_and_single_word() -> None:
    facade, _backbone, _adapter = _make_test_facade(dtype=torch.float32, seed=19)

    mat_empty, seq_empty = facade.encode_concept_batch([])
    assert mat_empty.shape == (0, 64)
    assert seq_empty.shape == (0, 1, 64)
    assert mat_empty.dtype == torch.float32

    mat_one, seq_one = facade.encode_concept_batch(["sunset"])
    ref_one = _single_item_reference(facade, ["sunset"])
    assert mat_one.shape == (1, 64)
    assert seq_one.shape == (1, 1, 64)
    assert torch.allclose(mat_one, ref_one, atol=1e-5, rtol=0.0)


def test_qwen3_rope_cache_reuse_growth_and_meta_init() -> None:
    # Verify meta-device construction + assign=True loading works cleanly
    torch.manual_seed(23)
    src = Qwen3Backbone(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_layers=1,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
    ).eval()
    sd = {k: v.detach().clone() for k, v in src.state_dict().items()}

    with torch.device("meta"):
        meta_backbone = Qwen3Backbone(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_layers=1,
            num_heads=4,
            num_kv_heads=2,
            head_dim=8,
        )
    assert meta_backbone._rope_cos is None
    assert meta_backbone._rope_sin is None
    meta_backbone.load_state_dict(sd, strict=False, assign=True)
    meta_backbone.to(dtype=torch.float32).eval()

    x_short = torch.randint(0, 128, (2, 5), dtype=torch.long)
    out1 = meta_backbone(x_short)
    cos_ptr = meta_backbone._rope_cos.data_ptr()
    sin_ptr = meta_backbone._rope_sin.data_ptr()
    assert meta_backbone._rope_cos.shape == (1, 1, 512, 4)

    # Second call with another short sequence reuses the exact same cached tensors
    x_short2 = torch.randint(0, 128, (3, 12), dtype=torch.long)
    _ = meta_backbone(x_short2)
    assert meta_backbone._rope_cos.data_ptr() == cos_ptr
    assert meta_backbone._rope_sin.data_ptr() == sin_ptr

    # Longer sequence (> 512) grows cache cleanly
    x_long = torch.randint(0, 128, (1, 600), dtype=torch.long)
    out_long = meta_backbone(x_long)
    assert out_long.shape == (1, 600, 32)
    assert meta_backbone._rope_cos.shape[2] >= 600

    # Matches fresh backbone without pre-warmed cache
    assert torch.allclose(out1, src(x_short), atol=1e-6)
