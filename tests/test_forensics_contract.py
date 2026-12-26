"""Unit tests for forensics_contract protocol, AST probe hygiene, Wan 2.2 48-ch snippets, hosted fail-fast, and external capabilities."""
from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import ext_backend
import hosted_backend
import model_atlas
import model_forensics
import prompt_probe
import reverse_lens
import xray
from forensics_contract import (
    DiffusersForensicsAdapter,
    ForensicsBackendAdapter,
    UnsupportedForensicsCapabilityError,
    adapt_pipeline,
)
from native_runtime.backend import NativeLocalPipelineFacade
from native_runtime.wan22_vae import Wan22LatentFormat


# ---------------------------------------------------------------------------
# 1. AST & Static Contract Guarantees
# ---------------------------------------------------------------------------


def test_zero_hasattr_getattr_probes_in_forensics_modules() -> None:
    for rel in ("xray.py", "model_atlas.py", "reverse_lens.py", "prompt_probe.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        probes = [
            (node.lineno, ast.unparse(node))
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("hasattr", "getattr")
        ]
        assert probes == [], f"Unexpected hasattr/getattr probes in {rel}: {probes}"


def test_model_atlas_has_no_private_facade_or_hardcoded_16ch_references() -> None:
    src = (REPO_ROOT / "model_atlas.py").read_text(encoding="utf-8")
    for forbidden in (
        "_module_on_gpu",
        "_move_only",
        "facade.dit",
        "facade.tae",
        "facade.latent_fmt",
        "(1, 16, 1,",
    ):
        assert forbidden not in src, f"model_atlas.py must not reference {forbidden!r}"


# ---------------------------------------------------------------------------
# 2. Native Wan 2.2 TI2V-5B 48-Channel Snippet Rendering
# ---------------------------------------------------------------------------


class _FakeWan22VAE:
    """Minimal Wan22VAE-like 5D decoder (no decode_2d method) with 16x spatial upsample."""

    def __init__(self) -> None:
        self.decode_shapes: list[tuple[int, ...]] = []

    def decode(self, z_5d: torch.Tensor) -> torch.Tensor:
        assert z_5d.ndim == 5, f"Expected 5D Wan22 latent (B, 48, T, H, W), got {z_5d.shape}"
        assert z_5d.shape[1] == 48, f"Expected 48 latent channels, got {z_5d.shape[1]}"
        self.decode_shapes.append(tuple(z_5d.shape))
        b, _, t, lh, lw = z_5d.shape
        rgb_low = z_5d[:, :3, 0, :, :].float().tanh()
        up = torch.nn.functional.interpolate(rgb_low, size=(lh * 16, lw * 16), mode="nearest")
        return up.unsqueeze(2).expand(b, 3, t, lh * 16, lw * 16).contiguous()


def _make_wan22_native_facade(*, with_vae: bool = True) -> tuple[NativeLocalPipelineFacade, list[tuple[int, ...]], _FakeWan22VAE | None]:
    seen_dit_shapes: list[tuple[int, ...]] = []

    def _fake_wan22_dit(x: torch.Tensor, t_vec: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        assert x.shape[1] == 48, f"Wan 2.2 DiT requires 48 channels, got {x.shape}"
        assert t_vec.ndim == 2 and t_vec.shape == (x.shape[0], 1)
        seen_dit_shapes.append(tuple(x.shape))
        return x * 0.25

    def _fake_encode_prompt_cached(text: str) -> torch.Tensor:
        h = int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)
        g = torch.Generator(device="cpu").manual_seed(h % (2**31 - 1))
        return torch.randn((1, 6, 16), dtype=torch.float32, generator=g)

    vae = _FakeWan22VAE() if with_vae else None
    facade = NativeLocalPipelineFacade.__new__(NativeLocalPipelineFacade)
    facade.dit = _fake_wan22_dit  # type: ignore[assignment]
    facade.transformer = _fake_wan22_dit  # type: ignore[assignment]
    facade.unet = None
    facade.text_encoder = None
    facade.tokenizer = None
    facade.vae = vae  # type: ignore[assignment]
    facade.tae = None
    facade.latent_fmt = Wan22LatentFormat()
    facade.is_wan22_video = True
    facade.is_video_model = True
    facade.is_native_local = True
    facade.device = torch.device("cpu")
    facade.dtype = torch.float32
    facade._cond_cache = {}
    facade.encode_prompt_cached = _fake_encode_prompt_cached  # type: ignore[method-assign]
    return facade, seen_dit_shapes, vae


def test_wan22_48ch_glimpse_and_crisp_snippet_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")

    # 1) Glimpse tier: 48-channel (1, 48, 1, 16, 16) latents -> 48-ch LatentRGB preview
    facade_g, shapes_g, _ = _make_wan22_native_facade(with_vae=False)
    caps = facade_g.capabilities()
    assert caps.supports_native_snippets is True
    assert caps.is_video is True
    assert caps.latent_channels == 48
    assert caps.latent_downsample == 16

    resolver = model_atlas.SnippetResolver()
    eng_g = SimpleNamespace(pipe=facade_g, model_id="wan22-glimpse-48ch")
    items = [{"key": "aurora", "prompt": "aurora borealis over snow", "blend": None}]
    res_g = resolver.resolve_items(eng_g, items=items, tier="glimpse")
    assert len(res_g) == 1
    assert res_g[0][0] == "aurora"
    assert res_g[0][1] == "glimpse"
    assert isinstance(res_g[0][2], Image.Image)
    assert res_g[0][2].size == (256, 256)
    assert shapes_g and all(s == (1, 48, 1, 16, 16) for s in shapes_g)

    # 2) Crisp tier: 48-channel (1, 48, 1, 16, 16) latents -> Wan22VAE.decode (5D)
    facade_c, shapes_c, vae_c = _make_wan22_native_facade(with_vae=True)
    eng_c = SimpleNamespace(pipe=facade_c, model_id="wan22-crisp-48ch")
    res_c = resolver.resolve_items(eng_c, items=items, tier="crisp")
    assert len(res_c) == 1
    assert res_c[0][1] == "crisp"
    assert res_c[0][2].size == (256, 256)
    assert shapes_c and all(s == (1, 48, 1, 16, 16) for s in shapes_c)
    assert vae_c is not None and vae_c.decode_shapes == [(1, 48, 1, 16, 16)]


# ---------------------------------------------------------------------------
# 3. HostedPipelineFacade Explicit Capabilities & Fail-Fast Behavior
# ---------------------------------------------------------------------------


def test_hosted_facade_capabilities_and_fail_fast_across_all_forensics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_atlas, "ATLAS_CACHE_DIR", tmp_path / "atlas")
    monkeypatch.setattr(model_atlas, "SNIPPET_CACHE_DIR", tmp_path / "snippets")

    facade, _ = hosted_backend.load_hosted_model("hosted:pollinations:flux")
    assert isinstance(facade, ForensicsBackendAdapter)
    assert adapt_pipeline(facade) is facade

    caps = facade.capabilities()
    assert caps.is_hosted is True
    assert caps.supports_weight_inspection is False
    assert caps.supports_text_encoding is False
    assert caps.supports_vocab_embeddings is False
    assert caps.supports_native_snippets is False
    assert caps.supports_concept_batch is False
    assert caps.is_video is False
    assert caps.latent_channels == 0
    assert caps.latent_downsample == 0

    with pytest.raises(UnsupportedForensicsCapabilityError):
        xray.discover_cross_attn_layers(facade)

    with pytest.raises(UnsupportedForensicsCapabilityError):
        xray.encode_text_embeddings(facade, "sunset", device="cpu")

    with pytest.raises(UnsupportedForensicsCapabilityError):
        xray.encode_text_embeddings_batch(facade, ["sunset"], device="cpu")

    with pytest.raises(UnsupportedForensicsCapabilityError):
        xray.scan_concept_xray(facade, "sunset", device="cpu")

    with pytest.raises(UnsupportedForensicsCapabilityError):
        reverse_lens.decode_model_dictionary(facade, model_key="hosted", device="cpu")

    with pytest.raises(UnsupportedForensicsCapabilityError):
        model_atlas.build_or_load_embedding_atlas(facade, model_key="hosted", device="cpu")

    dummy_atlas = model_atlas.EmbeddingAtlas(
        model_key="hosted",
        words=["sunset"],
        categories=["Lighting"],
        embeddings=torch.ones((1, 4), dtype=torch.float32),
        raw_mean=torch.zeros((1, 4), dtype=torch.float32),
        weight_energy=np.array([0.5], dtype=np.float32),
        global_coords=np.zeros((1, 3), dtype=np.float32),
        pca_basis=torch.zeros((4, 3), dtype=torch.float32),
        pca_scales=np.ones((3,), dtype=np.float32),
    )
    with pytest.raises(UnsupportedForensicsCapabilityError):
        model_atlas.query_embedding_atlas(facade, dummy_atlas, "sunset", device="cpu")

    with pytest.raises(UnsupportedForensicsCapabilityError):
        model_atlas.SnippetResolver().resolve_items(
            SimpleNamespace(pipe=facade, model_id="hosted:pollinations:flux"),
            items=[{"key": "sunset", "prompt": "sunset", "blend": None}],
        )

    with pytest.raises(UnsupportedForensicsCapabilityError):
        prompt_probe.probe_model_text_activations(
            facade, model_id="hosted:pollinations:flux", family="hosted", use_cache=False
        )

    with pytest.raises(UnsupportedForensicsCapabilityError):
        model_forensics.profile_cross_attn_blocks_from_pipe(facade)


# ---------------------------------------------------------------------------
# 4. ExternalPipelineFacade Capabilities & Guarded Vocab Extraction
# ---------------------------------------------------------------------------


class _GuardedClip:
    """Raises AssertionError if cond_stage_model is traversed when tokenizer is None."""

    def __init__(self) -> None:
        self.cond_stage_accessed = False

    @property
    def cond_stage_model(self) -> Any:
        self.cond_stage_accessed = True
        raise AssertionError("cond_stage_model must not be traversed when supports_vocab_embeddings is False")


class _TinyDenoiser(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn2 = nn.Module()
        self.attn2.heads = 2  # type: ignore[attr-defined]
        self.attn2.to_k = nn.Linear(8, 8, bias=False)  # type: ignore[attr-defined]
        self.attn2.to_v = nn.Linear(8, 8, bias=False)  # type: ignore[attr-defined]


def test_external_facade_capabilities_and_no_cond_stage_traversal() -> None:
    clip = _GuardedClip()
    denoiser = _TinyDenoiser()
    model_patcher = SimpleNamespace(model=SimpleNamespace(diffusion_model=denoiser))
    ext = ext_backend.ExternalPipelineFacade(
        model_patcher=model_patcher,
        clip=clip,
        vae=None,
        meta={"family": "sdxl", "modality": "image"},
        text_encoder_path=None,
        vae_path=None,
    )
    assert isinstance(ext, ForensicsBackendAdapter)
    assert adapt_pipeline(ext) is ext

    caps = ext.capabilities()
    assert caps.supports_weight_inspection is True
    assert caps.supports_text_encoding is True
    assert caps.supports_vocab_embeddings is False
    assert caps.supports_native_snippets is False
    assert caps.is_video is False
    assert caps.is_hosted is False
    assert caps.latent_channels == 4
    assert caps.latent_downsample == 8

    # _extract_raw_vocab_embeddings must short-circuit on supports_vocab_embeddings=False
    assert reverse_lens._extract_raw_vocab_embeddings(ext, target_dim=8) is None
    assert clip.cond_stage_accessed is False

    # Weight inspection works cleanly through the adapter
    layers = xray.discover_cross_attn_layers(ext, text_dim=8)
    assert len(layers) == 1

    # Native snippet rendering fails fast
    with pytest.raises(UnsupportedForensicsCapabilityError):
        ext.render_snippets([{"key": "cat", "prompt": "cat", "blend": None}])


def test_adapt_pipeline_wraps_diffusers_object() -> None:
    denoiser = _TinyDenoiser()
    diffusers_like = SimpleNamespace(transformer=denoiser, unet=None, tokenizer=None)
    adapter = adapt_pipeline(diffusers_like)
    assert isinstance(adapter, DiffusersForensicsAdapter)
    assert adapter.capabilities().supports_weight_inspection is True
    assert adapter.capabilities().supports_native_snippets is False
    assert len(adapter.discover_cross_attn_layers(text_dim=8)) == 1


# ---------------------------------------------------------------------------
# 5. NativeLocalPipelineFacade Batched Text Encoding & Caching (Wan 2.2 & Cosmos)
# ---------------------------------------------------------------------------


class _TinySPieceTokenizer:
    """Minimal SentencePiece-like tokenizer adapter for UMT5XXLEncoder unit tests."""

    pad_token_id = 0
    all_special_tokens = ["<pad>", "</s>"]

    def _ids_for(self, text: str, max_len: int = 512) -> list[int]:
        words = [w for w in text.strip().split() if w]
        ids = [2 + (int(hashlib.sha1(w.encode("utf-8")).hexdigest()[:4], 16) % 50) for w in words]
        ids = ids[: max(0, max_len - 1)] + [1]
        return ids

    def encode_ids(self, text: str, max_len: int = 512) -> list[int]:
        return self._ids_for(text, max_len=max_len)

    def __call__(self, text: str | list[str], **_kwargs: Any) -> dict[str, Any]:
        if isinstance(text, list):
            return {"input_ids": [self._ids_for(t) for t in text]}
        return {"input_ids": self._ids_for(text)}

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return ["<pad>" if i == 0 else ("</s>" if i == 1 else f"w{i}") for i in ids]


def test_native_wan22_encode_text_batch_uses_umt5_batch_caches_and_cleans_up() -> None:
    from forensics_contract import align_tokens_to_seq_len
    from native_runtime.umt5 import UMT5XXLEncoder

    torch.manual_seed(11)
    umt5 = UMT5XXLEncoder(d_model=16, inner_dim=16, d_ff=32, num_heads=2, num_layers=1, vocab_size=64)
    with torch.no_grad():
        for name, param in umt5.named_parameters():
            if "norm" in name or param.ndim == 1:
                param.fill_(1.0)
            else:
                nn.init.normal_(param, mean=0.0, std=0.05)
    umt5.eval()
    tok = _TinySPieceTokenizer()
    umt5.tokenizer = tok  # type: ignore[assignment]

    batch_calls: list[list[str]] = []
    orig_batch = umt5.encode_prompt_batch

    def _tracked_batch(texts: list[str], **kwargs: Any) -> list[torch.Tensor]:
        batch_calls.append(list(texts))
        return orig_batch(texts, **kwargs)

    umt5.encode_prompt_batch = _tracked_batch  # type: ignore[method-assign]

    facade = NativeLocalPipelineFacade.__new__(NativeLocalPipelineFacade)
    facade.dit = None  # type: ignore[assignment]
    facade.transformer = None  # type: ignore[assignment]
    facade.unet = None
    facade.text_encoder = umt5
    facade.tokenizer = tok  # type: ignore[assignment]
    facade.vae = None
    facade.tae = None
    facade.cpu_decoder = None  # type: ignore[assignment]
    facade.is_wan22_video = True
    facade.is_video_model = True
    facade.is_native_local = True
    facade.device = torch.device("cpu")
    facade.dtype = torch.float32
    facade._cond_cache = {}
    facade._text_embed_cache = {}  # type: ignore[assignment]

    prompts = ["", "red fox", "blue ocean waves", "red fox"]
    batched = facade.encode_text_batch(prompts, device="cpu", max_batch_size=8)

    # Deduplicated single call to UMT5XXLEncoder.encode_prompt_batch
    assert batch_calls == [["", "red fox", "blue ocean waves"]]
    assert len(batched) == len(prompts)

    # Compare numerically and token-wise against single-item uncached encode_prompt
    for text, (emb_b, toks_b, mask_b) in zip(prompts, batched, strict=True):
        (emb_ref,) = facade.encode_prompt(text, device="cpu")
        toks_ref, mask_ref = facade.extract_tokens(text)
        toks_ref, mask_ref = align_tokens_to_seq_len(toks_ref, mask_ref, emb_ref.shape[1])
        assert emb_b.shape == emb_ref.shape == (1, 512, 16)
        assert torch.allclose(emb_b, emb_ref, atol=1e-4, rtol=1e-4)
        assert toks_b == toks_ref
        assert mask_b == mask_ref

    # Cache hit across both encode_text_batch and single-item encode_text
    batched_hit = facade.encode_text_batch(["blue ocean waves", "red fox"], device="cpu")
    single_hit = facade.encode_text("red fox", device="cpu")
    assert len(batch_calls) == 1
    assert torch.equal(batched_hit[1][0], batched[1][0])
    assert torch.equal(single_hit[0], batched[1][0])
    assert single_hit[1] == batched[1][1]
    assert single_hit[2] == batched[1][2]

    # cleanup() clears cached tensors
    facade.cleanup()
    assert facade._cond_cache == {}
    assert len(facade._text_embed_cache) == 0


class _TinyCosmosAdapter(nn.Module):
    """Minimal length-preserving llm_adapter matching CosmosImageDiT.llm_adapter(hidden, t5_ids)."""

    def __init__(self, in_dim: int = 12, out_dim: int = 16, vocab_size: int = 64) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
        self.t5_emb = nn.Embedding(vocab_size, out_dim)
        self.call_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def forward(self, hidden: torch.Tensor, t5_ids: torch.Tensor) -> torch.Tensor:
        self.call_shapes.append((tuple(hidden.shape), tuple(t5_ids.shape)))
        # Pool hidden and combine with per-token t5 embedding -> unpadded (B, t5_len, out_dim)
        h_mean = self.proj(hidden.mean(dim=1, keepdim=True))
        return self.t5_emb(t5_ids) + h_mean


class _FakeQwen3TextEncoder(nn.Module):
    """Lightweight Qwen3TextEncoder stand-in implementing encode_cosmos_dual and encode_cosmos_dual_batch."""

    def __init__(self, hidden_dim: int = 12, vocab_size: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.t5_tokenizer = _TinySPieceTokenizer()
        self.dual_batch_calls: list[list[str]] = []

    def _q_ids(self, text: str) -> list[int]:
        words = [w for w in text.strip().split() if w]
        if not words:
            return [3]
        return [4 + (int(hashlib.sha1(w.encode("utf-8")).hexdigest()[:4], 16) % 50) for w in words]

    def encode_cosmos_dual(
        self, text: str, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_ids = self._q_ids(text)
        t5_ids = self.t5_tokenizer.encode_ids(text)
        q_t = torch.tensor([q_ids], dtype=torch.long, device=device)
        t5_t = torch.tensor([t5_ids], dtype=torch.long, device=device)
        t5_w = torch.ones((1, len(t5_ids), 1), dtype=dtype, device=device)
        return self.embed(q_t).to(dtype=dtype), t5_t, t5_w

    def encode_cosmos_dual_batch(
        self,
        texts: list[str],
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        max_batch_size: int = 64,
    ) -> tuple[list[torch.Tensor], list[list[int]]]:
        self.dual_batch_calls.append(list(texts))
        hiddens: list[torch.Tensor] = []
        t5_list: list[list[int]] = []
        for t in texts:
            h, t5_t, _ = self.encode_cosmos_dual(t, device=device, dtype=dtype)
            hiddens.append(h[0])
            t5_list.append(t5_t[0].tolist())
        return hiddens, t5_list


def test_native_cosmos_encode_text_batch_uses_qwen3_batch_unpadded_adapter_caches_and_cleans_up() -> None:
    from collections import OrderedDict

    from forensics_contract import align_tokens_to_seq_len

    torch.manual_seed(23)
    te = _FakeQwen3TextEncoder(hidden_dim=12, vocab_size=64)
    adapter = _TinyCosmosAdapter(in_dim=12, out_dim=16, vocab_size=64)
    dit = SimpleNamespace(llm_adapter=adapter)

    facade = NativeLocalPipelineFacade.__new__(NativeLocalPipelineFacade)
    facade.dit = dit  # type: ignore[assignment]
    facade.transformer = dit  # type: ignore[assignment]
    facade.unet = None
    facade.text_encoder = te  # type: ignore[assignment]
    facade.tokenizer = te.t5_tokenizer  # type: ignore[assignment]
    facade.vae = None
    facade.tae = None
    facade.cpu_decoder = None  # type: ignore[assignment]
    facade.is_wan22_video = False
    facade.is_video_model = False
    facade.is_native_local = True
    facade.device = torch.device("cpu")
    facade.dtype = torch.float32
    # Seed 512-padded _cond_cache to prove encode_text_batch never reads padded _cond_cache
    facade._cond_cache = {"cat": torch.full((1, 512, 16), 999.0, dtype=torch.float32)}
    facade._text_embed_cache = OrderedDict()

    prompts = ["", "cat", "dog", "golden sunset over mountains", "cat"]
    batched = facade.encode_text_batch(prompts, device="cpu", max_batch_size=8)

    # Deduplicated single call to Qwen3TextEncoder.encode_cosmos_dual_batch
    assert te.dual_batch_calls == [["", "cat", "dog", "golden sunset over mountains"]]
    # "cat" and "dog" share (q_len=1, t5_len=2) and are length-bucketed together in llm_adapter
    assert any(h_shape[0] == 2 for h_shape, _ in adapter.call_shapes)
    assert len(batched) == len(prompts)

    # Compare numerically and unpadded sequence length against single-item uncached encode_prompt math
    for text, (emb_b, toks_b, mask_b) in zip(prompts, batched, strict=True):
        h_ref, t5_ref, _ = te.encode_cosmos_dual(text, device=torch.device("cpu"), dtype=torch.float32)
        emb_ref = adapter(h_ref, t5_ref).detach()
        toks_ref, mask_ref = facade.extract_tokens(text)
        toks_ref, mask_ref = align_tokens_to_seq_len(toks_ref, mask_ref, emb_ref.shape[1])
        assert emb_b.shape == emb_ref.shape
        assert emb_b.shape[1] < 512  # Unpadded (must not reuse 512-padded _cond_cache!)
        assert torch.allclose(emb_b, emb_ref, atol=1e-4, rtol=1e-4)
        assert toks_b == toks_ref
        assert mask_b == mask_ref

    # Cache hit across repeated encode_text_batch and single-item encode_text
    adapter_calls_before = len(adapter.call_shapes)
    batched_hit = facade.encode_text_batch(["dog", "cat"], device="cpu")
    single_hit = facade.encode_text("cat", device="cpu")
    assert len(te.dual_batch_calls) == 1
    assert len(adapter.call_shapes) == adapter_calls_before
    assert torch.equal(batched_hit[1][0], batched[1][0])
    assert torch.equal(single_hit[0], batched[1][0])
    assert single_hit[1] == batched[1][1]
    assert single_hit[2] == batched[1][2]

    # cleanup() clears both _cond_cache and _text_embed_cache
    facade.cleanup()
    assert facade._cond_cache == {}
    assert len(facade._text_embed_cache) == 0

