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

    # 2) Crisp tier: 48-channel batched CFG (2, 48, 1, 16, 16) DiT latents -> Wan22VAE.decode (5D)
    facade_c, shapes_c, vae_c = _make_wan22_native_facade(with_vae=True)
    eng_c = SimpleNamespace(pipe=facade_c, model_id="wan22-crisp-48ch")
    res_c = resolver.resolve_items(eng_c, items=items, tier="crisp")
    assert len(res_c) == 1
    assert res_c[0][1] == "crisp"
    assert res_c[0][2].size == (256, 256)
    assert shapes_c and all(s == (2, 48, 1, 16, 16) for s in shapes_c)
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
