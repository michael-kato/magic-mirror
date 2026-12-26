"""Focused unit tests for extracted pure helpers in engine_core/."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

import engine
from engine_core import catalog, labels, loader, preview


# ---------------------------------------------------------------------------
# engine_core.catalog & engine facade exports
# ---------------------------------------------------------------------------


def test_catalog_exports_and_aliases() -> None:
    assert engine.MODEL_PRESETS is engine.CATALOG_MODEL_PRESETS
    assert catalog.MODEL_PRESETS is catalog.CATALOG_MODEL_PRESETS
    assert engine.CATALOG_MODEL_PRESETS is catalog.CATALOG_MODEL_PRESETS
    assert engine.GenerateRequest is catalog.GenerateRequest
    assert engine._should_enable_attention_slicing is loader.should_enable_attention_slicing

    req = catalog.GenerateRequest(run_id="r1")
    assert req.grid == 1
    assert req.steps == 20
    assert req.half_step_cfg is True
    assert req.extra_kwargs == {}


# ---------------------------------------------------------------------------
# engine_core.preview
# ---------------------------------------------------------------------------


def test_frame_and_video_normalization_handles_tensors_arrays_and_lists() -> None:
    t_img = torch.linspace(0.0, 1.0, 3 * 8 * 8).view(1, 3, 8, 8)
    pils = preview._tensor_to_pils(t_img)
    assert len(pils) == 1
    assert pils[0].size == (8, 8)

    # 2D grayscale array -> RGB PIL
    gray = np.full((6, 10), 128, dtype=np.uint8)
    pil_gray = preview._frame_to_pil(gray)
    assert pil_gray.mode == "RGB"
    assert pil_gray.size == (10, 6)

    # CHW float tensor in [-1, 1] -> RGB PIL
    chw = torch.full((3, 4, 6), -1.0, dtype=torch.float32)
    pil_chw = preview._frame_to_pil(chw)
    assert pil_chw.size == (6, 4)
    assert pil_chw.getpixel((0, 0)) == (0, 0, 0)

    # 5D tensor [B, C, T, H, W]
    vid_5d = torch.zeros((2, 3, 3, 4, 4), dtype=torch.float32)
    out_5d = preview._normalize_video_frames(vid_5d)
    assert len(out_5d) == 2
    assert all(len(v) == 3 for v in out_5d)

    # 4D ndarray [T, H, W, C]
    vid_4d = np.zeros((4, 8, 8, 3), dtype=np.uint8)
    out_4d = preview._normalize_video_frames(vid_4d)
    assert len(out_4d) == 1 and len(out_4d[0]) == 4

    # List of PIL frames
    pil_list = [Image.new("RGB", (8, 8), (10, 20, 30)) for _ in range(2)]
    out_list = preview._normalize_video_frames(pil_list)
    assert len(out_list) == 1 and len(out_list[0]) == 2

    # Nested list of videos
    out_nested = preview._normalize_video_frames([pil_list, vid_4d])
    assert len(out_nested) == 2
    assert len(out_nested[0]) == 2
    assert len(out_nested[1]) == 4

    assert preview._normalize_video_frames([]) == []
    assert preview._normalize_video_frames(None) == []


def test_unpack_latents_and_latent_rgb_matrix_caching() -> None:
    # Custom pipeline _unpack_latents hook is preferred when present
    called: list[tuple[int, int, int]] = []

    class _FluxPipe:
        vae_scale_factor = 8

        def _unpack_latents(self, latents: torch.Tensor, h: int, w: int, sf: int) -> torch.Tensor:
            called.append((h, w, sf))
            return torch.zeros((latents.shape[0], 16, 4, 4))

    packed = torch.randn(1, 4, 64)
    unpacked_flux = preview.unpack_latents_if_needed(_FluxPipe(), packed, 32, 32, capabilities={"latent_channels": 16})
    assert unpacked_flux.shape == (1, 16, 4, 4)
    assert called == [(32, 32, 8)]

    # Generic 3D patch unpacker fallback: seq_len=4 (2x2 patches), latent_ch=16, p=2 => dim=64
    unpacked_generic = preview.unpack_latents_if_needed(
        SimpleNamespace(), packed, 32, 32, capabilities={"latent_channels": 16}
    )
    assert unpacked_generic.shape == (1, 16, 4, 4)

    # RGB matrices: 4ch, 16ch, and deterministic cached 32ch fallback
    cache: dict[int, torch.Tensor] = {}
    m4 = preview.get_latent_rgb_matrix("sd15", 4, torch.device("cpu"), cache)
    m16 = preview.get_latent_rgb_matrix("flux", 16, torch.device("cpu"), cache)
    m32_a = preview.get_latent_rgb_matrix("sana", 32, torch.device("cpu"), cache)
    m32_b = preview.get_latent_rgb_matrix("sana", 32, torch.device("cpu"), cache)
    assert m4.shape == (4, 3)
    assert m16.shape == (16, 3)
    assert m32_a.shape == (32, 3)
    assert m32_a is m32_b


def test_decode_preview_pixel_space_and_video_rgb() -> None:
    # Pixel-space pipeline (vae=None, 3ch)
    lat_rgb = torch.zeros((1, 3, 8, 8))
    pils = preview.decode_preview(
        SimpleNamespace(vae=None),
        lat_rgb,
        "latent_rgb",
        16,
        16,
        taesd=None,
        device="cpu",
        dtype=torch.float32,
        family="other",
        capabilities={},
        fallback_cache={},
    )
    assert len(pils) == 1
    assert pils[0].size == (8, 8)

    # 5D video latent -> middle frame via decode_preview
    lat_vid = torch.zeros((2, 4, 5, 4, 4))
    vid_mids = preview.decode_preview(
        SimpleNamespace(vae=None),
        lat_vid,
        "latent_rgb",
        64,
        64,
        taesd=None,
        device="cpu",
        dtype=torch.float32,
        family="wan",
        capabilities={},
        fallback_cache={},
    )
    assert len(vid_mids) == 2
    assert vid_mids[0].size == (64, 64)


# ---------------------------------------------------------------------------
# engine_core.labels
# ---------------------------------------------------------------------------


def test_search_and_resolve_class_labels() -> None:
    pipe = SimpleNamespace(
        labels={
            "volcano": 980,
            "coral reef": 973,
            "golden retriever": 207,
            "retriever dog": 208,
            "red fox": 277,
            "kit fox": 278,
        }
    )

    # Exact / prefix / substring ranking
    hits = labels.search_class_labels(pipe, "fox")
    assert [h["name"] for h in hits] == ["red fox", "kit fox"]
    assert labels.search_class_labels(pipe, "980")[0] == {"name": "volcano", "id": 980}
    assert labels.search_class_labels(SimpleNamespace(), "fox") == []

    # Numeric ID, exact, substring, and word overlap
    assert labels.resolve_class_labels(pipe, "973", 2, "seeds") == ([973, 973], ["coral reef (#973)", "coral reef (#973)"])
    assert labels.resolve_class_labels(pipe, "volcano", 1, "seeds") == ([980], ["volcano (#980)"])
    assert labels.resolve_class_labels(pipe, "golden", 1, "seeds") == ([207], ["golden retriever (#207)"])
    assert labels.resolve_class_labels(pipe, "golden puppy", 1, "seeds") == ([207], ["golden retriever (#207)"])

    # Comma-separated classes cycle across batch
    cids, names = labels.resolve_class_labels(pipe, "volcano, coral reef", 3, "seeds")
    assert cids == [980, 973, 980]
    assert names == ["volcano (#980)", "coral reef (#973)", "volcano (#980)"]

    # Lenses mode expands related matches
    cids_l, _names_l = labels.resolve_class_labels(pipe, "fox", 2, "lenses")
    assert cids_l == [277, 278]

    with pytest.raises(ValueError, match="not found in model labels"):
        labels.resolve_class_labels(pipe, "nonexistent_zebra_xyz", 1, "seeds")


# ---------------------------------------------------------------------------
# engine_core.loader
# ---------------------------------------------------------------------------


def test_infer_family_and_choose_dtype() -> None:
    class WanPipeline:
        pass

    class FluxPipeline:
        pass

    class DiTPipeline:
        pass

    class StableDiffusionXLPipeline:
        pass

    class CustomTransformerPipe:
        def __init__(self, ch: int) -> None:
            self.transformer = object()
            self.vae = SimpleNamespace(config=SimpleNamespace(latent_channels=ch))

    assert loader.infer_family(WanPipeline(), "Wan-AI/Wan2.2") == ("wan", None, True)
    assert loader.infer_family(FluxPipeline(), "black-forest-labs/FLUX.1") == ("flux", "madebyollin/taef1", True)
    assert loader.infer_family(DiTPipeline(), "facebook/DiT-XL-2-256") == ("dit", "madebyollin/taesd", True)
    assert loader.infer_family(StableDiffusionXLPipeline(), "stabilityai/sdxl-turbo") == ("sdxl", "madebyollin/taesdxl", False)
    assert loader.infer_family(CustomTransformerPipe(16), "org/custom") == ("dit16", "madebyollin/taef1", True)
    assert loader.infer_family(CustomTransformerPipe(4), "org/custom") == ("dit4", "madebyollin/taesdxl", True)
    assert loader.infer_family(CustomTransformerPipe(32), "org/custom") == ("dit_other", None, True)

    assert loader.choose_dtype("cpu", torch.float32, True, "black-forest-labs/FLUX.1") is torch.float32
    assert loader.choose_dtype("cuda", torch.float16, True, "black-forest-labs/FLUX.1") is torch.bfloat16
    assert loader.choose_dtype("cuda", torch.float16, False, "black-forest-labs/FLUX.1") is torch.float16
    assert loader.choose_dtype("cuda", torch.float16, True, "stable-diffusion-v1-5") is torch.float16


def test_inspect_capabilities_and_vram_deduplication() -> None:
    class _FlowMatchEulerScheduler:
        pass

    shared = torch.nn.Linear(4, 4, bias=False)

    class _FakePipe:
        vae = SimpleNamespace(config=SimpleNamespace(latent_channels=16))
        transformer = SimpleNamespace(config=SimpleNamespace(sample_size=64, in_channels=16))
        vae_scale_factor = 8
        scheduler = _FlowMatchEulerScheduler()
        labels = {"volcano": 980, "coral reef": 973}
        components: dict[str, Any] = {"a": shared, "b": shared}

        def __call__(self, prompt: str = "", guidance_scale: float = 4.0, width: int = 512, height: int = 512) -> None:
            return None

    pipe = _FakePipe()
    caps = loader.inspect_capabilities(pipe, "flux", True)
    assert caps["arch"] == "DiT"
    assert caps["latent_channels"] == 16
    assert caps["is_flow_match"] is True
    assert caps["supports_prompt"] is True
    assert caps["supports_size"] is True
    assert caps["default_size"] == 512
    assert caps["class_count"] == 2
    assert caps["class_examples"] == ["volcano", "coral reef"]

    # Shared parameter tensor is counted only once (16 float32 params = 64 bytes)
    expected_gb = (16 * 4) / (1024**3)
    assert loader.estimate_pipe_vram_gb(pipe) == pytest.approx(expected_gb)
