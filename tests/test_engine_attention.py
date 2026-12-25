from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from diffusers import UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor2_0, SlicedAttnProcessor

import engine
from engine import DiffusionEngine, _should_enable_attention_slicing


_DEFAULT_VAE = object()


class _FakeVAE:
    """Minimal Diffusers-like VAE stub exposing component slicing/tiling methods."""

    def __init__(self) -> None:
        self.enable_slicing = MagicMock()
        self.enable_tiling = MagicMock()


class _FakePipeline:
    """Minimal Diffusers-like pipeline stub for testing DiffusionEngine.load_model."""

    def __init__(
        self,
        unet: UNet2DConditionModel | None = None,
        *,
        vae: object = _DEFAULT_VAE,
        transformer: object | None = None,
    ) -> None:
        self.unet = unet
        self.transformer = transformer
        self.vae = _FakeVAE() if vae is _DEFAULT_VAE else vae
        self.scheduler = None
        self.safety_checker = object()
        self.config: dict[str, object] = {"requires_safety_checker": True}
        self.components: dict[str, object] = {"unet": unet} if unet is not None else {}
        self.enable_attention_slicing = MagicMock(side_effect=self._apply_attention_slicing)
        self.set_progress_bar_config = MagicMock()

    def _apply_attention_slicing(self, slice_size: str | int = "auto") -> None:
        if self.unet is not None:
            self.unet.set_attention_slice(slice_size)

    def register_to_config(self, **kwargs: object) -> None:
        self.config.update(kwargs)

    def to(self, *args: object, **kwargs: object) -> _FakePipeline:
        return self

    def __call__(self, prompt: str = "", width: int = 512, height: int = 512) -> None:
        return None


def _make_engine(monkeypatch: pytest.MonkeyPatch, *, device: str = "cuda", rocm_version: str | None = None) -> DiffusionEngine:
    monkeypatch.setattr(engine, "_detect_device", lambda: (device, torch.float16, True, "Mock GPU"))
    monkeypatch.setattr(torch.version, "hip", rocm_version, raising=False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda idx=0: (16 * 1024**3, 24 * 1024**3))
    return DiffusionEngine()


def _make_tiny_unet() -> UNet2DConditionModel:
    return UNet2DConditionModel(
        sample_size=16,
        in_channels=4,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(32, 32),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=32,
        attention_head_dim=8,
    )


class TestShouldEnableAttentionSlicing:
    def test_default_disabled_on_cuda(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("MAGIC_MIRROR_ATTENTION_SLICING", raising=False)
        monkeypatch.delenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", raising=False)
        assert _should_enable_attention_slicing("cuda", is_rocm=False) is False

    def test_default_disabled_on_rocm_with_aotriton(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("MAGIC_MIRROR_ATTENTION_SLICING", raising=False)
        monkeypatch.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
        assert _should_enable_attention_slicing("cuda", is_rocm=True) is False

    def test_enabled_on_rocm_when_aotriton_disabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("MAGIC_MIRROR_ATTENTION_SLICING", raising=False)
        monkeypatch.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0")
        assert _should_enable_attention_slicing("cuda", is_rocm=True) is True

    def test_cuda_ignores_rocm_aotriton_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("MAGIC_MIRROR_ATTENTION_SLICING", raising=False)
        monkeypatch.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0")
        assert _should_enable_attention_slicing("cuda", is_rocm=False) is False

    @pytest.mark.parametrize("val", ["1", "true", "TRUE", " yes "])
    def test_env_override_forces_on(self, monkeypatch: pytest.MonkeyPatch, val: str) -> None:
        monkeypatch.setenv("MAGIC_MIRROR_ATTENTION_SLICING", val)
        monkeypatch.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
        assert _should_enable_attention_slicing("cuda", is_rocm=False) is True
        assert _should_enable_attention_slicing("cuda", is_rocm=True) is True

    @pytest.mark.parametrize("val", ["0", "false", "FALSE", " off "])
    def test_env_override_forces_off_even_when_rocm_aotriton_disabled(
        self, monkeypatch: pytest.MonkeyPatch, val: str
    ) -> None:
        monkeypatch.setenv("MAGIC_MIRROR_ATTENTION_SLICING", val)
        monkeypatch.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0")
        assert _should_enable_attention_slicing("cuda", is_rocm=True) is False


class TestLoadModelAttentionSlicing:
    def test_not_called_on_cuda_by_default(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.delenv("MAGIC_MIRROR_ATTENTION_SLICING", raising=False)
        monkeypatch.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
        fake_pipe = _FakePipeline()
        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=MagicMock(return_value=fake_pipe)))

        eng = _make_engine(monkeypatch, device="cuda", rocm_version=None)
        eng.load_model(str(tmp_path))

        fake_pipe.enable_attention_slicing.assert_not_called()
        fake_pipe.vae.enable_slicing.assert_called_once()

    def test_not_called_on_rocm_by_default(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.delenv("MAGIC_MIRROR_ATTENTION_SLICING", raising=False)
        monkeypatch.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
        fake_pipe = _FakePipeline()
        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=MagicMock(return_value=fake_pipe)))

        eng = _make_engine(monkeypatch, device="cuda", rocm_version="6.4.0")
        eng.load_model(str(tmp_path))

        fake_pipe.enable_attention_slicing.assert_not_called()
        fake_pipe.vae.enable_slicing.assert_called_once()

    def test_called_with_auto_when_env_override_enabled(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("MAGIC_MIRROR_ATTENTION_SLICING", "1")
        monkeypatch.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
        fake_pipe = _FakePipeline()
        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=MagicMock(return_value=fake_pipe)))

        eng = _make_engine(monkeypatch, device="cuda", rocm_version=None)
        eng.load_model(str(tmp_path))

        fake_pipe.enable_attention_slicing.assert_called_once_with("auto")
        fake_pipe.vae.enable_slicing.assert_called_once()

    def test_called_with_auto_on_rocm_when_aotriton_disabled(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv("MAGIC_MIRROR_ATTENTION_SLICING", raising=False)
        monkeypatch.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0")
        fake_pipe = _FakePipeline()
        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=MagicMock(return_value=fake_pipe)))

        eng = _make_engine(monkeypatch, device="cuda", rocm_version="6.4.0")
        eng.load_model(str(tmp_path))

        fake_pipe.enable_attention_slicing.assert_called_once_with("auto")
        fake_pipe.vae.enable_slicing.assert_called_once()

    def test_loaded_denoiser_keeps_attn_processor_2_0(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """Regression test: loaded Diffusers UNet keeps AttnProcessor2_0 instead of SlicedAttnProcessor."""
        monkeypatch.delenv("MAGIC_MIRROR_ATTENTION_SLICING", raising=False)
        monkeypatch.setenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

        unet = _make_tiny_unet()
        fake_pipe = _FakePipeline(unet=unet)
        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=MagicMock(return_value=fake_pipe)))

        eng = _make_engine(monkeypatch, device="cuda", rocm_version=None)
        eng.load_model(str(tmp_path))

        processors = list(unet.attn_processors.values())
        assert processors, "Expected UNet to have at least one attention processor"
        assert all(isinstance(p, AttnProcessor2_0) for p in processors)
        assert not any(isinstance(p, SlicedAttnProcessor) for p in processors)

    def test_env_override_switches_denoiser_to_sliced_attn_processor(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Verify opt-in slicing actually installs SlicedAttnProcessor on the denoiser."""
        monkeypatch.setenv("MAGIC_MIRROR_ATTENTION_SLICING", "1")

        unet = _make_tiny_unet()
        fake_pipe = _FakePipeline(unet=unet)
        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=MagicMock(return_value=fake_pipe)))

        eng = _make_engine(monkeypatch, device="cuda", rocm_version=None)
        eng.load_model(str(tmp_path))

        processors = list(unet.attn_processors.values())
        assert processors
        assert all(isinstance(p, SlicedAttnProcessor) for p in processors)


class TestLoadModelVaeSlicingAndTiling:
    def test_dit_pipeline_enables_vae_slicing_and_tiling(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake_pipe = _FakePipeline(transformer=object())
        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=MagicMock(return_value=fake_pipe)))

        eng = _make_engine(monkeypatch, device="cuda", rocm_version=None)
        eng.load_model(str(tmp_path))

        fake_pipe.vae.enable_slicing.assert_called_once()
        fake_pipe.vae.enable_tiling.assert_called_once()

    def test_unet_pipeline_enables_slicing_and_skips_tiling(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake_pipe = _FakePipeline(unet=_make_tiny_unet())
        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=MagicMock(return_value=fake_pipe)))

        eng = _make_engine(monkeypatch, device="cuda", rocm_version=None)
        eng.load_model(str(tmp_path))

        fake_pipe.vae.enable_slicing.assert_called_once()
        fake_pipe.vae.enable_tiling.assert_not_called()

    def test_pipeline_with_none_vae_loads_cleanly(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake_pipe = _FakePipeline(vae=None, transformer=object())
        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=MagicMock(return_value=fake_pipe)))

        eng = _make_engine(monkeypatch, device="cuda", rocm_version=None)
        eng.load_model(str(tmp_path))

        assert eng.pipe is fake_pipe

    def test_pipeline_with_vae_missing_methods_loads_cleanly(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake_pipe = _FakePipeline(vae=SimpleNamespace(), transformer=object())
        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=MagicMock(return_value=fake_pipe)))

        eng = _make_engine(monkeypatch, device="cuda", rocm_version=None)
        eng.load_model(str(tmp_path))

        assert eng.pipe is fake_pipe

    def test_vae_method_exceptions_do_not_abort_load(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake_vae = _FakeVAE()
        fake_vae.enable_slicing.side_effect = RuntimeError("slicing unsupported")
        fake_vae.enable_tiling.side_effect = RuntimeError("tiling unsupported")
        fake_pipe = _FakePipeline(vae=fake_vae, transformer=object())
        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=MagicMock(return_value=fake_pipe)))

        eng = _make_engine(monkeypatch, device="cuda", rocm_version=None)
        eng.load_model(str(tmp_path))

        assert eng.pipe is fake_pipe
        fake_vae.enable_slicing.assert_called_once()
        fake_vae.enable_tiling.assert_called_once()
