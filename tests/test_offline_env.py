"""Unit tests verifying HF_HUB_OFFLINE handling after removing deprecated TRANSFORMERS_OFFLINE."""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _install_missing_ml_stubs() -> None:
    """Install minimal stubs only for optional ML dependencies absent from the test environment."""
    if "numpy" not in sys.modules and importlib.util.find_spec("numpy") is None:
        np_stub = types.ModuleType("numpy")
        np_stub.ndarray = object  # type: ignore[attr-defined]
        np_stub.uint8 = int  # type: ignore[attr-defined]
        np_stub.float32 = float  # type: ignore[attr-defined]
        np_stub.__getattr__ = lambda _name: MagicMock()  # type: ignore[method-assign]
        sys.modules["numpy"] = np_stub

    if "PIL" not in sys.modules and importlib.util.find_spec("PIL") is None:
        pil_stub = types.ModuleType("PIL")
        pil_image_stub = types.ModuleType("PIL.Image")
        pil_image_stub.Image = object  # type: ignore[attr-defined]
        pil_stub.Image = pil_image_stub  # type: ignore[attr-defined]
        sys.modules["PIL"] = pil_stub
        sys.modules["PIL.Image"] = pil_image_stub

    if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
        torch_stub = types.ModuleType("torch")
        torch_stub.__version__ = "0.0.0-stub"  # type: ignore[attr-defined]
        torch_stub.cuda = SimpleNamespace(  # type: ignore[attr-defined]
            is_available=lambda: False,
            set_per_process_memory_fraction=lambda *_a, **_kw: None,
            empty_cache=lambda: None,
            mem_get_info=lambda idx=0: (16 * 1024**3, 24 * 1024**3),
        )
        torch_stub.backends = SimpleNamespace(  # type: ignore[attr-defined]
            cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
            cudnn=SimpleNamespace(allow_tf32=False, benchmark=False),
            mps=SimpleNamespace(is_available=lambda: False),
        )
        torch_stub.version = SimpleNamespace(hip=None, cuda=None)  # type: ignore[attr-defined]
        torch_stub.set_float32_matmul_precision = lambda *_a, **_kw: None  # type: ignore[attr-defined]
        torch_stub.no_grad = lambda: (lambda fn: fn)  # type: ignore[attr-defined]
        torch_stub.inference_mode = lambda: (lambda fn: fn)  # type: ignore[attr-defined]
        torch_stub.Tensor = object  # type: ignore[attr-defined]
        torch_stub.dtype = object  # type: ignore[attr-defined]
        torch_stub.float16 = "float16"  # type: ignore[attr-defined]
        torch_stub.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
        torch_stub.float32 = "float32"  # type: ignore[attr-defined]
        torch_stub.uint8 = "uint8"  # type: ignore[attr-defined]
        torch_stub.device = lambda d="cpu": d  # type: ignore[attr-defined]

        class _AnyAttrModule(types.ModuleType):
            def __getattr__(self, _name: str) -> Any:
                return object

        nn_stub = _AnyAttrModule("torch.nn")
        nn_stub.Module = type("Module", (), {})  # type: ignore[attr-defined]
        f_stub = _AnyAttrModule("torch.nn.functional")
        nn_stub.functional = f_stub  # type: ignore[attr-defined]
        torch_stub.nn = nn_stub  # type: ignore[attr-defined]
        sys.modules["torch"] = torch_stub
        sys.modules["torch.nn"] = nn_stub
        sys.modules["torch.nn.functional"] = f_stub

    if "safetensors" not in sys.modules and importlib.util.find_spec("safetensors") is None:
        st_mod = types.ModuleType("safetensors")
        st_torch = types.ModuleType("safetensors.torch")
        st_torch.load_file = lambda *_a, **_kw: {}  # type: ignore[attr-defined]
        st_torch.save_file = lambda *_a, **_kw: None  # type: ignore[attr-defined]
        st_mod.torch = st_torch  # type: ignore[attr-defined]
        sys.modules["safetensors"] = st_mod
        sys.modules["safetensors.torch"] = st_torch

    if "sentencepiece" not in sys.modules and importlib.util.find_spec("sentencepiece") is None:
        spm_mod = types.ModuleType("sentencepiece")
        spm_mod.SentencePieceProcessor = MagicMock  # type: ignore[attr-defined]
        sys.modules["sentencepiece"] = spm_mod

    if "transformers" not in sys.modules and importlib.util.find_spec("transformers") is None:
        tf_mod = types.ModuleType("transformers")
        tf_mod.__getattr__ = lambda _name: object  # type: ignore[method-assign]
        sys.modules["transformers"] = tf_mod


_install_missing_ml_stubs()

import engine
import logging_utils
import torch
from engine import DiffusionEngine


class _FakePipeline:
    """Minimal Diffusers-like pipeline stub for testing DiffusionEngine.load_model."""

    def __init__(self) -> None:
        self.unet = None
        self.vae = None
        self.scheduler = None
        self.safety_checker = object()
        self.config: dict[str, object] = {"requires_safety_checker": True}
        self.components: dict[str, object] = {}
        self.enable_attention_slicing = MagicMock()
        self.enable_vae_slicing = MagicMock()
        self.enable_vae_tiling = MagicMock()
        self.set_progress_bar_config = MagicMock()

    def register_to_config(self, **kwargs: object) -> None:
        self.config.update(kwargs)

    def to(self, *args: object, **kwargs: object) -> _FakePipeline:
        return self

    def __call__(self, prompt: str = "", width: int = 512, height: int = 512) -> None:
        return None


def _make_engine(monkeypatch: pytest.MonkeyPatch) -> DiffusionEngine:
    monkeypatch.setattr(engine, "_detect_device", lambda: ("cpu", torch.float32, False, "Mock CPU"))
    return DiffusionEngine()


class TestOfflineEnvConfig:
    def test_configure_logging_env_sets_hf_hub_offline_without_transformers_offline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

        assert "TRANSFORMERS_OFFLINE" not in logging_utils._QUIET_LOG_ENV
        assert logging_utils._QUIET_LOG_ENV["HF_HUB_OFFLINE"] == "1"

        logging_utils.configure_logging_env()

        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        assert "TRANSFORMERS_OFFLINE" not in os.environ

    def test_configure_logging_env_preserves_external_transformers_offline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "custom")

        logging_utils.configure_logging_env()

        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        assert os.environ.get("TRANSFORMERS_OFFLINE") == "custom"

    def test_launcher_script_exports_hf_hub_offline_only(self) -> None:
        launcher = (REPO_ROOT / "magic-mirror.sh").read_text(encoding="utf-8")
        assert "export HF_HUB_OFFLINE=1" in launcher
        assert "TRANSFORMERS_OFFLINE" not in launcher


class TestLoadModelOfflineEnv:
    def test_allow_online_toggles_and_restores_only_hf_hub_offline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

        observed: list[tuple[str | None, str | None, bool]] = []

        def fake_from_pretrained(*args: Any, **kwargs: Any) -> _FakePipeline:
            observed.append(
                (
                    os.environ.get("HF_HUB_OFFLINE"),
                    os.environ.get("TRANSFORMERS_OFFLINE"),
                    bool(kwargs.get("local_files_only")),
                )
            )
            return _FakePipeline()

        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=fake_from_pretrained))
        eng = _make_engine(monkeypatch)

        eng.load_model("org/fake-model", allow_online=True)

        assert observed == [("0", None, False)]
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        assert "TRANSFORMERS_OFFLINE" not in os.environ

    def test_allow_online_removes_unset_hf_hub_offline_and_ignores_external_transformers_offline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

        observed: list[tuple[str | None, str | None]] = []

        def fake_from_pretrained(*args: Any, **kwargs: Any) -> _FakePipeline:
            observed.append(
                (
                    os.environ.get("HF_HUB_OFFLINE"),
                    os.environ.get("TRANSFORMERS_OFFLINE"),
                )
            )
            return _FakePipeline()

        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=fake_from_pretrained))
        eng = _make_engine(monkeypatch)

        eng.load_model("org/fake-model", allow_online=True)

        assert observed == [("0", "1")]
        assert "HF_HUB_OFFLINE" not in os.environ
        assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"

    @pytest.mark.parametrize("initial_hf", ["1", None])
    def test_allow_online_restores_hf_hub_offline_on_exception(
        self, monkeypatch: pytest.MonkeyPatch, initial_hf: str | None
    ) -> None:
        if initial_hf is None:
            monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        else:
            monkeypatch.setenv("HF_HUB_OFFLINE", initial_hf)
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

        def failing_from_pretrained(*args: Any, **kwargs: Any) -> _FakePipeline:
            assert os.environ.get("HF_HUB_OFFLINE") == "0"
            assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
            raise RuntimeError("network failure")

        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=failing_from_pretrained))
        eng = _make_engine(monkeypatch)

        with pytest.raises(RuntimeError, match="network failure"):
            eng.load_model("org/fake-model", allow_online=True)

        assert os.environ.get("HF_HUB_OFFLINE") == initial_hf
        assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"

    def test_offline_load_does_not_toggle_env_vars(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

        observed: list[tuple[str | None, str | None, bool]] = []

        def fake_from_pretrained(*args: Any, **kwargs: Any) -> _FakePipeline:
            observed.append(
                (
                    os.environ.get("HF_HUB_OFFLINE"),
                    os.environ.get("TRANSFORMERS_OFFLINE"),
                    bool(kwargs.get("local_files_only")),
                )
            )
            return _FakePipeline()

        monkeypatch.setattr(engine, "DiffusionPipeline", SimpleNamespace(from_pretrained=fake_from_pretrained))
        eng = _make_engine(monkeypatch)

        eng.load_model(str(tmp_path), allow_online=False)

        assert observed == [("1", None, True)]
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        assert "TRANSFORMERS_OFFLINE" not in os.environ
