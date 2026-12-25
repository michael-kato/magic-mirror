from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_stub_class(name: str) -> type:
    return type(name, (), {"__init__": lambda self, *args, **kwargs: None})


def _make_qt_module(mod_name: str) -> types.ModuleType:
    mod = types.ModuleType(mod_name)
    cache: dict[str, Any] = {}

    def __getattr__(attr: str) -> Any:
        if attr in cache:
            return cache[attr]
        if attr == "Signal":
            val: Any = lambda *args, **kwargs: MagicMock()
        elif attr == "Slot":
            val = lambda *args, **kwargs: (lambda fn: fn)
        elif attr == "Qt":
            val = MagicMock()
        else:
            val = _make_stub_class(attr)
        cache[attr] = val
        return val

    mod.__getattr__ = __getattr__  # type: ignore[method-assign]
    return mod


def _make_torch_stub() -> types.ModuleType:
    torch_mod = types.ModuleType("torch")

    class _Device:
        def __init__(self, dev_type: str = "cpu") -> None:
            self.type = dev_type

    torch_mod.device = _Device  # type: ignore[attr-defined]
    torch_mod.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    torch_mod.float32 = "float32"  # type: ignore[attr-defined]
    torch_mod.uint8 = "uint8"  # type: ignore[attr-defined]
    torch_mod.Tensor = object  # type: ignore[attr-defined]
    torch_mod.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        empty_cache=lambda: None,
    )
    torch_mod.nn = types.SimpleNamespace(Module=_make_stub_class("Module"))  # type: ignore[attr-defined]
    torch_mod.inference_mode = lambda *args, **kwargs: (lambda fn: fn)  # type: ignore[attr-defined]
    torch_mod.no_grad = lambda *args, **kwargs: (lambda fn: fn)  # type: ignore[attr-defined]
    return torch_mod


def _make_missing_dep_stubs() -> dict[str, types.ModuleType]:
    stubs: dict[str, types.ModuleType] = {}

    if importlib.util.find_spec("numpy") is None:
        np_mod = types.ModuleType("numpy")
        np_mod.ndarray = object  # type: ignore[attr-defined]
        np_mod.uint8 = int  # type: ignore[attr-defined]
        np_mod.float32 = float  # type: ignore[attr-defined]
        np_mod.array = lambda *args, **kwargs: MagicMock()  # type: ignore[attr-defined]
        np_mod.zeros = lambda *args, **kwargs: MagicMock()  # type: ignore[attr-defined]
        np_mod.linspace = lambda *args, **kwargs: MagicMock()  # type: ignore[attr-defined]
        np_mod.interp = lambda *args, **kwargs: MagicMock()  # type: ignore[attr-defined]
        np_mod.clip = lambda *args, **kwargs: MagicMock()  # type: ignore[attr-defined]
        np_mod.__getattr__ = lambda attr: MagicMock()  # type: ignore[method-assign]
        stubs["numpy"] = np_mod

    if importlib.util.find_spec("PIL") is None:
        pil_mod = types.ModuleType("PIL")
        pil_image = types.ModuleType("PIL.Image")
        pil_image.Image = _make_stub_class("Image")  # type: ignore[attr-defined]
        pil_image.__getattr__ = lambda attr: MagicMock()  # type: ignore[method-assign]
        pil_draw = types.ModuleType("PIL.ImageDraw")
        pil_draw.__getattr__ = lambda attr: MagicMock()  # type: ignore[method-assign]
        pil_mod.Image = pil_image  # type: ignore[attr-defined]
        pil_mod.ImageDraw = pil_draw  # type: ignore[attr-defined]
        stubs["PIL"] = pil_mod
        stubs["PIL.Image"] = pil_image
        stubs["PIL.ImageDraw"] = pil_draw

    if importlib.util.find_spec("safetensors") is None:
        st_mod = types.ModuleType("safetensors")
        st_torch = types.ModuleType("safetensors.torch")
        st_torch.load_file = MagicMock()  # type: ignore[attr-defined]
        st_torch.save_file = MagicMock()  # type: ignore[attr-defined]
        st_mod.torch = st_torch  # type: ignore[attr-defined]
        stubs["safetensors"] = st_mod
        stubs["safetensors.torch"] = st_torch

    if importlib.util.find_spec("torch") is None:
        stubs["torch"] = _make_torch_stub()
        for submod in (
            "native_runtime.cosmos_dit",
            "native_runtime.qwen3",
            "native_runtime.sampler",
            "native_runtime.taew21",
            "native_runtime.umt5",
            "native_runtime.wan22_dit",
            "native_runtime.wan22_vae",
            "native_runtime.wan_vae",
        ):
            mod = types.ModuleType(submod)
            mod_cache: dict[str, Any] = {}

            def _submod_getattr(attr: str, _cache: dict[str, Any] = mod_cache) -> Any:
                if attr not in _cache:
                    _cache[attr] = _make_stub_class(attr) if attr[:1].isupper() else MagicMock()
                return _cache[attr]

            mod.__getattr__ = _submod_getattr  # type: ignore[method-assign]
            stubs[submod] = mod

    if importlib.util.find_spec("PySide6") is None:
        pyside = types.ModuleType("PySide6")
        qt_core = _make_qt_module("PySide6.QtCore")
        qt_gui = _make_qt_module("PySide6.QtGui")
        qt_widgets = _make_qt_module("PySide6.QtWidgets")
        pyside.QtCore = qt_core  # type: ignore[attr-defined]
        pyside.QtGui = qt_gui  # type: ignore[attr-defined]
        pyside.QtWidgets = qt_widgets  # type: ignore[attr-defined]
        stubs["PySide6"] = pyside
        stubs["PySide6.QtCore"] = qt_core
        stubs["PySide6.QtGui"] = qt_gui
        stubs["PySide6.QtWidgets"] = qt_widgets

    return stubs


def _import_native_backend() -> types.ModuleType:
    stubs = _make_missing_dep_stubs()
    if not stubs:
        return importlib.import_module("native_runtime.backend")
    with patch.dict(sys.modules, stubs):
        sys.modules.pop("native_runtime.backend", None)
        return importlib.import_module("native_runtime.backend")


def _import_viewer_module() -> types.ModuleType:
    stubs = _make_missing_dep_stubs()
    if importlib.util.find_spec("torch") is None:
        for mod_name in ("engine", "reverse_lens", "xray"):
            mod = types.ModuleType(mod_name)
            mod.__getattr__ = lambda attr: MagicMock()  # type: ignore[method-assign]
            stubs[mod_name] = mod
    if not stubs:
        return importlib.import_module("viewer")
    with patch.dict(sys.modules, stubs):
        sys.modules.pop("viewer", None)
        return importlib.import_module("viewer")


class TestViewerDiscoverLocalAssetsFallback(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.viewer_mod = _import_viewer_module()

    def _make_dummy_viewer(self, engine: Any) -> Any:
        dummy = types.SimpleNamespace(engine=engine)
        dummy._discover_local_assets = types.MethodType(
            self.viewer_mod.MainWindow._discover_local_assets, dummy
        )
        return dummy

    def test_uses_engine_list_local_assets_when_available(self) -> None:
        expected = {
            "models": [{"name": "cosmos-img"}],
            "text_encoders": ["qwen.safetensors"],
            "vaes": ["wan_vae.safetensors"],
            "native_runtime": True,
        }
        engine = MagicMock()
        engine.list_local_assets.return_value = expected
        dummy = self._make_dummy_viewer(engine)

        with patch.object(self.viewer_mod.local_backend, "discover_local_models") as mock_discover:
            result = dummy._discover_local_assets()

        self.assertEqual(result, expected)
        mock_discover.assert_not_called()

    def test_falls_back_to_local_backend_when_engine_lacks_method(self) -> None:
        fallback_assets = {
            "models": [{"name": "local-cosmos"}],
            "text_encoders": ["qwen_3_06b_base.safetensors"],
            "vaes": ["qwen_image_vae.safetensors"],
        }
        dummy = self._make_dummy_viewer(object())

        with patch.object(
            self.viewer_mod.local_backend,
            "discover_local_models",
            return_value=fallback_assets,
        ) as mock_discover:
            result = dummy._discover_local_assets()

        self.assertEqual(result, fallback_assets)
        mock_discover.assert_called_once_with()

    def test_falls_back_to_local_backend_when_engine_raises(self) -> None:
        fallback_assets = {
            "models": [],
            "text_encoders": ["qwen.safetensors"],
            "vaes": [],
        }
        engine = MagicMock()
        engine.list_local_assets.side_effect = RuntimeError("engine scan error")
        dummy = self._make_dummy_viewer(engine)

        with (
            patch.object(self.viewer_mod, "log_warning") as mock_warn,
            patch.object(
                self.viewer_mod.local_backend,
                "discover_local_models",
                return_value=fallback_assets,
            ) as mock_discover,
        ):
            result = dummy._discover_local_assets()

        self.assertEqual(result, fallback_assets)
        mock_discover.assert_called_once_with()
        mock_warn.assert_called_once_with("local asset scan failed")

    def test_returns_empty_asset_dict_when_both_discovery_paths_fail(self) -> None:
        engine = MagicMock()
        engine.list_local_assets.side_effect = RuntimeError("engine scan error")
        dummy = self._make_dummy_viewer(engine)

        with (
            patch.object(self.viewer_mod, "log_warning") as mock_warn,
            patch.object(
                self.viewer_mod.local_backend,
                "discover_local_models",
                side_effect=OSError("disk error"),
            ),
        ):
            result = dummy._discover_local_assets()

        self.assertEqual(
            result,
            {"models": [], "text_encoders": [], "vaes": []},
        )
        self.assertEqual(mock_warn.call_count, 2)


class TestNativeBackendCompileWarning(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.backend_mod = _import_native_backend()

    def test_compile_failure_logs_warning_and_continues_in_eager_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            model_file = tmp / "cosmos_predict2_2b_image.safetensors"
            te_file = tmp / "qwen_3_06b_base.safetensors"
            vae_file = tmp / "qwen_image_vae.safetensors"
            for f in (model_file, te_file, vae_file):
                f.write_bytes(b"stub")

            fake_dit = MagicMock()
            fake_dit.enable_compile.side_effect = RuntimeError("triton backend missing")
            fake_te = MagicMock()
            fake_vae = MagicMock()
            fake_meta = {
                "family": "cosmos_image",
                "default_text_encoder": str(te_file),
                "default_vae": str(vae_file),
                "default_size": 768,
            }

            with (
                patch.dict(os.environ, {"MAGIC_MIRROR_COMPILE": "1"}, clear=False),
                patch.object(self.backend_mod.torch.cuda, "is_available", return_value=True),
                patch.object(self.backend_mod, "classify_local_model", return_value=fake_meta),
                patch.object(self.backend_mod, "load_cosmos_image_dit", return_value=fake_dit),
                patch.object(self.backend_mod, "load_qwen3_encoder", return_value=fake_te),
                patch.object(self.backend_mod, "load_wan_vae", return_value=fake_vae),
                patch.object(self.backend_mod, "find_taew21_path", return_value=None),
                patch.object(self.backend_mod, "protect_host_from_oom", return_value=True),
                patch.object(self.backend_mod, "assert_memory_safe"),
                patch.object(self.backend_mod, "log_warning") as mock_warn,
            ):
                facade, caps = self.backend_mod.load_native_local_model(str(model_file))

            fake_dit.enable_compile.assert_called_once()
            mock_warn.assert_called_once_with(
                "torch.compile unavailable; continuing in eager mode"
            )
            self.assertIs(facade.dit, fake_dit)
            self.assertEqual(caps["backend"], "native_pytorch")
            self.assertEqual(caps["family"], "cosmos_image")


if __name__ == "__main__":
    unittest.main()
