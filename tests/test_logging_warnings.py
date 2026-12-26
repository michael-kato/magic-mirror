"""Unit and subprocess tests for entrypoint logging setup and scoped warning filters."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import tomllib
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import logging_utils


@pytest.fixture
def restore_logging_and_warnings() -> Iterator[None]:
    """Snapshot and restore global warnings, logging, excepthook, and bytecode state."""
    saved_filters = list(warnings.filters)
    saved_excepthook = sys.excepthook
    saved_dont_write = sys.dont_write_bytecode
    saved_disable = logging.root.manager.disable
    root = logging.getLogger()
    saved_root_level = root.level
    saved_root_handlers = list(root.handlers)
    try:
        yield
    finally:
        warnings.filters = saved_filters  # type: ignore[assignment]
        sys.excepthook = saved_excepthook
        sys.dont_write_bytecode = saved_dont_write
        logging.disable(saved_disable)
        root.setLevel(saved_root_level)
        root.handlers[:] = saved_root_handlers


def test_importing_engine_and_magic_mirror_does_not_install_global_ignore_filter() -> None:
    """Importing library modules in a fresh process must not install a blanket ignore filter."""
    code = """
import sys
import warnings

import engine
import magic_mirror

catch_all = ("ignore", None, Warning, None, 0)
assert catch_all not in warnings.filters, f"Unexpected catch-all ignore filter: {warnings.filters!r}"
assert sys.excepthook is sys.__excepthook__, "Import mutated sys.excepthook"

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("default")
    warnings.warn("dep notice", DeprecationWarning)
    warnings.warn("future notice", FutureWarning)

categories = [w.category for w in caught]
assert DeprecationWarning in categories
assert FutureWarning in categories
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env.pop("PYTHONWARNINGS", None)

    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_configure_logging_preserves_deprecations_and_scopes_third_party_user_warnings(
    monkeypatch: pytest.MonkeyPatch,
    restore_logging_and_warnings: None,
) -> None:
    """configure_logging() must not silence Deprecation/Future/Runtime warnings globally."""
    monkeypatch.delenv("PYTHONWARNINGS", raising=False)
    monkeypatch.setattr(sys, "warnoptions", [])

    with warnings.catch_warnings(record=True) as caught:
        warnings.resetwarnings()
        warnings.simplefilter("default")
        logging_utils.configure_logging()

        assert ("ignore", None, Warning, None, 0) not in warnings.filters

        warnings.warn_explicit(
            "dep from diffusers",
            DeprecationWarning,
            filename="diffusers/pipeline.py",
            lineno=10,
            module="diffusers.pipelines",
        )
        warnings.warn_explicit(
            "future from torch",
            FutureWarning,
            filename="torch/nn.py",
            lineno=20,
            module="torch.nn",
        )
        warnings.warn_explicit(
            "runtime from transformers",
            RuntimeWarning,
            filename="transformers/modeling.py",
            lineno=30,
            module="transformers.modeling_utils",
        )
        warnings.warn_explicit(
            "first-party user warning",
            UserWarning,
            filename="engine.py",
            lineno=40,
            module="engine",
        )
        warnings.warn_explicit(
            "noisy diffusers user warning",
            UserWarning,
            filename="diffusers/pipeline.py",
            lineno=50,
            module="diffusers.pipelines",
        )

    messages = [(w.category, str(w.message)) for w in caught]
    assert (DeprecationWarning, "dep from diffusers") in messages
    assert (FutureWarning, "future from torch") in messages
    assert (RuntimeWarning, "runtime from transformers") in messages
    assert (UserWarning, "first-party user warning") in messages
    assert (UserWarning, "noisy diffusers user warning") not in messages


def test_configure_logging_respects_pythonwarnings_env(
    monkeypatch: pytest.MonkeyPatch,
    restore_logging_and_warnings: None,
) -> None:
    """Explicit PYTHONWARNINGS prevents configure_logging() from adding default ignore filters."""
    monkeypatch.setenv("PYTHONWARNINGS", "default")
    monkeypatch.setattr(sys, "warnoptions", [])

    warnings.resetwarnings()
    warnings.simplefilter("default")
    before = list(warnings.filters)

    logging_utils.configure_logging()

    assert warnings.filters == before


def test_configure_logging_respects_pythonwarnings_in_fresh_subprocess() -> None:
    """PYTHONWARNINGS=always keeps even targeted third-party UserWarnings visible after configure_logging()."""
    code = """
import warnings
import logging_utils

logging_utils.configure_logging()
assert ("ignore", None, Warning, None, 0) not in warnings.filters

warnings.warn_explicit(
    "visible diffusers user warning",
    UserWarning,
    filename="diffusers/pipeline.py",
    lineno=1,
    module="diffusers.pipelines",
)
warnings.warn_explicit(
    "visible deprecation warning",
    DeprecationWarning,
    filename="torch/nn.py",
    lineno=2,
    module="torch.nn",
)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONWARNINGS"] = "always"

    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nstderr:\n{proc.stderr}"
    assert "visible diffusers user warning" in proc.stderr
    assert "visible deprecation warning" in proc.stderr


def test_ext_backend_ensure_external_imported_silences_loggers_without_overriding_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restore_logging_and_warnings: None,
) -> None:
    """_ensure_external_imported() must quiet external loggers without altering active warning filters."""
    import ext_backend

    pkg_name = f"_mm_fake_ext_{os.getpid()}"
    pkg_dir = tmp_path / pkg_name
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "model_management.py").write_text("EXTRA_RESERVED_VRAM = 0\n", encoding="utf-8")
    (pkg_dir / "sample.py").write_text("", encoding="utf-8")
    (pkg_dir / "samplers.py").write_text("", encoding="utf-8")
    (pkg_dir / "utils.py").write_text("", encoding="utf-8")
    (pkg_dir / "sd.py").write_text(
        "import logging\n"
        f"ext_logger = logging.getLogger({f'{pkg_name}.sd'!r})\n"
        "ext_logger.setLevel(logging.INFO)\n"
        "ext_logger.propagate = True\n"
        "ext_logger.addHandler(logging.StreamHandler())\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(ext_backend, "EXT_BACKEND_ROOT", tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))

    warnings.resetwarnings()
    warnings.filterwarnings("always", category=DeprecationWarning)
    warnings.filterwarnings("default", category=FutureWarning)
    before_filters = list(warnings.filters)

    try:
        sd, _sample, _samplers, _mm, _utils, root = ext_backend._ensure_external_imported()
        assert root == tmp_path
        assert warnings.filters == before_filters

        ext_logger: Any = sd.ext_logger
        assert ext_logger.level > logging.CRITICAL
        assert ext_logger.propagate is False
        assert len(ext_logger.handlers) == 1
        assert isinstance(ext_logger.handlers[0], logging.NullHandler)
    finally:
        for mod_key in [k for k in list(sys.modules) if k == pkg_name or k.startswith(f"{pkg_name}.")]:
            sys.modules.pop(mod_key, None)


def test_pyproject_configures_default_pytest_warning_visibility() -> None:
    """pyproject.toml should configure pytest filterwarnings to surface warnings by default."""
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pytest_cfg = data.get("tool", {}).get("pytest", {}).get("ini_options", {})
    filterwarnings = pytest_cfg.get("filterwarnings", [])
    assert "default" in filterwarnings
