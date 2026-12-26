"""Shared pytest configuration and headless Qt fixtures for Magic Mirror tests."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest

# Ensure Qt initializes headlessly before any test module imports PySide6.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _reset_shared_settings_if_loaded() -> None:
    mod = sys.modules.get("tabs.settings_store")
    if mod is not None:
        setter = getattr(mod, "set_shared_settings_store", None)
        if callable(setter):
            setter(None)


@pytest.fixture(autouse=True)
def _isolate_settings_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """Isolate AppSettingsStore per test without eagerly importing tabs or PySide6."""
    monkeypatch.setenv("MAGIC_MIRROR_CONFIG_DIR", str(tmp_path / "mm_config"))
    _reset_shared_settings_if_loaded()
    try:
        yield
    finally:
        _reset_shared_settings_if_loaded()


@pytest.fixture(scope="session")
def qapp() -> Any:
    """Provide a shared session-scoped QApplication without eager PySide6 imports."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app
