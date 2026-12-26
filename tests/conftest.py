"""Shared pytest configuration and headless Qt fixtures for Magic Mirror tests."""
from __future__ import annotations

import os
from typing import Any

import pytest

# Ensure Qt initializes headlessly before any test module imports PySide6.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def qapp() -> Any:
    """Provide a shared session-scoped QApplication without eager PySide6 imports."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app
