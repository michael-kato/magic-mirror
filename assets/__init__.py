"""Static UI asset loader for Magic Mirror stylesheets and help markup."""
from __future__ import annotations

import functools
from pathlib import Path

_ASSETS_DIR = Path(__file__).resolve().parent


@functools.lru_cache(maxsize=None)
def load_text_asset(relative_path: str) -> str:
    """Read and cache a UTF-8 text asset relative to the ``assets/`` directory."""
    return (_ASSETS_DIR / relative_path).read_text(encoding="utf-8")


__all__ = ["load_text_asset"]
