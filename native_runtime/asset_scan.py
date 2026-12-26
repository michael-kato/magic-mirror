"""Canonical local asset file scanner and matcher (pure Python stdlib, zero torch/numpy)."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

DEFAULT_ASSET_EXTENSIONS: tuple[str, ...] = (".safetensors", ".pt", ".ckpt", ".bin", ".gguf")


def scan_asset_files(
    dirs: Sequence[Path],
    extensions: tuple[str, ...] = DEFAULT_ASSET_EXTENSIONS,
) -> list[Path]:
    """Scan directories in order, returning sorted regular files whose suffix matches `extensions`."""
    ext_set = {e.lower() for e in extensions}
    files: list[Path] = []
    for d in dirs:
        if d.is_dir():
            for f in sorted(d.iterdir()):
                if f.is_file() and f.suffix.lower() in ext_set:
                    files.append(f)
    return files


def find_matching_asset(
    dirs: Sequence[Path],
    *,
    preferred_substrings: Sequence[str] = (),
    scanned_files: Sequence[Path] | None = None,
    extensions: tuple[str, ...] | None = None,
    required_substrings: Sequence[str] = (),
    excluded_substrings: Sequence[str] = (),
    fallback_first: bool = False,
) -> str | None:
    """Find the best matching local asset file across `dirs` (or pre-scanned `scanned_files`)."""
    if scanned_files is not None:
        if extensions is not None:
            ext_set = {e.lower() for e in extensions}
            files = [f for f in scanned_files if f.suffix.lower() in ext_set]
        else:
            files = list(scanned_files)
    else:
        scan_exts = extensions if extensions is not None else DEFAULT_ASSET_EXTENSIONS
        files = scan_asset_files(dirs, scan_exts)

    req_l = tuple(s.lower() for s in required_substrings)
    exc_l = tuple(s.lower() for s in excluded_substrings)
    if req_l or exc_l:
        filtered: list[Path] = []
        for f in files:
            nl = f.name.lower()
            if req_l and not all(r in nl for r in req_l):
                continue
            if exc_l and any(e in nl for e in exc_l):
                continue
            filtered.append(f)
        files = filtered

    for sub in preferred_substrings:
        sub_l = sub.lower()
        for f in files:
            if sub_l in f.name.lower():
                return str(f)

    if fallback_first and files:
        return str(files[0])
    return None
