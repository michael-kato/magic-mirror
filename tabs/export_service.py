"""Shared export service: sanitized timestamped filenames, QSettings folder memory, and PIL PngInfo metadata."""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL.PngImagePlugin import PngInfo
from PySide6.QtCore import QSettings

from stream_contracts import _UNSET

from .settings_store import get_shared_settings_store

CATEGORY_IMAGES = "images"
CATEGORY_COMICS = "comics"
CATEGORY_VIDEOS = "videos"
CATEGORY_LORAS = "loras"
CATEGORY_REPORTS = "reports"

_SETTINGS_ORG = "MagicMirror"
_SETTINGS_APP = "MagicMirror"
_SETTINGS_KEY_PREFIX = "export/last_dir/"
_UNSAFE_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


def _default_get_settings(settings: QSettings | None = None) -> QSettings:
    if settings is not None:
        return settings
    return QSettings(_SETTINGS_ORG, _SETTINGS_APP)


_get_settings = _default_get_settings


def _use_settings_store(settings: QSettings | None) -> bool:
    return settings is None and _get_settings is _default_get_settings


def sanitize_slug(text: str, *, max_len: int = 40, fallback: str = "magic_mirror") -> str:
    """Sanitize a prompt, model name, or label into a safe ASCII filename slug."""
    raw = str(text or "").strip()
    if raw:
        normalized = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
        cleaned = _UNSAFE_CHARS_RE.sub("_", normalized.lower())
        cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_-")
        if max_len > 0 and len(cleaned) > max_len:
            cleaned = cleaned[:max_len].rstrip("_-")
        if cleaned:
            return cleaned
    fb = _UNSAFE_CHARS_RE.sub("_", str(fallback or "magic_mirror").lower())
    fb = _MULTI_UNDERSCORE_RE.sub("_", fb).strip("_-")
    if max_len > 0 and len(fb) > max_len:
        fb = fb[:max_len].rstrip("_-")
    return fb or "magic_mirror"


def get_export_dir(category: str, *, settings: QSettings | None = None) -> Path:
    """Return the remembered export directory for *category*, falling back to home or cwd."""
    if _use_settings_store(settings):
        saved = get_shared_settings_store().get_export_dir(category)
    else:
        qs = _get_settings(settings)
        saved = qs.value(f"{_SETTINGS_KEY_PREFIX}{category}", "", type=str)
    if saved:
        candidate = Path(saved)
        if candidate.is_dir():
            return candidate
    home = Path.home()
    if home.is_dir():
        return home
    return Path.cwd()


def set_export_dir(category: str, path_or_dir: str | Path, *, settings: QSettings | None = None) -> Path | None:
    """Persist the export directory for *category* from a file or directory path."""
    if not path_or_dir:
        return None
    p = Path(path_or_dir)
    target = p if p.is_dir() else p.parent
    if not target.is_dir():
        return None
    if _use_settings_store(settings):
        get_shared_settings_store().set_export_dir(category, target)
    else:
        qs = _get_settings(settings)
        qs.setValue(f"{_SETTINGS_KEY_PREFIX}{category}", str(target))
        qs.sync()
    return target


@dataclass(frozen=True)
class ExportNameSpec:
    """Immutable specification for building a sanitized, timestamped export filename."""

    slug_source: str
    ext: str
    seed: int | None = None
    prefix: str | None = None
    suffix: str | None = None
    timestamp: datetime | None = None
    fallback: str = "magic_mirror"
    max_slug_len: int = 40


def _resolve_export_name_spec(
    fn_name: str,
    slug_source: str | ExportNameSpec,
    ext: Any,
    *,
    spec: ExportNameSpec | None,
    request: ExportNameSpec | None,
    seed: Any,
    prefix: Any,
    suffix: Any,
    timestamp: Any,
    fallback: Any,
    max_slug_len: Any,
) -> ExportNameSpec:
    legacy_tail: dict[str, Any] = {
        "ext": ext,
        "seed": seed,
        "prefix": prefix,
        "suffix": suffix,
        "timestamp": timestamp,
        "fallback": fallback,
        "max_slug_len": max_slug_len,
    }
    if spec is not None and request is not None:
        raise TypeError(f"{fn_name}() received ExportNameSpec via both 'spec' and 'request'")

    kw_name = "request" if request is not None else ("spec" if spec is not None else None)
    kw_obj = request if request is not None else spec

    if isinstance(slug_source, ExportNameSpec):
        if kw_obj is not None:
            raise TypeError(
                f"{fn_name}() received ExportNameSpec both positionally and via '{kw_name}'"
            )
        provided = [k for k, v in legacy_tail.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both ExportNameSpec and legacy export argument(s): {', '.join(provided)}"
            )
        return slug_source

    if kw_obj is not None:
        if not isinstance(kw_obj, ExportNameSpec):
            raise TypeError(
                f"{kw_name} must be an ExportNameSpec instance, got {type(kw_obj).__name__}"
            )
        all_legacy = {"slug_source": slug_source, **legacy_tail}
        provided = [k for k, v in all_legacy.items() if v is not _UNSET]
        if provided:
            raise TypeError(
                f"Cannot specify both '{kw_name}' and legacy export argument(s): {', '.join(provided)}"
            )
        return kw_obj

    missing = [k for k, v in (("slug_source", slug_source), ("ext", ext)) if v is _UNSET]
    if missing:
        raise TypeError(f"{fn_name}() missing required argument(s): {', '.join(missing)}")

    return ExportNameSpec(
        slug_source=slug_source,
        ext=ext,
        seed=(None if seed is _UNSET else seed),
        prefix=(None if prefix is _UNSET else prefix),
        suffix=(None if suffix is _UNSET else suffix),
        timestamp=(None if timestamp is _UNSET else timestamp),
        fallback=("magic_mirror" if fallback is _UNSET else fallback),
        max_slug_len=(40 if max_slug_len is _UNSET else max_slug_len),
    )


def build_export_filename(
    slug_source: str | ExportNameSpec = _UNSET,
    ext: str = _UNSET,
    *,
    spec: ExportNameSpec | None = None,
    request: ExportNameSpec | None = None,
    seed: int | None = _UNSET,
    prefix: str | None = _UNSET,
    suffix: str | None = _UNSET,
    timestamp: datetime | None = _UNSET,
    fallback: str = _UNSET,
    max_slug_len: int = _UNSET,
) -> str:
    """Build a collision-resistant filename with sanitized slug, optional seed, and YYYYMMDD_HHMMSS timestamp."""
    resolved = _resolve_export_name_spec(
        "build_export_filename",
        slug_source,
        ext,
        spec=spec,
        request=request,
        seed=seed,
        prefix=prefix,
        suffix=suffix,
        timestamp=timestamp,
        fallback=fallback,
        max_slug_len=max_slug_len,
    )
    parts: list[str] = []
    if resolved.prefix:
        parts.append(sanitize_slug(resolved.prefix, max_len=24, fallback="export"))
    parts.append(
        sanitize_slug(
            resolved.slug_source,
            max_len=resolved.max_slug_len,
            fallback=resolved.fallback,
        )
    )
    if resolved.suffix:
        parts.append(sanitize_slug(resolved.suffix, max_len=24, fallback="item"))
    if resolved.seed is not None and int(resolved.seed) >= 0:
        parts.append(f"seed{int(resolved.seed)}")
    ts = (resolved.timestamp or datetime.now()).strftime("%Y%m%d_%H%M%S")
    parts.append(ts)
    clean_ext = str(resolved.ext or "png").lstrip(".").lower()
    return f"{'_'.join(parts)}.{clean_ext}"


def build_export_path(
    category: str,
    slug_source: str | ExportNameSpec = _UNSET,
    ext: str = _UNSET,
    *,
    spec: ExportNameSpec | None = None,
    request: ExportNameSpec | None = None,
    seed: int | None = _UNSET,
    prefix: str | None = _UNSET,
    suffix: str | None = _UNSET,
    timestamp: datetime | None = _UNSET,
    fallback: str = _UNSET,
    max_slug_len: int = _UNSET,
    settings: QSettings | None = None,
) -> str:
    """Return a full default export path inside the remembered directory for *category*."""
    resolved = _resolve_export_name_spec(
        "build_export_path",
        slug_source,
        ext,
        spec=spec,
        request=request,
        seed=seed,
        prefix=prefix,
        suffix=suffix,
        timestamp=timestamp,
        fallback=fallback,
        max_slug_len=max_slug_len,
    )
    folder = get_export_dir(category, settings=settings)
    filename = build_export_filename(resolved)
    return str(folder / filename)


def format_parameters_text(metadata: dict[str, Any]) -> str:
    """Format generation metadata into a human-readable PNG ``parameters`` text block."""
    lines: list[str] = []
    prompt = str(metadata.get("prompt") or "").strip()
    if prompt:
        lines.append(prompt)

    neg = str(metadata.get("negative_prompt") or "").strip()
    if neg:
        lines.append(f"Negative prompt: {neg}")

    char_prompt = str(metadata.get("character_prompt") or "").strip()
    if char_prompt:
        lines.append(f"Character prompt: {char_prompt}")

    panel_prompt = str(metadata.get("panel_prompt") or "").strip()
    if panel_prompt:
        lines.append(f"Panel prompt: {panel_prompt}")

    kv: list[str] = []
    if metadata.get("steps") is not None:
        kv.append(f"Steps: {metadata['steps']}")
    if metadata.get("guidance_scale") is not None:
        kv.append(f"CFG scale: {metadata['guidance_scale']}")
    if metadata.get("scheduler"):
        kv.append(f"Sampler: {metadata['scheduler']}")
    if metadata.get("seed") is not None:
        kv.append(f"Seed: {metadata['seed']}")
    if metadata.get("width") is not None and metadata.get("height") is not None:
        kv.append(f"Size: {metadata['width']}x{metadata['height']}")
    if metadata.get("model_id"):
        kv.append(f"Model: {metadata['model_id']}")
    if metadata.get("panel_layout"):
        kv.append(f"Panel layout: {metadata['panel_layout']}")
    if kv:
        lines.append(", ".join(kv))

    return "\n".join(lines)


def build_png_info(metadata: dict[str, Any] | None) -> PngInfo | None:
    """Create a PIL ``PngInfo`` payload containing ``parameters`` and ``magic_mirror_metadata``."""
    if not metadata:
        return None
    clean: dict[str, Any] = {k: v for k, v in metadata.items() if v is not None}
    if not clean:
        return None
    info = PngInfo()
    params_txt = format_parameters_text(clean)
    if params_txt:
        info.add_text("parameters", params_txt)
    info.add_text(
        "magic_mirror_metadata",
        json.dumps(clean, ensure_ascii=False, sort_keys=True, default=str),
    )
    return info
