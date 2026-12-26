"""Pure-Python typed model metadata schema shared across presets and local discovery.

This module intentionally avoids importing ``torch``, ``diffusers``, or PySide6/PyQt
so lightweight modules (``hosted_backend``, ``model_hub``, ``tabs.common``) can import
``ModelSpec`` with zero startup overhead.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

Modality = Literal["image", "video"]
InputKind = Literal["text", "video", "class_labels"]

VALID_MODALITIES: tuple[Modality, ...] = ("image", "video")
VALID_INPUT_KINDS: tuple[InputKind, ...] = ("text", "video", "class_labels")

_CORE_FIELD_NAMES: frozenset[str] = frozenset(
    {
        "id",
        "name",
        "family",
        "modality",
        "input_kind",
        "default_steps",
        "default_cfg",
        "default_size",
        "default_scheduler",
        "default_width",
        "default_height",
        "default_frames",
        "default_fps",
        "arch",
        "description",
        "notes",
        "extra",
    }
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class ModelSpec:
    """Validated, immutable specification for a catalog, hosted, or local model."""

    id: str
    name: str
    family: str
    modality: Modality
    input_kind: InputKind
    default_steps: int
    default_cfg: float
    default_size: int
    default_scheduler: str = "default"
    default_width: int | None = None
    default_height: int | None = None
    default_frames: int | None = None
    default_fps: int | None = None
    arch: str | None = None
    description: str | None = None
    notes: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for attr in ("id", "name", "family"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"ModelSpec.{attr} must be a non-empty string, got {val!r}")

        if self.modality not in VALID_MODALITIES:
            raise ValueError(
                f"ModelSpec.modality must be one of {VALID_MODALITIES}, got {self.modality!r} (id={self.id!r})"
            )

        if self.input_kind not in VALID_INPUT_KINDS:
            raise ValueError(
                f"ModelSpec.input_kind must be one of {VALID_INPUT_KINDS}, got {self.input_kind!r} (id={self.id!r})"
            )

        if self.modality == "image":
            if self.input_kind == "video":
                raise ValueError(
                    f"Image ModelSpec cannot use input_kind='video' (id={self.id!r})"
                )
            if self.default_frames is not None:
                if not _is_strict_int(self.default_frames) or self.default_frames > 1 or self.default_frames < 1:
                    raise ValueError(
                        f"Image ModelSpec default_frames must be None or 1, got {self.default_frames!r} (id={self.id!r})"
                    )
        else:  # self.modality == "video"
            if self.default_frames is None or not _is_strict_int(self.default_frames) or self.default_frames < 2:
                raise ValueError(
                    f"Video ModelSpec must set default_frames >= 2, got {self.default_frames!r} (id={self.id!r})"
                )

        if not isinstance(self.extra, Mapping):
            raise TypeError(f"ModelSpec.extra must be a mapping, got {type(self.extra).__name__}")
        collisions = _CORE_FIELD_NAMES.intersection(self.extra.keys())
        if collisions:
            raise ValueError(
                f"ModelSpec.extra cannot override core fields: {sorted(collisions)} (id={self.id!r})"
            )
        object.__setattr__(self, "extra", MappingProxyType(dict(self.extra)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict compatible with legacy UI and backend callers."""
        out: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "family": self.family,
            "modality": self.modality,
            "input_kind": self.input_kind,
            "default_steps": self.default_steps,
            "default_cfg": self.default_cfg,
            "default_size": self.default_size,
            "default_scheduler": self.default_scheduler,
        }
        for key in (
            "arch",
            "default_width",
            "default_height",
            "default_frames",
            "default_fps",
            "description",
            "notes",
        ):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        if self.extra:
            out.update(self.extra)
        return out


__all__ = [
    "InputKind",
    "Modality",
    "ModelSpec",
    "VALID_INPUT_KINDS",
    "VALID_MODALITIES",
]
