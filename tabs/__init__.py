"""Modular workspace tabs package for Magic Mirror."""
from __future__ import annotations

from dataclasses import dataclass

from .comic_tab import ComicTab
from .common import (
    MAGIC_MIRROR_STYLE,
    BaseWorkspaceTab,
    ModelSetupCard,
    PictureTile,
    build_centered_setup_page,
    is_video_model_meta,
)
from .image_tab import ImageGenTab
from .labs_tab import LabsTab
from .model_viewer_tab import ModelViewerTab
from .sculpt_tab import SculptTab
from .video_tab import VideoGenTab


@dataclass
class TabSpec:
    tab_id: str
    title: str
    widget: BaseWorkspaceTab


__all__ = [
    "MAGIC_MIRROR_STYLE",
    "BaseWorkspaceTab",
    "ModelSetupCard",
    "PictureTile",
    "TabSpec",
    "ImageGenTab",
    "VideoGenTab",
    "ComicTab",
    "ModelViewerTab",
    "SculptTab",
    "LabsTab",
    "build_centered_setup_page",
    "is_video_model_meta",
]
