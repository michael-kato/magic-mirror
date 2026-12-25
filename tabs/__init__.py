"""Modular workspace tabs package for Magic Mirror."""
from __future__ import annotations

from dataclasses import dataclass

from .comic_tab import ComicTab
from .common import (
    MAGIC_MIRROR_STYLE,
    TILE_ACTIONS,
    TILE_ACTION_COMPARE,
    TILE_ACTION_COPY,
    TILE_ACTION_INPUT,
    TILE_ACTION_SAVE,
    TILE_ACTION_SEND_VIDEO,
    BaseWorkspaceTab,
    PictureTile,
    RecoveryBanner,
    is_video_model_meta,
    safe_open_image,
    safe_save_image,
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
    "TILE_ACTIONS",
    "TILE_ACTION_COMPARE",
    "TILE_ACTION_COPY",
    "TILE_ACTION_INPUT",
    "TILE_ACTION_SAVE",
    "TILE_ACTION_SEND_VIDEO",
    "BaseWorkspaceTab",
    "PictureTile",
    "RecoveryBanner",
    "TabSpec",
    "ImageGenTab",
    "VideoGenTab",
    "ComicTab",
    "ModelViewerTab",
    "SculptTab",
    "LabsTab",
    "is_video_model_meta",
    "safe_open_image",
    "safe_save_image",
]
