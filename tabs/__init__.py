"""Modular workspace tabs package for Magic Mirror."""
from __future__ import annotations

from dataclasses import dataclass

from .comic_tab import ComicTab
from .common import (
    DEFAULT_TILE_MENU_ACTIONS,
    MAGIC_MIRROR_STYLE,
    TILE_ACTIONS,
    TILE_ACTION_COMPARE,
    TILE_ACTION_COPY,
    TILE_ACTION_INPUT,
    TILE_ACTION_INSPECT,
    TILE_ACTION_SAVE,
    TILE_ACTION_SAVE_MP4,
    TILE_ACTION_SEND_VIDEO,
    BaseWorkspaceTab,
    ImageLightboxDialog,
    PictureTile,
    RecoveryBanner,
    is_video_model_meta,
    safe_open_image,
    safe_save_image,
)
from .guard_dialog import SystemGuardDialog
from .image_tab import ImageGenTab
from .model_insights import ModelInsightsDrawer
from .model_viewer_tab import ModelViewerTab
from .sculpt_tab import SculptTab
from .video_tab import VideoGenTab
from .widgets import InfernoLegendBar, MaskCanvasWidget, MaskEditorDialog, XRayHeatmapWidget


@dataclass
class TabSpec:
    tab_id: str
    title: str
    widget: BaseWorkspaceTab


__all__ = [
    "DEFAULT_TILE_MENU_ACTIONS",
    "MAGIC_MIRROR_STYLE",
    "TILE_ACTIONS",
    "TILE_ACTION_COMPARE",
    "TILE_ACTION_COPY",
    "TILE_ACTION_INPUT",
    "TILE_ACTION_INSPECT",
    "TILE_ACTION_SAVE",
    "TILE_ACTION_SAVE_MP4",
    "TILE_ACTION_SEND_VIDEO",
    "BaseWorkspaceTab",
    "ImageLightboxDialog",
    "PictureTile",
    "RecoveryBanner",
    "TabSpec",
    "ImageGenTab",
    "VideoGenTab",
    "ComicTab",
    "ModelViewerTab",
    "SculptTab",
    "SystemGuardDialog",
    "ModelInsightsDrawer",
    "MaskCanvasWidget",
    "MaskEditorDialog",
    "InfernoLegendBar",
    "XRayHeatmapWidget",
    "is_video_model_meta",
    "safe_open_image",
    "safe_save_image",
]
