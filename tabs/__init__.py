"""Modular workspace tabs package for Magic Mirror."""
from __future__ import annotations

from dataclasses import dataclass

from .comic_tab import ComicTab
from .common import MAGIC_MIRROR_STYLE, BaseWorkspaceTab, PictureTile, is_video_model_meta
from .guard_dialog import SystemGuardDialog
from .image_tab import ImageGenTab
from .model_insights import ModelInsightsDrawer
from .model_viewer_tab import ModelViewerTab
from .sculpt_tab import SculptTab
from .video_tab import VideoGenTab
from .widgets import InfernoLegendBar, MaskCanvasWidget, XRayHeatmapWidget


@dataclass
class TabSpec:
    tab_id: str
    title: str
    widget: BaseWorkspaceTab


__all__ = [
    "MAGIC_MIRROR_STYLE",
    "BaseWorkspaceTab",
    "PictureTile",
    "TabSpec",
    "ImageGenTab",
    "VideoGenTab",
    "ComicTab",
    "ModelViewerTab",
    "SculptTab",
    "SystemGuardDialog",
    "ModelInsightsDrawer",
    "MaskCanvasWidget",
    "InfernoLegendBar",
    "XRayHeatmapWidget",
    "is_video_model_meta",
]
