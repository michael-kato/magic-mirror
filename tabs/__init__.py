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
    UiTaskRunner,
    WorkspaceTabId,
    get_shared_ui_task_runner,
    is_video_model_meta,
    safe_open_image,
    safe_save_image,
    shutdown_qthread,
)
from .export_service import (
    CATEGORY_COMICS,
    CATEGORY_IMAGES,
    CATEGORY_LORAS,
    CATEGORY_REPORTS,
    CATEGORY_VIDEOS,
    ExportNameSpec,
    build_export_filename,
    build_export_path,
    build_png_info,
    get_export_dir,
    sanitize_slug,
    set_export_dir,
)
from .guard_dialog import SystemGuardDialog
from .image_input_guard import ImageInputGuardController
from .image_tab import ImageGenTab
from .model_hub_dialog import ModelHubDialog
from .model_insights import ModelInsightsDrawer
from .model_viewer_tab import ModelViewerTab
from .prompt_generator_tab import PromptGeneratorTab
from .sculpt_tab import SculptTab
from .settings_store import (
    AppSettingsStore,
    GuardPolicySettings,
    get_shared_settings_store,
    set_shared_settings_store,
)
from .video_redraw_tab import VideoRedrawTab
from .video_tab import VideoGenTab
from .widgets import EmptyStateOverlay, InfernoLegendBar, MaskCanvasWidget, XRayHeatmapWidget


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
    "UiTaskRunner",
    "WorkspaceTabId",
    "get_shared_ui_task_runner",
    "shutdown_qthread",
    "AppSettingsStore",
    "GuardPolicySettings",
    "get_shared_settings_store",
    "set_shared_settings_store",
    "TabSpec",
    "ImageGenTab",
    "VideoGenTab",
    "VideoRedrawTab",
    "ComicTab",
    "ModelViewerTab",
    "PromptGeneratorTab",
    "SculptTab",
    "SystemGuardDialog",
    "ImageInputGuardController",
    "ModelHubDialog",
    "ModelInsightsDrawer",
    "EmptyStateOverlay",
    "MaskCanvasWidget",
    "InfernoLegendBar",
    "XRayHeatmapWidget",
    "is_video_model_meta",
    "safe_open_image",
    "safe_save_image",
    "CATEGORY_COMICS",
    "CATEGORY_IMAGES",
    "CATEGORY_LORAS",
    "CATEGORY_REPORTS",
    "CATEGORY_VIDEOS",
    "ExportNameSpec",
    "build_export_filename",
    "build_export_path",
    "build_png_info",
    "get_export_dir",
    "sanitize_slug",
    "set_export_dir",
]
