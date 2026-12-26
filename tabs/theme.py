"""Centralized dark-studio theme color tokens and Qt Style Sheet builder for Magic Mirror."""
from __future__ import annotations

from string import Template

from assets import load_text_asset

__all__ = [
    "BUTTON_ID_SELECTORS",
    "THEME_ALPHA_TOKENS",
    "THEME_TOKENS",
    "build_magic_mirror_style",
    "MAGIC_MIRROR_STYLE",
]

BUTTON_ID_SELECTORS: tuple[str, ...] = (
    "#PrimaryBtn",
    "#TealBtn",
    "#StopBtn",
    "#EraseBtn",
    "#DangerBtn",
    "#GhostBtn",
    "#SegBtn",
    "#ChipBtn",
    "#PresetPill",
    "#GuardPillBtn",
    "#BoosterChip",
    "#DemoPillActionBtn",
    "#ErrorRetryBtn",
    "#ErrorCopyBtn",
)

THEME_TOKENS: dict[str, str] = {
    # Surfaces
    "surface_window": "#07090f",
    "surface_base": "#090b12",
    "surface_canvas": "#070912",
    "surface_input": "#0b0e18",
    "surface_tile": "#0c101b",
    "surface_group": "#0d111c",
    "surface_search": "#0d111e",
    "surface_tab_idle": "#0f1320",
    "surface_card": "#101420",
    "surface_status": "#121828",
    "surface_tab_hover": "#141a2b",
    "surface_tooltip": "#151b2c",
    "surface_list_hover": "#161c2e",
    "surface_tab_selected": "#171e32",
    "surface_menu_hover": "#1d2742",
    "surface_list_selected": "#242e4f",
    "surface_table_alt": "#0f1422",
    "surface_table_header": "#13192b",
    "surface_disabled": "#141926",
    "surface_checkbox_disabled": "#121622",
    "surface_checkbox_checked_disabled": "#2b2847",
    "surface_scrollbar_track": "#0b0e18",
    "surface_scrollbar_handle": "#2c354c",
    "surface_scrollbar_handle_hover": "#47557a",
    "surface_scrollbar_handle_disabled": "#1c2233",
    # Borders
    "border_subtle": "#1e2538",
    "border_tab": "#1d253a",
    "border_tile": "#1f273d",
    "border_list": "#20283e",
    "border_card": "#222b44",
    "border_progress": "#222a40",
    "border_input": "#232b42",
    "border_status": "#242f4a",
    "border_search": "#25304d",
    "border_menu": "#2b3654",
    "border_combo_popup": "#2b3556",
    "border_tooltip": "#334066",
    "border_tab_selected": "#36446e",
    "border_checkbox": "#394461",
    "border_disabled": "#232b40",
    "border_checkbox_checked_disabled": "#3e3a66",
    # Text
    "text_bright": "#ffffff",
    "text_brand": "#f3f6ff",
    "text_card_title": "#f0f4ff",
    "text_input": "#eef2fc",
    "text_primary": "#e9eef8",
    "text_checkbox": "#dbe2f2",
    "text_section": "#d6e0f8",
    "text_card_sub": "#93a0bd",
    "text_tab_idle": "#8f9dbd",
    "text_muted": "#8492b0",
    "text_hint": "#7583a3",
    "text_disabled": "#8d99b5",
    # Accents & Focus
    "accent_purple": "#5d4ce6",
    "accent_purple_bright": "#7c6cff",
    "accent_purple_border": "#8a7dff",
    "accent_purple_hover_border": "#6f62ff",
    "accent_purple_selection": "#5b4fe0",
    "accent_teal": "#46e0cd",
    "accent_teal_soft": "#9debe0",
    "accent_teal_bright": "#e9fffb",
    "focus_ring": "#46e0cd",
    "focus_ring_bright": "#8cf5e8",
    # Base QPushButton
    "btn_bg": "#171d2f",
    "btn_border": "#27314c",
    "btn_fg": "#e4eaf8",
    "btn_hover_bg": "#1e263e",
    "btn_hover_border": "#6f62ff",
    # #PrimaryBtn (WCAG AA >= 4.5:1)
    "primary_bg": "#5d4ce6",
    "primary_border": "#8a7dff",
    "primary_fg": "#ffffff",
    "primary_hover_bg": "#6a59ef",
    "primary_hover_border": "#a296ff",
    # #TealBtn
    "teal_bg": "#133237",
    "teal_border": "#2f8580",
    "teal_fg": "#68f0df",
    "teal_hover_bg": "#1a434a",
    "teal_hover_border": "#46e0cd",
    # #StopBtn (WCAG AA >= 4.5:1)
    "stop_bg": "#c43345",
    "stop_border": "#ef6575",
    "stop_fg": "#ffffff",
    "stop_hover_bg": "#ad2839",
    "stop_hover_border": "#f4828f",
    # #EraseBtn (WCAG AA >= 4.5:1)
    "erase_bg": "#a82f45",
    "erase_border": "#e0526b",
    "erase_fg": "#fff2f4",
    "erase_hover_bg": "#be3750",
    "erase_hover_border": "#f07288",
    # #DangerBtn (WCAG AA >= 4.5:1)
    "danger_bg": "#a62639",
    "danger_border": "#e05368",
    "danger_fg": "#ffffff",
    "danger_hover_bg": "#be2e45",
    "danger_hover_border": "#f27488",
    # #GhostBtn
    "ghost_bg": "#121727",
    "ghost_border": "#242e48",
    "ghost_fg": "#cdd6ec",
    "ghost_hover_bg": "#1a2238",
    "ghost_hover_border": "#46e0cd",
    # #SegBtn
    "seg_bg": "#111625",
    "seg_border": "#222c46",
    "seg_fg": "#9ba8c6",
    "seg_checked_bg": "#252f52",
    "seg_checked_border": "#7c6cff",
    "seg_checked_fg": "#ffffff",
    # #ChipBtn
    "chip_bg": "#141a2b",
    "chip_border": "#25304d",
    "chip_fg": "#c5d0ec",
    "chip_checked_bg": "#5b4fe0",
    "chip_checked_border": "#8c82ff",
    "chip_checked_fg": "#ffffff",
    # #PresetPill
    "preset_bg": "#141a2b",
    "preset_border": "#26314f",
    "preset_fg": "#c5d1ef",
    "preset_hover_bg": "#1d263e",
    "preset_hover_border": "#46e0cd",
    "preset_hover_fg": "#ffffff",
    # #GuardPillBtn
    "guard_bg": "#141c2e",
    "guard_border": "#2f8580",
    "guard_fg": "#9debe0",
    "guard_hover_bg": "#1a263e",
    "guard_hover_border": "#46e0cd",
    "guard_hover_fg": "#e9fffb",
    # Severity variants (warn & critical for #GuardPillBtn and #GhostBtn, WCAG AA >= 4.5:1)
    "severity_warn_bg": "#2f2414",
    "severity_warn_border": "#e6a84c",
    "severity_warn_fg": "#ffe2a8",
    "severity_warn_hover_bg": "#3d2f1a",
    "severity_warn_hover_border": "#f2be6b",
    "severity_warn_hover_fg": "#fff2d1",
    "severity_critical_bg": "#381620",
    "severity_critical_border": "#ef5369",
    "severity_critical_fg": "#ffd0d7",
    "severity_critical_hover_bg": "#4a1d2a",
    "severity_critical_hover_border": "#f77487",
    "severity_critical_hover_fg": "#ffe8ec",
    # Demo & #DemoPillActionBtn (WCAG AA >= 4.5:1)
    "demo_fg": "#ffb95f",
    "demo_action_bg": "#14b8a6",
    "demo_action_fg": "#042420",
    "demo_action_hover_border": "#71f8e4",
    "demo_action_hover_fg": "#031e1a",
    # #BoosterChip
    "booster_bg": "#141a2b",
    "booster_border": "#25304d",
    "booster_fg": "#c5d0ec",
    "booster_hover_bg": "#1b243b",
    "booster_hover_border": "#46e0cd",
    "booster_hover_fg": "#ffffff",
    # #ErrorRetryBtn & #ErrorCopyBtn & Error Banner
    "error_status_bg": "#36131c",
    "error_status_border": "#ce023c",
    "error_status_fg": "#ffdad6",
    "error_banner_bg": "#271018",
    "error_banner_border": "#b81d48",
    "error_banner_icon": "#ffb3b6",
    "error_banner_title": "#ffdad6",
    "error_banner_body": "#ccc3d8",
    "error_retry_bg": "#6d28d9",
    "error_retry_border": "#9162ff",
    "error_retry_fg": "#ede0ff",
    "error_retry_hover_bg": "#5b21b6",
    "error_retry_hover_border": "#a78bfa",
    "error_retry_hover_fg": "#ffffff",
    "error_copy_bg": "#171b26",
    "error_copy_border": "#4a4455",
    "error_copy_fg": "#ccc3d8",
    "error_copy_hover_bg": "#232838",
    "error_copy_hover_border": "#6f6680",
    "error_copy_hover_fg": "#dfe2f2",
    "error_ghost_hover_bg": "#1b1f2b",
    # #RemovedPill
    "removed_bg": "#2a1721",
    "removed_border": "#6e2b40",
    "removed_fg": "#ffb8c6",
    "removed_hover_bg": "#3d1d2b",
    "removed_hover_border": "#e0526b",
    # Slider & Splitter
    "slider_groove": "#1e263c",
    "slider_handle": "#46e0cd",
    "slider_subpage": "#5d4ce6",
    "slider_groove_disabled": "#161b2a",
    "slider_handle_disabled": "#4f5a75",
    "splitter_handle": "#192033",
}

THEME_ALPHA_TOKENS: dict[str, str] = {
    "overlay_inspector_bg": "rgba(14, 18, 30, 235)",
    "overlay_demo_bg": "rgba(255, 185, 95, 32)",
    "overlay_demo_border": "rgba(255, 185, 95, 96)",
    "overlay_demo_pill_bg": "rgba(16, 20, 32, 232)",
    "overlay_demo_pill_border": "rgba(70, 224, 205, 115)",
    "overlay_empty_badge_bg": "rgba(70, 224, 205, 24)",
    "overlay_empty_badge_border": "rgba(70, 224, 205, 90)",
    "overlay_toast_bg": "rgba(20, 26, 44, 240)",
}


def build_magic_mirror_style(
    tokens: dict[str, str] | None = None,
    alpha_tokens: dict[str, str] | None = None,
) -> str:
    """Build the dark-studio Qt Style Sheet from centralized color and alpha tokens."""
    t = {**THEME_ALPHA_TOKENS, **THEME_TOKENS, **(alpha_tokens or {}), **(tokens or {})}
    disabled_btn_selectors = ",\n".join(
        [
            "QPushButton:disabled",
            *[f"{sel}:disabled" for sel in BUTTON_ID_SELECTORS],
            "#SegBtn:checked:disabled",
            "#ChipBtn:checked:disabled",
            "#ErrorHelpBtn:disabled",
            "#ErrorDismissBtn:disabled",
            "#RemovedPill:disabled",
        ]
    )
    focus_btn_selectors = ",\n".join(
        [
            "QPushButton:focus",
            *[f"{sel}:focus" for sel in BUTTON_ID_SELECTORS],
            "#ErrorHelpBtn:focus",
            "#ErrorDismissBtn:focus",
        ]
    )
    template = Template(load_text_asset("magic_mirror.qss"))
    return template.substitute(
        t,
        disabled_btn_selectors=disabled_btn_selectors,
        focus_btn_selectors=focus_btn_selectors,
    )


MAGIC_MIRROR_STYLE: str = build_magic_mirror_style()
