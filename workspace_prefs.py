"""Unified versioned, atomic workspace preferences store for Magic Mirror."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from resource_guard import GuardPolicy

SCHEMA_VERSION = 1

FOLDER_CATEGORIES: tuple[str, ...] = (
    "input_image",
    "export_image",
    "export_video",
    "lora",
    "model_browse",
)

# Validated numeric bounds matching UI widgets and GuardPolicy safety limits
_GUARD_BOUNDS: dict[str, tuple[float, float]] = {
    "min_vram_free_gb": (0.5, 8.0),
    "min_ram_avail_gb": (1.0, 24.0),
    "emergency_vram_free_gb": (0.3, 4.0),
    "max_other_gpu_busy_pct": (40, 100),
}

_DEFAULT_WINDOW_WIDTH = 1520
_DEFAULT_WINDOW_HEIGHT = 920
_MIN_WINDOW_WIDTH = 1160
_MIN_WINDOW_HEIGHT = 720
_VALID_TAB_IDS = ("image_gen", "video_gen", "comic_sheet", "model_viewer", "sculpt")
_VALID_COMIC_COUNTS = (2, 4, 6)
_VALID_COMIC_STYLES = ("concat_rope", "blend")


@dataclass(frozen=True)
class SaveResult:
    """Structured result returned by WorkspacePreferences.save()."""

    ok: bool
    path: Path
    error: str = ""
    exception: BaseException | None = None


def default_preferences_path() -> Path:
    """Return the user-writable configuration path for workspace preferences."""
    override = os.environ.get("MAGIC_MIRROR_PREFS_PATH", "").strip()
    if override:
        return Path(override).expanduser()

    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        config_root = Path(xdg).expanduser()
    elif os.name == "nt":
        appdata = os.environ.get("APPDATA", "").strip()
        config_root = Path(appdata).expanduser() if appdata else (Path.home() / "AppData" / "Roaming")
    else:
        config_root = Path.home() / ".config"
    return config_root / "magic-mirror" / "workspace_preferences.json"


def _clamp_float(value: Any, low: float, high: float, default: float) -> float:
    if isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if num != num:  # NaN check
        return default
    return max(low, min(high, num))


def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        num = int(round(float(value)))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, num))


def _to_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    return default


def _to_str(value: Any, default: str = "") -> str:
    if isinstance(value, str):
        return value
    return default


def _to_optional_str(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return value
    return None


def clamp_window_geometry(
    rect: tuple[int, int, int, int],
    screens: Sequence[tuple[int, int, int, int]],
    min_size: tuple[int, int] = (_MIN_WINDOW_WIDTH, _MIN_WINDOW_HEIGHT),
) -> tuple[int, int, int, int]:
    """Clamp a saved (x, y, width, height) rectangle onto available screen geometries.

    If the saved window does not intersect any active display (e.g. a disconnected
    external monitor), it is moved cleanly onto the primary screen (``screens[0]``).
    """
    x, y, w, h = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
    min_w, min_h = int(min_size[0]), int(min_size[1])

    if not screens:
        return (max(0, x), max(0, y), max(min_w, w), max(min_h, h))

    # Pick the screen with the largest overlap area; fall back to primary screen.
    best_screen = screens[0]
    best_area = 0
    for sx, sy, sw, sh in screens:
        ix1 = max(x, sx)
        iy1 = max(y, sy)
        ix2 = min(x + max(1, w), sx + sw)
        iy2 = min(y + max(1, h), sy + sh)
        if ix2 > ix1 and iy2 > iy1:
            area = (ix2 - ix1) * (iy2 - iy1)
            if area > best_area:
                best_area = area
                best_screen = (sx, sy, sw, sh)

    sx, sy, sw, sh = (int(best_screen[0]), int(best_screen[1]), int(best_screen[2]), int(best_screen[3]))
    max_w = max(min_w, sw)
    max_h = max(min_h, sh)
    cw = max(min_w, min(w, max_w))
    ch = max(min_h, min(h, max_h))

    if sw > cw:
        cx = max(sx, min(x, sx + sw - cw))
    else:
        cx = sx
    if sh > ch:
        cy = max(sy, min(y, sy + sh - ch))
    else:
        cy = sy

    return (cx, cy, cw, ch)


def _sanitize_image_model_entry(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    if "steps" in raw:
        out["steps"] = _clamp_int(raw["steps"], 1, 60, 24)
    if "cfg" in raw:
        out["cfg"] = _clamp_float(raw["cfg"], 0.0, 15.0, 4.5)
    if "grid" in raw:
        out["grid"] = _clamp_int(raw["grid"], 1, 8, 1)
    if "width" in raw:
        out["width"] = _clamp_int(raw["width"], 256, 2048, 768)
    if "height" in raw:
        out["height"] = _clamp_int(raw["height"], 256, 2048, 768)
    if "decoder" in raw and isinstance(raw["decoder"], str):
        out["decoder"] = raw["decoder"]
    if "stage" in raw and isinstance(raw["stage"], str):
        out["stage"] = raw["stage"]
    if "text_encoder_path" in raw:
        out["text_encoder_path"] = _to_optional_str(raw["text_encoder_path"])
    if "vae_path" in raw:
        out["vae_path"] = _to_optional_str(raw["vae_path"])
    if "negative_prompt" in raw and isinstance(raw["negative_prompt"], str):
        out["negative_prompt"] = raw["negative_prompt"]
    if "half_step_cfg" in raw:
        out["half_step_cfg"] = _to_bool(raw["half_step_cfg"], True)
    if "teacache" in raw:
        out["teacache"] = _to_bool(raw["teacache"], False)
    if "liteca_mode" in raw and isinstance(raw["liteca_mode"], str):
        out["liteca_mode"] = raw["liteca_mode"]
    if "crisp_stages" in raw:
        out["crisp_stages"] = _to_bool(raw["crisp_stages"], True)
    if "scheduler" in raw and isinstance(raw["scheduler"], str):
        out["scheduler"] = raw["scheduler"]
    return out if out else None


def _sanitize_video_model_entry(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    if "frames" in raw:
        out["frames"] = _clamp_int(raw["frames"], 5, 81, 25)
    if "fps" in raw:
        out["fps"] = _clamp_int(raw["fps"], 6, 30, 16)
    if "steps" in raw:
        out["steps"] = _clamp_int(raw["steps"], 1, 60, 24)
    if "cfg" in raw:
        out["cfg"] = _clamp_float(raw["cfg"], 0.0, 15.0, 6.5)
    if "width" in raw:
        out["width"] = _clamp_int(raw["width"], 256, 2048, 832)
    if "height" in raw:
        out["height"] = _clamp_int(raw["height"], 256, 2048, 480)
    if "teacache" in raw:
        out["teacache"] = _to_bool(raw["teacache"], False)
    if "half_step_cfg" in raw:
        out["half_step_cfg"] = _to_bool(raw["half_step_cfg"], True)
    if "negative_prompt" in raw and isinstance(raw["negative_prompt"], str):
        out["negative_prompt"] = raw["negative_prompt"]
    if "text_encoder_path" in raw:
        out["text_encoder_path"] = _to_optional_str(raw["text_encoder_path"])
    if "vae_path" in raw:
        out["vae_path"] = _to_optional_str(raw["vae_path"])
    if "liteca_mode" in raw and isinstance(raw["liteca_mode"], str):
        out["liteca_mode"] = raw["liteca_mode"]
    return out if out else None


def _sanitize_comic_model_entry(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    if "width" in raw:
        out["width"] = _clamp_int(raw["width"], 256, 2048, 512)
    if "height" in raw:
        out["height"] = _clamp_int(raw["height"], 256, 2048, 512)
    if "steps" in raw:
        out["steps"] = _clamp_int(raw["steps"], 6, 40, 16)
    if "cfg" in raw:
        out["cfg"] = _clamp_float(raw["cfg"], 1.0, 12.0, 4.5)
    if "negative_prompt" in raw and isinstance(raw["negative_prompt"], str):
        out["negative_prompt"] = raw["negative_prompt"]
    if "style" in raw and raw["style"] in _VALID_COMIC_STYLES:
        out["style"] = str(raw["style"])
    if "consistency" in raw:
        out["consistency"] = _clamp_int(raw["consistency"], 0, 100, 65)
    return out if out else None


def _default_guard_policy_dict() -> dict[str, Any]:
    gp = GuardPolicy()
    return {
        "enabled": bool(gp.enabled),
        "min_vram_free_gb": float(gp.min_vram_free_gb),
        "min_ram_avail_gb": float(gp.min_ram_avail_gb),
        "emergency_vram_free_gb": float(gp.emergency_vram_free_gb),
        "max_other_gpu_busy_pct": int(gp.max_other_gpu_busy_pct),
    }


def _default_window_dict() -> dict[str, Any]:
    return {
        "x": None,
        "y": None,
        "width": _DEFAULT_WINDOW_WIDTH,
        "height": _DEFAULT_WINDOW_HEIGHT,
        "active_tab_id": "image_gen",
        "image_splitter_sizes": None,
        "image_insights_visible": False,
    }


def _default_toggles_dict() -> dict[str, Any]:
    return {
        "image_online_presets": False,
        "video_online_presets": False,
        "viewer_auto_resolve": False,
        "viewer_billboards": True,
        "viewer_autorot": True,
        "viewer_card_size": 105,
    }


def _default_comic_dict() -> dict[str, Any]:
    return {
        "has_custom_script": False,
        "character": "",
        "panels": [],
        "panel_count": 4,
        "style": "concat_rope",
        "consistency": 65,
        "width": 512,
        "height": 512,
        "steps": 16,
        "cfg": 4.5,
        "negative_prompt": None,
        "stamp_labels": False,
    }


class WorkspacePreferences:
    """Versioned, atomic JSON preferences store for Magic Mirror."""

    def __init__(
        self,
        path: Path | None = None,
        legacy_path: Path | None = None,
    ) -> None:
        self.path: Path = Path(path) if path is not None else default_preferences_path()
        self.legacy_path: Path | None = Path(legacy_path) if legacy_path is not None else None
        self.schema_version: int = SCHEMA_VERSION
        self.migrated_from_legacy: bool = False
        self.loaded_with_fallback: bool = False

        self.guard_policy: dict[str, Any] = _default_guard_policy_dict()
        self.window: dict[str, Any] = _default_window_dict()
        self.toggles: dict[str, Any] = _default_toggles_dict()
        self.folders: dict[str, str] = {}
        self.image_model_settings: dict[str, dict[str, Any]] = {}
        self.video_model_settings: dict[str, dict[str, Any]] = {}
        self.comic_model_settings: dict[str, dict[str, Any]] = {}
        self.comic: dict[str, Any] = _default_comic_dict()

    def reset_defaults(self) -> None:
        self.schema_version = SCHEMA_VERSION
        self.guard_policy = _default_guard_policy_dict()
        self.window = _default_window_dict()
        self.toggles = _default_toggles_dict()
        self.folders = {}
        self.image_model_settings = {}
        self.video_model_settings = {}
        self.comic_model_settings = {}
        self.comic = _default_comic_dict()

    # ------------------------------------------------------------------
    # Load, Validate & Legacy Migration
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load preferences once from disk, migrating legacy model_settings.json if needed."""
        self.reset_defaults()
        self.migrated_from_legacy = False
        self.loaded_with_fallback = False

        if self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._apply_raw_payload(raw)
                else:
                    self.loaded_with_fallback = True
            except Exception:
                self.loaded_with_fallback = True
            return

        # First launch with no unified preferences file: migrate legacy model_settings.json
        if self.legacy_path is not None and self.legacy_path.is_file():
            try:
                legacy_raw = json.loads(self.legacy_path.read_text(encoding="utf-8"))
                if isinstance(legacy_raw, dict):
                    imported = 0
                    for mid, cfg in legacy_raw.items():
                        if not isinstance(mid, str) or not mid:
                            continue
                        clean = _sanitize_image_model_entry(cfg)
                        if clean is not None:
                            self.image_model_settings[mid] = clean
                            imported += 1
                    if imported > 0 or len(legacy_raw) == 0:
                        self.migrated_from_legacy = True
                        # Best-effort persist migrated file without touching legacy_path
                        self.save()
                else:
                    self.loaded_with_fallback = True
            except Exception:
                self.loaded_with_fallback = True

    def _apply_raw_payload(self, raw: dict[str, Any]) -> None:
        # Guard Policy
        gp_raw = raw.get("guard_policy")
        if isinstance(gp_raw, dict):
            defaults = _default_guard_policy_dict()
            self.guard_policy["enabled"] = _to_bool(gp_raw.get("enabled"), defaults["enabled"])
            self.guard_policy["min_vram_free_gb"] = _clamp_float(
                gp_raw.get("min_vram_free_gb"),
                *_GUARD_BOUNDS["min_vram_free_gb"],
                defaults["min_vram_free_gb"],
            )
            self.guard_policy["min_ram_avail_gb"] = _clamp_float(
                gp_raw.get("min_ram_avail_gb"),
                *_GUARD_BOUNDS["min_ram_avail_gb"],
                defaults["min_ram_avail_gb"],
            )
            self.guard_policy["emergency_vram_free_gb"] = _clamp_float(
                gp_raw.get("emergency_vram_free_gb"),
                *_GUARD_BOUNDS["emergency_vram_free_gb"],
                defaults["emergency_vram_free_gb"],
            )
            self.guard_policy["max_other_gpu_busy_pct"] = _clamp_int(
                gp_raw.get("max_other_gpu_busy_pct"),
                int(_GUARD_BOUNDS["max_other_gpu_busy_pct"][0]),
                int(_GUARD_BOUNDS["max_other_gpu_busy_pct"][1]),
                defaults["max_other_gpu_busy_pct"],
            )

        # Window layout
        win_raw = raw.get("window")
        if isinstance(win_raw, dict):
            wx = win_raw.get("x")
            wy = win_raw.get("y")
            if isinstance(wx, (int, float)) and not isinstance(wx, bool):
                self.window["x"] = int(round(wx))
            if isinstance(wy, (int, float)) and not isinstance(wy, bool):
                self.window["y"] = int(round(wy))
            self.window["width"] = _clamp_int(win_raw.get("width"), _MIN_WINDOW_WIDTH, 16384, _DEFAULT_WINDOW_WIDTH)
            self.window["height"] = _clamp_int(win_raw.get("height"), _MIN_WINDOW_HEIGHT, 16384, _DEFAULT_WINDOW_HEIGHT)
            tab_id = win_raw.get("active_tab_id")
            if isinstance(tab_id, str) and tab_id in _VALID_TAB_IDS:
                self.window["active_tab_id"] = tab_id
            splitter = win_raw.get("image_splitter_sizes")
            if isinstance(splitter, list) and len(splitter) == 2:
                s0 = _clamp_int(splitter[0], 0, 16384, -1)
                s1 = _clamp_int(splitter[1], 0, 16384, -1)
                if s0 > 0 and s1 > 0:
                    self.window["image_splitter_sizes"] = [s0, s1]
            self.window["image_insights_visible"] = _to_bool(win_raw.get("image_insights_visible"), False)

        # Workspace toggles
        tog_raw = raw.get("toggles")
        if isinstance(tog_raw, dict):
            tdef = _default_toggles_dict()
            self.toggles["image_online_presets"] = _to_bool(tog_raw.get("image_online_presets"), tdef["image_online_presets"])
            self.toggles["video_online_presets"] = _to_bool(tog_raw.get("video_online_presets"), tdef["video_online_presets"])
            self.toggles["viewer_auto_resolve"] = _to_bool(tog_raw.get("viewer_auto_resolve"), tdef["viewer_auto_resolve"])
            self.toggles["viewer_billboards"] = _to_bool(tog_raw.get("viewer_billboards"), tdef["viewer_billboards"])
            self.toggles["viewer_autorot"] = _to_bool(tog_raw.get("viewer_autorot"), tdef["viewer_autorot"])
            self.toggles["viewer_card_size"] = _clamp_int(tog_raw.get("viewer_card_size"), 60, 180, tdef["viewer_card_size"])

        # Folder memory
        fld_raw = raw.get("folders")
        if isinstance(fld_raw, dict):
            for cat in FOLDER_CATEGORIES:
                val = fld_raw.get(cat)
                if isinstance(val, str) and val.strip():
                    self.folders[cat] = val.strip()

        # Per-model settings
        ms_raw = raw.get("model_settings")
        if isinstance(ms_raw, dict):
            img_raw = ms_raw.get("image")
            if isinstance(img_raw, dict):
                for mid, cfg in img_raw.items():
                    if isinstance(mid, str) and mid:
                        clean = _sanitize_image_model_entry(cfg)
                        if clean is not None:
                            self.image_model_settings[mid] = clean

            vid_raw = ms_raw.get("video")
            if isinstance(vid_raw, dict):
                for mid, cfg in vid_raw.items():
                    if isinstance(mid, str) and mid:
                        clean = _sanitize_video_model_entry(cfg)
                        if clean is not None:
                            self.video_model_settings[mid] = clean

            com_raw = ms_raw.get("comic")
            if isinstance(com_raw, dict):
                for mid, cfg in com_raw.items():
                    if isinstance(mid, str) and mid:
                        clean = _sanitize_comic_model_entry(cfg)
                        if clean is not None:
                            self.comic_model_settings[mid] = clean

        # Comic script & settings
        comic_raw = raw.get("comic")
        if isinstance(comic_raw, dict):
            cdef = _default_comic_dict()
            self.comic["has_custom_script"] = _to_bool(comic_raw.get("has_custom_script"), False)
            self.comic["character"] = _to_str(comic_raw.get("character"), "")
            raw_panels = comic_raw.get("panels")
            if isinstance(raw_panels, list):
                self.comic["panels"] = [str(p) for p in raw_panels[:6] if isinstance(p, str)]
            cnt = _clamp_int(comic_raw.get("panel_count"), 2, 6, cdef["panel_count"])
            self.comic["panel_count"] = cnt if cnt in _VALID_COMIC_COUNTS else cdef["panel_count"]
            st = comic_raw.get("style")
            if isinstance(st, str) and st in _VALID_COMIC_STYLES:
                self.comic["style"] = st
            self.comic["consistency"] = _clamp_int(comic_raw.get("consistency"), 0, 100, cdef["consistency"])
            self.comic["width"] = _clamp_int(comic_raw.get("width"), 256, 2048, cdef["width"])
            self.comic["height"] = _clamp_int(comic_raw.get("height"), 256, 2048, cdef["height"])
            self.comic["steps"] = _clamp_int(comic_raw.get("steps"), 6, 40, cdef["steps"])
            self.comic["cfg"] = _clamp_float(comic_raw.get("cfg"), 1.0, 12.0, cdef["cfg"])
            neg = comic_raw.get("negative_prompt")
            if isinstance(neg, str):
                self.comic["negative_prompt"] = neg
            self.comic["stamp_labels"] = _to_bool(comic_raw.get("stamp_labels"), False)

    # ------------------------------------------------------------------
    # Serialization & Atomic Save
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "guard_policy": dict(self.guard_policy),
            "window": dict(self.window),
            "toggles": dict(self.toggles),
            "folders": dict(self.folders),
            "model_settings": {
                "image": dict(self.image_model_settings),
                "video": dict(self.video_model_settings),
                "comic": dict(self.comic_model_settings),
            },
            "comic": dict(self.comic),
        }

    def save(self) -> SaveResult:
        """Atomically persist preferences to disk using a temp file + os.replace."""
        tmp_path: str | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.path.parent),
                prefix=".workspace_prefs_",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(payload)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self.path)
            tmp_path = None
            return SaveResult(ok=True, path=self.path)
        except Exception as exc:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            return SaveResult(ok=False, path=self.path, error=str(exc), exception=exc)

    # ------------------------------------------------------------------
    # Domain Helpers
    # ------------------------------------------------------------------

    def to_guard_policy(self) -> GuardPolicy:
        """Build a GuardPolicy configured with the validated persisted reserves."""
        gp = GuardPolicy()
        gp.enabled = bool(self.guard_policy["enabled"])
        gp.min_vram_free_gb = float(self.guard_policy["min_vram_free_gb"])
        gp.min_ram_avail_gb = float(self.guard_policy["min_ram_avail_gb"])
        gp.emergency_vram_free_gb = float(self.guard_policy["emergency_vram_free_gb"])
        gp.max_other_gpu_busy_pct = int(self.guard_policy["max_other_gpu_busy_pct"])
        return gp

    def update_guard_policy(self, policy: GuardPolicy) -> None:
        self.guard_policy["enabled"] = bool(policy.enabled)
        self.guard_policy["min_vram_free_gb"] = _clamp_float(
            policy.min_vram_free_gb, *_GUARD_BOUNDS["min_vram_free_gb"], 2.5
        )
        self.guard_policy["min_ram_avail_gb"] = _clamp_float(
            policy.min_ram_avail_gb, *_GUARD_BOUNDS["min_ram_avail_gb"], 6.0
        )
        self.guard_policy["emergency_vram_free_gb"] = _clamp_float(
            policy.emergency_vram_free_gb, *_GUARD_BOUNDS["emergency_vram_free_gb"], 1.25
        )
        self.guard_policy["max_other_gpu_busy_pct"] = _clamp_int(
            policy.max_other_gpu_busy_pct,
            int(_GUARD_BOUNDS["max_other_gpu_busy_pct"][0]),
            int(_GUARD_BOUNDS["max_other_gpu_busy_pct"][1]),
            88,
        )

    def get_folder(self, category: str, default_dir: Path | None = None) -> Path:
        """Return the last valid directory for ``category``, or fall back safely to home."""
        saved = self.folders.get(category)
        if saved:
            candidate = Path(saved).expanduser()
            if candidate.is_dir():
                return candidate
        if default_dir is not None and default_dir.is_dir():
            return default_dir
        return Path.home()

    def remember_folder(self, category: str, selected_path: str | Path) -> None:
        """Record the directory of a chosen file or folder for ``category``."""
        if not selected_path:
            return
        p = Path(selected_path).expanduser()
        folder = p if p.is_dir() else p.parent
        if folder.is_dir():
            self.folders[category] = str(folder)

    def dialog_path(self, category: str, filename: str = "", default_dir: Path | None = None) -> str:
        """Return a starting directory or directory/filename path for QFileDialog."""
        base = self.get_folder(category, default_dir=default_dir)
        if filename:
            return str(base / filename)
        return str(base)
