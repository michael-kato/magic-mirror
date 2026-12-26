"""Versioned, typed user settings store with atomic JSON persistence and legacy migration."""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from logging_utils import record_diagnostic
from resource_guard import GuardPolicy

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1

_LEGACY_QSETTINGS_ORG = "MagicMirror"
_LEGACY_QSETTINGS_APP = "MagicMirror"
_LEGACY_EXPORT_PREFIX = "export/last_dir/"
_KNOWN_EXPORT_CATEGORIES = ("images", "comics", "videos", "loras", "reports")

# Canonical model generation setting types and legacy key aliases.
_MODEL_INT_FIELDS: dict[str, tuple[int, int | None]] = {
    "steps": (1, None),
    "grid": (1, 8),
    "width": (16, None),
    "height": (16, None),
    "num_frames": (1, None),
    "fps": (1, None),
    "panels": (1, None),
}
_MODEL_FLOAT_FIELDS: dict[str, tuple[float, float | None]] = {
    "cfg": (0.0, None),
}
_MODEL_BOOL_FIELDS: frozenset[str] = frozenset({
    "half_step_cfg",
    "teacache",
    "crisp_stages",
})
_MODEL_STR_FIELDS: frozenset[str] = frozenset({
    "decoder",
    "stage",
    "negative_prompt",
    "liteca_mode",
    "scheduler",
})
_MODEL_OPTIONAL_STR_FIELDS: frozenset[str] = frozenset({
    "text_encoder_path",
    "vae_path",
})
_MODEL_KEY_ALIASES: dict[str, str] = {
    "frames": "num_frames",
    "panel_count": "panels",
}


def default_settings_path() -> Path:
    """Return the platform-appropriate user config path for Magic Mirror settings."""
    env_override = os.environ.get("MAGIC_MIRROR_CONFIG_DIR", "").strip()
    if env_override:
        return Path(env_override).expanduser() / "settings.json"
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        return base / "MagicMirror" / "settings.json"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "MagicMirror" / "settings.json"
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "magic-mirror" / "settings.json"


def default_legacy_model_settings_path() -> Path:
    """Return the legacy repo-local model_settings.json path used for one-time migration."""
    return Path(__file__).resolve().parent.parent / "model_settings.json"


def _is_valid_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_valid_float(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _coerce_bounded_int(
    raw_val: Any,
    *,
    field_name: str,
    min_val: int,
    max_val: int | None = None,
) -> int | None:
    if not _is_valid_int(raw_val):
        logger.warning("Ignoring invalid int setting %s=%r", field_name, raw_val)
        return None
    value = int(raw_val)
    if value < min_val:
        value = min_val
    if max_val is not None and value > max_val:
        value = max_val
    return value


def _coerce_bounded_float(
    raw_val: Any,
    *,
    field_name: str,
    min_val: float,
    max_val: float | None = None,
) -> float | None:
    if not _is_valid_float(raw_val):
        logger.warning("Ignoring invalid float setting %s=%r", field_name, raw_val)
        return None
    value = float(raw_val)
    if value < min_val:
        value = min_val
    if max_val is not None and value > max_val:
        value = max_val
    return value


def normalize_model_settings(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate per-model settings against explicit types and normalize legacy alias keys.

    Alias normalization:
      - ``frames`` -> ``num_frames`` (canonical ``num_frames`` takes precedence if both exist)
      - ``panel_count`` -> ``panels`` (canonical ``panels`` takes precedence if both exist)
    """
    if not isinstance(raw, Mapping):
        logger.warning("Ignoring non-mapping model settings entry: %r", type(raw).__name__)
        return {}

    merged: dict[str, Any] = {}
    # First ingest alias keys, then canonical keys so canonical keys always win.
    for alias_key, canonical_key in _MODEL_KEY_ALIASES.items():
        if alias_key in raw and canonical_key not in raw:
            merged[canonical_key] = raw[alias_key]
    for key, val in raw.items():
        if key in _MODEL_KEY_ALIASES:
            continue
        merged[str(key)] = val

    out: dict[str, Any] = {}
    for key, (min_v, max_v) in _MODEL_INT_FIELDS.items():
        if key in merged and merged[key] is not None:
            parsed = _coerce_bounded_int(merged[key], field_name=key, min_val=min_v, max_val=max_v)
            if parsed is not None:
                out[key] = parsed

    for key, (min_v, max_v) in _MODEL_FLOAT_FIELDS.items():
        if key in merged and merged[key] is not None:
            parsed = _coerce_bounded_float(merged[key], field_name=key, min_val=min_v, max_val=max_v)
            if parsed is not None:
                out[key] = parsed

    for key in _MODEL_BOOL_FIELDS:
        if key in merged and merged[key] is not None:
            val = merged[key]
            if isinstance(val, bool):
                out[key] = val
            else:
                logger.warning("Ignoring invalid bool setting %s=%r", key, val)

    for key in _MODEL_STR_FIELDS:
        if key in merged and merged[key] is not None:
            val = merged[key]
            if isinstance(val, str):
                out[key] = val
            else:
                logger.warning("Ignoring invalid str setting %s=%r", key, val)

    for key in _MODEL_OPTIONAL_STR_FIELDS:
        if key in merged:
            val = merged[key]
            if val is None:
                continue
            if isinstance(val, str):
                if val.strip():
                    out[key] = val
            else:
                logger.warning("Ignoring invalid optional str setting %s=%r", key, val)

    return out


MIN_VRAM_THRESHOLD_GAP_GB = 0.15


@dataclass
class GuardPolicySettings:
    """Persisted subset of ResourceGuard policy thresholds edited in SystemGuardDialog."""

    enabled: bool = True
    min_vram_free_gb: float = 2.5
    min_ram_avail_gb: float = 6.0
    emergency_vram_free_gb: float = 1.25
    max_other_gpu_busy_pct: int = 88

    @classmethod
    def from_policy(cls, policy: GuardPolicy) -> GuardPolicySettings:
        return cls.from_dict(
            {
                "enabled": bool(policy.enabled),
                "min_vram_free_gb": float(policy.min_vram_free_gb),
                "min_ram_avail_gb": float(policy.min_ram_avail_gb),
                "emergency_vram_free_gb": float(policy.emergency_vram_free_gb),
                "max_other_gpu_busy_pct": int(policy.max_other_gpu_busy_pct),
            }
        )

    @classmethod
    def from_dict(cls, raw: Any) -> GuardPolicySettings:
        defaults = cls()
        if not isinstance(raw, Mapping):
            return defaults
        enabled = raw.get("enabled", defaults.enabled)
        if not isinstance(enabled, bool):
            logger.warning("Ignoring invalid guard_policy.enabled=%r", enabled)
            enabled = defaults.enabled

        min_vram = _coerce_bounded_float(
            raw.get("min_vram_free_gb", defaults.min_vram_free_gb),
            field_name="guard_policy.min_vram_free_gb",
            min_val=0.0,
            max_val=128.0,
        )
        min_ram = _coerce_bounded_float(
            raw.get("min_ram_avail_gb", defaults.min_ram_avail_gb),
            field_name="guard_policy.min_ram_avail_gb",
            min_val=0.0,
            max_val=512.0,
        )
        emerg_vram = _coerce_bounded_float(
            raw.get("emergency_vram_free_gb", defaults.emergency_vram_free_gb),
            field_name="guard_policy.emergency_vram_free_gb",
            min_val=0.0,
            max_val=128.0,
        )
        max_gpu_pct = _coerce_bounded_int(
            raw.get("max_other_gpu_busy_pct", defaults.max_other_gpu_busy_pct),
            field_name="guard_policy.max_other_gpu_busy_pct",
            min_val=0,
            max_val=100,
        )
        resolved_min_vram = defaults.min_vram_free_gb if min_vram is None else min_vram
        resolved_min_ram = defaults.min_ram_avail_gb if min_ram is None else min_ram
        resolved_emerg_vram = defaults.emergency_vram_free_gb if emerg_vram is None else emerg_vram
        resolved_max_gpu_pct = defaults.max_other_gpu_busy_pct if max_gpu_pct is None else max_gpu_pct
        max_emerg_vram = max(0.0, round(resolved_min_vram - MIN_VRAM_THRESHOLD_GAP_GB, 2))
        if resolved_emerg_vram > max_emerg_vram:
            logger.warning(
                "Clamping guard_policy.emergency_vram_free_gb=%r to %.2f (below min_vram_free_gb=%.2f)",
                resolved_emerg_vram,
                max_emerg_vram,
                resolved_min_vram,
            )
            resolved_emerg_vram = max_emerg_vram
        return cls(
            enabled=enabled,
            min_vram_free_gb=resolved_min_vram,
            min_ram_avail_gb=resolved_min_ram,
            emergency_vram_free_gb=resolved_emerg_vram,
            max_other_gpu_busy_pct=resolved_max_gpu_pct,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "min_vram_free_gb": float(self.min_vram_free_gb),
            "min_ram_avail_gb": float(self.min_ram_avail_gb),
            "emergency_vram_free_gb": float(self.emergency_vram_free_gb),
            "max_other_gpu_busy_pct": int(self.max_other_gpu_busy_pct),
        }

    def apply_to_policy(self, policy: GuardPolicy) -> None:
        policy.enabled = bool(self.enabled)
        policy.min_vram_free_gb = float(self.min_vram_free_gb)
        policy.min_ram_avail_gb = float(self.min_ram_avail_gb)
        policy.emergency_vram_free_gb = float(self.emergency_vram_free_gb)
        policy.max_other_gpu_busy_pct = int(self.max_other_gpu_busy_pct)


@dataclass
class AppSettingsData:
    """In-memory typed representation of versioned application settings."""

    schema_version: int = SCHEMA_VERSION
    model_settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    export_dirs: dict[str, str] = field(default_factory=dict)
    guard_policy: GuardPolicySettings = field(default_factory=GuardPolicySettings)
    model_hub_dest_dir: str = ""
    migrated_legacy_model_settings: bool = False
    migrated_legacy_qsettings_exports: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "model_settings": {k: dict(v) for k, v in self.model_settings.items()},
            "export_dirs": dict(self.export_dirs),
            "guard_policy": self.guard_policy.to_dict(),
            "model_hub": {
                "dest_dir": str(self.model_hub_dest_dir or ""),
            },
            "migrations": {
                "legacy_model_settings": bool(self.migrated_legacy_model_settings),
                "legacy_qsettings_exports": bool(self.migrated_legacy_qsettings_exports),
            },
        }


class AppSettingsStore:
    """Validated, versioned user settings store with atomic JSON persistence."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        legacy_settings_path: str | Path | None = None,
        legacy_qsettings: Any = None,
        migrate_legacy: bool = True,
        auto_load: bool = True,
        in_memory: bool = False,
    ) -> None:
        self._in_memory = bool(in_memory)
        self.path: Path | None = None if self._in_memory else Path(path or default_settings_path())
        self.legacy_settings_path: Path | None = (
            None
            if not migrate_legacy or self._in_memory
            else Path(legacy_settings_path or default_legacy_model_settings_path())
        )
        self._legacy_qsettings = legacy_qsettings
        self._migrate_legacy = bool(migrate_legacy) and not self._in_memory
        self._data = AppSettingsData()
        self.last_error: str | None = None

        if auto_load and not self._in_memory:
            self.load()

    @classmethod
    def in_memory(
        cls,
        initial_model_settings: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> AppSettingsStore:
        """Create a non-persisting in-memory store (useful for isolated unit tests)."""
        store = cls(path=None, migrate_legacy=False, auto_load=False, in_memory=True)
        if initial_model_settings:
            for mid, cfg in initial_model_settings.items():
                if isinstance(mid, str) and mid and isinstance(cfg, Mapping):
                    store._data.model_settings[mid] = normalize_model_settings(cfg)
        return store

    # ------------------------------------------------------------------
    # Load, Validate, Migrate, and Save
    # ------------------------------------------------------------------

    def _record_error(self, operation: str, exc: BaseException, detail: str = "") -> None:
        msg = f"{detail}: {exc}" if detail else str(exc)
        self.last_error = msg
        logger.error("Settings store %s failed: %s", operation, msg)
        record_diagnostic(f"settings_store:{operation}", type(exc).__name__, msg, level="error")

    def load(self) -> bool:
        """Load settings from disk, recover safely from corrupt JSON, and run one-time legacy migration."""
        self.last_error = None
        self._data = AppSettingsData()
        loaded_ok = True

        if self.path is not None and self.path.is_file():
            try:
                raw_text = self.path.read_text(encoding="utf-8")
                parsed = json.loads(raw_text)
                if not isinstance(parsed, Mapping):
                    raise ValueError(f"Expected JSON object at root, got {type(parsed).__name__}")
                self._apply_loaded_payload(parsed)
            except Exception as exc:
                self._record_error("load", exc, f"Failed to load {self.path}")
                self._data = AppSettingsData()
                loaded_ok = False

        if self._migrate_legacy:
            migrated = self._run_legacy_migrations()
            if migrated:
                self.save()

        return loaded_ok

    def _apply_loaded_payload(self, payload: Mapping[str, Any]) -> None:
        raw_models = payload.get("model_settings")
        if isinstance(raw_models, Mapping):
            for mid, entry in raw_models.items():
                if isinstance(mid, str) and mid.strip() and isinstance(entry, Mapping):
                    self._data.model_settings[mid] = normalize_model_settings(entry)

        raw_exports = payload.get("export_dirs")
        if isinstance(raw_exports, Mapping):
            for cat, path_val in raw_exports.items():
                if isinstance(cat, str) and cat.strip() and isinstance(path_val, str) and path_val.strip():
                    self._data.export_dirs[cat.strip()] = path_val.strip()

        raw_guard = payload.get("guard_policy")
        if raw_guard is not None:
            self._data.guard_policy = GuardPolicySettings.from_dict(raw_guard)

        raw_hub = payload.get("model_hub")
        if isinstance(raw_hub, Mapping):
            dest = raw_hub.get("dest_dir")
            if isinstance(dest, str):
                self._data.model_hub_dest_dir = dest.strip()
        elif isinstance(payload.get("model_hub_dest_dir"), str):
            self._data.model_hub_dest_dir = str(payload["model_hub_dest_dir"]).strip()

        raw_migrations = payload.get("migrations")
        if isinstance(raw_migrations, Mapping):
            self._data.migrated_legacy_model_settings = bool(raw_migrations.get("legacy_model_settings", False))
            self._data.migrated_legacy_qsettings_exports = bool(raw_migrations.get("legacy_qsettings_exports", False))

    def _run_legacy_migrations(self) -> bool:
        changed = False

        # 1) One-time migration from legacy repo-local model_settings.json (never deletes legacy file).
        if not self._data.migrated_legacy_model_settings:
            if self.legacy_settings_path is not None and self.legacy_settings_path.is_file():
                try:
                    raw_text = self.legacy_settings_path.read_text(encoding="utf-8")
                    parsed = json.loads(raw_text)
                    if not isinstance(parsed, Mapping):
                        raise ValueError(
                            f"Expected JSON object in legacy model_settings.json, got {type(parsed).__name__}"
                        )
                    for mid, entry in parsed.items():
                        if isinstance(mid, str) and mid.strip() and isinstance(entry, Mapping):
                            if mid not in self._data.model_settings:
                                self._data.model_settings[mid] = normalize_model_settings(entry)
                    self._data.migrated_legacy_model_settings = True
                    changed = True
                except Exception as exc:
                    self._record_error(
                        "migrate_legacy_model_settings",
                        exc,
                        f"Failed to migrate {self.legacy_settings_path}",
                    )
            else:
                self._data.migrated_legacy_model_settings = True

        # 2) One-time migration from QSettings("MagicMirror", "MagicMirror") export/last_dir/* keys.
        if not self._data.migrated_legacy_qsettings_exports:
            try:
                qs = self._legacy_qsettings
                if qs is None:
                    from PySide6.QtCore import QSettings

                    qs = QSettings(_LEGACY_QSETTINGS_ORG, _LEGACY_QSETTINGS_APP)

                discovered_categories = set(_KNOWN_EXPORT_CATEGORIES)
                try:
                    for key in qs.allKeys():
                        if isinstance(key, str) and key.startswith(_LEGACY_EXPORT_PREFIX):
                            cat = key[len(_LEGACY_EXPORT_PREFIX):].strip()
                            if cat:
                                discovered_categories.add(cat)
                except Exception:
                    pass

                migrated_any = False
                for cat in sorted(discovered_categories):
                    val = qs.value(f"{_LEGACY_EXPORT_PREFIX}{cat}", "", type=str)
                    if isinstance(val, str) and val.strip() and cat not in self._data.export_dirs:
                        self._data.export_dirs[cat] = val.strip()
                        migrated_any = True

                self._data.migrated_legacy_qsettings_exports = True
                if migrated_any:
                    changed = True
            except Exception as exc:
                self._record_error(
                    "migrate_legacy_qsettings",
                    exc,
                    "Failed to migrate legacy QSettings export directories",
                )

        return changed

    def save(self) -> bool:
        """Atomically persist settings to disk via a same-directory temp file and os.replace."""
        self.last_error = None
        if self._in_memory or self.path is None:
            return True

        tmp_path: Path | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(self._data.to_dict(), indent=2, sort_keys=True) + "\n"
            fd, raw_tmp = tempfile.mkstemp(
                dir=str(self.path.parent),
                prefix=f".{self.path.name}.",
                suffix=".tmp",
            )
            tmp_path = Path(raw_tmp)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.path)
            tmp_path = None
            return True
        except Exception as exc:
            self._record_error("save", exc, f"Failed to save settings to {self.path}")
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass
            return False

    # ------------------------------------------------------------------
    # Typed Accessors
    # ------------------------------------------------------------------

    def get_model_settings(self, model_id: str) -> dict[str, Any]:
        """Return a shallow copy of canonical validated settings for *model_id* (or {})."""
        if not model_id:
            return {}
        entry = self._data.model_settings.get(model_id)
        return dict(entry) if isinstance(entry, dict) else {}

    def has_model_settings(self, model_id: str) -> bool:
        return bool(model_id) and model_id in self._data.model_settings

    def set_model_settings(self, model_id: str, settings: Mapping[str, Any]) -> bool:
        """Validate, normalize, store, and atomically persist per-model generation settings."""
        if not model_id:
            return False
        self._data.model_settings[model_id] = normalize_model_settings(settings)
        return self.save()

    def get_export_dir(self, category: str) -> str:
        """Return the saved export directory string for *category*, or '' if unset."""
        if not category:
            return ""
        return str(self._data.export_dirs.get(category, ""))

    def set_export_dir(self, category: str, directory: str | Path) -> bool:
        """Store and atomically persist the remembered export directory for *category*."""
        if not category or not directory:
            return False
        self._data.export_dirs[str(category)] = str(directory)
        return self.save()

    def get_guard_policy(self) -> GuardPolicySettings:
        """Return a copy of the persisted System Guard policy settings."""
        return GuardPolicySettings(
            enabled=self._data.guard_policy.enabled,
            min_vram_free_gb=self._data.guard_policy.min_vram_free_gb,
            min_ram_avail_gb=self._data.guard_policy.min_ram_avail_gb,
            emergency_vram_free_gb=self._data.guard_policy.emergency_vram_free_gb,
            max_other_gpu_busy_pct=self._data.guard_policy.max_other_gpu_busy_pct,
        )

    def apply_guard_policy(self, policy: GuardPolicy) -> None:
        """Apply persisted System Guard settings onto a live GuardPolicy instance."""
        self._data.guard_policy.apply_to_policy(policy)

    def set_guard_policy(self, policy: GuardPolicy | GuardPolicySettings) -> bool:
        """Store and atomically persist System Guard policy settings."""
        if isinstance(policy, GuardPolicySettings):
            self._data.guard_policy = GuardPolicySettings.from_dict(policy.to_dict())
        else:
            self._data.guard_policy = GuardPolicySettings.from_policy(policy)
        return self.save()

    def get_model_hub_dest_dir(self) -> str:
        """Return the persisted Model Hub destination directory, or '' if unset."""
        return str(self._data.model_hub_dest_dir or "")

    def set_model_hub_dest_dir(self, directory: str | Path) -> bool:
        """Store and atomically persist the Model Hub destination directory."""
        self._data.model_hub_dest_dir = str(directory or "").strip()
        return self.save()


_SHARED_SETTINGS_STORE: AppSettingsStore | None = None


def get_shared_settings_store() -> AppSettingsStore:
    """Return the process-wide shared AppSettingsStore instance."""
    global _SHARED_SETTINGS_STORE
    if _SHARED_SETTINGS_STORE is None:
        _SHARED_SETTINGS_STORE = AppSettingsStore()
    return _SHARED_SETTINGS_STORE


def set_shared_settings_store(store: AppSettingsStore | None) -> None:
    """Override or clear the process-wide shared AppSettingsStore instance."""
    global _SHARED_SETTINGS_STORE
    _SHARED_SETTINGS_STORE = store


class _LegacyDictSettingsStore(AppSettingsStore):
    """In-memory adapter backing legacy ``(saved_dict, save_cb)`` tab constructors."""

    def __init__(
        self,
        legacy_dict: dict[str, Any],
        save_cb: Any = None,
    ) -> None:
        super().__init__(path=None, migrate_legacy=False, auto_load=False, in_memory=True)
        self._legacy_dict = legacy_dict
        self._legacy_save_cb = save_cb if callable(save_cb) else None
        for mid, raw in legacy_dict.items():
            if isinstance(mid, str) and isinstance(raw, Mapping):
                self._data.model_settings[mid] = normalize_model_settings(raw)

    def get_model_settings(self, model_id: str) -> dict[str, Any]:
        if not model_id:
            return {}
        raw = self._legacy_dict.get(model_id)
        if isinstance(raw, Mapping):
            merged = dict(raw)
            merged.update(normalize_model_settings(raw))
            return merged
        return super().get_model_settings(model_id)

    def has_model_settings(self, model_id: str) -> bool:
        return bool(model_id) and (
            model_id in self._legacy_dict or model_id in self._data.model_settings
        )

    def set_model_settings(self, model_id: str, settings: Mapping[str, Any]) -> bool:
        if not model_id:
            return False
        norm = normalize_model_settings(settings)
        self._data.model_settings[model_id] = norm
        self._legacy_dict[model_id] = dict(norm)
        if self._legacy_save_cb is not None:
            self._legacy_save_cb()
        return True


def coerce_tab_settings_args(
    settings_store: AppSettingsStore | Mapping[str, Any] | None,
    parent: Any = None,
    *,
    save_settings_cb: Any = None,
) -> tuple[AppSettingsStore, Any]:
    """Normalize both typed ``(settings_store, parent)`` and legacy ``(dict, save_cb)`` args."""
    cb = save_settings_cb
    actual_parent = parent
    if callable(parent):
        cb = parent
        actual_parent = None
    if isinstance(settings_store, AppSettingsStore):
        return settings_store, actual_parent
    if isinstance(settings_store, dict):
        return _LegacyDictSettingsStore(settings_store, save_cb=cb), actual_parent
    if isinstance(settings_store, Mapping):
        return _LegacyDictSettingsStore(dict(settings_store), save_cb=cb), actual_parent
    return AppSettingsStore.in_memory(), actual_parent
