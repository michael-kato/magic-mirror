"""
Logging configuration and console output utilities for Magic Mirror.

Keeps third-party ML/GUI frameworks (diffusers, transformers, huggingface_hub,
torch, Qt) quiet with concise console output and no automatic log files on disk.
"""
from __future__ import annotations

from collections import deque
import contextlib
from dataclasses import dataclass
from datetime import UTC, datetime
import logging
import os
from pathlib import Path
import re
import sys
import threading
import warnings
from collections.abc import Callable, Iterator, Sequence


_QUIET_LOG_ENV: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "DO_NOT_TRACK": "1",
    "TQDM_DISABLE": "1",
    "DIFFUSERS_VERBOSITY": "error",
    "TRANSFORMERS_VERBOSITY": "error",
    "QT_LOGGING_RULES": "*.debug=false;*.info=false;*.warning=false",
    "PYTHONDONTWRITEBYTECODE": "1",
}

_MAX_DIAGNOSTIC_ENTRIES = 100
_MAX_MESSAGE_LEN = 320

_HOME_UNIX_RE = re.compile(r"/(?:home|Users)/[^/\s'\"]+")
_HOME_WIN_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\\s'\"]+")
_PROMPT_KV_RE = re.compile(
    r"""(?i)\b(negative_prompt|character_prompt|panel_prompts|prompt)\s*([=:])\s*(?:"[^"]*"|'[^']*'|\[[^\]]*\]|[^,\n;]+)""",
)


@dataclass(frozen=True)
class DiagnosticEntry:
    timestamp: str
    source: str
    level: str
    category: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "timestamp": self.timestamp,
            "source": self.source,
            "level": self.level,
            "category": self.category,
            "message": self.message,
        }


_DIAGNOSTIC_LOCK = threading.Lock()
_DIAGNOSTIC_BUFFER: deque[DiagnosticEntry] = deque(maxlen=_MAX_DIAGNOSTIC_ENTRIES)
_UI_ERROR_CALLBACK: Callable[[str, str], None] | None = None
_HOOK_LOCAL = threading.local()


def sanitize_message(text: str, extra_redactions: Sequence[str] = ()) -> str:
    """Strip local home directory prefixes and prompt content from diagnostic text."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    try:
        home_str = str(Path.home())
        if home_str and len(home_str) > 1:
            cleaned = cleaned.replace(home_str, "~")
    except Exception:
        pass
    cleaned = _HOME_UNIX_RE.sub("~", cleaned)
    cleaned = _HOME_WIN_RE.sub("~", cleaned)
    cleaned = _PROMPT_KV_RE.sub(r"\1\2<redacted>", cleaned)
    for secret in extra_redactions:
        s = str(secret or "").strip()
        if len(s) >= 3:
            cleaned = cleaned.replace(s, "<redacted>")
    cleaned = " ".join(cleaned.splitlines()).strip()
    if len(cleaned) > _MAX_MESSAGE_LEN:
        cleaned = cleaned[: _MAX_MESSAGE_LEN - 1].rstrip() + "…"
    return cleaned


def record_diagnostic(
    source: str,
    category: str,
    message: str,
    *,
    level: str = "error",
    extra_redactions: Sequence[str] = (),
) -> DiagnosticEntry:
    """Append a sanitized diagnostic record to the bounded in-memory ring buffer."""
    entry = DiagnosticEntry(
        timestamp=datetime.now(UTC).strftime("%H:%M:%SZ"),
        source=str(source or "app"),
        level=str(level or "error"),
        category=str(category or "Error"),
        message=sanitize_message(message, extra_redactions=extra_redactions),
    )
    with _DIAGNOSTIC_LOCK:
        _DIAGNOSTIC_BUFFER.append(entry)
    return entry


def get_diagnostic_entries(limit: int | None = None) -> list[dict[str, str]]:
    """Return recent sanitized diagnostic entries from memory (never reads/writes disk)."""
    with _DIAGNOSTIC_LOCK:
        items = list(_DIAGNOSTIC_BUFFER)
    if limit is not None and limit >= 0:
        items = items[-limit:] if limit > 0 else []
    return [entry.to_dict() for entry in items]


def clear_diagnostic_entries() -> None:
    """Clear the in-memory diagnostic ring buffer."""
    with _DIAGNOSTIC_LOCK:
        _DIAGNOSTIC_BUFFER.clear()


def format_diagnostics_summary(limit: int = 8) -> str:
    """Format recent in-memory diagnostic entries for clipboard copying."""
    entries = get_diagnostic_entries(limit=limit)
    if not entries:
        return ""
    lines = []
    for e in entries:
        msg_part = f": {e['message']}" if e["message"] else ""
        lines.append(f"[{e['timestamp']}] {e['source']}/{e['level']} ({e['category']}){msg_part}")
    return "\n".join(lines)


def register_ui_error_callback(callback: Callable[[str, str], None] | None) -> None:
    """Register (or clear) a callback invoked on unexpected UI exceptions or Qt critical messages."""
    global _UI_ERROR_CALLBACK
    with _DIAGNOSTIC_LOCK:
        _UI_ERROR_CALLBACK = callback


def _notify_ui_error(category: str, sanitized_msg: str) -> None:
    if getattr(_HOOK_LOCAL, "active", False):
        return
    with _DIAGNOSTIC_LOCK:
        cb = _UI_ERROR_CALLBACK
    if cb is None:
        return
    _HOOK_LOCAL.active = True
    try:
        cb(category, sanitized_msg)
    except Exception:
        pass
    finally:
        _HOOK_LOCAL.active = False


def configure_logging_env() -> None:
    """Apply quiet-logging, offline, and no-progress-bar environment defaults."""
    for key, val in _QUIET_LOG_ENV.items():
        os.environ[key] = val


def _concise_excepthook(exc_type: type[BaseException], exc_val: BaseException, _exc_tb: object) -> None:
    """Record a sanitized exception summary in memory, notify UI if active, and keep stderr concise."""
    entry = record_diagnostic("excepthook", exc_type.__name__, str(exc_val or ""), level="error")
    try:
        sys.stderr.write(f"[error] {exc_type.__name__}\n")
        sys.stderr.flush()
    except Exception:
        pass
    if not issubclass(exc_type, KeyboardInterrupt):
        _notify_ui_error(exc_type.__name__, entry.message)


_THIRD_PARTY_USER_WARNING_MODULES: tuple[str, ...] = (
    r"^diffusers(\.|$)",
    r"^transformers(\.|$)",
    r"^huggingface_hub(\.|$)",
    r"^torch(\.|$)",
    r"^accelerate(\.|$)",
)


def silence_third_party_loggers() -> None:
    """Silence stdlib and third-party ML library loggers without altering Python warning filters."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    root.addHandler(logging.NullHandler())
    root.setLevel(logging.CRITICAL + 1)
    logging.disable(logging.CRITICAL)

    for logger_obj in list(logging.Logger.manager.loggerDict.values()):
        if isinstance(logger_obj, logging.Logger):
            for handler in list(logger_obj.handlers):
                logger_obj.removeHandler(handler)
                try:
                    handler.close()
                except Exception:
                    pass
            logger_obj.addHandler(logging.NullHandler())
            logger_obj.setLevel(logging.CRITICAL + 1)
            logger_obj.propagate = False

    for mod_name in ("diffusers.utils.logging", "transformers.utils.logging"):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for fn_name in ("disable_progress_bar", "disable_default_handler", "disable_propagation"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
        set_verb = getattr(mod, "set_verbosity", None)
        if callable(set_verb):
            try:
                set_verb(logging.CRITICAL + 1)
            except Exception:
                pass


def _configure_warning_filters() -> None:
    """Install targeted third-party UserWarning filters unless PYTHONWARNINGS or -W is active."""
    if os.environ.get("PYTHONWARNINGS", "").strip() or sys.warnoptions:
        return
    for module_pattern in _THIRD_PARTY_USER_WARNING_MODULES:
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            module=module_pattern,
        )


def configure_logging() -> None:
    """Configure quiet application and library logging with no file handlers."""
    configure_logging_env()
    sys.dont_write_bytecode = True

    silence_third_party_loggers()
    _configure_warning_filters()

    sys.excepthook = _concise_excepthook


def _qt_message_handler(msg_type: object, _context: object, message: str) -> None:
    """Capture Qt critical/fatal messages into the bounded in-memory buffer without stderr spam."""
    try:
        from PySide6.QtCore import QtMsgType

        if msg_type in (QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
            level = "fatal" if msg_type == QtMsgType.QtFatalMsg else "critical"
            record_diagnostic("qt", f"Qt{level.capitalize()}", str(message or ""), level=level)
    except Exception:
        pass


def install_qt_log_handler() -> None:
    """Silence noisy Qt runtime messages on stderr while recording critical/fatal messages in memory."""
    try:
        from PySide6.QtCore import qInstallMessageHandler

        qInstallMessageHandler(_qt_message_handler)
    except Exception:
        pass


def log_warning(category: str) -> None:
    """Emit a concise warning label to stderr."""
    try:
        sys.stderr.write(f"[warn] {category}\n")
        sys.stderr.flush()
    except Exception:
        pass


@contextlib.contextmanager
def suppress_stdio() -> Iterator[None]:
    """Suppress verbose stdout/stderr output from third-party model loaders."""
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            yield
