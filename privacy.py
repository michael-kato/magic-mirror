"""
Privacy & minimal-logging helpers for Magic Mirror / Diffusion Viewer.

Ensures:
- Zero automatic log files, telemetry, or usage artifacts written to disk.
- Third-party libraries (diffusers, transformers, huggingface_hub, torch, ComfyUI, Qt)
  do not log model paths, prompts, seeds, steps, or usage details.
- Any console warnings emitted by the app contain only generic, usage-free labels.
"""
from __future__ import annotations

import contextlib
import logging
import os
import sys
import warnings
from typing import Iterator


_PRIVACY_ENV: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "DO_NOT_TRACK": "1",
    "TQDM_DISABLE": "1",
    "DIFFUSERS_VERBOSITY": "error",
    "TRANSFORMERS_VERBOSITY": "error",
    "QT_LOGGING_RULES": "*.debug=false;*.info=false;*.warning=false",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def configure_privacy_env() -> None:
    """Set offline, no-telemetry, no-progress-bar, and quiet-logging env vars."""
    for key, val in _PRIVACY_ENV.items():
        os.environ[key] = val


from logging_utils import (
    clear_diagnostic_entries,
    get_diagnostic_entries,
    install_qt_log_handler,
    record_diagnostic,
    register_ui_error_callback,
    sanitize_message,
)


def _private_excepthook(exc_type: type[BaseException], exc_val: BaseException, _exc_tb: object) -> None:
    """Record a sanitized in-memory summary and emit only the exception class name to stderr."""
    record_diagnostic("privacy_excepthook", exc_type.__name__, str(exc_val or ""), level="error")
    try:
        sys.stderr.write(f"[error] {exc_type.__name__}\n")
        sys.stderr.flush()
    except Exception:
        pass


def configure_private_logging() -> None:
    """Disable Python & library logging/warnings so usage details are never logged."""
    configure_privacy_env()

    # Prevent writing .pyc files from this point onward as well
    sys.dont_write_bytecode = True

    # Strip all handlers (including any FileHandlers) from the root logger and silence logging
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

    # Silence all existing named loggers and strip any handlers they may have added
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

    # Suppress Python warnings that may include file paths, shapes, or config details
    warnings.filterwarnings("ignore")

    # Silence diffusers / transformers internal loggers and progress bars if loaded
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

    sys.excepthook = _private_excepthook


def install_qt_privacy_handler() -> None:
    """Suppress Qt console/journald output while recording sanitized critical messages in memory."""
    install_qt_log_handler()


def log_generic_warning(category: str) -> None:
    """Emit a fixed, usage-free warning category without paths, prompts, steps, or exception text."""
    try:
        sys.stderr.write(f"[warn] {category}\n")
        sys.stderr.flush()
    except Exception:
        pass


@contextlib.contextmanager
def silent_stdio() -> Iterator[None]:
    """Suppress stdout/stderr from noisy third-party backends (e.g. ComfyUI loader prints)."""
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            yield
