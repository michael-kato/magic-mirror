"""
Logging configuration and console output utilities for Magic Mirror.

Keeps third-party ML/GUI frameworks (diffusers, transformers, huggingface_hub,
torch, Qt) quiet with concise console output and no automatic log files on disk.
"""
from __future__ import annotations

import contextlib
import logging
import os
import sys
import warnings
from collections.abc import Iterator


_QUIET_LOG_ENV: dict[str, str] = {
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


def configure_logging_env() -> None:
    """Apply quiet-logging, offline, and no-progress-bar environment defaults."""
    for key, val in _QUIET_LOG_ENV.items():
        os.environ[key] = val


def _concise_excepthook(exc_type: type[BaseException], _exc_val: BaseException, _exc_tb: object) -> None:
    """Write a concise exception summary to stderr."""
    try:
        sys.stderr.write(f"[error] {exc_type.__name__}\n")
        sys.stderr.flush()
    except Exception:
        pass


def configure_logging() -> None:
    """Configure quiet application and library logging with no file handlers."""
    configure_logging_env()
    sys.dont_write_bytecode = True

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

    warnings.filterwarnings("ignore")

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

    sys.excepthook = _concise_excepthook


def install_qt_log_handler() -> None:
    """Silence noisy Qt runtime diagnostic messages on stderr."""
    try:
        from PySide6.QtCore import qInstallMessageHandler

        qInstallMessageHandler(lambda *_args: None)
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
