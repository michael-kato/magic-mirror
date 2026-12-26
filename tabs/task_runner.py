"""Shared Qt thread-pool async UI task runner with generation tokens and widget lifetime guards."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
import weakref

from PySide6.QtCore import (
    QCoreApplication,
    QObject,
    QRunnable,
    Qt,
    QThread,
    QThreadPool,
    Signal,
    Slot,
)
from shiboken6 import isValid

from error_recovery import RecoveryInfo, map_exception_to_recovery
from logging_utils import record_diagnostic

if TYPE_CHECKING:
    from PIL import Image

__all__ = [
    "UiTaskRunner",
    "get_shared_ui_task_runner",
    "shutdown_qthread",
    "BatchSaveResult",
    "submit_open_image",
    "submit_save_image",
    "submit_save_images_batch",
    "submit_save_text_report",
    "submit_classify_local_model",
]


def _common_module() -> Any:
    from . import common

    return common


@dataclass
class _PendingUiTask:
    task_id: int
    owner_ref: weakref.ref[QObject] | None
    token_key: tuple[int | None, str] | None
    token: int
    on_success: Callable[[Any], None] | None
    on_error: Callable[[Exception], None] | None
    on_finally: Callable[[], None] | None
    runnable: _UiTaskRunnable


class _UiTaskDispatcher(QObject):
    """GUI-thread QObject signal bridge that marshals worker completions back to Qt's event loop."""

    completed = Signal(int, object, object)

    def __init__(self, runner: UiTaskRunner, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._runner = runner
        self.completed.connect(self._on_completed, Qt.ConnectionType.QueuedConnection)

    @Slot(int, object, object)
    def _on_completed(self, task_id: int, result: object, exc: object) -> None:
        self._runner._deliver(task_id, result, exc)


class _UiTaskRunnable(QRunnable):
    """QRunnable wrapper that executes a blocking callable on a worker thread and emits its outcome."""

    def __init__(self, task_id: int, fn: Callable[[], Any], dispatcher: _UiTaskDispatcher) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self._task_id = task_id
        self._fn = fn
        self._dispatcher = dispatcher

    def run(self) -> None:
        result: Any = None
        exc: Exception | None = None
        try:
            result = self._fn()
        except Exception as err:
            exc = err
        try:
            if isValid(self._dispatcher):
                self._dispatcher.completed.emit(self._task_id, result, exc)
        except RuntimeError:
            pass


class UiTaskRunner:
    """Shared QThreadPool-backed async UI task runner with generation tokens and widget lifetime guards."""

    def __init__(self, thread_pool: QThreadPool | None = None) -> None:
        self._pool = thread_pool
        self._dispatcher: _UiTaskDispatcher | None = None
        self._next_task_id: int = 0
        self._inflight: dict[int, _PendingUiTask] = {}
        self._generations: dict[tuple[int | None, str], int] = {}
        self._owner_refs: dict[int, weakref.ref[QObject]] = {}

    def _get_pool(self) -> QThreadPool:
        if self._pool is None:
            pool = QThreadPool.globalInstance()
            if pool.maxThreadCount() < 4:
                pool.setMaxThreadCount(4)
            return pool
        return self._pool

    def _ensure_dispatcher(self) -> _UiTaskDispatcher:
        if self._dispatcher is None or not isValid(self._dispatcher):
            self._dispatcher = _UiTaskDispatcher(self, parent=QCoreApplication.instance())
        return self._dispatcher

    def _cleanup_owner_id(self, owner_id: int) -> None:
        self._owner_refs.pop(owner_id, None)
        stale_keys = [k for k in self._generations if k[0] == owner_id]
        for k in stale_keys:
            self._generations.pop(k, None)

    def invalidate(self, owner: QObject | None, key: str) -> int:
        """Advance the generation token for (owner, key) so in-flight results for older tokens are dropped."""
        owner_id = id(owner) if owner is not None else None
        token_key = (owner_id, key)
        token = self._generations.get(token_key, 0) + 1
        self._generations[token_key] = token
        return token

    def invalidate_owner(self, owner: QObject) -> None:
        """Advance all generation tokens belonging to owner so any in-flight completions are ignored."""
        owner_id = id(owner)
        for token_key in list(self._generations):
            if token_key[0] == owner_id:
                self._generations[token_key] += 1

    def active_count(self) -> int:
        """Return the number of tasks currently in flight or awaiting GUI-thread delivery."""
        return len(self._inflight)

    def submit(
        self,
        fn: Callable[[], Any],
        *,
        owner: QObject | None = None,
        key: str | None = None,
        on_success: Callable[[Any], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        on_finally: Callable[[], None] | None = None,
    ) -> int:
        """Run ``fn`` on the Qt thread pool and deliver callbacks onto the GUI thread."""
        dispatcher = self._ensure_dispatcher()

        owner_id: int | None = None
        owner_ref: weakref.ref[QObject] | None = None
        if owner is not None:
            owner_id = id(owner)
            existing_ref = self._owner_refs.get(owner_id)
            if existing_ref is None or existing_ref() is not owner:
                owner_ref = weakref.ref(owner, lambda _ref, oid=owner_id: self._cleanup_owner_id(oid))
                self._owner_refs[owner_id] = owner_ref
            else:
                owner_ref = existing_ref

        token_key: tuple[int | None, str] | None = None
        token = 0
        if key is not None:
            token_key = (owner_id, key)
            token = self._generations.get(token_key, 0) + 1
            self._generations[token_key] = token

        self._next_task_id += 1
        task_id = self._next_task_id
        runnable = _UiTaskRunnable(task_id, fn, dispatcher)
        self._inflight[task_id] = _PendingUiTask(
            task_id=task_id,
            owner_ref=owner_ref,
            token_key=token_key,
            token=token,
            on_success=on_success,
            on_error=on_error,
            on_finally=on_finally,
            runnable=runnable,
        )
        self._get_pool().start(runnable)
        return task_id

    def _deliver(self, task_id: int, result: object, exc: object) -> None:
        task = self._inflight.pop(task_id, None)
        if task is None:
            return

        if task.owner_ref is not None:
            owner = task.owner_ref()
            if owner is None or not isValid(owner):
                return

        if task.token_key is not None and self._generations.get(task.token_key) != task.token:
            return

        try:
            if exc is not None:
                if task.on_error is not None and isinstance(exc, Exception):
                    task.on_error(exc)
            else:
                if task.on_success is not None:
                    task.on_success(result)
        finally:
            if task.on_finally is not None:
                if task.owner_ref is None:
                    task.on_finally()
                else:
                    owner = task.owner_ref()
                    if owner is not None and isValid(owner):
                        task.on_finally()


_SHARED_UI_TASK_RUNNER: UiTaskRunner | None = None


def get_shared_ui_task_runner() -> UiTaskRunner:
    """Return the process-wide shared Qt thread-pool UI task runner."""
    global _SHARED_UI_TASK_RUNNER
    if _SHARED_UI_TASK_RUNNER is None:
        _SHARED_UI_TASK_RUNNER = UiTaskRunner()
    return _SHARED_UI_TASK_RUNNER


def _is_qt_object_valid(obj: object) -> bool:
    try:
        return bool(isValid(obj))
    except TypeError:
        return True


def shutdown_qthread(
    thread: QThread | None,
    timeout_ms: int,
    cancel_fn: Callable[[], None] | None = None,
) -> bool:
    """Gracefully stop a QThread, detaching it on timeout to avoid Qt destruction aborts.

    Returns ``True`` if the thread is already stopped or exited cleanly within ``timeout_ms``,
    and ``False`` if it timed out and was detached with ``setParent(None)`` and ``deleteLater``.
    """
    if cancel_fn is not None:
        try:
            cancel_fn()
        except Exception as exc:
            record_diagnostic("thread_shutdown", type(exc).__name__, str(exc), level="warning")

    if thread is None or not _is_qt_object_valid(thread):
        return True
    if not thread.isRunning():
        return True

    thread.quit()
    if thread.wait(max(0, int(timeout_ms))):
        return True

    record_diagnostic(
        "thread_shutdown",
        "ThreadShutdownTimeout",
        f"Detaching {type(thread).__name__} after {timeout_ms}ms timeout",
        level="warning",
    )
    thread.setParent(None)
    thread.finished.connect(thread.deleteLater)
    return False


@dataclass
class BatchSaveResult:
    """Summary returned by ``submit_save_images_batch`` after saving a snapshot of tiles."""

    saved_count: int
    failed_count: int
    total_count: int
    first_error: RecoveryInfo | None = None


def submit_open_image(
    path: str | Path,
    *,
    owner: QObject | None = None,
    key: str | None = None,
    convert_rgb: bool = True,
    open_fn: Callable[..., tuple[Image.Image | None, RecoveryInfo | None]] | None = None,
    on_success: Callable[[Image.Image], None] | None = None,
    on_error: Callable[[RecoveryInfo], None] | None = None,
    on_finally: Callable[[], None] | None = None,
    runner: UiTaskRunner | None = None,
) -> int:
    """Decode an image file on the shared UI thread pool and deliver callbacks on the GUI thread."""
    common_mod = _common_module()
    target_path = Path(path)
    loader = open_fn or common_mod.safe_open_image
    task_runner = runner or common_mod.get_shared_ui_task_runner()

    def _work() -> tuple[Image.Image | None, RecoveryInfo | None]:
        return loader(target_path, convert_rgb=convert_rgb)

    def _on_done(result: tuple[Image.Image | None, RecoveryInfo | None]) -> None:
        img, err = result
        if err is not None or img is None:
            if err is not None and on_error is not None:
                on_error(err)
            return
        if on_success is not None:
            on_success(img)

    def _on_exc(exc: Exception) -> None:
        record_diagnostic("file_open", type(exc).__name__, str(exc), level="error")
        info = map_exception_to_recovery(exc, operation="open_image", context={"path": str(target_path)})
        if on_error is not None:
            on_error(info)

    return task_runner.submit(
        _work,
        owner=owner,
        key=key,
        on_success=_on_done,
        on_error=_on_exc,
        on_finally=on_finally,
    )


def submit_save_image(
    img: Image.Image,
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
    owner: QObject | None = None,
    key: str | None = None,
    save_fn: Callable[..., RecoveryInfo | None] | None = None,
    on_success: Callable[[Path], None] | None = None,
    on_error: Callable[[RecoveryInfo], None] | None = None,
    on_finally: Callable[[], None] | None = None,
    runner: UiTaskRunner | None = None,
) -> int:
    """Encode and write a PIL image on the shared UI thread pool and deliver callbacks on the GUI thread."""
    common_mod = _common_module()
    dest = Path(path)
    meta_snapshot = dict(metadata) if metadata is not None else None
    saver = save_fn or common_mod.safe_save_image
    task_runner = runner or common_mod.get_shared_ui_task_runner()

    def _work() -> RecoveryInfo | None:
        return saver(img, dest, metadata=meta_snapshot)

    def _on_done(err: RecoveryInfo | None) -> None:
        if err is not None:
            if on_error is not None:
                on_error(err)
            return
        if on_success is not None:
            on_success(dest)

    def _on_exc(exc: Exception) -> None:
        record_diagnostic("file_save", type(exc).__name__, str(exc), level="error")
        info = map_exception_to_recovery(exc, operation="save_image", context={"path": str(dest)})
        if on_error is not None:
            on_error(info)

    return task_runner.submit(
        _work,
        owner=owner,
        key=key,
        on_success=_on_done,
        on_error=_on_exc,
        on_finally=on_finally,
    )


def submit_save_images_batch(
    items: Sequence[tuple[Image.Image, str | Path, dict[str, Any] | None]],
    *,
    owner: QObject | None = None,
    key: str | None = None,
    save_fn: Callable[..., RecoveryInfo | None] | None = None,
    on_complete: Callable[[BatchSaveResult], None] | None = None,
    on_error: Callable[[Exception], None] | None = None,
    on_finally: Callable[[], None] | None = None,
    runner: UiTaskRunner | None = None,
) -> int:
    """Save a pre-snapshotted sequence of ``(image, path, metadata)`` items on the shared UI thread pool."""
    common_mod = _common_module()
    work_items = [
        (im, Path(dest), dict(meta) if meta is not None else None)
        for im, dest, meta in items
    ]
    saver = save_fn or common_mod.safe_save_image
    task_runner = runner or common_mod.get_shared_ui_task_runner()

    def _work() -> BatchSaveResult:
        saved_count = 0
        failed_count = 0
        first_error: RecoveryInfo | None = None
        for im, dest, meta in work_items:
            try:
                err = saver(im, dest, metadata=meta)
            except Exception as exc:
                record_diagnostic("file_save", type(exc).__name__, str(exc), level="error")
                err = map_exception_to_recovery(exc, operation="save_image", context={"path": str(dest)})
            if err is not None:
                failed_count += 1
                if first_error is None:
                    first_error = err
            else:
                saved_count += 1
        return BatchSaveResult(
            saved_count=saved_count,
            failed_count=failed_count,
            total_count=len(work_items),
            first_error=first_error,
        )

    return task_runner.submit(
        _work,
        owner=owner,
        key=key,
        on_success=on_complete,
        on_error=on_error,
        on_finally=on_finally,
    )


def submit_save_text_report(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    owner: QObject | None = None,
    key: str | None = None,
    write_fn: Callable[[Path, str, str], Any] | None = None,
    on_success: Callable[[Path], None] | None = None,
    on_error: Callable[[RecoveryInfo], None] | None = None,
    on_finally: Callable[[], None] | None = None,
    runner: UiTaskRunner | None = None,
) -> int:
    """Write a text or Markdown report to disk on the shared UI thread pool."""
    common_mod = _common_module()
    dest = Path(path)
    task_runner = runner or common_mod.get_shared_ui_task_runner()

    def _work() -> RecoveryInfo | None:
        try:
            if write_fn is not None:
                write_fn(dest, text, encoding)
            else:
                dest.write_text(text, encoding=encoding)
            return None
        except Exception as exc:
            record_diagnostic("file_save", type(exc).__name__, str(exc), level="error")
            return map_exception_to_recovery(exc, operation="save_report", context={"path": str(dest)})

    def _on_done(err: RecoveryInfo | None) -> None:
        if err is not None:
            if on_error is not None:
                on_error(err)
            return
        if on_success is not None:
            on_success(dest)

    return task_runner.submit(
        _work,
        owner=owner,
        key=key,
        on_success=_on_done,
        on_finally=on_finally,
    )


def submit_classify_local_model(
    path: str | Path,
    *,
    text_encoder_files: Sequence[Path] | None = None,
    vae_files: Sequence[Path] | None = None,
    owner: QObject | None = None,
    key: str | None = None,
    classify_fn: Callable[..., dict[str, Any]] | None = None,
    on_success: Callable[[dict[str, Any]], None] | None = None,
    on_error: Callable[[RecoveryInfo], None] | None = None,
    on_finally: Callable[[], None] | None = None,
    runner: UiTaskRunner | None = None,
) -> int:
    """Classify a local model checkpoint header on the shared UI thread pool."""
    common_mod = _common_module()
    model_path = Path(path)
    te_snapshot = [Path(p) for p in text_encoder_files] if text_encoder_files is not None else None
    vae_snapshot = [Path(p) for p in vae_files] if vae_files is not None else None
    task_runner = runner or common_mod.get_shared_ui_task_runner()

    def _work() -> dict[str, Any]:
        fn = classify_fn
        if fn is None:
            from native_runtime.backend import classify_local_model as fn
        return fn(model_path, text_encoder_files=te_snapshot, vae_files=vae_snapshot)

    def _on_exc(exc: Exception) -> None:
        record_diagnostic("file_open", type(exc).__name__, str(exc), level="error")
        info = map_exception_to_recovery(exc, operation="open_model", context={"path": str(model_path)})
        if on_error is not None:
            on_error(info)

    return task_runner.submit(
        _work,
        owner=owner,
        key=key,
        on_success=on_success,
        on_error=_on_exc,
        on_finally=on_finally,
    )
