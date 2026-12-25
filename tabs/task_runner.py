"""Shared Qt thread-pool async UI task runner with generation tokens and widget lifetime guards."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
import weakref

from PySide6.QtCore import (
    QCoreApplication,
    QObject,
    QRunnable,
    Qt,
    QThreadPool,
    Signal,
    Slot,
)
from shiboken6 import isValid

__all__ = [
    "UiTaskRunner",
    "get_shared_ui_task_runner",
]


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
