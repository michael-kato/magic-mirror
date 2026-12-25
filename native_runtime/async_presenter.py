"""
Shared asynchronous pinned-memory preview presenters for both native and Diffusers pipelines.

Moves D2H uint8 tensor copies, PIL image construction, and UI event emission off the
denoising thread using bounded pinned host buffer pools and torch.cuda.Event synchronization.
"""
from __future__ import annotations

import collections
import threading
from collections.abc import Callable
from typing import Any

import torch
from PIL import Image


class _BaseAsyncPresenter:
    """
    Shared bounded pinned host buffer pool and CUDA event synchronization helpers.

    Enforces strict slot, shape, and total byte caps so repeated runs or changing
    resolutions never leak pinned host memory, and guarantees pinned buffers are
    only recycled after their recorded CUDA/ROCm event has completed.
    """

    _MAX_BUFFERS_PER_SHAPE = 2
    _MAX_POOL_SHAPES = 2
    _MAX_POOL_BYTES = 128 * 1024 * 1024

    def __init__(
        self,
        emit_fn: Callable[[dict[str, Any]], None],
        cancel_event: Any = None,
    ) -> None:
        self._emit_fn = emit_fn
        self._cancel_event = cancel_event
        self._cond = threading.Condition()
        self._stop = False
        self._closed = False
        self._pool_lock = threading.Lock()
        self._pinned_pool: dict[tuple[int, ...], list[torch.Tensor]] = {}
        self._pool_bytes = 0

    def _is_cancelled(self) -> bool:
        return self._cancel_event is not None and bool(self._cancel_event.is_set())

    @staticmethod
    def _buf_bytes(buf: torch.Tensor) -> int:
        return int(buf.numel() * buf.element_size())

    def _acquire_pinned(self, shape: tuple[int, ...]) -> torch.Tensor:
        with self._pool_lock:
            bufs = self._pinned_pool.get(shape)
            if bufs:
                buf = bufs.pop()
                self._pool_bytes = max(0, self._pool_bytes - self._buf_bytes(buf))
                return buf
        return torch.empty(shape, dtype=torch.uint8, pin_memory=True)

    def _release_pinned(self, buf: torch.Tensor) -> None:
        shape = tuple(buf.shape)
        nbytes = self._buf_bytes(buf)
        if nbytes > self._MAX_POOL_BYTES:
            return
        with self._pool_lock:
            if self._closed:
                return
            if shape not in self._pinned_pool:
                while len(self._pinned_pool) >= self._MAX_POOL_SHAPES:
                    oldest = next(iter(self._pinned_pool))
                    removed = self._pinned_pool.pop(oldest, [])
                    for r in removed:
                        self._pool_bytes = max(0, self._pool_bytes - self._buf_bytes(r))
                self._pinned_pool[shape] = []
            bufs = self._pinned_pool[shape]
            if len(bufs) >= self._MAX_BUFFERS_PER_SHAPE:
                return
            while self._pool_bytes + nbytes > self._MAX_POOL_BYTES and self._pinned_pool:
                oldest = next(iter(self._pinned_pool))
                obufs = self._pinned_pool[oldest]
                if obufs:
                    evicted = obufs.pop(0)
                    self._pool_bytes = max(0, self._pool_bytes - self._buf_bytes(evicted))
                if not obufs:
                    self._pinned_pool.pop(oldest, None)
            self._pinned_pool.setdefault(shape, []).append(buf)
            self._pool_bytes += nbytes

    def _sync_and_release_item(self, item: tuple[Any, Any, dict[str, Any], bool]) -> None:
        payload, ready, _ev, is_pooled = item
        if ready is not None:
            try:
                ready.synchronize()
            except Exception:
                pass
        if is_pooled and isinstance(payload, torch.Tensor):
            self._release_pinned(payload)

    def _prepare_gpu_item(
        self, u8_gpu: torch.Tensor, ev_meta: dict[str, Any]
    ) -> tuple[Any, Any, dict[str, Any], bool]:
        if u8_gpu.device.type == "cuda":
            if hasattr(u8_gpu, "is_contiguous") and not u8_gpu.is_contiguous():
                u8_gpu = u8_gpu.contiguous()
            cpu_buf = self._acquire_pinned(tuple(u8_gpu.shape))
            try:
                cpu_buf.copy_(u8_gpu, non_blocking=True)
                ready = torch.cuda.Event()
                ready.record()
            except Exception:
                self._release_pinned(cpu_buf)
                raise
            return (cpu_buf, ready, ev_meta, True)
        return (u8_gpu, None, ev_meta, False)

    @staticmethod
    def _tensor_to_numpy(payload: torch.Tensor) -> Any:
        if payload.device.type == "cpu":
            return payload.numpy()
        return payload.detach().cpu().numpy()

    def _finalize_pool_after_join(self, thread: threading.Thread) -> None:
        thread.join(timeout=10.0)
        if thread.is_alive():
            return
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        with self._pool_lock:
            self._closed = True
            self._pinned_pool.clear()
            self._pool_bytes = 0


class _AsyncFramePresenter(_BaseAsyncPresenter):
    """
    Zero-blocking FIFO background image presenter thread:
      - Overlaps D2H uint8 copy + PIL wrap + UI emit with the GPU launching the next step
      - Preserves every submitted image step in strict FIFO order (zero dropped timeline steps)
      - Uses a byte-bounded pinned host buffer pool (max 2 buffers/shape, max 2 shapes, max 128 MiB)
      - Drops pending work cleanly on cancellation or flush(drop_pending=True)
    """

    def __init__(
        self,
        emit_fn: Callable[[dict[str, Any]], None],
        cancel_event: Any = None,
    ) -> None:
        super().__init__(emit_fn=emit_fn, cancel_event=cancel_event)
        self._queue: collections.deque[tuple[Any, Any, dict[str, Any], bool]] = collections.deque()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _enqueue(self, item: tuple[Any, Any, dict[str, Any], bool]) -> None:
        dropped: tuple[Any, Any, dict[str, Any], bool] | None = None
        with self._cond:
            if self._stop or self._is_cancelled():
                dropped = item
            else:
                self._queue.append(item)
                self._cond.notify()
        if dropped is not None:
            self._sync_and_release_item(dropped)

    def submit_gpu_uint8(self, u8_gpu: torch.Tensor, ev_meta: dict[str, Any]) -> None:
        if self._stop or self._is_cancelled():
            return
        item = self._prepare_gpu_item(u8_gpu, ev_meta)
        self._enqueue(item)

    def submit_pils(self, pils: list[Image.Image], ev_meta: dict[str, Any]) -> None:
        if self._stop or self._is_cancelled():
            return
        self._enqueue((pils, None, ev_meta, False))

    def flush(self, *, drop_pending: bool = False) -> None:
        dropped_items: list[tuple[Any, Any, dict[str, Any], bool]] = []
        with self._cond:
            if self._stop:
                return
            should_drop = drop_pending or self._is_cancelled()
            if should_drop and self._queue:
                dropped_items = list(self._queue)
                self._queue.clear()
            self._stop = True
            self._cond.notify_all()
        for item in dropped_items:
            self._sync_and_release_item(item)
        self._finalize_pool_after_join(self._thread)

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._stop:
                    self._cond.wait()
                if not self._queue and self._stop:
                    return
                item = self._queue.popleft()
            payload, ready, ev, is_pooled = item
            synced = ready is None
            try:
                if self._is_cancelled():
                    if not synced and ready is not None:
                        ready.synchronize()
                        synced = True
                    if is_pooled and isinstance(payload, torch.Tensor):
                        self._release_pinned(payload)
                        is_pooled = False
                    continue
                if not synced and ready is not None:
                    ready.synchronize()
                    synced = True
                if isinstance(payload, torch.Tensor):
                    arr = self._tensor_to_numpy(payload)
                    # Image.fromarray copies pixel bytes into Pillow's own buffer, so payload can be recycled safely
                    if arr.ndim == 4 and arr.shape[-1] == 3:
                        pils = [Image.fromarray(arr[i], mode="RGB") for i in range(arr.shape[0])]
                    else:
                        pils = [Image.fromarray(arr[i]) for i in range(arr.shape[0])]
                    if is_pooled:
                        self._release_pinned(payload)
                        is_pooled = False
                else:
                    pils = payload
                if self._is_cancelled():
                    continue
                ev["pil_images"] = pils
                if self._is_cancelled():
                    continue
                self._emit_fn(ev)
            except Exception:
                if not synced and ready is not None:
                    try:
                        ready.synchronize()
                    except Exception:
                        pass
                if is_pooled and isinstance(payload, torch.Tensor):
                    self._release_pinned(payload)


class _AsyncVideoFramePresenter(_BaseAsyncPresenter):
    """
    Zero-blocking background video preview presenter:
      - Copies 5D (B, T, H, W, 3) uint8 CUDA tensors into a byte-bounded pinned host buffer
        pool (max 2 buffers/shape, max 2 shapes, max 128 MiB total) with non_blocking=True +
        torch.cuda.Event sync
      - Coalesces queued previews to the latest item (synchronizing dropped events before
        recycling their pinned buffers so ROCm/CUDA D2H transfers never race buffer reuse)
      - Builds PIL frame lists and emits UI events off the denoising thread
    """

    def __init__(
        self,
        emit_fn: Callable[[dict[str, Any]], None],
        cancel_event: Any = None,
    ) -> None:
        super().__init__(emit_fn=emit_fn, cancel_event=cancel_event)
        self._pending: tuple[Any, Any, dict[str, Any], bool] | None = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _enqueue(self, item: tuple[Any, Any, dict[str, Any], bool]) -> None:
        dropped: tuple[Any, Any, dict[str, Any], bool] | None = None
        with self._cond:
            if self._stop:
                dropped = item
            else:
                dropped = self._pending
                self._pending = item
                self._cond.notify()
        if dropped is not None:
            self._sync_and_release_item(dropped)

    def submit_gpu_uint8(self, u8_gpu: torch.Tensor, ev_meta: dict[str, Any]) -> None:
        if self._stop or self._is_cancelled():
            return
        item = self._prepare_gpu_item(u8_gpu, ev_meta)
        self._enqueue(item)

    def submit_pil_videos(self, pil_videos: list[list[Image.Image]], ev_meta: dict[str, Any]) -> None:
        if self._stop or self._is_cancelled():
            return
        self._enqueue((pil_videos, None, ev_meta, False))

    def flush(self, *, drop_pending: bool = False) -> None:
        dropped: tuple[Any, Any, dict[str, Any], bool] | None = None
        with self._cond:
            if self._stop:
                return
            should_drop = drop_pending or self._is_cancelled()
            if should_drop and self._pending is not None:
                dropped = self._pending
                self._pending = None
            self._stop = True
            self._cond.notify_all()
        if dropped is not None:
            self._sync_and_release_item(dropped)
        self._finalize_pool_after_join(self._thread)

    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._pending is None and self._stop:
                    return
                item = self._pending
                self._pending = None
            payload, ready, ev, is_pooled = item
            synced = ready is None
            try:
                if self._is_cancelled():
                    if not synced and ready is not None:
                        ready.synchronize()
                        synced = True
                    if is_pooled and isinstance(payload, torch.Tensor):
                        self._release_pinned(payload)
                        is_pooled = False
                    continue
                if not synced and ready is not None:
                    ready.synchronize()
                    synced = True
                if isinstance(payload, torch.Tensor):
                    arr = self._tensor_to_numpy(payload)
                    # Image.fromarray copies pixel bytes into Pillow's own buffer, so payload can be recycled safely
                    vids = [
                        [Image.fromarray(arr[bi, fi], mode="RGB") for fi in range(arr.shape[1])]
                        for bi in range(arr.shape[0])
                    ]
                    if is_pooled:
                        self._release_pinned(payload)
                        is_pooled = False
                else:
                    vids = payload
                if self._is_cancelled():
                    continue
                ev["pil_videos"] = vids
                if self._is_cancelled():
                    continue
                self._emit_fn(ev)
            except Exception:
                if not synced and ready is not None:
                    try:
                        ready.synchronize()
                    except Exception:
                        pass
                if is_pooled and isinstance(payload, torch.Tensor):
                    self._release_pinned(payload)
