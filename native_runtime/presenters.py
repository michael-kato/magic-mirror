"""VAE tensor-to-PIL conversion helpers and zero-blocking async GPU frame/video presenters."""
from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from typing import Any

import torch
from PIL import Image


def _vae_video_to_pils(dec: torch.Tensor) -> list[list[Image.Image]]:
    # dec: (B, 3, T, H, W) in [-1, 1] -> list[batch][frame]
    arr = ((dec.float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).permute(0, 2, 3, 4, 1).cpu().numpy()
    return [[Image.fromarray(arr[bi, fi], mode="RGB") for fi in range(arr.shape[1])] for bi in range(arr.shape[0])]


def _vae_tensor_to_uint8_gpu(dec: torch.Tensor) -> torch.Tensor:
    """Full-precision FP32 -> rounded uint8 HWC conversion on GPU (zero BF16 gradient banding)."""
    img = dec[:, :, 0] if dec.ndim == 5 else dec
    return img.float().clamp_(-1.0, 1.0).add_(1.0).mul_(127.5).round_().to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def _vae_tensor_to_pils(dec: torch.Tensor) -> list[Image.Image]:
    arr = _vae_tensor_to_uint8_gpu(dec).cpu().numpy()
    return [Image.fromarray(arr[i], mode="RGB") for i in range(arr.shape[0])]


class _AsyncFramePresenter:
    """
    Zero-blocking background presenter thread: overlaps D2H uint8 copy + PIL wrap + Qt emit
    with the GPU launching the very next DiT step immediately!
    """

    def __init__(self, emit_fn: Callable[[dict[str, Any]], None]) -> None:
        self._emit_fn = emit_fn
        self._q: queue.Queue[Any] = queue.Queue()
        # 2-slot reusable pinned host buffer pool per shape avoids repeated hipHostMalloc/cudaHostAlloc stalls
        self._pool_lock = threading.Lock()
        self._pinned_pool: dict[tuple[int, ...], list[torch.Tensor]] = {}
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _acquire_pinned(self, shape: tuple[int, ...]) -> torch.Tensor:
        with self._pool_lock:
            bufs = self._pinned_pool.get(shape)
            if bufs:
                return bufs.pop()
        return torch.empty(shape, dtype=torch.uint8, pin_memory=True)

    def _release_pinned(self, buf: torch.Tensor) -> None:
        shape = tuple(buf.shape)
        with self._pool_lock:
            bufs = self._pinned_pool.setdefault(shape, [])
            if len(bufs) < 2:
                bufs.append(buf)
                # Keep pool bounded across changing progressive resolutions
                if len(self._pinned_pool) > 4:
                    oldest = next(iter(self._pinned_pool))
                    if oldest != shape:
                        self._pinned_pool.pop(oldest, None)

    def submit_gpu_uint8(self, u8_gpu: torch.Tensor, ev_meta: dict[str, Any]) -> None:
        if u8_gpu.device.type == "cuda":
            cpu_buf = self._acquire_pinned(tuple(u8_gpu.shape))
            cpu_buf.copy_(u8_gpu, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record()
            self._q.put((cpu_buf, ready, ev_meta, True))
        else:
            self._q.put((u8_gpu, None, ev_meta, False))

    def submit_pils(self, pils: list[Image.Image], ev_meta: dict[str, Any]) -> None:
        self._q.put((pils, None, ev_meta, False))

    def flush(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=10.0)
        with self._pool_lock:
            self._pinned_pool.clear()

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            payload, ready, ev, is_pooled = item
            try:
                if ready is not None:
                    ready.synchronize()
                if isinstance(payload, torch.Tensor):
                    arr = payload.numpy()
                    # Image.fromarray copies pixel bytes into Pillow's own buffer, so payload can be recycled safely
                    pils = [Image.fromarray(arr[i], mode="RGB") for i in range(arr.shape[0])]
                    if is_pooled:
                        self._release_pinned(payload)
                        is_pooled = False
                else:
                    pils = payload
                ev["pil_images"] = pils
                self._emit_fn(ev)
            except Exception:
                if is_pooled and isinstance(payload, torch.Tensor):
                    self._release_pinned(payload)


class _AsyncVideoFramePresenter:
    """
    Zero-blocking background video preview presenter:
      - Copies 5D (B, T, H, W, 3) uint8 CUDA tensors into a byte-bounded pinned host buffer
        pool (max 2 buffers/shape, max 2 shapes, max 128 MiB total) with non_blocking=True +
        torch.cuda.Event sync
      - Coalesces queued previews to the latest item (synchronizing dropped events before
        recycling their pinned buffers so ROCm/CUDA D2H transfers never race buffer reuse)
      - Builds PIL frame lists and emits UI events off the denoising thread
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
        self._pending: tuple[Any, Any, dict[str, Any], bool] | None = None
        self._stop = False
        self._closed = False
        self._pool_lock = threading.Lock()
        self._pinned_pool: dict[tuple[int, ...], list[torch.Tensor]] = {}
        self._pool_bytes = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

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
            old_payload, old_ready, _old_ev, old_pooled = dropped
            if old_ready is not None:
                try:
                    old_ready.synchronize()
                except Exception:
                    pass
            if old_pooled and isinstance(old_payload, torch.Tensor):
                self._release_pinned(old_payload)

    def submit_gpu_uint8(self, u8_gpu: torch.Tensor, ev_meta: dict[str, Any]) -> None:
        if self._stop:
            return
        if u8_gpu.device.type == "cuda":
            cpu_buf = self._acquire_pinned(tuple(u8_gpu.shape))
            try:
                cpu_buf.copy_(u8_gpu, non_blocking=True)
                ready = torch.cuda.Event()
                ready.record()
            except Exception:
                self._release_pinned(cpu_buf)
                raise
            self._enqueue((cpu_buf, ready, ev_meta, True))
        else:
            self._enqueue((u8_gpu, None, ev_meta, False))

    def submit_pil_videos(self, pil_videos: list[list[Image.Image]], ev_meta: dict[str, Any]) -> None:
        if self._stop:
            return
        self._enqueue((pil_videos, None, ev_meta, False))

    def flush(self, *, drop_pending: bool = False) -> None:
        dropped: tuple[Any, Any, dict[str, Any], bool] | None = None
        with self._cond:
            if self._stop:
                return
            should_drop = drop_pending or (self._cancel_event is not None and self._cancel_event.is_set())
            if should_drop and self._pending is not None:
                dropped = self._pending
                self._pending = None
            self._stop = True
            self._cond.notify_all()
        if dropped is not None:
            old_payload, old_ready, _old_ev, old_pooled = dropped
            if old_ready is not None:
                try:
                    old_ready.synchronize()
                except Exception:
                    pass
            if old_pooled and isinstance(old_payload, torch.Tensor):
                self._release_pinned(old_payload)
        self._thread.join(timeout=10.0)
        if self._thread.is_alive():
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
            try:
                if self._cancel_event is not None and self._cancel_event.is_set():
                    if ready is not None:
                        ready.synchronize()
                    if is_pooled and isinstance(payload, torch.Tensor):
                        self._release_pinned(payload)
                        is_pooled = False
                    continue
                if ready is not None:
                    ready.synchronize()
                if isinstance(payload, torch.Tensor):
                    arr = payload.numpy()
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
                if self._cancel_event is not None and self._cancel_event.is_set():
                    continue
                ev["pil_videos"] = vids
                if self._cancel_event is not None and self._cancel_event.is_set():
                    continue
                self._emit_fn(ev)
            except Exception:
                if is_pooled and isinstance(payload, torch.Tensor):
                    self._release_pinned(payload)


__all__ = [
    "_AsyncFramePresenter",
    "_AsyncVideoFramePresenter",
    "_vae_tensor_to_pils",
    "_vae_tensor_to_uint8_gpu",
    "_vae_video_to_pils",
]
