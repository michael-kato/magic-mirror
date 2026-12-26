"""Shared capability, busy, and async-decode guard controller for tab image pickers."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QObject
from PySide6.QtWidgets import QWidget

from error_recovery import RecoveryInfo

from .common import _is_qt_object_valid, submit_open_image
from .task_runner import UiTaskRunner, get_shared_ui_task_runner

__all__ = ["ImageInputGuardController"]


class ImageInputGuardController:
    """Centralizes picker button enablement, async decode tracking, and capability-gated image payloads.

    A registered picker button is enabled if and only if:
    ``(not busy) and supports_image and (not is_decoding)``.
    """

    def __init__(
        self,
        owner: QObject,
        *,
        task_key: str,
        picker_buttons: Sequence[QWidget] = (),
        enabled_tooltip: str | None = None,
        disabled_tooltip: str | None = None,
        supports_image: bool = True,
        busy: bool = False,
        on_sync: Callable[[], None] | None = None,
    ) -> None:
        self._owner = owner
        self._task_key = task_key
        self._picker_buttons: tuple[QWidget, ...] = tuple(picker_buttons)
        self._enabled_tooltip = enabled_tooltip
        self._disabled_tooltip = disabled_tooltip
        self._busy = bool(busy)
        self._supports_image = bool(supports_image)
        self._decoding = False
        self._decode_seq = 0
        self._image: Image.Image | None = None
        self._on_sync = on_sync

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def supports_image(self) -> bool:
        return self._supports_image

    @property
    def is_decoding(self) -> bool:
        return self._decoding

    @property
    def can_pick(self) -> bool:
        return (not self._busy) and self._supports_image and (not self._decoding)

    @property
    def image(self) -> Image.Image | None:
        return self._image

    @image.setter
    def image(self, value: Image.Image | None) -> None:
        self._image = value

    def register_picker_buttons(
        self,
        *buttons: QWidget,
        enabled_tooltip: str | None = None,
        disabled_tooltip: str | None = None,
    ) -> None:
        """Register picker buttons controlled by this guard and sync their initial state."""
        self._picker_buttons = tuple(buttons)
        if enabled_tooltip is not None:
            self._enabled_tooltip = enabled_tooltip
        if disabled_tooltip is not None:
            self._disabled_tooltip = disabled_tooltip
        self.sync()

    def sync(self) -> bool:
        """Recompute picker button enabled state and tooltips from busy, capability, and decode flags."""
        enabled = self.can_pick
        has_tooltips = self._enabled_tooltip is not None or self._disabled_tooltip is not None
        tooltip = (self._enabled_tooltip or "") if self._supports_image else (self._disabled_tooltip or "")
        for btn in self._picker_buttons:
            if not _is_qt_object_valid(btn):
                continue
            btn.setEnabled(enabled)
            if has_tooltips:
                btn.setToolTip(tooltip)
        if self._on_sync is not None:
            self._on_sync()
        return enabled

    def set_busy(self, busy: bool) -> None:
        """Update the tab busy state and resync picker controls."""
        self._busy = bool(busy)
        self.sync()

    def set_supports_image(self, supports_image: bool) -> None:
        """Update model image-input capability and resync picker controls without clearing the staged image."""
        self._supports_image = bool(supports_image)
        self.sync()

    def invalidate_pending(self, *, runner: UiTaskRunner | None = None) -> None:
        """Invalidate any in-flight async image decode for this tab."""
        self._decode_seq += 1
        self._decoding = False
        task_runner = runner or get_shared_ui_task_runner()
        task_runner.invalidate(self._owner, self._task_key)

    def set_image(
        self,
        pil_img: Image.Image,
        *,
        copy_rgb: bool = True,
        runner: UiTaskRunner | None = None,
    ) -> Image.Image:
        """Stage a handed-off or decoded image, invalidating pending decodes and syncing picker guards."""
        self.invalidate_pending(runner=runner)
        stored = pil_img.copy().convert("RGB") if copy_rgb else pil_img
        self._image = stored
        self.sync()
        return stored

    def clear(self, *, runner: UiTaskRunner | None = None) -> None:
        """Invalidate pending decodes, clear the staged image, and resync picker guards."""
        self.invalidate_pending(runner=runner)
        self._image = None
        self.sync()

    def load_file(
        self,
        path: str | Path,
        *,
        convert_rgb: bool = True,
        open_fn: Callable[..., tuple[Image.Image | None, RecoveryInfo | None]] | None = None,
        on_success: Callable[[Image.Image], None] | None = None,
        on_error: Callable[[RecoveryInfo], None] | None = None,
        runner: UiTaskRunner | None = None,
    ) -> int:
        """Decode an image file asynchronously and resync picker guards on completion or failure."""
        self._decode_seq += 1
        seq = self._decode_seq
        self._decoding = True
        self.sync()

        def _handle_success(img: Image.Image) -> None:
            self._image = img
            if on_success is not None:
                on_success(img)

        def _handle_finally() -> None:
            if self._decode_seq == seq:
                self._decoding = False
            self.sync()

        return submit_open_image(
            path,
            owner=self._owner,
            key=self._task_key,
            convert_rgb=convert_rgb,
            open_fn=open_fn,
            on_success=_handle_success,
            on_error=on_error,
            on_finally=_handle_finally,
            runner=runner,
        )

    def payload_image(self, *, override: Image.Image | None = None) -> Image.Image | None:
        """Return the active PIL image only when the loaded model supports image input."""
        if not self._supports_image:
            return None
        if override is not None:
            return override
        return self._image
