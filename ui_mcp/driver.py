"""Qt-native synthetic UI driver for Magic Mirror.

Drives the real PySide6 ``MagicMirrorWindow`` via ``PySide6.QtTest`` and synthetic Qt
mouse/keyboard/wheel events. Runs offscreen by default (``QT_QPA_PLATFORM=offscreen``) so it
never pops up windows, steals focus, or moves the user's real OS mouse cursor.
"""
from __future__ import annotations

import base64
import io
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_SHOT_DIR = _REPO_ROOT / ".cache" / "ui_mcp_shots"


def _ensure_qt_env(visible: bool) -> None:
    if not visible:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.*=false")


class MagicMirrorUIDriver:
    """In-process synthetic mouse/keyboard/screenshot driver for the real Magic Mirror app."""

    def __init__(self, shot_dir: Path | str | None = None) -> None:
        self._shot_dir = Path(shot_dir) if shot_dir is not None else _DEFAULT_SHOT_DIR
        self._shot_dir.mkdir(parents=True, exist_ok=True)
        self._app: Any = None
        self._win: Any = None
        self._visible: bool = False
        self._shot_counter: int = 0
        self._logs: deque[str] = deque(maxlen=400)
        self._element_cache: dict[int, tuple[Any, tuple[int, int, int, int], dict[str, Any]]] = {}

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self._logs.append(f"[{ts}] {msg}")

    @property
    def is_running(self) -> bool:
        return self._win is not None

    def _require_window(self) -> Any:
        if self._win is None:
            raise RuntimeError("Magic Mirror app is not running. Call launch_app first.")
        return self._win

    def _pump(self, duration_ms: int = 40) -> None:
        if self._app is None:
            return
        deadline = time.monotonic() + max(0.0, duration_ms / 1000.0)
        while True:
            self._app.processEvents()
            if time.monotonic() >= deadline:
                break
            time.sleep(0.01)

    def launch(
        self,
        *,
        device: str = "auto",
        width: int = 1520,
        height: int = 920,
        visible: bool = False,
        wait_discovery: bool = True,
        discovery_timeout_s: float = 20.0,
    ) -> dict[str, Any]:
        """Launch (or relaunch) the real Magic Mirror PySide6 application."""
        if self._win is not None:
            self.close()

        self._visible = bool(visible)
        _ensure_qt_env(self._visible)

        from gpu_accel import configure_gpu_env

        configure_gpu_env()

        from PySide6.QtWidgets import QApplication

        from magic_mirror import MagicMirrorWindow
        from tabs import MAGIC_MIRROR_STYLE

        app = QApplication.instance()
        if app is None:
            app = QApplication(["magic-mirror-mcp"])
            app.setStyle("Fusion")
            app.setStyleSheet(MAGIC_MIRROR_STYLE)
        self._app = app

        dev_arg = None if device in ("", "auto", None) else str(device)
        self._log(f"Launching MagicMirrorWindow(device={dev_arg or 'auto'}, visible={self._visible})")
        win = MagicMirrorWindow(device=dev_arg)
        win.resize(int(width), int(height))
        win.show()
        self._win = win
        self._pump(120)

        if wait_discovery:
            deadline = time.monotonic() + max(1.0, float(discovery_timeout_s))
            while not getattr(win, "_assets_ready", False) and time.monotonic() < deadline:
                self._app.processEvents()
                time.sleep(0.02)
            self._pump(80)

        self._log("MagicMirrorWindow ready")
        return self.get_state()

    def close(self) -> dict[str, Any]:
        """Close the running Magic Mirror window and cleanly stop worker threads."""
        if self._win is None:
            return {"closed": False, "reason": "App was not running"}
        win = self._win
        self._win = None
        self._element_cache.clear()
        try:
            win.close()
            self._pump(150)
            win.deleteLater()
            self._pump(80)
        except Exception as exc:
            self._log(f"Warning while closing window: {exc}")
        self._log("MagicMirrorWindow closed")
        return {"closed": True}

    def _active_surface(self) -> Any:
        """Return the active modal dialog/popup if one is open, else the main window."""
        win = self._require_window()
        if self._app is not None:
            popup = self._app.activePopupWidget()
            if popup is not None and popup.isVisible():
                return popup
            modal = self._app.activeModalWidget()
            if modal is not None and modal.isVisible():
                return modal
            active = self._app.activeWindow()
            if active is not None and active.isVisible():
                return active
        return win

    def _widget_rect_in_surface(self, widget: Any, surface: Any) -> tuple[int, int, int, int] | None:
        from PySide6.QtCore import QPoint

        try:
            if not widget.isVisible():
                return None
            w = int(widget.width())
            h = int(widget.height())
            if w <= 1 or h <= 1:
                return None
            if widget is surface:
                return (0, 0, w, h)
            g_pos = widget.mapToGlobal(QPoint(0, 0))
            s_pos = surface.mapFromGlobal(g_pos)
            x, y = int(s_pos.x()), int(s_pos.y())
            if x + w <= 0 or y + h <= 0 or x >= surface.width() or y >= surface.height():
                return None
            return (x, y, w, h)
        except Exception:
            return None

    def _widget_text(self, w: Any) -> str:
        from PySide6.QtWidgets import (
            QAbstractButton,
            QComboBox,
            QDoubleSpinBox,
            QLabel,
            QLineEdit,
            QPlainTextEdit,
            QSpinBox,
            QTextEdit,
        )

        try:
            if isinstance(w, QAbstractButton):
                return str(w.text() or "").strip()
            if isinstance(w, QComboBox):
                return str(w.currentText() or "").strip()
            if isinstance(w, QLineEdit):
                return str(w.text() or "").strip()
            if isinstance(w, (QPlainTextEdit, QTextEdit)):
                return str(w.toPlainText() or "").strip()[:120]
            if isinstance(w, (QSpinBox, QDoubleSpinBox)):
                return str(w.text() or "").strip()
            if isinstance(w, QLabel):
                return str(w.text() or "").strip()[:120]
        except Exception:
            pass
        return ""

    def _collect_elements(self, *, only_interactive: bool = True, max_elements: int = 200) -> list[dict[str, Any]]:
        from PySide6.QtWidgets import (
            QAbstractButton,
            QAbstractSlider,
            QComboBox,
            QDoubleSpinBox,
            QLabel,
            QLineEdit,
            QPlainTextEdit,
            QSpinBox,
            QTabBar,
            QTextEdit,
            QWidget,
        )

        surface = self._active_surface()
        self._element_cache.clear()
        elements: list[dict[str, Any]] = []
        next_id = 1

        interactive_types = (
            QAbstractButton,
            QComboBox,
            QLineEdit,
            QPlainTextEdit,
            QTextEdit,
            QSpinBox,
            QDoubleSpinBox,
            QAbstractSlider,
        )

        # First collect QTabBar tabs explicitly so each tab has its own clickable element!
        for tb in surface.findChildren(QTabBar):
            if not tb.isVisible():
                continue
            for idx in range(tb.count()):
                if len(elements) >= max_elements:
                    break
                r = tb.tabRect(idx)
                if r.width() <= 1 or r.height() <= 1:
                    continue
                g_pos = tb.mapToGlobal(r.topLeft())
                s_pos = surface.mapFromGlobal(g_pos)
                rect = (int(s_pos.x()), int(s_pos.y()), int(r.width()), int(r.height()))
                cx, cy = rect[0] + rect[2] // 2, rect[1] + rect[3] // 2
                info: dict[str, Any] = {
                    "id": next_id,
                    "class": "QTabBar::tab",
                    "object_name": tb.objectName() or "",
                    "accessible_name": f"Tab: {tb.tabText(idx)}",
                    "text": tb.tabText(idx),
                    "enabled": bool(tb.isTabEnabled(idx)),
                    "selected": bool(tb.currentIndex() == idx),
                    "tab_index": idx,
                    "rect": list(rect),
                    "center": [cx, cy],
                }
                self._element_cache[next_id] = (tb, rect, info)
                elements.append(info)
                next_id += 1

        for child in surface.findChildren(QWidget):
            if len(elements) >= max_elements:
                break
            if isinstance(child, QTabBar):
                continue
            cls_name = child.__class__.__name__
            is_interactive = isinstance(child, interactive_types) or cls_name in ("PictureTile", "Embedding3DCanvas")
            if only_interactive and not is_interactive:
                continue
            if not only_interactive and not (is_interactive or isinstance(child, QLabel)):
                continue
            rect = self._widget_rect_in_surface(child, surface)
            if rect is None:
                continue
            # Skip internal sub-widgets of spinboxes/combos (like qt_spinbox_lineedit) to reduce clutter
            if child.objectName() in ("qt_spinbox_lineedit",):
                continue
            cx, cy = rect[0] + rect[2] // 2, rect[1] + rect[3] // 2
            info = {
                "id": next_id,
                "class": cls_name,
                "object_name": child.objectName() or "",
                "accessible_name": child.accessibleName() or "",
                "text": self._widget_text(child),
                "enabled": bool(child.isEnabled()),
                "rect": list(rect),
                "center": [cx, cy],
            }
            if isinstance(child, QAbstractButton) and child.isCheckable():
                info["checked"] = bool(child.isChecked())
            if isinstance(child, QComboBox):
                info["current_data"] = repr(child.currentData()) if child.currentData() is not None else None
                info["item_count"] = int(child.count())
                info["items"] = [child.itemText(i) for i in range(min(child.count(), 25))]
            if isinstance(child, (QSpinBox, QDoubleSpinBox, QAbstractSlider)):
                info["value"] = child.value()
                info["range"] = [child.minimum(), child.maximum()]
            if isinstance(child, QLineEdit) and child.placeholderText():
                info["placeholder"] = child.placeholderText()[:80]
            self._element_cache[next_id] = (child, rect, info)
            elements.append(info)
            next_id += 1

        return elements

    def get_state(self) -> dict[str, Any]:
        """Return a structured snapshot of the running app's live UI and engine state."""
        win = self._require_window()
        self._pump(30)
        st = win.engine.get_status() if getattr(win, "engine", None) is not None else {}
        tabs = getattr(win, "tabs", None)
        active_tab = tabs.tabText(tabs.currentIndex()) if tabs is not None and tabs.currentIndex() >= 0 else ""

        rec_banner = getattr(win, "recovery_banner", None)
        recovery: dict[str, Any] = {"visible": False}
        if rec_banner is not None and rec_banner.isVisible():
            info = getattr(rec_banner, "current_info", None)
            recovery = {
                "visible": True,
                "title": getattr(info, "title", "") if info is not None else "",
                "summary": getattr(info, "summary", "") if info is not None else "",
                "suggestion": getattr(info, "suggestion", "") if info is not None else "",
                "category": getattr(info, "category", "") if info is not None else "",
            }

        toast_lbl = getattr(win, "_toast", None)
        toast_text = str(toast_lbl.text()) if toast_lbl is not None and toast_lbl.isVisible() else ""

        open_dialogs: list[str] = []
        if self._app is not None:
            for tl in self._app.topLevelWidgets():
                if tl is not win and tl.isVisible():
                    open_dialogs.append(f"{tl.__class__.__name__}: {tl.windowTitle()}")

        img_tab = getattr(win, "image_tab", None)
        vid_tab = getattr(win, "video_tab", None)
        comic_tab = getattr(win, "comic_tab", None)

        return {
            "window_size": [int(win.width()), int(win.height())],
            "visible": self._visible,
            "assets_ready": bool(getattr(win, "_assets_ready", False)),
            "discovered_models": len((getattr(win, "_local_assets", None) or {}).get("models") or []),
            "busy": bool(getattr(win, "_busy", False)),
            "active_tab": active_tab,
            "active_model_label": win.lbl_active_model.text() if hasattr(win, "lbl_active_model") else "",
            "status_pill": win.pill_status.text() if hasattr(win, "pill_status") else "",
            "health_pill": win.pill_health.text() if hasattr(win, "pill_health") else "",
            "device": st.get("device"),
            "device_name": st.get("device_name"),
            "loaded_model_id": st.get("model_id"),
            "loaded_family": st.get("family"),
            "engine_status": st.get("status_message"),
            "recovery_banner": recovery,
            "toast": toast_text,
            "open_dialogs": open_dialogs,
            "image_history_steps": len(getattr(img_tab, "_history", []) or []) if img_tab is not None else 0,
            "video_history_steps": len(getattr(vid_tab, "_history", []) or []) if vid_tab is not None else 0,
            "comic_panels_rendered": len(getattr(comic_tab, "_final_pils", []) or []) if comic_tab is not None else 0,
        }

    def inspect_ui(self, *, only_interactive: bool = True, max_elements: int = 160) -> dict[str, Any]:
        """Return live app state plus all visible UI elements and bounding boxes."""
        self._require_window()
        self._pump(40)
        elements = self._collect_elements(only_interactive=only_interactive, max_elements=max_elements)
        return {
            "state": self.get_state(),
            "surface": self._active_surface().__class__.__name__,
            "element_count": len(elements),
            "elements": elements,
        }

    def screenshot(
        self,
        *,
        name: str | None = None,
        annotate: bool = False,
        include_base64: bool = False,
    ) -> dict[str, Any]:
        """Capture the real rendered PySide6 window as a PNG without touching OS screen/mouse."""
        from PySide6.QtCore import QBuffer, QIODevice

        self._require_window()
        self._pump(60)
        surface = self._active_surface()
        pix = surface.grab()

        qbuf = QBuffer()
        qbuf.open(QIODevice.OpenModeFlag.WriteOnly)
        pix.save(qbuf, "PNG")
        png_bytes = bytes(qbuf.data())
        qbuf.close()

        elements: list[dict[str, Any]] = []
        if annotate:
            elements = self._collect_elements(only_interactive=True, max_elements=120)
            img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            for el in elements:
                x, y, w, h = el["rect"]
                color = (70, 224, 205, 220) if el["enabled"] else (180, 100, 100, 180)
                draw.rectangle([x, y, x + w - 1, y + h - 1], outline=color, width=2)
                tag = f"#{el['id']}"
                tx = max(0, x)
                ty = max(0, y - 13) if y >= 13 else y
                draw.rectangle([tx, ty, tx + 6 * len(tag) + 6, ty + 13], fill=(12, 18, 32, 225))
                draw.text((tx + 3, ty + 1), tag, fill=(70, 224, 205, 255))
            img = Image.alpha_composite(img, overlay).convert("RGB")
            out_buf = io.BytesIO()
            img.save(out_buf, format="PNG")
            png_bytes = out_buf.getvalue()

        self._shot_counter += 1
        stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in (name or f"shot_{self._shot_counter:03d}"))
        out_path = self._shot_dir / f"{stem}.png"
        out_path.write_bytes(png_bytes)

        result: dict[str, Any] = {
            "path": str(out_path),
            "width": int(pix.width()),
            "height": int(pix.height()),
            "annotated": bool(annotate),
            "state": self.get_state(),
        }
        if annotate:
            result["elements"] = elements
        if include_base64:
            result["png_base64"] = base64.b64encode(png_bytes).decode("ascii")
        return result

    def _mouse_btn(self, button: str) -> Any:
        from PySide6.QtCore import Qt

        b = str(button or "left").strip().lower()
        if b == "right":
            return Qt.MouseButton.RightButton
        if b == "middle":
            return Qt.MouseButton.MiddleButton
        return Qt.MouseButton.LeftButton

    def click(
        self,
        x: int,
        y: int,
        *,
        button: str = "left",
        double: bool = False,
    ) -> dict[str, Any]:
        """Simulate a synthetic Qt mouse click at window coordinate (x, y) without moving OS cursor."""
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest

        self._require_window()
        self._pump(30)
        surface = self._active_surface()
        pt = QPoint(int(x), int(y))
        target = surface.childAt(pt) or surface
        local_pt = target.mapFrom(surface, pt)
        qt_btn = self._mouse_btn(button)

        if double:
            QTest.mouseDClick(target, qt_btn, pos=local_pt)
        else:
            QTest.mouseClick(target, qt_btn, pos=local_pt)
        self._pump(80)

        hit = {
            "class": target.__class__.__name__,
            "object_name": target.objectName() or "",
            "accessible_name": target.accessibleName() or "",
            "text": self._widget_text(target),
            "enabled": bool(target.isEnabled()),
            "click_window_pos": [int(x), int(y)],
            "click_local_pos": [int(local_pt.x()), int(local_pt.y())],
        }
        self._log(f"click({x}, {y}, button={button}, double={double}) -> {hit['class']} '{hit['text'] or hit['object_name']}'")
        return {"hit": hit, "state": self.get_state()}

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        steps: int = 10,
        button: str = "left",
    ) -> dict[str, Any]:
        """Simulate a synthetic Qt mouse press -> drag -> release inside the app window."""
        from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtWidgets import QApplication

        self._require_window()
        self._pump(30)
        surface = self._active_surface()
        p1 = QPoint(int(x1), int(y1))
        target = surface.childAt(p1) or surface
        qt_btn = self._mouse_btn(button)
        n_steps = max(2, int(steps))

        def _send(ev_type: Any, wx: float, wy: float, buttons: Any) -> None:
            lpt = target.mapFrom(surface, QPoint(int(round(wx)), int(round(wy))))
            gpt = target.mapToGlobal(lpt)
            ev = QMouseEvent(
                ev_type,
                QPointF(lpt),
                QPointF(gpt),
                qt_btn if ev_type != QEvent.Type.MouseMove else Qt.MouseButton.NoButton,
                buttons,
                Qt.KeyboardModifier.NoModifier,
            )
            QApplication.sendEvent(target, ev)
            self._app.processEvents()

        _send(QEvent.Type.MouseButtonPress, x1, y1, qt_btn)
        for i in range(1, n_steps + 1):
            frac = i / n_steps
            _send(QEvent.Type.MouseMove, x1 + (x2 - x1) * frac, y1 + (y2 - y1) * frac, qt_btn)
            time.sleep(0.008)
        _send(QEvent.Type.MouseButtonRelease, x2, y2, Qt.MouseButton.NoButton)
        self._pump(60)
        self._log(f"drag(({x1},{y1}) -> ({x2},{y2})) on {target.__class__.__name__}")
        return {"target": target.__class__.__name__, "state": self.get_state()}

    def scroll(self, x: int, y: int, *, delta_y: int = -120) -> dict[str, Any]:
        """Simulate a synthetic Qt mouse wheel scroll at window coordinate (x, y)."""
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent
        from PySide6.QtWidgets import QApplication

        self._require_window()
        surface = self._active_surface()
        pt = QPoint(int(x), int(y))
        target = surface.childAt(pt) or surface
        local_pt = target.mapFrom(surface, pt)
        global_pt = target.mapToGlobal(local_pt)
        ev = QWheelEvent(
            QPointF(local_pt),
            QPointF(global_pt),
            QPoint(0, 0),
            QPoint(0, int(delta_y)),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(target, ev)
        self._pump(50)
        return {"target": target.__class__.__name__, "delta_y": int(delta_y), "state": self.get_state()}

    def _find_element(self, query: str) -> tuple[Any, tuple[int, int, int, int], dict[str, Any]]:
        q = str(query or "").strip()
        if not q:
            raise ValueError("Widget query cannot be empty")
        if not self._element_cache:
            self._collect_elements(only_interactive=True, max_elements=200)
        else:
            # Refresh so coordinates & visibility are always current
            self._collect_elements(only_interactive=True, max_elements=200)

        if q.startswith("#") and q[1:].isdigit():
            eid = int(q[1:])
            if eid in self._element_cache:
                return self._element_cache[eid]
            raise ValueError(f"Element {q} not found in current view")

        ql = q.lower()
        # Priority: exact objectName -> exact accessibleName -> exact text -> substring match
        for key in ("object_name", "accessible_name", "text"):
            for entry in self._element_cache.values():
                if str(entry[2].get(key) or "").strip().lower() == ql:
                    return entry
        for key in ("accessible_name", "text", "object_name"):
            for entry in self._element_cache.values():
                val = str(entry[2].get(key) or "").strip().lower()
                if ql in val:
                    return entry
        raise ValueError(f"No visible interactive widget matching '{q}'. Run inspect_ui to see available widgets.")

    def click_widget(
        self,
        query: str,
        *,
        button: str = "left",
        double: bool = False,
    ) -> dict[str, Any]:
        """Find a visible widget by #id, objectName, accessibleName, or text and click it via Qt mouse simulation."""
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest

        self._require_window()
        widget, rect, info = self._find_element(query)
        cx, cy = rect[0] + rect[2] // 2, rect[1] + rect[3] // 2
        if info["class"] == "QTabBar::tab":
            surface = self._active_surface()
            local_pt = widget.mapFrom(surface, QPoint(cx, cy))
            QTest.mouseClick(widget, self._mouse_btn(button), pos=local_pt)
            self._pump(80)
            self._log(f"click_widget('{query}') -> tab '{info['text']}'")
            return {"hit": info, "state": self.get_state()}

        if not widget.isEnabled():
            return {
                "hit": info,
                "clicked": False,
                "warning": f"Widget '{info['text'] or info['accessible_name'] or info['object_name']}' is disabled",
                "state": self.get_state(),
            }

        qt_btn = self._mouse_btn(button)
        local_center = QPoint(max(1, widget.width() // 2), max(1, widget.height() // 2))
        if double:
            QTest.mouseDClick(widget, qt_btn, pos=local_center)
        else:
            QTest.mouseClick(widget, qt_btn, pos=local_center)
        self._pump(80)
        self._log(f"click_widget('{query}') -> {info['class']} '{info['text'] or info['accessible_name']}'")
        return {"hit": info, "clicked": True, "state": self.get_state()}

    def select_tab(self, tab: str | int) -> dict[str, Any]:
        """Switch workspace tab by clicking the real QTabBar tab."""
        from PySide6.QtTest import QTest
        from PySide6.QtCore import Qt

        win = self._require_window()
        tb = win.tabs.tabBar()
        target_idx = -1
        if isinstance(tab, int) or (isinstance(tab, str) and tab.isdigit()):
            target_idx = int(tab)
        else:
            ql = str(tab).strip().lower()
            for i in range(tb.count()):
                if ql in tb.tabText(i).lower():
                    target_idx = i
                    break
        if not (0 <= target_idx < tb.count()):
            available = [tb.tabText(i) for i in range(tb.count())]
            raise ValueError(f"Tab '{tab}' not found. Available tabs: {available}")

        center = tb.tabRect(target_idx).center()
        QTest.mouseClick(tb, Qt.MouseButton.LeftButton, pos=center)
        self._pump(100)
        self._log(f"select_tab('{tb.tabText(target_idx)}')")
        return {"selected_tab": tb.tabText(target_idx), "tab_index": target_idx, "state": self.get_state()}

    def select_combo(self, combo_query: str, option: str) -> dict[str, Any]:
        """Select an option in a visible QComboBox by matching text substring or itemData."""
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QComboBox

        self._require_window()
        widget, _rect, info = self._find_element(combo_query)
        if not isinstance(widget, QComboBox):
            raise ValueError(f"Widget matching '{combo_query}' is {widget.__class__.__name__}, not QComboBox")

        opt_l = str(option).strip().lower()
        matched_idx = -1
        for i in range(widget.count()):
            txt = str(widget.itemText(i) or "").strip().lower()
            data = str(widget.itemData(i) or "").strip().lower()
            if opt_l == txt or opt_l == data:
                matched_idx = i
                break
        if matched_idx < 0:
            for i in range(widget.count()):
                txt = str(widget.itemText(i) or "").strip().lower()
                data = str(widget.itemData(i) or "").strip().lower()
                if opt_l in txt or (data and opt_l in data):
                    matched_idx = i
                    break
        if matched_idx < 0:
            avail = [widget.itemText(i) for i in range(widget.count())]
            raise ValueError(f"Option '{option}' not found in '{info['accessible_name'] or combo_query}'. Available: {avail}")

        widget.setFocus(Qt.FocusReason.MouseFocusReason)
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton)
        self._pump(30)
        widget.hidePopup()
        widget.setCurrentIndex(matched_idx)
        widget.activated.emit(matched_idx)
        self._pump(100)
        self._log(f"select_combo('{combo_query}', '{widget.itemText(matched_idx)}')")
        return {
            "combo": info["accessible_name"] or info["object_name"],
            "selected_index": matched_idx,
            "selected_text": widget.itemText(matched_idx),
            "selected_data": repr(widget.itemData(matched_idx)),
            "state": self.get_state(),
        }

    def type_text(
        self,
        text: str,
        *,
        target: str | None = None,
        clear: bool = True,
        press_enter: bool = False,
    ) -> dict[str, Any]:
        """Click/focus an input widget and type text via synthetic Qt key events."""
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QDoubleSpinBox, QLineEdit, QPlainTextEdit, QSpinBox, QTextEdit

        self._require_window()
        widget = None
        if target:
            widget, _rect, _info = self._find_element(target)
            QTest.mouseClick(widget, Qt.MouseButton.LeftButton)
            widget.setFocus(Qt.FocusReason.MouseFocusReason)
            self._pump(40)
        elif self._app is not None:
            widget = self._app.focusWidget()
        if widget is None:
            raise RuntimeError("No target or focused widget to type into. Pass target=<query>.")

        if clear:
            if isinstance(widget, QLineEdit):
                widget.selectAll()
                QTest.keyClick(widget, Qt.Key.Key_Backspace)
            elif isinstance(widget, (QPlainTextEdit, QTextEdit)):
                widget.selectAll()
                QTest.keyClick(widget, Qt.Key.Key_Backspace)
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.selectAll()
                QTest.keyClick(widget, Qt.Key.Key_Backspace)
            else:
                QTest.keyClick(widget, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
                QTest.keyClick(widget, Qt.Key.Key_Backspace)
            self._pump(20)

        QTest.keyClicks(widget, str(text))
        if press_enter:
            QTest.keyClick(widget, Qt.Key.Key_Return)
        elif isinstance(widget, (QLineEdit, QSpinBox, QDoubleSpinBox)):
            widget.editingFinished.emit()
        self._pump(80)
        self._log(f"type_text(target={target!r}, text={text!r}, press_enter={press_enter})")
        return {
            "target": widget.accessibleName() or widget.objectName() or widget.__class__.__name__,
            "value": self._widget_text(widget),
            "state": self.get_state(),
        }

    def press_key(self, key: str) -> dict[str, Any]:
        """Send a synthetic Qt key press or chord (e.g. 'Return', 'Escape', 'Ctrl+Return')."""
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        win = self._require_window()
        parts = [p.strip() for p in str(key).split("+") if p.strip()]
        if not parts:
            raise ValueError("Key string cannot be empty")
        mods = Qt.KeyboardModifier.NoModifier
        for mod in parts[:-1]:
            ml = mod.lower()
            if ml in ("ctrl", "control"):
                mods |= Qt.KeyboardModifier.ControlModifier
            elif ml == "shift":
                mods |= Qt.KeyboardModifier.ShiftModifier
            elif ml == "alt":
                mods |= Qt.KeyboardModifier.AltModifier
        kname = parts[-1]
        qt_key = getattr(Qt.Key, f"Key_{kname}", None)
        if qt_key is None:
            qt_key = getattr(Qt.Key, f"Key_{kname.upper()}", None)
        if qt_key is None and len(kname) == 1:
            qt_key = getattr(Qt.Key, f"Key_{kname.upper()}", None)
        if qt_key is None:
            raise ValueError(f"Unknown Qt key: {key!r}")

        target = (self._app.focusWidget() if self._app is not None else None) or self._active_surface() or win
        QTest.keyClick(target, qt_key, mods)
        self._pump(80)
        self._log(f"press_key('{key}')")
        return {"key": key, "state": self.get_state()}

    def wait_idle(
        self,
        *,
        timeout_s: float = 60.0,
        wait_for_text: str | None = None,
        require_not_busy: bool = True,
    ) -> dict[str, Any]:
        """Pump the real Qt event loop until the app becomes idle (and optionally matches text)."""
        win = self._require_window()
        t0 = time.monotonic()
        deadline = t0 + max(0.2, float(timeout_s))
        want = str(wait_for_text).lower() if wait_for_text else None
        timed_out = True

        while time.monotonic() < deadline:
            self._app.processEvents()
            ready_assets = bool(getattr(win, "_assets_ready", True))
            busy_ok = (not require_not_busy) or (not bool(getattr(win, "_busy", False)))
            text_ok = True
            if want:
                blob = " ".join([
                    win.lbl_active_model.text() if hasattr(win, "lbl_active_model") else "",
                    win.pill_status.text() if hasattr(win, "pill_status") else "",
                    str(getattr(win.engine, "status_message", "") or ""),
                ]).lower()
                text_ok = want in blob
            if ready_assets and busy_ok and text_ok:
                timed_out = False
                break
            time.sleep(0.025)

        self._pump(80)
        return {
            "timed_out": timed_out,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "state": self.get_state(),
        }

    def get_logs(self, *, tail: int = 50) -> dict[str, Any]:
        """Return recent driver action logs and app diagnostics."""
        from logging_utils import get_recent_diagnostics

        try:
            diags = list(get_recent_diagnostics())[-tail:]
        except Exception:
            diags = []
        return {
            "driver_logs": list(self._logs)[-tail:],
            "app_diagnostics": diags,
        }
