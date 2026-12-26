"""Magic Mirror App UI Automation MCP Server (synthetic Qt mouse/keyboard, zero OS mouse hijack)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ui_mcp.driver import MagicMirrorUIDriver

__all__ = ["MagicMirrorUIDriver"]


def __getattr__(name: str) -> Any:
    if name == "MagicMirrorUIDriver":
        from ui_mcp.driver import MagicMirrorUIDriver

        return MagicMirrorUIDriver
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
