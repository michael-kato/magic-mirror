"""Declarative tool registry shared by the Magic Mirror MCP server, driver, and CLI.

This module is the single source of truth for:
- All 15 MCP tool schemas exposed via ``tools/list``
- Argument coercion and parameter-to-driver-kwarg binding in ``_dispatch_tool``
- Shared defaults such as ``DEFAULT_MAX_ELEMENTS``
- Explicit CLI-only defaults (e.g. ``screenshot.return_image = False`` for text-only output)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

DEFAULT_MAX_ELEMENTS: int = 160

# The CLI runner prints JSON step results to stdout, so screenshot omits inline base64
# image payloads by default unless the caller explicitly sets ``return_image``.
CLI_TOOL_DEFAULT_OVERRIDES: dict[str, dict[str, Any]] = {
    "screenshot": {"return_image": False},
}


class _UnsetType:
    """Sentinel distinguishing an omitted parameter default from ``None``."""


_UNSET = _UnsetType()


@dataclass(frozen=True)
class ParamSpec:
    """Declarative specification for a single MCP tool parameter."""

    name: str
    schema_type: str | tuple[str, ...]
    required: bool = False
    default: Any = _UNSET
    description: str | None = None
    enum: tuple[Any, ...] | None = None
    driver_arg: str | None = None

    @property
    def target_kwarg(self) -> str:
        """Keyword argument name expected by the bound ``MagicMirrorUIDriver`` method."""
        return self.driver_arg or self.name

    def to_json_schema(self) -> dict[str, Any]:
        schema: dict[str, Any] = {
            "type": list(self.schema_type) if isinstance(self.schema_type, tuple) else self.schema_type,
        }
        if self.description is not None:
            schema["description"] = self.description
        if self.enum is not None:
            schema["enum"] = list(self.enum)
        if not isinstance(self.default, _UnsetType):
            schema["default"] = self.default
        return schema

    def coerce(self, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(self.schema_type, tuple):
            if "integer" in self.schema_type and isinstance(value, int) and not isinstance(value, bool):
                return value
            if "number" in self.schema_type and isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
            if "string" in self.schema_type:
                return str(value)
            return value
        if self.schema_type == "string":
            return str(value)
        if self.schema_type == "integer":
            return int(value)
        if self.schema_type == "number":
            return float(value)
        if self.schema_type == "boolean":
            return bool(value)
        return value


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification for an MCP tool and its ``MagicMirrorUIDriver`` binding."""

    name: str
    description: str
    driver_method: str
    params: tuple[ParamSpec, ...] = ()
    image_result_field: str | None = None

    def to_mcp_tool(self) -> dict[str, Any]:
        properties: dict[str, dict[str, Any]] = {}
        required: list[str] = []
        for param in self.params:
            properties[param.name] = param.to_json_schema()
            if param.required:
                required.append(param.name)
        input_schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
        }
        if required:
            input_schema["required"] = required
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": input_schema,
        }

    def bind_driver_kwargs(self, args: dict[str, Any] | None) -> dict[str, Any]:
        provided = args or {}
        kwargs: dict[str, Any] = {}
        for param in self.params:
            if param.name in provided and provided[param.name] is not None:
                val = param.coerce(provided[param.name])
            elif param.required:
                raise ValueError(f"Missing required parameter '{param.name}' for tool '{self.name}'")
            elif not isinstance(param.default, _UnsetType):
                val = param.default
            else:
                val = None
            kwargs[param.target_kwarg] = val
        return kwargs


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="launch_app",
        description=(
            "Launch the real Magic Mirror PySide6 desktop app inside an isolated virtual/offscreen Qt "
            "session (never steals focus or takes control of the OS mouse)."
        ),
        driver_method="launch",
        params=(
            ParamSpec("device", "string", enum=("auto", "cpu", "cuda"), default="auto"),
            ParamSpec("width", "integer", default=1520),
            ParamSpec("height", "integer", default=920),
            ParamSpec("visible", "boolean", default=False),
            ParamSpec("wait_discovery", "boolean", default=True),
            ParamSpec("discovery_timeout_s", "number", default=20.0),
        ),
    ),
    ToolSpec(
        name="close_app",
        description="Close the running Magic Mirror app cleanly and release its worker threads.",
        driver_method="close",
    ),
    ToolSpec(
        name="screenshot",
        description=(
            "Capture a real rendered PNG screenshot of the Magic Mirror window (or active dialog). "
            "Set annotate=true to draw bounding boxes and #id labels on all clickable widgets."
        ),
        driver_method="screenshot",
        params=(
            ParamSpec("name", "string", description="Optional filename stem for saved PNG"),
            ParamSpec("annotate", "boolean", default=False),
            ParamSpec("return_image", "boolean", default=True, driver_arg="include_base64"),
        ),
        image_result_field="png_base64",
    ),
    ToolSpec(
        name="inspect_ui",
        description=(
            "Inspect the live widget tree, returning app state plus visible widgets with their #id, "
            "class, text, accessibleName, enabled/checked/value state, and [x, y, w, h] coordinates."
        ),
        driver_method="inspect_ui",
        params=(
            ParamSpec("only_interactive", "boolean", default=True),
            ParamSpec("max_elements", "integer", default=DEFAULT_MAX_ELEMENTS),
        ),
    ),
    ToolSpec(
        name="click",
        description="Simulate a synthetic Qt mouse click at window coordinates (x, y) without moving the OS mouse.",
        driver_method="click",
        params=(
            ParamSpec("x", "integer", required=True),
            ParamSpec("y", "integer", required=True),
            ParamSpec("button", "string", enum=("left", "right", "middle"), default="left"),
            ParamSpec("double", "boolean", default=False),
        ),
    ),
    ToolSpec(
        name="click_widget",
        description=(
            "Find a visible widget by #id (from inspect_ui/screenshot), objectName, accessibleName, "
            "or button text and click it via synthetic Qt mouse events."
        ),
        driver_method="click_widget",
        params=(
            ParamSpec("query", "string", required=True),
            ParamSpec("button", "string", enum=("left", "right", "middle"), default="left"),
            ParamSpec("double", "boolean", default=False),
        ),
    ),
    ToolSpec(
        name="drag",
        description="Simulate a synthetic Qt mouse drag from (x1, y1) to (x2, y2) (sliders, masks, 3D orbit).",
        driver_method="drag",
        params=(
            ParamSpec("x1", "integer", required=True),
            ParamSpec("y1", "integer", required=True),
            ParamSpec("x2", "integer", required=True),
            ParamSpec("y2", "integer", required=True),
            ParamSpec("steps", "integer", default=10),
            ParamSpec("button", "string", enum=("left", "right", "middle"), default="left"),
        ),
    ),
    ToolSpec(
        name="scroll",
        description="Simulate a synthetic Qt mouse wheel scroll at window coordinate (x, y).",
        driver_method="scroll",
        params=(
            ParamSpec("x", "integer", required=True),
            ParamSpec("y", "integer", required=True),
            ParamSpec("delta_y", "integer", default=-120),
        ),
    ),
    ToolSpec(
        name="select_tab",
        description="Switch top-level workspace tab by clicking the real tab bar (name substring or index).",
        driver_method="select_tab",
        params=(
            ParamSpec(
                "tab",
                ("string", "integer"),
                required=True,
                description="Tab name substring (e.g. 'Video', 'Image', 'Comic') or index",
            ),
        ),
    ),
    ToolSpec(
        name="select_combo",
        description="Select an item in a visible QComboBox by matching text substring or item data.",
        driver_method="select_combo",
        params=(
            ParamSpec("combo_query", "string", required=True, description="#id, accessibleName, or objectName of the QComboBox"),
            ParamSpec("option", "string", required=True, description="Substring of option text or itemData"),
        ),
    ),
    ToolSpec(
        name="type_text",
        description="Focus an input widget via synthetic click and type text via Qt key events.",
        driver_method="type_text",
        params=(
            ParamSpec("text", "string", required=True),
            ParamSpec("target", "string", description="Optional widget query (#id, accessibleName, objectName)"),
            ParamSpec("clear", "boolean", default=True),
            ParamSpec("press_enter", "boolean", default=False),
        ),
    ),
    ToolSpec(
        name="press_key",
        description="Send a synthetic Qt key press or chord (e.g. 'Return', 'Escape', 'Ctrl+Return').",
        driver_method="press_key",
        params=(
            ParamSpec("key", "string", required=True),
        ),
    ),
    ToolSpec(
        name="wait_idle",
        description="Pump the Qt event loop until model loading/generation completes (or timeout).",
        driver_method="wait_idle",
        params=(
            ParamSpec("timeout_s", "number", default=60.0),
            ParamSpec("wait_for_text", "string"),
            ParamSpec("require_not_busy", "boolean", default=True),
        ),
    ),
    ToolSpec(
        name="get_state",
        description="Get live status of the Magic Mirror window, engine device, loaded model, errors, and history.",
        driver_method="get_state",
    ),
    ToolSpec(
        name="get_logs",
        description="Get recent synthetic UI driver logs and Magic Mirror internal diagnostics.",
        driver_method="get_logs",
        params=(
            ParamSpec("tail", "integer", default=50),
        ),
    ),
)

TOOL_SPECS_BY_NAME: dict[str, ToolSpec] = {spec.name: spec for spec in TOOL_SPECS}


def build_mcp_tools() -> list[dict[str, Any]]:
    """Build the ``tools/list`` JSON Schema payload from ``TOOL_SPECS``."""
    return [spec.to_mcp_tool() for spec in TOOL_SPECS]


def apply_cli_defaults(tool_name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    """Return a copy of ``args`` with any CLI-specific default overrides applied."""
    resolved = dict(args or {})
    for key, default_val in CLI_TOOL_DEFAULT_OVERRIDES.get(tool_name, {}).items():
        resolved.setdefault(key, default_val)
    return resolved
