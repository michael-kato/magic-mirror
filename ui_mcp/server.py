#!/usr/bin/env python3
"""Zero-dependency Stdio MCP Server for Magic Mirror App UI automation.

Speaks standard Model Context Protocol (JSON-RPC 2.0 over stdin/stdout, supporting both
newline-delimited JSON and Content-Length framed messages). Keeps all library/Qt/PyTorch
noise off stdout so the MCP transport stays clean.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

# Ensure repo root is importable regardless of working directory
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


TOOLS: list[dict[str, Any]] = [
    {
        "name": "launch_app",
        "description": (
            "Launch the real Magic Mirror PySide6 desktop app inside an isolated virtual/offscreen Qt "
            "session (never steals focus or takes control of the OS mouse)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "device": {"type": "string", "enum": ["auto", "cpu", "cuda"], "default": "auto"},
                "width": {"type": "integer", "default": 1520},
                "height": {"type": "integer", "default": 920},
                "visible": {"type": "boolean", "default": False},
                "wait_discovery": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "close_app",
        "description": "Close the running Magic Mirror app cleanly and release its worker threads.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "screenshot",
        "description": (
            "Capture a real rendered PNG screenshot of the Magic Mirror window (or active dialog). "
            "Set annotate=true to draw bounding boxes and #id labels on all clickable widgets."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Optional filename stem for saved PNG"},
                "annotate": {"type": "boolean", "default": False},
                "return_image": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "inspect_ui",
        "description": (
            "Inspect the live widget tree, returning app state plus visible widgets with their #id, "
            "class, text, accessibleName, enabled/checked/value state, and [x, y, w, h] coordinates."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "only_interactive": {"type": "boolean", "default": True},
                "max_elements": {"type": "integer", "default": 160},
            },
        },
    },
    {
        "name": "click",
        "description": "Simulate a synthetic Qt mouse click at window coordinates (x, y) without moving the OS mouse.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                "double": {"type": "boolean", "default": False},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "click_widget",
        "description": (
            "Find a visible widget by #id (from inspect_ui/screenshot), objectName, accessibleName, "
            "or button text and click it via synthetic Qt mouse events."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                "double": {"type": "boolean", "default": False},
            },
            "required": ["query"],
        },
    },
    {
        "name": "drag",
        "description": "Simulate a synthetic Qt mouse drag from (x1, y1) to (x2, y2) (sliders, masks, 3D orbit).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x1": {"type": "integer"},
                "y1": {"type": "integer"},
                "x2": {"type": "integer"},
                "y2": {"type": "integer"},
                "steps": {"type": "integer", "default": 10},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
            },
            "required": ["x1", "y1", "x2", "y2"],
        },
    },
    {
        "name": "scroll",
        "description": "Simulate a synthetic Qt mouse wheel scroll at window coordinate (x, y).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "integer"},
                "y": {"type": "integer"},
                "delta_y": {"type": "integer", "default": -120},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "select_tab",
        "description": "Switch top-level workspace tab by clicking the real tab bar (name substring or index).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tab": {"type": "string", "description": "Tab name substring (e.g. 'Video', 'Image', 'Comic') or index"},
            },
            "required": ["tab"],
        },
    },
    {
        "name": "select_combo",
        "description": "Select an item in a visible QComboBox by matching text substring or item data.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "combo_query": {"type": "string", "description": "#id, accessibleName, or objectName of the QComboBox"},
                "option": {"type": "string", "description": "Substring of option text or itemData"},
            },
            "required": ["combo_query", "option"],
        },
    },
    {
        "name": "type_text",
        "description": "Focus an input widget via synthetic click and type text via Qt key events.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "target": {"type": "string", "description": "Optional widget query (#id, accessibleName, objectName)"},
                "clear": {"type": "boolean", "default": True},
                "press_enter": {"type": "boolean", "default": False},
            },
            "required": ["text"],
        },
    },
    {
        "name": "press_key",
        "description": "Send a synthetic Qt key press or chord (e.g. 'Return', 'Escape', 'Ctrl+Return').",
        "inputSchema": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
    },
    {
        "name": "wait_idle",
        "description": "Pump the Qt event loop until model loading/generation completes (or timeout).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "timeout_s": {"type": "number", "default": 60.0},
                "wait_for_text": {"type": "string"},
                "require_not_busy": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "get_state",
        "description": "Get live status of the Magic Mirror window, engine device, loaded model, errors, and history.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_logs",
        "description": "Get recent synthetic UI driver logs and Magic Mirror internal diagnostics.",
        "inputSchema": {
            "type": "object",
            "properties": {"tail": {"type": "integer", "default": 50}},
        },
    },
]


class StdioMCPServer:
    """Minimal, spec-compliant MCP stdio JSON-RPC 2.0 server."""

    def __init__(self, proto_in: Any, proto_out: Any) -> None:
        self._in = proto_in
        self._out = proto_out
        self._use_content_length = False
        from ui_mcp.driver import MagicMirrorUIDriver

        self._driver = MagicMirrorUIDriver()

    def _read_message(self) -> dict[str, Any] | None:
        while True:
            line = self._in.readline()
            if not line:
                return None
            if isinstance(line, bytes):
                line_s = line.decode("utf-8", errors="replace")
            else:
                line_s = line
            stripped = line_s.strip()
            if not stripped:
                continue
            if stripped.lower().startswith("content-length:"):
                self._use_content_length = True
                length = int(stripped.split(":", 1)[1].strip())
                # Consume remaining headers until blank line
                while True:
                    hdr = self._in.readline()
                    if not hdr:
                        return None
                    hdr_s = hdr.decode("utf-8", errors="replace") if isinstance(hdr, bytes) else hdr
                    if not hdr_s.strip():
                        break
                body = self._in.read(length)
                if not body:
                    return None
                body_s = body.decode("utf-8", errors="replace") if isinstance(body, bytes) else body
                return json.loads(body_s)
            self._use_content_length = False
            return json.loads(stripped)

    def _write_message(self, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if self._use_content_length:
            header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
            self._out.write(header + raw)
        else:
            self._out.write(raw + b"\n")
        self._out.flush()

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> list[dict[str, Any]]:
        d = self._driver
        if name == "launch_app":
            res = d.launch(
                device=str(args.get("device", "auto")),
                width=int(args.get("width", 1520)),
                height=int(args.get("height", 920)),
                visible=bool(args.get("visible", False)),
                wait_discovery=bool(args.get("wait_discovery", True)),
            )
            return [{"type": "text", "text": json.dumps(res, indent=2)}]
        if name == "close_app":
            return [{"type": "text", "text": json.dumps(d.close(), indent=2)}]
        if name == "screenshot":
            return_img = bool(args.get("return_image", True))
            res = d.screenshot(
                name=args.get("name"),
                annotate=bool(args.get("annotate", False)),
                include_base64=return_img,
            )
            b64 = res.pop("png_base64", None)
            blocks: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(res, indent=2)}]
            if b64:
                blocks.append({"type": "image", "data": b64, "mimeType": "image/png"})
            return blocks
        if name == "inspect_ui":
            res = d.inspect_ui(
                only_interactive=bool(args.get("only_interactive", True)),
                max_elements=int(args.get("max_elements", 160)),
            )
            return [{"type": "text", "text": json.dumps(res, indent=2)}]
        if name == "click":
            res = d.click(
                int(args["x"]),
                int(args["y"]),
                button=str(args.get("button", "left")),
                double=bool(args.get("double", False)),
            )
            return [{"type": "text", "text": json.dumps(res, indent=2)}]
        if name == "click_widget":
            res = d.click_widget(
                str(args["query"]),
                button=str(args.get("button", "left")),
                double=bool(args.get("double", False)),
            )
            return [{"type": "text", "text": json.dumps(res, indent=2)}]
        if name == "drag":
            res = d.drag(
                int(args["x1"]),
                int(args["y1"]),
                int(args["x2"]),
                int(args["y2"]),
                steps=int(args.get("steps", 10)),
                button=str(args.get("button", "left")),
            )
            return [{"type": "text", "text": json.dumps(res, indent=2)}]
        if name == "scroll":
            res = d.scroll(
                int(args["x"]),
                int(args["y"]),
                delta_y=int(args.get("delta_y", -120)),
            )
            return [{"type": "text", "text": json.dumps(res, indent=2)}]
        if name == "select_tab":
            res = d.select_tab(args["tab"])
            return [{"type": "text", "text": json.dumps(res, indent=2)}]
        if name == "select_combo":
            res = d.select_combo(str(args["combo_query"]), str(args["option"]))
            return [{"type": "text", "text": json.dumps(res, indent=2)}]
        if name == "type_text":
            res = d.type_text(
                str(args["text"]),
                target=args.get("target"),
                clear=bool(args.get("clear", True)),
                press_enter=bool(args.get("press_enter", False)),
            )
            return [{"type": "text", "text": json.dumps(res, indent=2)}]
        if name == "press_key":
            res = d.press_key(str(args["key"]))
            return [{"type": "text", "text": json.dumps(res, indent=2)}]
        if name == "wait_idle":
            res = d.wait_idle(
                timeout_s=float(args.get("timeout_s", 60.0)),
                wait_for_text=args.get("wait_for_text"),
                require_not_busy=bool(args.get("require_not_busy", True)),
            )
            return [{"type": "text", "text": json.dumps(res, indent=2)}]
        if name == "get_state":
            return [{"type": "text", "text": json.dumps(d.get_state(), indent=2)}]
        if name == "get_logs":
            return [{"type": "text", "text": json.dumps(d.get_logs(tail=int(args.get("tail", 50))), indent=2)}]
        raise ValueError(f"Unknown tool: {name}")

    def _handle_request(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "notifications/initialized" or req_id is None:
            return None

        if method == "initialize":
            proto = str(params.get("protocolVersion") or "2024-11-05")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "magic-mirror-ui", "version": "1.0.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            try:
                content = self._dispatch_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": content, "isError": False},
                }
            except Exception as exc:
                tb = traceback.format_exc(limit=8)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error in {tool_name}: {exc}\n{tb}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_forever(self) -> None:
        try:
            while True:
                msg = self._read_message()
                if msg is None:
                    break
                resp = self._handle_request(msg)
                if resp is not None:
                    self._write_message(resp)
        finally:
            try:
                if self._driver.is_running:
                    self._driver.close()
            except Exception:
                pass


def main() -> None:
    # Reserve the real stdout fd exclusively for MCP JSON-RPC frames; route stray prints to stderr.
    proto_out_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_out_fd, "wb", buffering=0)
    proto_in = sys.stdin.buffer
    sys.stdout = sys.stderr

    server = StdioMCPServer(proto_in, proto_out)
    server.serve_forever()


if __name__ == "__main__":
    main()
