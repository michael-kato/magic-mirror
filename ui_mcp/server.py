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


from ui_mcp.tool_specs import TOOL_SPECS_BY_NAME, build_mcp_tools

TOOLS: list[dict[str, Any]] = build_mcp_tools()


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
        spec = TOOL_SPECS_BY_NAME.get(name)
        if spec is None:
            raise ValueError(f"Unknown tool: {name}")
        kwargs = spec.bind_driver_kwargs(args)
        method = getattr(self._driver, spec.driver_method)
        res = method(**kwargs)
        b64 = res.pop(spec.image_result_field, None) if spec.image_result_field else None
        blocks: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(res, indent=2)}]
        if b64:
            blocks.append({"type": "image", "data": b64, "mimeType": "image/png"})
        return blocks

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
