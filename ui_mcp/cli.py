#!/usr/bin/env python3
"""Interactive / scriptable stdio MCP client for driving Magic Mirror UI tests.

Usage:
  python -m ui_mcp.cli steps.json
  echo '[{"tool":"launch_app","args":{"device":"cpu"}},{"tool":"screenshot","args":{"name":"home"}}]' | python -m ui_mcp.cli -
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent


class MCPStdioClient:
    """Spawns ``ui_mcp/server.py`` and communicates strictly over MCP JSON-RPC 2.0 stdio."""

    def __init__(self, python_exe: str | None = None) -> None:
        exe = python_exe or sys.executable
        self._proc = subprocess.Popen(
            [exe, str(_REPO_ROOT / "ui_mcp" / "server.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(_REPO_ROOT),
        )
        self._req_id = 0

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._req_id += 1
        req: dict[str, Any] = {"jsonrpc": "2.0", "id": self._req_id, "method": method}
        if params is not None:
            req["params"] = params
        self._proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
            raise RuntimeError(f"MCP server closed unexpectedly. stderr:\n{err}")
        return json.loads(line.decode("utf-8"))

    def initialize(self) -> dict[str, Any]:
        resp = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "magic-mirror-cli", "version": "1.0.0"},
            },
        )
        assert self._proc.stdin is not None
        self._proc.stdin.write((json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n").encode("utf-8"))
        self._proc.stdin.flush()
        return resp

    def list_tools(self) -> list[dict[str, Any]]:
        return self._rpc("tools/list")["result"]["tools"]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        result = resp.get("result") or {}
        text_blocks = [b.get("text", "") for b in result.get("content") or [] if b.get("type") == "text"]
        text = "\n".join(text_blocks)
        parsed: Any = text
        try:
            parsed = json.loads(text)
        except Exception:
            pass
        return {
            "isError": bool(result.get("isError", False)),
            "hasImage": any(b.get("type") == "image" for b in result.get("content") or []),
            "data": parsed,
        }

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.wait(timeout=10)
        except Exception:
            self._proc.kill()


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m ui_mcp.cli <steps.json | ->", file=sys.stderr)
        sys.exit(2)
    src = sys.argv[1]
    raw = sys.stdin.read() if src == "-" else Path(src).read_text(encoding="utf-8")
    steps = json.loads(raw)
    if not isinstance(steps, list):
        raise ValueError("Input must be a JSON array of {tool, args} steps")

    client = MCPStdioClient()
    try:
        client.initialize()
        out: list[dict[str, Any]] = []
        for idx, step in enumerate(steps):
            tool = str(step["tool"])
            args = dict(step.get("args") or {})
            if tool == "screenshot" and "return_image" not in args:
                args["return_image"] = False
            res = client.call_tool(tool, args)
            out.append({"step": idx, "tool": tool, "isError": res["isError"], "data": res["data"]})
            if res["isError"] and not step.get("allow_error", False):
                break
        print(json.dumps(out, indent=2))
    finally:
        client.close()


if __name__ == "__main__":
    main()
