"""A stub MCP server that replays a saved tools/list response over stdio.

ToolScope only evaluates tool *selection*, so servers never need to execute anything: the stub
lets CI exercise the real MCP handshake and tools/list without SaaS credentials.

    toolscope stub catalogs/github.json
"""

from __future__ import annotations

import json
from pathlib import Path

import anyio


def build_server(fixture: Path, name: str | None = None):
    import mcp_types as types
    from mcp.server.lowlevel import Server

    from .snapshot import parse_tools_list

    raw = parse_tools_list(json.loads(fixture.read_text()))
    tools = [types.Tool.model_validate(t) for t in raw]

    async def on_list_tools(ctx, params):  # noqa: ARG001
        return types.ListToolsResult(tools=tools)

    async def on_call_tool(ctx, params):  # noqa: ARG001
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"[toolscope stub] {params.name} was not executed")],
            is_error=False,
        )

    return Server(name or fixture.stem, on_list_tools=on_list_tools, on_call_tool=on_call_tool)


def run_stub(fixture: Path, name: str | None = None) -> None:
    from mcp.server.stdio import stdio_server

    server = build_server(fixture, name)

    async def main() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(main)
