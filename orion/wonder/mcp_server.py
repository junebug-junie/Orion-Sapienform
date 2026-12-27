"""Stdio MCP server for wonder hands. No shell, no web, no other tools."""
from __future__ import annotations

import asyncio
import json
import os

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from orion.wonder.hands import WonderHands


def _binding() -> dict:
    raw = os.environ.get("ORION_WONDER_BINDING") or "{}"
    return json.loads(raw)


def _fetch(kind: str, args: dict):
    # Live reads are filled in by Hub through a local helper when the sitting runs.
    # The MCP process itself does not open Postgres.
    return {"words": "This hand is bound to the sitting. Hub answers it.", "day": "", "source": kind}


def build_server() -> Server:
    server = Server("orion-wonder")
    bind = _binding()
    hands = WonderHands(_fetch, sitting_id=str(bind.get("sitting_id") or ""), turn_id=str(bind.get("turn_id") or ""))

    @server.list_tools()
    async def list_tools():
        return [
            Tool(name="remember", description="One memory, in words, with its day.",
                 inputSchema={"type": "object", "properties": {"about": {"type": "string"}}, "required": ["about"]}),
            Tool(name="reread", description="One letter, dream, page or journal entry.",
                 inputSchema={"type": "object", "properties": {"what": {"type": "string"}}, "required": ["what"]}),
            Tool(name="see", description="What a camera sees now, as a picture.",
                 inputSchema={"type": "object", "properties": {"where": {"type": "string"}}, "required": ["where"]}),
            Tool(name="feel", description="What the body is going through, and the recorded cause.",
                 inputSchema={"type": "object", "properties": {}}),
            Tool(name="what_i_chose", description="Up to 5 real choices: what was picked and passed over.",
                 inputSchema={"type": "object", "properties": {"about": {"type": "string"}}, "required": ["about"]}),
            Tool(name="ask_juniper", description="Ask Juniper. Her answer comes to the next sitting.",
                 inputSchema={"type": "object", "properties": {"words": {"type": "string"}}, "required": ["words"]}),
        ]

    @server.call_tool()
    async def call_tool(name, arguments):
        arguments = arguments or {}
        fn = getattr(hands, name, None)
        if fn is None:
            text = "That hand is not here."
        elif name == "feel":
            text = fn()
        else:
            key = "about" if name in ("remember", "what_i_chose") else "what" if name == "reread" else "where" if name == "see" else "words"
            text = fn(str(arguments.get(key) or ""))
        return [TextContent(type="text", text=text)]

    return server


async def _main() -> None:
    server = build_server()
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(_main())
