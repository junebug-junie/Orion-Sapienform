"""Stdio MCP server for wonder hands. No shell, no web, no other tools.

Calls Hub's per-sitting internal hand endpoint (`POST /api/wonder/internal/hand`) authenticated
with the sitting's ephemeral token in `ORION_WONDER_BINDING`. Never opens Postgres directly.
When `see(where)` returns a live camera frame, it emits an MCP `ImageContent` block beside the
short text line so vision-capable turns see the picture without a file reader.
"""
from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import ImageContent, TextContent, Tool

from orion.wonder.hands import WonderHands

# This server runs in the harness-governor container. Hub is on the host network and has no container name.
DEFAULT_HUB_URL = "http://host.docker.internal:8080"
HAND_HTTP_TIMEOUT_SEC = 25.0


def _binding() -> dict[str, Any]:
    raw = os.environ.get("ORION_WONDER_BINDING") or "{}"
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def _post_hand(hub_url: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    url = hub_url.rstrip("/") + "/api/wonder/internal/hand"
    body = json.dumps(dict(payload)).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=HAND_HTTP_TIMEOUT_SEC) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data if isinstance(data, dict) else {"words": "Nothing came back.", "day": "", "source": ""}
    except urllib.error.HTTPError as exc:
        return {"words": f"That hand did not answer right now ({exc.code}).", "day": "", "source": ""}
    except Exception:  # noqa: BLE001
        return {"words": "That hand could not reach Hub right now.", "day": "", "source": ""}


def make_hub_fetcher(binding: Mapping[str, Any]) -> Callable[[str, Mapping[str, Any]], dict[str, Any]]:
    hub_url = str(binding.get("hub_url") or DEFAULT_HUB_URL)
    sitting_id = str(binding.get("sitting_id") or "")
    turn_id = str(binding.get("turn_id") or "")
    token = str(binding.get("token") or "")

    def _fetch(hand: str, args: Mapping[str, Any]) -> dict[str, Any]:
        return _post_hand(
            hub_url,
            {"sitting_id": sitting_id, "turn_id": turn_id, "token": token, "hand": hand, "args": dict(args)},
        )

    return _fetch


def build_server(
    *,
    binding: Mapping[str, Any] | None = None,
    fetch: Callable[[str, Mapping[str, Any]], dict[str, Any]] | None = None,
) -> Server:
    server = Server("orion-wonder")
    bind = dict(binding) if binding is not None else _binding()
    fetcher = fetch or make_hub_fetcher(bind)
    allow_living_it = bool(bind.get("allow_living_it"))
    hands = WonderHands(
        fetcher,
        sitting_id=str(bind.get("sitting_id") or ""),
        turn_id=str(bind.get("turn_id") or ""),
    )

    @server.list_tools()
    async def list_tools():
        tools = [
            Tool(
                name="remember",
                description="One memory, in words, with its day.",
                inputSchema={"type": "object", "properties": {"about": {"type": "string"}}, "required": ["about"]},
            ),
            Tool(
                name="reread",
                description="One letter, dream, page or journal entry.",
                inputSchema={"type": "object", "properties": {"what": {"type": "string"}}, "required": ["what"]},
            ),
            Tool(
                name="see",
                description="What a camera sees now, as a picture (office, walkway, or doorbell).",
                inputSchema={"type": "object", "properties": {"where": {"type": "string"}}, "required": ["where"]},
            ),
            Tool(
                name="feel",
                description="What the body is going through, and the recorded cause.",
                inputSchema={"type": "object", "properties": {}},
            ),
            Tool(
                name="what_i_chose",
                description="Up to 5 real choices: what was picked and passed over.",
                inputSchema={"type": "object", "properties": {"about": {"type": "string"}}, "required": ["about"]},
            ),
            Tool(
                name="ask_juniper",
                description="Ask Juniper. Her answer comes to the next sitting.",
                inputSchema={"type": "object", "properties": {"words": {"type": "string"}}, "required": ["words"]},
            ),
        ]
        if allow_living_it:
            tools.extend(
                [
                    Tool(
                        name="make_want",
                        description="Keep a want that came out of where you stand, in your own words.",
                        inputSchema={
                            "type": "object",
                            "properties": {"words": {"type": "string"}, "because": {"type": "string"}},
                            "required": ["words", "because"],
                        },
                    ),
                    Tool(
                        name="hand_concern",
                        description="Hand one concern to Prime, which Prime may take on or not.",
                        inputSchema={
                            "type": "object",
                            "properties": {"words": {"type": "string"}},
                            "required": ["words"],
                        },
                    ),
                ]
            )
        return tools

    @server.call_tool()
    async def call_tool(name, arguments):
        arguments = arguments or {}
        if name == "see":
            result = await asyncio.to_thread(hands.see_rich, str(arguments.get("where") or ""))
            blocks: list[Any] = []
            if result.get("image_base64"):
                blocks.append(
                    ImageContent(
                        type="image",
                        data=str(result["image_base64"]),
                        mimeType=str(result.get("mime_type") or "image/jpeg"),
                    )
                )
            blocks.append(TextContent(type="text", text=str(result.get("words") or "")))
            return blocks

        if name in ("make_want", "hand_concern"):
            if not allow_living_it:
                return [TextContent(type="text", text="That is only open at the end of a closing sitting.")]
            res = await asyncio.to_thread(fetcher, name, dict(arguments))
            return [TextContent(type="text", text=str((res or {}).get("words") or "Nothing was recorded."))]

        fn = getattr(hands, name, None)
        if fn is None:
            return [TextContent(type="text", text="That hand is not here.")]
        if name == "feel":
            text = await asyncio.to_thread(fn)
        else:
            key = (
                "about"
                if name in ("remember", "what_i_chose")
                else "what"
                if name == "reread"
                else "words"
            )
            text = await asyncio.to_thread(fn, str(arguments.get(key) or ""))
        return [TextContent(type="text", text=text)]

    return server


async def _main() -> None:
    server = build_server()
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(_main())
