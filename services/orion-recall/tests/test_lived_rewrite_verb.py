"""Lived-memory rewrite stays on the gateway and names llm_call_usage.verb."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from orion.core.bus.bus_schemas import ServiceRef

from app.lived_rewrite import BusRewriter, ContextTurn


class _Codec:
    def decode(self, _data):
        return SimpleNamespace(
            ok=True,
            error=None,
            envelope=SimpleNamespace(payload={"content": "the game last night"}),
        )


class _Bus:
    def __init__(self) -> None:
        self.codec = _Codec()
        self.payload = None
        self.channel = None
        self.kind = None

    async def rpc_request(self, channel, env, *, reply_channel, timeout_sec):
        self.channel = channel
        self.kind = env.kind
        self.payload = env.payload
        return {"data": b"x"}


def _rewrite(*, short: bool) -> dict:
    bus = _Bus()
    rewriter = BusRewriter(
        bus,
        channel="orion:exec:request:LLMGatewayService",
        route="quick_turn",
        timeout_sec=2.5,
        source=ServiceRef(name="recall", version="0"),
    )
    asyncio.run(rewriter("okay, I beat it!", [ContextTurn(user="playing a game", orion="nice")], short=short))
    assert bus.payload is not None
    assert bus.channel == "orion:exec:request:LLMGatewayService"
    assert bus.kind == "llm.chat.request"
    return bus.payload


def test_general_rewrite_names_the_verb_on_the_gateway_request() -> None:
    payload = _rewrite(short=False)
    assert payload["options"]["verb"] == "lived_memory_query_rewrite"
    assert payload["options"]["purpose"] == "lived_memory_query_rewrite"
    assert payload["route"] == "quick_turn"


def test_short_rewrite_names_the_short_verb_on_the_gateway_request() -> None:
    payload = _rewrite(short=True)
    assert payload["options"]["verb"] == "lived_memory_query_rewrite_short"
    assert payload["options"]["purpose"] == "lived_memory_query_rewrite_short"
