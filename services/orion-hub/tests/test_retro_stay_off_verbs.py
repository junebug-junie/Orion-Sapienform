"""Retro planner and watch stay on the gateway and name llm_call_usage.verb."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from scripts import retro_planner as planner
from scripts.retro_watch import WatchService


class _Codec:
    def __init__(self, content: str) -> None:
        self._content = content

    def decode(self, _data):
        return SimpleNamespace(
            ok=True,
            error=None,
            envelope=SimpleNamespace(payload={"content": self._content, "text": self._content}),
        )


class _Bus:
    def __init__(self, content: str) -> None:
        self.codec = _Codec(content)
        self.payload = None
        self.kind = None

    async def connect(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def rpc_request(self, channel, env, *, reply_channel, timeout_sec):
        self.kind = env.kind
        self.payload = env.payload
        return {"data": b"x"}


def test_retro_choose_names_retro_goal() -> None:
    bus = _Bus(json.dumps({"goal": "wait", "rationale": "Nothing observed."}))
    config = SimpleNamespace(
        ORION_BUS_URL="redis://fake:6379/0",
        LLM_GATEWAY_SERVICE_NAME="LLMGatewayService",
        NODE_NAME="test",
        CHANNEL_LLM_INTAKE="orion:exec:request:LLMGatewayService",
    )
    with patch("orion.core.bus.async_service.OrionBusAsync", lambda *_a, **_k: bus):
        asyncio.run(planner.choose(config, {"observation": {"status": "unknown"}}))
    assert bus.kind == "llm.chat.request"
    assert bus.payload["options"]["verb"] == "retro_goal"
    assert bus.payload["options"]["purpose"] == "retro_goal"


def test_retro_gateway_chat_names_retro_goal_v2() -> None:
    bus = _Bus(json.dumps({"goal": "wait"}))
    config = SimpleNamespace(
        ORION_BUS_URL="redis://fake:6379/0",
        LLM_GATEWAY_SERVICE_NAME="LLMGatewayService",
        NODE_NAME="test",
        CHANNEL_LLM_INTAKE="orion:exec:request:LLMGatewayService",
    )
    with patch("orion.core.bus.async_service.OrionBusAsync", lambda *_a, **_k: bus):
        asyncio.run(planner._gateway_chat(config, "pick a goal", max_tokens=64))
    assert bus.kind == "llm.chat.request"
    assert bus.payload["options"]["verb"] == "retro_goal_v2"


def test_retro_watch_look_names_the_verb() -> None:
    bus = _Bus("a quiet room")
    config = SimpleNamespace(
        LLM_GATEWAY_SERVICE_NAME="LLMGatewayService",
        NODE_NAME="test",
        CHANNEL_LLM_INTAKE="orion:exec:request:LLMGatewayService",
        HUB_RETRO_WATCH_ENABLED=False,
    )
    sitting = SimpleNamespace(enabled=False)
    watch = WatchService(config, sitting=sitting)
    lease = SimpleNamespace(grant=SimpleNamespace(
        lease_id="lease-1", generation=1, role="fast",
    ))
    asyncio.run(watch._default_call(
        bus=bus, want_id=str(uuid4()), prompt="look", refs=[], lease=lease,
    ))
    assert bus.kind == "llm.chat.request"
    assert bus.payload["options"]["verb"] == "retro_watch_look"
    assert bus.payload["options"]["purpose"] == "retro_watch_look"
