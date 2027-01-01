"""Stay-off gateway calls inside cortex-orch name llm_call_usage.verb."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

from app.decision_router import DecisionRouter
from app.memory_extractor import _rpc_annotation_llm
from orion.core.bus.bus_schemas import ServiceRef
from orion.schemas.cortex.contracts import CortexClientContext, CortexClientRequest


class _Codec:
    def __init__(self, content: str) -> None:
        self._content = content

    def decode(self, _data):
        return SimpleNamespace(
            ok=True,
            error=None,
            envelope=SimpleNamespace(payload={"content": self._content}),
        )


class _Bus:
    def __init__(self, content: str) -> None:
        self.codec = _Codec(content)
        self.payload = None
        self.kind = None
        self.channel = None

    async def connect(self) -> None:
        return None

    async def rpc_request(self, channel, env, *, reply_channel, timeout_sec):
        self.channel = channel
        self.kind = env.kind
        self.payload = env.payload
        return {"data": b"x"}


def test_auto_depth_router_names_the_verb_on_the_gateway_request() -> None:
    bus = _Bus(json.dumps({
        "execution_depth": 0,
        "primary_verb": None,
        "confidence": 0.7,
        "reason": "test",
        "source": "llm",
    }))
    router = DecisionRouter(bus)
    req = CortexClientRequest(
        mode="auto",
        route_intent="auto",
        context=CortexClientContext(
            messages=[{"role": "user", "content": "hello"}],
            raw_user_text="hello",
            user_message="hello",
        ),
    )
    asyncio.run(router.llm_router(
        req,
        correlation_id=str(uuid4()),
        source=ServiceRef(name="cortex-orch", version="t"),
        shortlist=[],
    ))
    assert bus.kind == "llm.chat.request"
    assert bus.payload["options"]["verb"] == "auto_depth_select"


def test_memory_annotation_names_the_verb_on_the_gateway_request(monkeypatch) -> None:
    import app.memory_extractor as mod

    class S:
        auto_router_llm_reply_prefix = "orion:llm:reply"
        auto_router_llm_request_channel = "orion:exec:request:LLMGatewayService"

    monkeypatch.setattr(mod, "get_settings", lambda: S())
    bus = _Bus(json.dumps({
        "worth_saving": True,
        "title": "Lives in Millbrook",
        "summary": "Juniper lives in Millbrook, UT",
        "confidence": "certain",
        "priority": "high_recall",
        "time_horizon": {"kind": "current"},
        "types": ["fact"],
        "tags": [],
        "anchors": [],
        "still_true": [],
        "project": None,
    }))
    asyncio.run(_rpc_annotation_llm(
        bus,
        prompt="annotate this",
        turn_text="I live in Millbrook",
        correlation_id=str(uuid4()),
        source=ServiceRef(name="cortex-orch", version="t"),
        timeout_sec=2.0,
    ))
    assert bus.kind == "llm.chat.request"
    assert bus.payload["options"]["verb"] == "memory_card_annotate"
