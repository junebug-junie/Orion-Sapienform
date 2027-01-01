"""Agent council stays on the gateway and names llm_call_usage.verb."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
for path in (str(REPO_ROOT), str(SERVICE_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from app.llm_client import LLMClient
from app.models import AgentConfig


class _Codec:
    def decode(self, _data):
        return SimpleNamespace(
            ok=True,
            error=None,
            envelope=SimpleNamespace(payload={"content": "ok"}),
        )


class _Bus:
    def __init__(self) -> None:
        self.codec = _Codec()
        self.payload = None
        self.kind = None

    async def rpc_request(self, request_channel, envelope, *, reply_channel, timeout_sec):
        self.kind = envelope.kind
        self.payload = envelope.payload
        return {"data": b"x"}


def test_council_generate_names_the_verb_on_the_gateway_request() -> None:
    bus = _Bus()
    client = LLMClient(bus)
    agent = AgentConfig(name="critic", role_description="Find holes.")
    text = asyncio.run(client.generate(agent, prompt="Say one word."))
    assert text == "ok"
    assert bus.kind == "llm.chat.request"
    assert bus.payload["options"]["verb"] == "agent_council_generate"
