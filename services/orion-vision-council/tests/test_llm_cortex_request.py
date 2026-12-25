"""Main interpretation asks cortex; the foveal probe stays on the gateway."""
from __future__ import annotations

import ast
import uuid
from pathlib import Path

import pytest

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec

from app.main import CouncilService

SERVICE = Path(__file__).resolve().parents[1]


def _src():
    return BaseEnvelope(kind="vision.window", source=ServiceRef(name="t"), correlation_id=uuid.uuid4(), payload={})


class FakeRpcBus:
    def __init__(self, reply):
        self.codec = OrionCodec()
        self.reply = reply
        self.channel = None
        self.envelope = None
        self.timeout_sec = None

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec):
        self.channel = channel
        self.envelope = envelope
        self.timeout_sec = timeout_sec
        out = BaseEnvelope(
            kind="cortex.orch.result",
            source=ServiceRef(name="orch"),
            correlation_id=uuid.uuid4(),
            payload=self.reply,
        )
        return {"data": self.codec.encode(out)}


@pytest.mark.asyncio
async def test_main_interpretation_sends_a_verbatim_cortex_verb():
    reply = {
        "ok": True,
        "verb": "vision_council_interpret",
        "status": "success",
        "final_text": '{"ok": true}',
        "steps": [
            {
                "result": {
                    "LLMGatewayService": {
                        "content": '{"ok": true}',
                        "model_used": "qwen",
                        "raw": {},
                    }
                }
            }
        ],
    }
    svc = CouncilService()
    svc._rpc_bus = FakeRpcBus(reply)
    text = await svc._call_llm_raw("PROMPT", _src())
    assert text == '{"ok": true}'
    assert svc._rpc_bus.channel == "orion:cortex:request"
    env = svc._rpc_bus.envelope
    assert env.kind == "cortex.orch.request"
    payload = env.payload if isinstance(env.payload, dict) else env.payload.model_dump(mode="json")
    assert payload["verb"] == "vision_council_interpret"
    assert payload["options"]["caller_messages_verbatim"] is True
    assert payload["options"]["llm_route"] == "metacog_perception"
    assert payload["options"]["execution_lane"] == "background"
    assert payload["options"]["return_json"] is True
    assert payload["options"]["temperature"] == 0.1
    assert payload["options"]["max_tokens"] == 2048
    assert payload["options"]["structured_output_method"]
    assert payload["options"]["structured_output_schema"]
    assert payload["options"]["gateway_read_timeout_sec"] == 90.0
    messages = payload["context"]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": "PROMPT"}
    assert svc._rpc_bus.timeout_sec == 92.0


def test_foveal_probe_still_builds_a_gateway_chat_request():
    source = (SERVICE / "app" / "foveal_probe.py").read_text()
    tree = ast.parse(source)
    kinds = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and node.value == "llm.chat.request"
    ]
    assert kinds
    main = (SERVICE / "app" / "main.py").read_text()
    assert "llm.chat.request" not in main
    assert "vision_council_interpret" in main
