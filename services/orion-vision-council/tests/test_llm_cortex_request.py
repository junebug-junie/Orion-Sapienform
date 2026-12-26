"""Main interpretation asks cortex; the foveal probe stays on the gateway."""
from __future__ import annotations

import ast
import json
import uuid
from pathlib import Path

import pytest
import yaml

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec

from orion.gpu_pool.shed_backoff import BASE_SEC, ShedBackoff

from app import main as council_main
from app.main import CouncilService, _SERVED_MODEL

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]
# What cortex-exec and cortex-orch really return. services/orion-cortex-exec/tests/test_vision_council_reply_contract.py
# and services/orion-cortex-orch/tests/test_vision_council_orch_refusals.py run the real code and fail when
# these stop matching.
FIXTURES = REPO / "orion/cognition/tests/fixtures"
REPLIES = json.loads((FIXTURES / "vision_council_cortex_replies.json").read_text())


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
    assert svc._rpc_bus.timeout_sec == 100.0


@pytest.mark.asyncio
async def test_the_options_are_the_ones_exec_and_the_gateway_are_tested_with():
    svc = CouncilService()
    svc._rpc_bus = FakeRpcBus(REPLIES["served"])
    await svc._call_llm_raw("PROMPT", _src())
    options = dict(svc._rpc_bus.envelope.payload["options"])
    assert options.pop("structured_output_schema")
    assert options == json.loads((FIXTURES / "vision_council_cortex_request_options.json").read_text())


@pytest.mark.asyncio
async def test_each_wait_outlives_the_one_below_it():
    """gateway budget < exec step < orch wait < council wait, so the named failure arrives."""
    svc = CouncilService()
    svc._rpc_bus = FakeRpcBus(REPLIES["served"])
    await svc._call_llm_raw("PROMPT", _src())
    options = svc._rpc_bus.envelope.payload["options"]
    verb = yaml.safe_load((REPO / "orion/cognition/verbs/vision_council_interpret.yaml").read_text())
    exec_step = verb["timeout_ms"] / 1000.0
    assert options["gateway_read_timeout_sec"] < exec_step < options["timeout_sec"] < svc._rpc_bus.timeout_sec


@pytest.mark.asyncio
async def test_a_real_exec_reply_gives_the_text_and_the_served_model():
    svc = CouncilService()
    svc._rpc_bus = FakeRpcBus(REPLIES["served"])
    assert await svc._call_llm_raw("PROMPT", _src()) == '{"scene_summary": "a desk"}'
    assert _SERVED_MODEL.get() == "/models/gguf/served-model.gguf"


@pytest.mark.asyncio
async def test_a_real_truncated_exec_reply_is_dropped():
    svc = CouncilService()
    svc._rpc_bus = FakeRpcBus(REPLIES["truncated"])
    assert await svc._call_llm_raw("PROMPT", _src()) is None


class NoReplyBus(FakeRpcBus):
    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec):
        self.envelope = envelope
        raise TimeoutError("RPC timeout")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bus, named",
    [
        (FakeRpcBus(REPLIES["exec_timeout"]), "RPC timeout"),
        (FakeRpcBus(REPLIES["orch_unknown_verb"]), "inactive_verb:vision_council_interpret"),
        (FakeRpcBus(REPLIES["orch_exec_silent"]), "RPC timeout"),
        (NoReplyBus(None), "no reply in 100s"),
    ],
    ids=["exec_timeout", "orch_unknown_verb", "orch_exec_silent", "no_reply"],
)
async def test_a_failed_hop_is_named_and_does_not_end_a_shed_episode(monkeypatch, bus, named):
    """A probe that dies in orch or exec learned nothing about the pool."""
    lines = []
    monkeypatch.setattr(council_main.logger, "warning", lambda msg, *a, **k: lines.append(str(msg)))
    now = [1000.0]
    svc = CouncilService()
    svc._shed_backoff = ShedBackoff(name="t", clock=lambda: now[0], rng=lambda: 0.5, log=lambda m: None)
    key = council_main.settings.COUNCIL_LLM_ROUTE

    svc._rpc_bus = FakeRpcBus(REPLIES["shed"])
    assert await svc._call_llm_raw("PROMPT", _src()) is None
    assert svc._shed_backoff.reason(key) == "shed:cabinet_hot"

    now[0] += BASE_SEC * 2
    svc._rpc_bus = bus
    window = _src()
    assert await svc._call_llm_raw("PROMPT", window) is None
    assert svc._shed_backoff.reason(key) == "shed:cabinet_hot"
    # bus_tract finds an unread window by this id, so the ask must carry the window's own.
    assert bus.envelope.correlation_id == window.correlation_id
    assert any(
        "cortex hop failed" in line and named in line and str(window.correlation_id) in line for line in lines
    )
    # The probe was released: the very next window asks again.
    assert svc._shed_backoff.admit(key)[0] is None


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
