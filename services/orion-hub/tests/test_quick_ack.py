"""The quick ack and the mutters: one line from the small model, or nothing (orion/hub/quick_ack.py)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from orion.hub import quick_ack
from orion.hub.runtime_activity import step_detail
from test_durable_chat_turn_patch1 import _FakeRedis

SETTINGS = SimpleNamespace(SERVICE_NAME="orion-hub", SERVICE_VERSION="0", NODE_NAME="test")


class _Exec:
    enabled = True

    def __init__(self, answer):
        self.answer, self.asked, self.redis = answer, [], _FakeRedis()
        self.codec = SimpleNamespace(decode=lambda data: SimpleNamespace(ok=True, envelope=SimpleNamespace(payload=data)))

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec):
        self.asked.append((channel, envelope, timeout_sec))
        if isinstance(self.answer, Exception):
            raise self.answer
        return {"data": {"result": {"final_text": self.answer}}}


async def _ack(answer):
    bus = _Exec(answer)
    line = await quick_ack.ack_line(user_message="thanks", before="", doing="", message_id="m-1", bus=bus, settings=SETTINGS)
    return line, bus


@pytest.mark.asyncio
async def test_the_ack_is_one_line_from_the_small_model_under_its_own_id():
    line, bus = await _ack(json.dumps({"line": " Mm,\n sure. "}))
    channel, envelope, wait = bus.asked[0]
    assert line == "Mm, sure." and channel == "orion:cortex:exec:request:chat" and wait == quick_ack.WAIT_SEC
    assert envelope.payload["plan"]["verb_name"] == "quick_ack" and envelope.payload["context"]["llm_route"] == "quick_turn"
    assert str(envelope.correlation_id) != "m-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [TimeoutError(), "", "not json", json.dumps({"line": "  "}),
                                    "[Error: llamacpp timed out after waiting]"])
async def test_anything_else_is_no_line(answer):
    assert (await _ack(answer))[0] is None


@pytest.mark.asyncio
async def test_the_saved_row_says_that_it_was_autopilot():
    bus = _Exec("")
    assert await quick_ack.quick_ack_meta(bus, "m-1") == {}
    await quick_ack.keep_ack(bus, "m-1", "Mm, sure.")
    await quick_ack.keep_mutter(bus, "m-1", "Still in the logs.")
    kept = (await quick_ack.quick_ack_meta(bus, "m-1"))["quick_ack"]
    assert kept["autopilot"] is True and kept["line"] == "Mm, sure." and [m["line"] for m in kept["mutters"]] == ["Still in the logs."]


def test_only_work_is_muttered_about():
    def step(block):
        return {"raw": {"type": "assistant", "message": {"content": [block]}}}
    assert "Grep" in step_detail(step({"type": "tool_use", "name": "Grep", "input": {"pattern": "bench"}}))
    assert step_detail(step({"type": "text", "text": "thinking aloud"})) == ""
    assert step_detail(step({"type": "tool_result", "content": "secret body"})) == ""
