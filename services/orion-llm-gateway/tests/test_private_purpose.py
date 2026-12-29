"""The thread keeper's answers are made of chat words. They go back to it, and nowhere else: no log line, no print, no copy for the vector store."""
from __future__ import annotations

import asyncio
import logging
import uuid
from types import SimpleNamespace

import httpx
import pytest

from app import main as gateway
from app import upstream_cancel
from orion.core.bus.bus_schemas import BaseEnvelope, ChatRequestPayload, LLMMessage, ServiceRef

ANSWER = {"model": "m", "choices": [{"finish_reason": "stop", "reasoning": "SECRET why", "message": {
    "content": "<think>SECRET thought</think>{\"moves\": \"SECRET\"}", "reasoning_content": "SECRET reasons"}}]}
ODD = {"model": "m", "choices": [{"finish_reason": "stop", "message": {"content": None, "thinking": "SECRET"}}]}
PARTS = {"model": "m", "choices": [{"finish_reason": "stop", "message": {"content": [{"type": "thinking", "text": "SECRET part"}, {"type": "text", "text": "{}"}]}}]}
BROKEN = {"error": {"message": "can not read 'SECRET'"}}


async def _call(monkeypatch, purpose, status, body, debug):
    published = []

    async def publish(channel, envelope):
        published.append(str(envelope))

    monkeypatch.setenv("DEBUG_THOUGHT_PROCESS", debug)
    monkeypatch.setattr(upstream_cancel, "cancellable_transport", lambda: httpx.MockTransport(lambda r: httpx.Response(status, json=body)))
    monkeypatch.setattr(gateway, "bus_handle", SimpleNamespace(enabled=True, publish=publish, redis=None))
    out = await gateway.handle_chat(BaseEnvelope(
        kind="llm.chat.request", source=ServiceRef(name="t", node="n", version="0"), correlation_id=str(uuid.uuid4()),
        payload=ChatRequestPayload(messages=[LLMMessage(role="user", content="SECRET prompt")], route="agent", options={"purpose": purpose}).model_dump(mode="json")))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    return out.payload, published


@pytest.mark.asyncio
@pytest.mark.parametrize("debug", ["false", "true"])
@pytest.mark.parametrize("purpose, status, body", [("chat_threads", 200, ANSWER), ("chat_threads", 502, BROKEN), ("chat_threads", 200, BROKEN), ("chat_threads", 200, ODD),
                                                   ("chat_threads", 200, PARTS), ("other", 200, ANSWER)])
async def test_a_private_answer_goes_only_to_who_asked(fake_pool, monkeypatch, caplog, capsys, purpose, status, body, debug):
    with caplog.at_level(logging.INFO):
        reply, published = await _call(monkeypatch, purpose, status, body, debug)
    seen = caplog.text + capsys.readouterr().out + "".join(published)
    if purpose == "other":      # or this test would see nothing
        assert "SECRET reasons" in seen and any("SECRET" in p for p in published)
        return
    assert "SECRET" not in seen
    if body is ANSWER:
        assert reply.content == '{"moves": "SECRET"}' and not reply.reasoning_content and not reply.reasoning_trace and not reply.inline_think_content
        assert "reasons" not in str(reply.raw) and "why" not in str(reply.raw)
    elif body is BROKEN:
        assert reply.raw["error"] == ("upstream_http_5xx" if status == 502 else "upstream_error") and "SECRET" not in str(reply.raw)
