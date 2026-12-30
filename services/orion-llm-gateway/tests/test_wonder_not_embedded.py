"""A reply on the route `wonder` never reaches the vector store (wonders test 2). All words are invented."""
from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from orion.core.bus.bus_schemas import BaseEnvelope, ChatRequestPayload, LLMMessage, ServiceRef  # noqa: E402

from app import main  # noqa: E402


@pytest.mark.asyncio
@pytest.mark.parametrize("route,kept", [("quick", True), ("wonder", False)])
async def test_only_another_routes_words_are_published(route, kept):
    sent = []

    async def publish(channel, envelope):
        sent.append((channel, envelope.model_dump_json()))

    async def dispatch(_body, **_k):
        return {"text": "HOLD: PLANTED WORDS", "raw": {}, "spark_vector": [0.1], "backend": "vllm"}

    req = BaseEnvelope(kind="llm.chat.request", source=ServiceRef(name="cortex-exec"), correlation_id=str(uuid.uuid4()),
                       payload=ChatRequestPayload(messages=[LLMMessage(role="user", content="ASKED WORDS")], route=route).model_dump(mode="json"))
    with patch.object(main, "_dispatch_chat", dispatch), patch.object(main, "bus_handle", SimpleNamespace(enabled=True, publish=publish)), \
            patch.object(main.settings, "llm_gateway_grammar_enabled", False):
        out = await main.handle_chat(req)
        await asyncio.sleep(0.05)
    assert out.payload.content == "HOLD: PLANTED WORDS", "the caller still gets them"
    assert any("PLANTED WORDS" in body for _, body in sent) is kept
    assert any(channel == main.settings.channel_embedding_generate for channel, _ in sent) is kept
    assert not any("ASKED WORDS" in body for _, body in sent)


@pytest.mark.asyncio
async def test_health_says_so():
    with patch.object(main.pool_placement, "pool_routes", lambda: {}):
        assert (await main.health())["not_embedded_routes"] == ["wonder"]
