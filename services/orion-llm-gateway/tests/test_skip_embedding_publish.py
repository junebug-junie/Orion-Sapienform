"""``skip_embedding_publish``: a caller can keep its reply out of the vector store of replies. Every other reply still goes there."""
import asyncio
import sys
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from orion.core.bus.bus_schemas import BaseEnvelope, ChatRequestPayload, LLMMessage, ServiceRef  # noqa: E402

from app import main  # noqa: E402


@pytest.mark.asyncio
@pytest.mark.parametrize("options,published", [({}, 1), ({"skip_embedding_publish": False}, 1), ({"skip_embedding_publish": "yes"}, 1),
                                               ({"skip_spark_candidate_publish": True}, 1), ({"skip_embedding_publish": True}, 0)])
async def test_only_the_option_keeps_a_reply_out(fake_pool, options, published):
    req = BaseEnvelope(kind="llm.chat.request", source=ServiceRef(name="t", node="n", version="0"), correlation_id=str(uuid.uuid4()),
                       payload=ChatRequestPayload(messages=[LLMMessage(role="user", content="ping")], route="quick", options=options).model_dump(mode="json"))
    sent = AsyncMock()
    with patch("app.main.run_llm_chat", return_value={"text": "hi", "spark_meta": {}, "raw": {"usage": {}}}), \
            patch("app.main.publish_assistant_embedding", sent), patch("app.main.bus_handle", object()):
        out = await main.handle_chat(req)
        await asyncio.sleep(0)
    assert out.payload.content == "hi" and sent.call_count == published
