"""The body car's own view (stream body_car, orion-body-roam) costs the council no model call and makes no event."""
import sys
import uuid
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.vision import VisionWindowPayload

from app.main import CouncilService


def _window(stream: str) -> BaseEnvelope:
    window = VisionWindowPayload(window_id="w1", start_ts=1.0, end_ts=2.0, stream_id=stream, artifact_ids=["a1"],
                                 summary={"item_count": 1, "captions": ["a chair"],
                                          "evidence": {"hard_labels": ["chair"]}})
    return BaseEnvelope(kind="vision.window", source=ServiceRef(name="t"), correlation_id=uuid.uuid4(),
                        payload=window.model_dump(mode="json"))


@pytest.mark.asyncio
@pytest.mark.parametrize("stream,calls", [("body_car", 0), ("cam0", 1)])
async def test_only_house_cameras_reach_the_model(stream, calls):
    svc = CouncilService()
    svc.bus = AsyncMock()
    svc._call_llm_raw = AsyncMock(return_value=None)
    svc._maybe_publish_unresolved = AsyncMock()
    await svc._process_window(_window(stream))
    assert svc._call_llm_raw.await_count == calls
    assert svc._maybe_publish_unresolved.await_count == calls
    if stream == "body_car":
        svc.bus.publish.assert_not_awaited()
