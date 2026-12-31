"""The body car's own view (stream body_car, orion-body-roam) makes no window, no presence and no person crop."""
from __future__ import annotations

import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.vision import VisionArtifactPayload

import app.main as main_mod


@pytest.mark.asyncio
@pytest.mark.parametrize("stream,kept", [("body_car", False), ("cam0", True)])
async def test_only_house_cameras_are_buffered(stream, kept):
    svc = main_mod.WindowService()
    svc._publish_crop_observation = AsyncMock()
    art = VisionArtifactPayload(artifact_id="a1", correlation_id="c1", task_type="detect_open_vocab", device="cpu",
                                inputs={"stream_id": stream}, outputs={"objects": []}, timing={}, model_fingerprints={})
    env = BaseEnvelope(kind="vision.artifact", source=ServiceRef(name="t"), correlation_id=uuid.uuid4(),
                       payload=art.model_dump(mode="json"))
    svc.bus = SimpleNamespace(codec=SimpleNamespace(decode=lambda _d: SimpleNamespace(ok=True, envelope=env)))
    await svc._on_intake({"data": b"x"})
    assert bool(svc._buffers.get(stream)) is kept
    assert svc._publish_crop_observation.await_count == int(kept)
