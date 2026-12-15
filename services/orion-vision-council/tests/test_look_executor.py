from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.look_executor import LookExecutorDeps, run_room_arrival_look
from orion.schemas.vision import RoomArrivalLookRequestV1
from orion.vision.room_arrival_look import LookRateLimiter


@pytest.mark.asyncio
async def test_look_executor_dedupes_cap(monkeypatch) -> None:
    settings = MagicMock()
    settings.look_cam0_enabled = True
    settings.look_cam0_max_per_day = 1
    settings.look_cam0_cooldown_sec = 0
    settings.FOVEAL_FRAMES_DIR = "/tmp"
    settings.SERVICE_NAME = "vision-council"
    settings.SERVICE_VERSION = "0.1.0"
    settings.CHANNEL_COUNCIL_PUB = "orion:vision:events"

    bus = AsyncMock()
    req = RoomArrivalLookRequestV1(
        arrival_event_id="arr1",
        stream_id="cam0",
        correlation_id="c1",
        requested_at=datetime.now(timezone.utc),
    )
    lim = LookRateLimiter(max_per_day=0, cooldown_sec=0)
    out = await run_room_arrival_look(bus, settings, req, rate_limiter=lim)
    assert out.get("skipped") and out.get("reason") == "declined:cap"
    bus.publish.assert_not_called()


@pytest.mark.asyncio
async def test_look_executor_happy_path(monkeypatch, tmp_path: Path) -> None:
    epoch_ms = int(time.time() * 1000)
    frame = tmp_path / f"cam0_cam0_{epoch_ms}_abcd1234.jpg"
    # minimal complete JPEG (SOI + EOI)
    frame.write_bytes(b"\xff\xd8\xff\xd9")

    settings = SimpleNamespace(
        look_cam0_enabled=True,
        look_cam0_max_per_day=6,
        look_cam0_cooldown_sec=0,
        FOVEAL_FRAMES_DIR=str(tmp_path),
        look_enrolled_subject="juniper",
        SERVICE_NAME="vision-council",
        SERVICE_VERSION="0.1.0",
        CHANNEL_COUNCIL_PUB="orion:vision:events",
        FOVEAL_LLM_ROUTE="chat",
    )

    published: list = []

    async def _pub(bus, event, **kwargs):
        published.append(event.event_kind)

    monkeypatch.setattr("app.look_executor.publish_grammar_event", _pub)

    deps = LookExecutorDeps(
        run_face=AsyncMock(return_value={"candidates": [{"subject": "juniper", "state": "possible", "similarity": 0.5}]}),
        run_detect_labels=AsyncMock(return_value={"person", "desk"}),
        run_foveal=AsyncMock(return_value="Sitting at the desk."),
    )
    bus = AsyncMock()
    req = RoomArrivalLookRequestV1(
        arrival_event_id="arr2",
        stream_id="cam0",
        correlation_id="00000000-0000-4000-8000-000000000002",
        requested_at=datetime.now(timezone.utc),
    )
    out = await run_room_arrival_look(
        bus, settings, req, deps=deps, rate_limiter=LookRateLimiter(max_per_day=6, cooldown_sec=0)
    )
    assert out.get("ok") is True
    assert out.get("expect_met") is True
    assert "act_opened" in published
    assert "act_closed" in published
    bus.publish.assert_called_once()
