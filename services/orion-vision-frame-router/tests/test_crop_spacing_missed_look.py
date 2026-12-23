"""A look that finds nobody hands the next look its crops back (carbon, crops_min_seconds_between)."""

import asyncio

import pytest
from orion.schemas.vision import VisionObject
from test_walkway_caption_dispatch import _make, _reply, _triggered_primary


async def _look(d, bus):
    """The detector task of one look (carbon's face check goes out right after it)."""
    bus.published.clear()
    await _triggered_primary(d, bus, "carbon")
    (env,) = [e for _, e in bus.published if e.payload["task_type"] == "retina_fast"]
    return env


@pytest.mark.parametrize("seen, next_carries_crops", [(True, False), (False, True)])
def test_one_missed_detection_does_not_open_a_ten_second_hole(seen, next_carries_crops) -> None:
    """orion-sql-writer joins a box to the last one only within 10 s; a missed crop look would leave 10 s."""
    async def go() -> None:
        d, bus = _make()
        first = await _look(d, bus)
        assert first.payload["request"]["want_crop_embeddings"] is True
        person = [VisionObject(label="person", score=0.9, box_xyxy=[10, 10, 200, 300])] if seen else []
        await d.handle_reply_envelope(_reply(str(first.correlation_id), stream="carbon", objects=person))
        second = await _look(d, bus)
        assert second.payload["request"]["want_crop_embeddings"] is next_carries_crops
        assert second.payload["request"]["want_crop_faces"] is next_carries_crops

    asyncio.run(go())
