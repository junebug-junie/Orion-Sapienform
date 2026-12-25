"""The walkway looks fast while somebody walks through, and not because of the patio skeleton."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from orion.schemas.vision import VisionObject, VisionTaskResultPayload
from test_walkway_caption_dispatch import PERSON, SKELETON, _frame_env, _make, _reply, _triggered_primary

from app.metrics import make_health_details


def _walker(x: float) -> VisionObject:
    return VisionObject(label="person", score=0.5, box_xyxy=[x, 300, x + 60, 480])


def _look(d, objects, now: float, stream: str = "walkway") -> bool:
    """One reply at `now`; True while the camera is looking fast afterwards."""
    reply = _reply(str(uuid4()), stream=stream, objects=objects)
    d.policy.note_people(stream, stream, VisionTaskResultPayload.model_validate(reply.payload), d.state, now=now)
    return now < d.state.camera(stream).burst_until


def _known_skeleton(d) -> float:
    for i in range(10):
        _look(d, [SKELETON], 1000.0 + 3 * i)
    return 1000.0 + 3 * 9 + 60  # any burst from learning it is over


def test_the_skeleton_stops_being_news() -> None:
    d, _ = _make()
    now = _known_skeleton(d)
    assert not any(_look(d, [SKELETON], now + 3 * i) for i in range(2000))


def test_a_skeleton_the_detector_loses_for_minutes_is_still_known() -> None:
    d, _ = _make()
    now = _known_skeleton(d)
    assert not any(_look(d, [SKELETON] if i % 60 == 0 else [], now + 3 * i) for i in range(600))


def test_somebody_walking_past_the_skeleton_is_news() -> None:
    d, _ = _make()
    now = _known_skeleton(d)
    assert _look(d, [SKELETON, _walker(100)], now)
    assert not _look(d, [SKELETON], now + 9)


def test_walkers_a_minute_apart_on_one_path_are_all_news() -> None:
    """Each stays on the same boxes for a few fast looks; none of them may read as a prop."""
    d, _ = _make()
    for person in range(3):  # a fourth within the minute, on the very same boxes, would read as a prop
        for step in range(4):
            for look in range(3):
                assert _look(d, [_walker(100 + 200 * step)], 1000.0 + 55 * person + 3 * step + look)


def test_somebody_who_sat_down_is_news_again_when_they_leave() -> None:
    d, _ = _make()
    now = 1000.0
    for i in range(20):
        fast = _look(d, [_walker(100)], now + 3 * i)
    assert not fast
    assert _look(d, [_walker(400)], now + 60)


def test_a_weak_box_or_a_dog_is_not_a_moving_person() -> None:
    d, _ = _make()
    weak = VisionObject(label="person", score=0.2, box_xyxy=[1, 1, 60, 180])
    dog = VisionObject(label="dog", score=0.9, box_xyxy=[1, 1, 60, 180])
    assert not _look(d, [weak, dog], 1000.0)


@pytest.mark.parametrize("stream", ["cam0", "carbon", "doorbell"])
def test_other_cameras_keep_their_pace(stream) -> None:
    d, _ = _make()
    assert not _look(d, [PERSON], 1000.0, stream)


def test_somebody_who_never_stops_moving_cannot_keep_it_fast() -> None:
    d, _ = _make()
    fast = [_look(d, [_walker(100.0 * (i % 90))], 1000.0 + i) for i in range(400)]     # a new place every second
    assert all(fast[:59])
    longest = max(len(run) for run in "".join("x" if f else " " for f in fast).split())
    assert longest <= 60 and sum(fast) <= 280          # 60 s fast, 30 s rest


@pytest.mark.parametrize("every", [7, 9, 10])
def test_a_new_place_every_few_seconds_cannot_keep_it_fast_either(every) -> None:
    """Longer apart than one burst: each used to begin a run of its own, and none ever rested."""
    d, _ = _make()
    fast = [_look(d, [_walker(100.0 * (i // every % 90))] if i % every == 0 else [], 1000.0 + i) for i in range(1800)]
    slow = [len(run) for run in "".join(" " if f else "x" for f in fast).split()]
    assert sum(fast) <= 1800 * 60 / 90 + 60 and max(slow) >= 30


@pytest.mark.parametrize("every, seen", [(28, 8), (35, 8), (20, 5)])
def test_an_hour_of_separate_walkers_all_get_fast_looks(every, seen) -> None:
    d, _ = _make()
    for n in range(3600 // every):
        for s in range(seen):
            assert _look(d, [_walker(100.0 * ((n * seen + s) % 90))], 1000.0 + every * n + s), (n, s)


def _decide(d, now: float):
    return d.policy.decide(_frame_env(), d.state, now=now, image_path_exists=True)


def test_fast_looks_take_every_frame_and_keep_a_slot_free() -> None:
    d, _ = _make()
    cam = d.state.camera("walkway")
    cam.frames_seen, cam.last_dispatch_ts, cam.burst_until = 1, 1000.0, 1008.0
    assert _decide(d, 1000.5).reason == "camera_rate_limited"
    look = _decide(d, 1001.0)
    assert look.should_dispatch and look.burst and look.slots == 2
    for i in range(2):
        d.state.mark_dispatched(correlation_id=f"x{i}", camera_id="cam0", image_path="", task_type="retina_fast",
                                reply_to="r", now=1001.0, frame_ts=None)
    assert _decide(d, 1001.5).reason == "global_inflight_limit"
    # Over: the ordinary pace, and all three slots, again.
    after = [_decide(d, 1008.0 + i / 2) for i in range(5)]
    assert [a.reason for a in after].count("dispatch") == 1 and not any(a.burst for a in after)


def test_a_reply_with_a_walker_makes_the_next_frame_a_fast_look() -> None:
    """The whole router path: reply in, burst on, the look counted in the health details."""
    async def go() -> None:
        d, bus = _make()
        corr, _ = await _triggered_primary(d, bus)
        await d.handle_reply_envelope(_reply(corr, objects=[PERSON]))
        cam = d.state.camera("walkway")
        cam.last_dispatch_ts -= 1.0
        cam.frames_seen = 0  # the next frame is number 1: every 5th would leave it out
        before = d.metrics.frames_dispatched_total
        await d.handle_frame_envelope(_frame_env())
        assert d.metrics.frames_dispatched_total == before + 1
        details = make_health_details(router_enabled=True, dry_run=False, policy_path="", metrics=d.metrics, state=d.state)
        assert details["moving_person_bursts_total"] == 1 and details["moving_person_looks_total"] == 1

    asyncio.run(go())
