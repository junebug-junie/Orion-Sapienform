"""A message sent while her turn runs: offered to that turn, answered once, never lost (scripts/interjections.py)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from orion.schemas.harness_finalize import HarnessRunInterjectResultV1
from scripts import interjections
from scripts.turn_lanes import Lane, LaneMessage


def _message(turn_id, **kw):
    return LaneMessage(data={"mode": "orion"}, client_turn_id=turn_id, turn_id=turn_id, **kw)


@pytest.fixture
def world(monkeypatch):
    """A lane with one running turn, and a governor that answers with ``answers`` in order (the last one stays)."""
    monkeypatch.setattr(interjections, "TRY_EVERY_SEC", 0.01)
    monkeypatch.setattr(interjections, "OFFER_AGAIN_SEC", 0.01)
    running = _message("first", correlation_id="first")
    lane = Lane("chat")
    lane.current = running
    asked, answers = [], [(True, None)]

    async def ask(_bus, _settings, request):
        asked.append(request)
        accepted, reason = answers.pop(0) if len(answers) > 1 else answers[0]
        return HarnessRunInterjectResultV1(chat_correlation_id=request.chat_correlation_id, message_id=request.message_id,
                                           accepted=accepted, reason=reason)

    monkeypatch.setattr(interjections, "_ask", ask)

    def offer(message, joins=lambda a, b: True):
        return asyncio.create_task(interjections.offer(
            message, "and the blue one?", joins=joins, bus=object(), settings=None,
            lane_of=lambda m: lane if m is lane.current or any(m is w for w in lane.waiting) else None))

    return SimpleNamespace(lane=lane, running=running, asked=asked, answers=answers, offer=offer)


async def _until(true, sec=1.0):
    async with asyncio.timeout(sec):
        while not true():
            await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_it_is_offered_again_until_the_motor_has_a_mailbox_and_keeps_its_place(world):
    world.answers[:] = [(False, "not_started"), (False, "not_started"), (True, None)]
    second = _message("second")
    second.ack_line = "Blue, sure."
    world.lane.waiting.append(second)
    task = world.offer(second)
    await _until(lambda: second.offered_to == "first")
    assert len(world.asked) >= 3 and world.asked[0].op == "put" and world.asked[0].message.ack == "Blue, sure."
    assert second in world.lane.waiting
    second.answered_in = "first"
    await asyncio.wait_for(task, 1)


@pytest.mark.asyncio
async def test_a_closed_mailbox_is_not_asked_again(world):
    world.answers[:] = [(False, "closed")]
    second = _message("second")
    world.lane.waiting.append(second)
    task = world.offer(second)
    await asyncio.sleep(0.1)
    assert len(world.asked) == 1 and second.offered_to is None
    world.lane.waiting.clear()
    world.lane.current = second
    await asyncio.wait_for(task, 1)    # its own turn


@pytest.mark.asyncio
async def test_a_later_message_waits_for_an_earlier_one_that_was_not_offered(world):
    earlier, later = _message("earlier"), _message("later")
    world.lane.waiting.extend([earlier, later])
    task = world.offer(later)
    await asyncio.sleep(0.05)
    assert world.asked == []
    earlier.offered_to = "first"
    await _until(lambda: later.offered_to == "first")
    task.cancel()


@pytest.mark.asyncio
async def test_a_turn_it_does_not_belong_to_never_gets_it(world):
    second = _message("second")
    world.lane.waiting.append(second)
    task = world.offer(second, joins=lambda a, b: False)
    await asyncio.sleep(0.05)
    assert world.asked == []
    task.cancel()


@pytest.mark.asyncio
async def test_stop_takes_an_offered_message_back(world):
    second = _message("second", offered_to="first")
    await interjections.withdraw(second, bus=object(), settings=None)
    assert [(r.op, r.message_id, r.chat_correlation_id) for r in world.asked] == [("withdraw", "second", "first")]


def test_only_what_the_reply_names_is_answered():
    read, unread = _message("read"), _message("unread")
    frames = [{"type": "final", "llm_response": "Both.", "interjections": [{"id": "read", "text": "and the blue one?"}]}]
    assert interjections.answered_with(frames, [read, unread], chat_id="first") == ["and the blue one?"]
    assert read.answered_in == "first" and unread.answered_in is None
    failed = _message("read")
    assert interjections.answered_with([{"type": "turn_error"}], [failed], chat_id="first") == [] and failed.answered_in is None
