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

    def offer(message, joins=lambda a, b: True, words="and the blue one?", outreach=None):
        return asyncio.create_task(interjections.offer(
            message, words, joins=joins, outreach=outreach, bus=object(), settings=None,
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
    second = _message("second", asked_to="first")
    assert await interjections.withdraw(second, bus=object(), settings=None)
    assert [(r.op, r.message_id, r.chat_correlation_id) for r in world.asked] == [("withdraw", "second", "first")]


def test_only_what_the_reply_names_is_answered():
    read, unread = _message("read"), _message("unread")
    frames = [{"type": "final", "llm_response": "Both.", "interjections": [{"id": "read", "text": "and the blue one?"}]}]
    assert interjections.answered_with(frames, [read, unread], chat_id="first") == ["and the blue one?"]
    assert read.answered_in == "first" and unread.answered_in is None
    failed = _message("read")
    assert interjections.answered_with([{"type": "turn_error"}], [failed], chat_id="first") == [] and failed.answered_in is None


@pytest.mark.asyncio
async def test_a_message_too_long_for_the_mailbox_waits_for_its_own_turn(world):
    second = _message("second")
    world.lane.waiting.append(second)
    await asyncio.wait_for(world.offer(second, words="x" * (interjections.TEXT_MAX_CHARS + 1)), 1)
    assert world.asked == [] and second.asked_to is None


@pytest.mark.asyncio
@pytest.mark.parametrize("running_answers, offered", [(None, False), ("out-1", True), ("out-0", False)])
async def test_her_answer_to_something_orion_sent_meanwhile_gets_its_own_turn(world, running_answers, offered):
    async def outreach():
        return "out-1"

    world.running.answers_outreach = running_answers
    second = _message("second")
    world.lane.waiting.append(second)
    task = world.offer(second, outreach=outreach)
    await asyncio.sleep(0.05)
    assert bool(world.asked) is offered
    task.cancel()


@pytest.mark.asyncio
async def test_stop_takes_it_back_when_the_governors_answer_was_lost(world, monkeypatch):
    asked = []

    async def lost(_bus, _settings, request):
        asked.append(request.op)
        if request.op == "put":
            second.stopped = True
        return None

    monkeypatch.setattr(interjections, "_ask", lost)
    second = _message("second")
    world.lane.waiting.append(second)
    await asyncio.wait_for(world.offer(second), 1)
    assert asked == ["put", "withdraw"] and second.offered_to is None
    assert await interjections.withdraw(second, bus=object(), settings=None) is False, "nobody can say"


@pytest.mark.asyncio
@pytest.mark.parametrize("given_back, read, told", [(True, False, ["second"]), (False, True, []), (False, False, ["second"])])
async def test_when_the_page_goes_she_is_told_only_what_nobody_answers(given_back, read, told):
    from scripts.turn_lanes import ConnectionLanes

    dropped, end = [], asyncio.Event()

    async def run_lane(lane):
        async for message in lanes.messages(lane):
            await end.wait()
            if read:
                interjections.answered_with([{"type": "final", "interjections": [{"id": "second", "text": "x"}]}],
                                            [*lane.waiting, *lane.gone], chat_id="first")

    async def nothing(*_a):
        return None

    async def take_back(_message):
        return given_back

    lanes = ConnectionLanes(run_lane=run_lane, send=nothing, on_crash=nothing, on_idle=lambda: None,
                            on_drop=lambda m: dropped.append(m.turn_id), take_back=take_back)
    lanes.submit("chat", {})
    await asyncio.sleep(0.01)
    lanes.lanes["chat"].current.correlation_id = "first"
    second = lanes.submit("chat", {})
    second.turn_id, second.asked_to = "second", "first"
    closing = asyncio.create_task(lanes.close())
    await asyncio.sleep(0.01)
    assert dropped == (["second"] if given_back else [])
    end.set()
    await asyncio.wait_for(closing, 1)
    assert dropped == told


@pytest.mark.asyncio
async def test_a_saved_reply_shown_again_names_what_it_answered(monkeypatch):
    from unittest.mock import AsyncMock

    from orion.schemas.harness_finalize import HarnessRunV1
    from scripts import durable_chat_delivery as delivery

    run = HarnessRunV1(correlation_id="a", final_text="Both.", finalize_ran=True, step_count=1, compliance_verdict="completed",
                       grounding_status="grounded", interjections=[{"id": "m1", "text": "and the blue one?"}])
    monkeypatch.setattr(delivery, "attempt_run", AsyncMock(return_value=run))
    monkeypatch.setattr(delivery, "shown_pictures_of", AsyncMock(return_value=[]))
    async with delivery.message_for("chat-1", "s") as message:
        await delivery.show_saved(message, object(), None, "Both.", turn_id="a", attempt=1)
        (frame,) = message.outcome.result()[1]
    assert [m["id"] for m in frame["interjections"]] == ["m1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("had_it, asked_to", [(True, "first"), (False, None)])
async def test_a_turn_that_had_it_and_is_over_may_have_read_it(world, had_it, asked_to):
    """Its reply can still be on its way. Until that is here, a page that goes is not told "not answered"."""
    world.answers[:] = [(True, None), (False, "not_started")] if had_it else [(False, "not_started")]
    second = _message("second")
    world.lane.waiting.append(second)
    task = world.offer(second)
    await _until(lambda: len(world.asked) >= 4)
    assert (second.asked_to, second.offered_to) == (asked_to, None)
    task.cancel()


@pytest.mark.asyncio
async def test_a_put_whose_answer_was_lost_may_have_been_read(world, monkeypatch):
    replies = [None, HarnessRunInterjectResultV1(chat_correlation_id="first", message_id="second", accepted=False,
                                                 reason="not_started")]
    asked = []

    async def ask(_bus, _settings, request):
        asked.append(request)
        return replies.pop(0) if len(replies) > 1 else replies[0]

    monkeypatch.setattr(interjections, "_ask", ask)
    second = _message("second")
    world.lane.waiting.append(second)
    task = world.offer(second)
    await _until(lambda: len(asked) >= 4)
    assert (second.asked_to, second.offered_to) == ("first", None)
    task.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("running, maybe", [("first", True), ("next", False)])
async def test_only_the_turn_that_runs_may_still_have_read_it(running, maybe):
    """"next" began after the turn that was offered the message ended without naming it: nobody answers it any more."""
    from scripts.turn_lanes import ConnectionLanes

    dropped, end = [], asyncio.Event()

    async def run_lane(lane):
        async for _message_ in lanes.messages(lane):
            await end.wait()

    async def nothing(*_a):
        return None

    async def not_given_back(_message):
        return False

    lanes = ConnectionLanes(run_lane=run_lane, send=nothing, on_crash=nothing, on_idle=lambda: None,
                            on_drop=lambda m: dropped.append(m.turn_id), take_back=not_given_back)
    lanes.submit("chat", {"session_id": "s"})
    await asyncio.sleep(0.01)
    lanes.lanes["chat"].current.correlation_id = running
    second = lanes.submit("chat", {"session_id": "s", "client_turn_id": "c2"})
    second.turn_id, second.asked_to = "second", "first"
    item = {"client_turn_id": "c2", "correlation_id": "second", "running": "first"}
    assert lanes.maybe_read("s") == ([{**item, "waiting": True}] if maybe else [])
    closing = asyncio.create_task(lanes.close())
    await asyncio.sleep(0.01)
    assert lanes.maybe_read("s") == ([{**item, "waiting": False}] if maybe else [])
    assert dropped == ([] if maybe else ["second"])
    end.set()
    await asyncio.wait_for(closing, 1)
    assert dropped == ["second"]
