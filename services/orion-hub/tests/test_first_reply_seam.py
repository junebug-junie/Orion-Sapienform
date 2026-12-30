"""What Orion already said to a message reaches the writer of the full reply, and not the stance (2026-12-29-quick-ack-design.md).
So do the lines from before that no reply settled (2026-12-30-quick-ack-repair-design.md)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from orion.hub import turn_orchestrator
from orion.hub.chat_turn_idempotency import FACT_FIRST_REPLY, keep_chat_turn_fact
from orion.rest_mode.notes import SOURCE as NOTE_SOURCE
from test_durable_chat_turn_patch1 import _FakeBus, _FakeRedis, _make_run
from test_turn_orchestrator_ws_frames import _hub_client_patches, _thought

MESSAGE = "00000000-0000-4000-8000-000000000701"
ATTEMPT = "00000000-0000-4000-8000-000000000702"


async def _turn(*, said="On my way, looking.", origin="juniper", to_settle=None, payload=None, dies=False, **ids):
    bus = _FakeBus(redis=_FakeRedis())
    bus.enabled = True    # a durable attempt fails when its reply can not be saved
    if said:
        await keep_chat_turn_fact(bus, fact=FACT_FIRST_REPLY, chat_correlation_id=MESSAGE, value=said)
    harness = AsyncMock(return_value=_make_run("" if dies else "Bench two, I looked it up."))
    patches = _hub_client_patches(thought=_thought(), harness_run=harness)
    from scripts.autopilot_lines import autopilot_lines    # after the line above: it imports Hub's modules anew

    back, kept = [], []
    with patches[0], patches[1] as react, patches[2], patch.object(autopilot_lines, "to_settle", to_settle or AsyncMock(return_value=[])), \
            patch.object(autopilot_lines, "give_back", back.append), \
            patch.object(autopilot_lines, "answered", lambda ids, **kw: kept.append((ids, kw))):
        await turn_orchestrator.execute_unified_turn(
            bus=bus, session_id="s", user_message="which bench?", payload=payload or {"mode": "orion"}, utterance_origin=origin,
            emit_observation_fn=lambda **_kw: None, **ids)
    return SimpleNamespace(run=harness.await_args.args[0], stance=react.await_args.args[0], back=back, kept=kept)


@pytest.mark.asyncio
@pytest.mark.parametrize("ids", [{"correlation_id": MESSAGE},                                       # live chat
                                 {"correlation_id": ATTEMPT, "persist_correlation_id": MESSAGE}])    # a durable attempt
async def test_the_full_turn_reads_what_was_said_to_the_same_message(ids):
    out = await _turn(**ids)
    assert out.run.first_reply == "On my way, looking."
    assert "first_reply" not in out.stance.stance_inputs


@pytest.mark.asyncio
async def test_nothing_was_said_or_the_words_are_not_junipers():
    quiet = await _turn(said=None, correlation_id=MESSAGE)
    assert quiet.run.first_reply is None and "first_reply" not in quiet.stance.stance_inputs
    assert (await _turn(origin=None, correlation_id=MESSAGE)).run.first_reply is None


@pytest.mark.asyncio
@pytest.mark.parametrize("more, told", [
    ({}, True), ({"origin": None}, False), ({"turn_origin": "car_clock"}, False),
    ({"payload": {"mode": "orion", "surface_context": {"surface": "retro"}}}, False),
    ({"payload": {"mode": "orion", "chat_history_source": NOTE_SOURCE, "rest_note_id": "n-1"}}, False),
    ({"payload": {"mode": "orion", "no_write": True}}, False)])
async def test_lines_that_nobody_settled_reach_junipers_next_turn(more, told):
    from orion.schemas.harness_finalize import HarnessEarlierLineV1

    asked = []

    async def to_settle(**kw):
        asked.append(kw)
        return [HarnessEarlierLineV1(line="I will remind you.", said_at="2026-12-30T10:00:00Z", turn_end="stopped")]

    out = await _turn(to_settle=to_settle, correlation_id=ATTEMPT, persist_correlation_id=MESSAGE, **more)
    assert [item.line for item in out.run.earlier_lines] == (["I will remind you."] if told else [])
    assert asked == ([{"session_id": "s", "message_id": MESSAGE}] if told else [])
    assert "I will remind you" not in str(out.stance.stance_inputs)


@pytest.mark.asyncio
@pytest.mark.parametrize("dies, origin, back", [(False, "juniper", []), (True, "juniper", [MESSAGE]), (True, None, [])])
async def test_a_turn_without_a_reply_gives_back_what_it_was_told_on_every_way_in(dies, origin, back):
    assert (await _turn(dies=dies, origin=origin, correlation_id=MESSAGE)).back == back


@pytest.mark.asyncio
@pytest.mark.parametrize("said, seen", [("On my way, looking.", [MESSAGE]), (None, [])])
async def test_the_saved_reply_says_whether_the_turn_knew_of_the_quick_ack(said, seen):
    ((_, kw),) = (await _turn(said=said, correlation_id=ATTEMPT, persist_correlation_id=MESSAGE)).kept
    assert kw["seen"] == seen
