"""What Orion already said to a message reaches the full turn that answers it: the stance and the reply writer both read it."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from orion.hub import turn_orchestrator
from orion.hub.chat_turn_idempotency import FACT_FIRST_REPLY, keep_chat_turn_fact
from test_durable_chat_turn_patch1 import _FakeBus, _FakeRedis, _make_run
from test_turn_orchestrator_ws_frames import _hub_client_patches, _thought

MESSAGE = "00000000-0000-4000-8000-000000000701"
ATTEMPT = "00000000-0000-4000-8000-000000000702"


async def _turn(*, said="On my way, looking.", origin="juniper", **ids):
    bus = _FakeBus(redis=_FakeRedis())
    bus.enabled = True    # a durable attempt fails when its reply can not be saved
    if said:
        await keep_chat_turn_fact(bus, fact=FACT_FIRST_REPLY, chat_correlation_id=MESSAGE, value=said)
    harness = AsyncMock(return_value=_make_run("Bench two, I looked it up."))
    patches = _hub_client_patches(thought=_thought(), harness_run=harness)
    with patches[0], patches[1] as react, patches[2]:
        await turn_orchestrator.execute_unified_turn(
            bus=bus, session_id="s", user_message="which bench?", payload={"mode": "orion"}, utterance_origin=origin,
            emit_observation_fn=lambda **_kw: None, **ids)
    return SimpleNamespace(run=harness.await_args.args[0], stance=react.await_args.args[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("ids", [{"correlation_id": MESSAGE},                                       # live chat
                                 {"correlation_id": ATTEMPT, "persist_correlation_id": MESSAGE}])    # a durable attempt
async def test_the_full_turn_reads_what_was_said_to_the_same_message(ids):
    out = await _turn(**ids)
    assert out.run.first_reply == "On my way, looking."
    assert out.stance.stance_inputs["first_reply"] == "On my way, looking."


@pytest.mark.asyncio
async def test_nothing_was_said_or_the_words_are_not_junipers():
    quiet = await _turn(said=None, correlation_id=MESSAGE)
    assert quiet.run.first_reply is None and "first_reply" not in quiet.stance.stance_inputs
    assert (await _turn(origin=None, correlation_id=MESSAGE)).run.first_reply is None
