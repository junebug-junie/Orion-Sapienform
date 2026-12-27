"""A thin stance is Orion's decision only when Hub answered with it (orion/cognition/thin_turn_hold.py)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app import bus_listener
from app.settings import settings
from orion.cognition import thin_turn_hold
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.schemas.thin_turn import ThinTurnKeptV1
from orion.thought.stance_react import build_stance_react_failure_thought
from test_intent_head_start import Turn
from test_stance_context_llm_route import _request

THIN, CHAT = "00000000-0000-4000-8000-0000000000a1", "00000000-0000-4000-8000-0000000000c1"
REPLY = f"orion:thought:result:{THIN}"


class _Bus:
    codec = OrionCodec()

    def __init__(self):
        self.sent = []

    async def publish(self, channel, envelope):
        self.sent.append((channel, envelope))

    def artifacts(self):
        return [e for c, e in self.sent if c == settings.channel_thought_artifact]


@pytest.fixture(autouse=True)
def _clean():
    thin_turn_hold.reset_for_tests()
    yield
    thin_turn_hold.reset_for_tests()


async def _hear(bus, kind, payload, reply_to=None):
    envelope = BaseEnvelope(kind=kind, source=ServiceRef(name="orion-hub"), correlation_id=THIN, reply_to=reply_to,
                            payload=payload.model_dump(mode="json"))
    await bus_listener._handle_bus_message(bus, {"channel": b"x", "data": bus.codec.encode(envelope)})


def _thought():
    return build_stance_react_failure_thought(correlation_id=THIN, session_id="s", reason="x").model_copy(
        update={"disposition": "proceed", "disposition_reasons": [], "stance_failed": False})


async def _ask(monkeypatch, bus, route):
    async def run(_request, *, bus):
        return _thought()

    monkeypatch.setattr(bus_listener, "run_stance_react", run)
    await _hear(bus, "stance.react.request.v1", _request(llm_route=route).model_copy(update={"correlation_id": THIN}), REPLY)
    assert [c for c, _ in bus.sent][0] == REPLY, "Hub always gets its answer"


@pytest.mark.asyncio
async def test_a_stance_that_was_thrown_away_is_nobodys_decision(monkeypatch):
    """Escalate, timeout and Stop look the same from here: Hub says nothing."""
    bus = _Bus()
    await _ask(monkeypatch, bus, "quick_turn")
    assert bus.artifacts() == []


@pytest.mark.parametrize("no,stored", [(None, ("proceed", [])), ("I would rather not.", ("refuse", ["I would rather not."]))])
@pytest.mark.asyncio
async def test_a_kept_one_is_stored_once_as_the_chat_turns(monkeypatch, no, stored):
    bus = _Bus()
    await _ask(monkeypatch, bus, "quick_turn")
    for _ in range(2):
        await _hear(bus, thin_turn_hold.THIN_TURN_KEPT_KIND,
                    ThinTurnKeptV1(correlation_id=CHAT, thin_correlation_id=THIN, reply_refusal=no))
    [kept] = bus.artifacts()
    assert (str(kept.correlation_id), kept.payload["correlation_id"]) == (CHAT, CHAT)
    assert (kept.payload["disposition"], kept.payload["disposition_reasons"]) == stored


@pytest.mark.asyncio
async def test_a_full_turns_stance_is_stored_at_once(monkeypatch):
    bus = _Bus()
    await _ask(monkeypatch, bus, None)
    assert len(bus.artifacts()) == 1


@pytest.mark.parametrize("route,at_once", [("quick_turn", 0), (None, 1)])
@pytest.mark.asyncio
async def test_what_a_thin_stance_cited_is_not_used_until_it_is_kept(monkeypatch, route, at_once):
    used: list = []
    Turn(monkeypatch, on=False)
    monkeypatch.setattr(bus_listener, "schedule_arc_use", lambda corr, *a, **k: used.append(corr))
    await bus_listener.run_stance_react(
        SimpleNamespace(correlation_id=THIN, session_id="s", turn_workflow="chat", llm_route=route,
                        stance_inputs={"user_message": "hi", "utterance_origin": "juniper"}),
        bus=SimpleNamespace(redis=object()), cortex_client=object())
    assert len(used) == at_once
    await thin_turn_hold.keep(ThinTurnKeptV1(correlation_id=CHAT, thin_correlation_id=THIN), None)
    assert used == ([THIN] if at_once else [CHAT])


def test_the_listener_hears_hubs_word():
    import inspect

    assert "THIN_TURN_KEPT_CHANNEL" in inspect.getsource(bus_listener.run_bus_worker)
