"""Every stored chat turn says who spoke, set at the door from what the caller already passes (orion/schemas/said.py)."""

from __future__ import annotations

from uuid import uuid4

import pytest

from orion.hub import turn_orchestrator
from orion.schemas.harness_finalize import HarnessInterjectionV1, HarnessRunV1
from scripts.chat_history import build_chat_history_envelope, build_chat_turn_envelope


@pytest.mark.parametrize("given, said", [
    ({"source_label": "hub_orion"}, ("juniper", "assumed", "hub")),
    ({"source_label": "hub_ws", "turn_origin": "typed"}, ("juniper", "assumed", "hub")),
    ({"source_label": "hub_orion", "turn_origin": "car_voice"}, ("juniper", "assumed", "car")),
    ({"source_label": "hub_orion", "turn_origin": "car_clock", "prompt": ""}, ("orion", "none", "car")),
    ({"source_label": "retro_guest"}, ("unknown", "none", "game")),
    ({"source_label": "hub_ws", "client_meta": {"unsolicited": True}}, ("orion", "none", "hub")),
])
def test_the_turn_envelope_says_who_spoke(given, said):
    env = build_chat_turn_envelope(**{
        "prompt": "hi", "response": "hello", "session_id": "s", "correlation_id": str(uuid4()), "user_id": None, **given})
    assert (env.payload.speaker, env.payload.speaker_basis, env.payload.door) == said
    assert env.payload.source == given["source_label"]


@pytest.mark.parametrize("role, origin, source, said", [
    ("user", None, "hub_orion", ("juniper", "assumed", "hub")), ("user", "car_voice", "hub_orion", ("juniper", "assumed", "car")),
    ("user", None, "retro_guest", ("unknown", "none", "game")), ("assistant", None, "hub_orion", None)])
def test_a_persons_line_says_who_spoke_before_the_turn_event_can(role, origin, source, said):
    env = build_chat_history_envelope(
        content="hi", role=role, session_id="s", correlation_id=str(uuid4()), speaker="user", turn_origin=origin,
        source_label=source)
    got = env.payload.said
    assert (got and (got.speaker, got.speaker_basis, got.door)) == said


@pytest.mark.asyncio
@pytest.mark.parametrize("origin, source, said", [
    ("car_voice", "hub_orion", ("juniper", "assumed", "car")), (None, "retro_guest", ("unknown", "none", "game")),
    (None, "hub_orion", ("juniper", "assumed", "hub"))])
async def test_the_main_chat_path_puts_who_spoke_on_every_line_a_person_said(monkeypatch, origin, source, said):
    import scripts.chat_history as chat_history

    lines, turns = [], []

    async def keep_lines(_bus, envelopes, **_kw):
        lines.extend(envelopes)

    async def keep_turn(_bus, envelope, **_kw):
        turns.append(envelope)

    async def no_ack(_bus, _corr):
        return {}

    monkeypatch.setattr(chat_history, "publish_chat_history", keep_lines)
    monkeypatch.setattr(chat_history, "publish_chat_turn", keep_turn)
    monkeypatch.setattr("orion.hub.quick_ack.quick_ack_meta", no_ack)
    corr = str(uuid4())
    run = HarnessRunV1(run_id="r", correlation_id=corr, session_id="s", mode="orion", step_count=1, final_text="hello",
                       grounding_status="grounded", compliance_verdict="completed", finalize_ran=True,
                       interjections=[HarnessInterjectionV1(id="later", text="and one more thing")])
    await turn_orchestrator._publish_unified_turn_chat_history(
        bus=object(), correlation_id=corr, session_id="s", user_message="hi", response_text="hello",
        payload={"mode": "orion"}, run=run, turn_origin=origin, source_label=source, open_say_act=False)
    spoken = [e.payload.said for e in lines if e.payload.role == "user"]
    assert [(s.speaker, s.speaker_basis, s.door) for s in spoken] == [said, said]     # the message and the interjection
    assert [(t.payload.speaker, t.payload.speaker_basis, t.payload.door) for t in turns] == [said]
