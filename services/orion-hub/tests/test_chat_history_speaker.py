"""Every stored chat turn says who spoke, set at the door from what the caller already passes (orion/schemas/said.py)."""

from __future__ import annotations

from uuid import uuid4

import pytest

from scripts.chat_history import build_chat_turn_envelope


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
