"""What cortex-orch hands the vision council when the call never reaches the gateway (PR #5966).

The council's tests cannot import this service, so they read a stored reply:
orion/cognition/tests/fixtures/vision_council_cortex_replies.json. The other cases in that file
come from services/orion-cortex-exec/tests/test_vision_council_reply_contract.py. This test runs
orch's real handler with only the bus faked. Regenerate after a deliberate change:

    UPDATE_VISION_COUNCIL_REPLIES=1 python -m pytest tests/test_vision_council_orch_refusals.py
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from app import main as orch_main
from orion.cognition import verb_activation
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

VERB = "vision_council_interpret"
FIXTURE = Path(__file__).resolve().parents[3] / "orion/cognition/tests/fixtures/vision_council_cortex_replies.json"
REQUEST_OPTIONS = json.loads(FIXTURE.with_name("vision_council_cortex_request_options.json").read_text())


class SilentBus:
    """Nobody answers: not the state service, not cortex-exec."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, float]] = []

    async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec, **_):
        self.asked.append((channel, timeout_sec))
        raise TimeoutError("RPC timeout")

    async def publish(self, *_args, **_kwargs) -> None:
        return None


def _reply(monkeypatch: pytest.MonkeyPatch, bus: SilentBus) -> dict:
    monkeypatch.setattr(orch_main, "_bus_for_rpc", lambda: bus)
    settings = orch_main.get_settings()
    monkeypatch.setattr(settings, "exec_lane_routing_enabled", True)  # as live: the background exec container
    monkeypatch.setattr(settings, "node_name", "athena")
    messages = [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "PROMPT"}]
    env = BaseEnvelope(
        kind="cortex.orch.request",
        source=ServiceRef(name="vision-council", version="0", node="n"),
        correlation_id="00000000-0000-0000-0000-000000000001",
        payload={
            "mode": "brain",
            "route_intent": "none",
            "verb": VERB,
            "packs": [],
            "options": dict(REQUEST_OPTIONS),
            "recall": {"enabled": False},
            "context": {"messages": messages, "metadata": {"purpose": VERB}},
        },
    )
    payload = asyncio.run(orch_main.handle(env)).payload
    reply = payload if isinstance(payload, dict) else payload.model_dump(mode="json")
    return {k: reply[k] for k in ("ok", "verb", "status", "final_text", "error", "steps")}


def _check(case: str, reply: dict) -> None:
    if os.environ.get("UPDATE_VISION_COUNCIL_REPLIES"):
        assert not os.environ.get("CI"), "CI compares the stored replies, it never rewrites them"
        stored = json.loads(FIXTURE.read_text())
        stored[case] = reply
        FIXTURE.write_text(json.dumps(stored, indent=2, sort_keys=True) + "\n")
    assert json.loads(FIXTURE.read_text())[case] == reply


def test_an_orch_without_the_verb_refuses_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """The council was rebuilt before orch."""
    old = {k: v for k, v in verb_activation._discover_verbs().items() if k != VERB}
    monkeypatch.setattr(verb_activation, "_discover_verbs", lambda: old)
    bus = SilentBus()
    _check("orch_unknown_verb", _reply(monkeypatch, bus))
    assert bus.asked == []


def test_a_silent_exec_ends_in_a_named_timeout_and_a_silent_state_service_does_not_refuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bus = SilentBus()
    _check("orch_exec_silent", _reply(monkeypatch, bus))
    channels = [channel for channel, _ in bus.asked]
    settings = orch_main.get_settings()
    # State is asked first and says nothing. Orch goes on to exec all the same.
    # That wait comes on top of the exec wait, so a hung state service can outlast the council.
    assert channels == [settings.state_request_channel, settings.exec_request_channel_for_lane("background")]
    assert bus.asked[1][1] == REQUEST_OPTIONS["timeout_sec"]
