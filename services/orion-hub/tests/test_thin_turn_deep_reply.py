"""The deeper reply behind a short one, through the real unified turn, and how both are spoken.

Design: docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md, checks 4, 6, 7, 11, 12.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from orion.hub import live_turns, turn_orchestrator
from orion.hub.chat_turn_idempotency import FACT_FIRST_REPLY, keep_chat_turn_fact
from orion.hub.turn_depth import depth_meta
from orion.schemas.thin_turn import ESCALATE, THIN_THEN_DEEP, TurnDepthV1
from test_durable_chat_one_reply_one_count import SENT_AT, _Stop, heard  # noqa: F401 -- heard is the fixture
from test_durable_chat_turn_patch1 import _FakeBus, _FakeRedis, _make_run
from test_thin_turn import _Bus, _thought, _until, stance  # noqa: F401 -- stance is the fixture
from test_durable_chat_delivery import _one_set_of_modules, wh  # noqa: F401 -- fixture, and Hub as it knows it
from test_turn_orchestrator_ws_frames import _hub_client_patches

PARENT = "00000000-0000-4000-8000-000000000701"
DEEP = "00000000-0000-4000-8000-000000000702"


def _deep_meta(parent: str = PARENT) -> dict:
    return depth_meta(TurnDepthV1(correlation_id=DEEP, depth=THIN_THEN_DEEP, reason="behind_first_reply", surface="desk",
                                  parent_correlation_id=parent))


# --- the unified turn behind a short reply ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_she_is_not_heard_a_second_time(heard):  # noqa: F811
    """Her message was observed, counted and traced by the first reply."""
    heard.thoughts = ["proceed"]
    with pytest.raises(_Stop):
        await turn_orchestrator.execute_unified_turn(
            bus=_FakeBus(redis=_FakeRedis()), correlation_id=DEEP, session_id="s", user_message="which bench?",
            payload={"mode": "orion", "surface_context": {"surface": "hub_desktop"}}, utterance_origin="juniper",
            client_meta=_deep_meta(), user_sent_at=SENT_AT.isoformat(),
            emit_observation_fn=lambda *, surface_text, source_id: heard.observed.append(surface_text))
    assert heard.observed == [] and heard.traces == [] and heard.clock == [False]


async def _run_deep(*, revises, first_reply="The short answer.", thought=None):
    bus = _Bus()
    if first_reply:
        await keep_chat_turn_fact(bus, fact=FACT_FIRST_REPLY, chat_correlation_id=PARENT, value=first_reply)
    run = _make_run("Bench two, I looked it up.")
    run = run.model_copy(update={"correlation_id": DEEP, "reflection": run.reflection.model_copy(
        update={"revises_first_reply": revises})})
    harness = AsyncMock(return_value=run)
    act = AsyncMock()
    patches = _hub_client_patches(thought=thought or _thought(needs=["tool"]), harness_run=harness)
    with patches[0], patches[1] as react, patches[2], patch("orion.grammar.publish.publish_grammar_event", act):
        frames = await turn_orchestrator.execute_unified_turn(
            bus=bus, correlation_id=DEEP, session_id="s", user_message="which bench?", payload={"mode": "orion"},
            utterance_origin="juniper", client_meta=_deep_meta(), user_sent_at=SENT_AT.isoformat(),
            emit_observation_fn=lambda **_kw: None)
    return SimpleNamespace(bus=bus, frames=frames, harness=harness, react=react)


@pytest.mark.parametrize("revises", [True, False, None])
@pytest.mark.asyncio
async def test_the_deeper_row_is_orions_and_says_what_it_goes_on_from(revises):
    out = await _run_deep(revises=revises)
    [row] = out.bus.rows()
    assert (row["prompt"], row["response"], row["correlation_id"]) == ("", "Bench two, I looked it up.", DEEP)
    assert (row["client_meta"]["turn_depth"], row["client_meta"]["parent_correlation_id"]) == (THIN_THEN_DEEP, PARENT)
    assert [m["role"] for m in out.bus.messages()] == ["assistant"], "her message is stored once, by the first reply"
    # Only the judge's own yes or no is written down. No answer is no key.
    assert row["client_meta"].get("revises_parent") is revises
    final = next(f for f in out.frames if f.get("type") == "final")
    assert final["parent_correlation_id"] == PARENT and final.get("revises_parent") is revises


@pytest.mark.asyncio
async def test_the_deeper_turn_knows_what_was_already_said():
    out = await _run_deep(revises=False)
    assert out.harness.await_args.args[0].first_reply == "The short answer."
    assert out.react.await_args.args[0].stance_inputs["first_reply"] == "The short answer."
    assert out.react.await_args.args[0].llm_route != "quick_turn"


@pytest.mark.asyncio
async def test_a_deeper_turn_whose_first_reply_can_not_be_read_still_answers():
    out = await _run_deep(revises=None, first_reply=None)
    assert out.harness.await_args.args[0].first_reply is None and len(out.bus.rows()) == 1


@pytest.mark.parametrize("meta,moves", [({}, True), (None, True), ("deep", False),
                                        ({"turn_depth": ESCALATE, "turn_depth_reason": "needs_move", "turn_depth_surface": "desk"}, True)])
@pytest.mark.asyncio
async def test_only_her_own_turn_can_let_a_move_through(monkeypatch, meta, moves):
    """Check 7. An escalated message is her turn as it always was. The deep turn is not."""
    seen: dict = {}

    async def _body(**_kw):
        return []

    real = live_turns.opened

    def _opened(corr, *, browser_turn_outside_docker, **kw):
        seen["moves"], seen["deeper"] = browser_turn_outside_docker, kw["deeper_turn"]
        return real(corr, browser_turn_outside_docker=browser_turn_outside_docker, **kw)

    monkeypatch.setattr(live_turns, "opened", _opened)
    monkeypatch.setattr(turn_orchestrator, "_execute_unified_turn_body", _body)
    await turn_orchestrator.execute_unified_turn(
        bus=MagicMock(), correlation_id=str(uuid4()), session_id="s", user_message="go",
        payload={"mode": "orion", "surface_context": {"surface": "hub_desktop", "input_modality": "typed"}},
        utterance_origin="juniper", client_meta=_deep_meta() if meta == "deep" else meta, caller_outside_docker=True)
    assert seen["moves"] is moves and seen["deeper"] is not moves


@pytest.mark.asyncio
async def test_a_deeper_turn_that_did_not_come_from_her_has_no_rights_at_all(monkeypatch):
    seen: list = []

    async def _body(**kw):
        seen.append(live_turns.lookup(kw["correlation_id"]))
        return []

    monkeypatch.setattr(turn_orchestrator, "_execute_unified_turn_body", _body)
    await turn_orchestrator.execute_unified_turn(
        bus=MagicMock(), correlation_id=str(uuid4()), session_id="s", user_message="go",
        payload={"mode": "orion", "surface_context": {"surface": "hub_desktop", "input_modality": "typed"}},
        utterance_origin="juniper", client_meta=_deep_meta(), caller_outside_docker=False)
    assert (seen[0].browser_turn_outside_docker, seen[0].deeper_turn) == (False, False)


# --- spoken -----------------------------------------------------------------------------------------------------------


class _Voice:
    def __init__(self, monkeypatch):
        self.said: list[str] = []
        self.gate = asyncio.Event()

        async def synth(text, _client, **_kw):
            self.said.append(text)
            if text.startswith("First"):
                await self.gate.wait()
            return {"audio_response": text, "tts_source_text": text}

        monkeypatch.setattr(wh, "synthesize_tts_reply", synth)


@pytest.mark.parametrize("wanted", [True, False])
@pytest.mark.asyncio
async def test_a_deeper_reply_waits_for_the_speaker_and_asks_again_then(monkeypatch, wanted):
    """Check 11: what counts is whether she has moved on when the speaker is free, not when the reply was ready."""
    voice, queue = _Voice(monkeypatch), asyncio.Queue()
    still = {"wanted": True}
    first = asyncio.create_task(wh.run_tts_remote("First reply.", object(), queue))
    await _until(lambda: voice.said == ["First reply."])
    deep = asyncio.create_task(wh.run_tts_remote("Deeper reply.", object(), queue, still_wanted=lambda: still["wanted"]))
    await asyncio.sleep(0.02)
    assert voice.said == ["First reply."], "two replies never sound at once"
    still["wanted"] = wanted    # she may speak while the first one is still being said
    voice.gate.set()
    await asyncio.gather(first, deep)
    assert voice.said == ["First reply.", *(["Deeper reply."] if wanted else [])]


@pytest.mark.asyncio
async def test_the_time_to_the_first_sound_is_on_the_turns_record(monkeypatch):
    """Check 12."""
    import scripts.main as hub_main

    published: list[dict] = []

    async def _publish(_bus, frames):
        published.extend(frames)

    monkeypatch.setattr("orion.hub.cockpit_emit.publish_cockpit_frames", _publish)
    monkeypatch.setattr(hub_main, "bus", object(), raising=False)
    from datetime import datetime, timedelta, timezone

    sent_at = (datetime.now(timezone.utc) - timedelta(seconds=3)).isoformat()
    depth = TurnDepthV1(correlation_id=PARENT, depth="thin_reply", reason="first_audio", surface="car")
    wh._await_first_audio(depth, sent_at=sent_at)
    await wh._note_first_audio("someone-else")
    assert published == []
    await wh._note_first_audio(PARENT)
    await wh._note_first_audio(PARENT)    # the second sentence is not the first sound
    [hop] = published
    assert hop["correlation_id"] == PARENT and hop["hop"]["stage"] == "turn_depth"
    assert 3000 <= hop["hop"]["summary"]["reply_first_audio_ms"] < 60000 and hop["hop"]["summary"]["surface"] == "car"


# --- the car's clock line ----------------------------------------------------------------------------------------------


@pytest.fixture
def car(monkeypatch, stance):  # noqa: F811
    import scripts.main as hub_main

    from starlette.websockets import WebSocketState

    seen = SimpleNamespace(bus=_Bus(), frames=[], spoken=[], unified=[], registered=[], awaited=[], queued=True, stance=stance)

    class _Socket:
        client_state = WebSocketState.CONNECTED

        async def send_json(self, payload):
            seen.frames.append(payload)

    async def _unified(_page, **kw):
        seen.unified.append(kw)
        return [{"type": "final", "correlation_id": kw["correlation_id"], "llm_response": "The long way round."}]

    async def _nothing(*_a, **_kw):
        return None

    for name in ("cortex_client", "tts_client", "biometrics_cache", "harness_step_relay", "rpc_bus"):
        monkeypatch.setattr(hub_main, name, None, raising=False)
    monkeypatch.setattr(hub_main, "bus", seen.bus, raising=False)
    monkeypatch.setattr(turn_orchestrator, "run_unified_turn", _unified)
    monkeypatch.setattr(wh, "_rehydrate_connection_history", _nothing)
    monkeypatch.setattr(wh, "dispatch_tts_reply", lambda **kw: bool(seen.spoken.append(kw)) or seen.queued)
    monkeypatch.setattr(wh.explore_talk, "register_line_at_send", lambda corr, **kw: seen.registered.append((corr, kw)))
    monkeypatch.setattr(wh.explore_talk, "expect_playback_report", lambda conn, corr: seen.awaited.append((conn, corr)))
    monkeypatch.setitem(wh._CAR_SOCKETS, "car-1", {"websocket": _Socket(), "tts_q": asyncio.Queue(), "lease_id": "lease-1"})
    wh._AWAITED_FIRST_AUDIO.clear()

    async def line():
        return await wh.run_car_clock_line(connection_id="car-1", session_id="s", correlation_id=PARENT, lease_id="lease-1")

    seen.line = line
    return seen


def _switch(monkeypatch, on):
    monkeypatch.setattr(wh.settings, "HUB_THIN_TURN_CAR_ENABLED", on, raising=False)


@pytest.mark.asyncio
async def test_a_clock_line_takes_the_short_path_and_is_registered_and_timed(car, monkeypatch):
    _switch(monkeypatch, True)
    assert await car.line() == "The short answer."
    assert car.unified == [] and [s["text"] for s in car.spoken] == ["The short answer."]
    assert car.registered == [(PARENT, {"lease_id": "lease-1", "connection_id": "car-1"})]
    assert car.awaited == [("car-1", PARENT)], "a line that is never reported must still end in a quiet"
    assert list(wh._AWAITED_FIRST_AUDIO) == [PARENT]
    [row] = car.bus.rows()
    assert (row["prompt"], row["turn_origin"], row["client_meta"]["audio_origin"]) == ("", "car_clock", "car")
    assert [f["llm_response"] for f in car.frames if f.get("type") == "final"] == ["The short answer."]


@pytest.mark.parametrize("case", ["off", "escalates"])
@pytest.mark.asyncio
async def test_a_clock_line_that_does_not_is_the_unified_turn_as_before(car, monkeypatch, case):
    _switch(monkeypatch, case == "escalates")
    car.stance.thought = _thought(needs=["move"])
    assert await car.line() == "The long way round."
    [turn] = car.unified
    assert (turn["correlation_id"], turn["turn_origin"], turn["utterance_origin"], turn["caller_outside_docker"]) == (
        PARENT, "car_clock", None, False)
    assert turn["client_meta"].get("turn_depth") == (None if case == "off" else ESCALATE)
    assert len(car.stance.requests) == (0 if case == "off" else 1)
    assert car.bus.rows() == [] and len(car.spoken) == 1 and len(car.registered) == 1
    assert car.awaited == [("car-1", PARENT)]


@pytest.mark.parametrize("thin_path", [True, False])
@pytest.mark.asyncio
async def test_a_clock_line_with_no_sound_waits_for_no_report(car, monkeypatch, thin_path):
    _switch(monkeypatch, thin_path)
    car.queued = False
    await car.line()
    assert len(car.spoken) == 1 and car.registered == [] and car.awaited == [] and not wh._AWAITED_FIRST_AUDIO


@pytest.mark.asyncio
async def test_orions_no_at_the_car_is_spoken_and_asks_for_nothing_more(car, monkeypatch):
    _switch(monkeypatch, True)
    car.stance.thought = _thought(disposition="refuse", reasons=["I would rather be quiet."])
    assert await car.line() == "I would rather be quiet."
    assert car.unified == [] and [s["text"] for s in car.spoken] == ["I would rather be quiet."]


def test_both_switches_ship_off():
    from pathlib import Path

    from app.settings import Settings

    for name in ("HUB_THIN_TURN_CAR_ENABLED", "HUB_THIN_TURN_DESK_ENABLED"):
        assert Settings.model_fields[name].default is False
        example = (Path(wh.__file__).resolve().parents[1] / ".env_example").read_text(encoding="utf-8")
        assert f"\n{name}=false" in example


@pytest.mark.asyncio
async def test_fluid_over_http_is_orion_mode(monkeypatch):
    import scripts.api_routes as api_routes
    import scripts.main as hub_main

    seen: dict = {}

    async def _turn(**kw):
        seen.update(kw)
        return [{"type": "final", "correlation_id": "c", "llm_response": "ok", "finalize_ran": True}]

    for name in ("ORION_UNIFIED_TURN_ENABLED", "ORION_HARNESS_GOVERNOR_ENABLED"):
        monkeypatch.setattr(api_routes.settings, name, True, raising=False)
    monkeypatch.setattr(hub_main, "bus", SimpleNamespace(enabled=True), raising=False)
    monkeypatch.setattr(hub_main, "harness_step_relay", None, raising=False)
    monkeypatch.setattr(hub_main, "rpc_bus", None, raising=False)
    monkeypatch.setattr(turn_orchestrator, "execute_unified_turn", _turn)
    await api_routes.handle_chat_request(
        object(), {"mode": "fluid", "messages": [{"role": "user", "content": "hi"}]}, "s", no_write=True)
    assert seen["payload"]["mode"] == "orion"
