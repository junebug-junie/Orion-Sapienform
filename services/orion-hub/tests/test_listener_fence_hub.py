"""Acceptance check 2 at Hub, before the first call and at the motor's request: one marker per producer leaves Hub for Juniper, and does not
for anybody else unless orion/common_ground/producers.py allows it. And with the switch off, nothing changes for anybody."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from orion.common_ground.producers import PRODUCERS
from orion.hub import turn_orchestrator as orch
from orion.hub.chat_turn_idempotency import FACT_FIRST_REPLY, keep_chat_turn_fact
from orion.schemas.harness_finalize import HarnessEarlierLineV1
from orion.schemas.listener import ListenerV1, juniper_alone
from orion.schemas.pre_turn_appraisal import TurnAppraisalBundleV1
from orion.schemas.thought import HubAssociationBundleV1
from test_durable_chat_turn_patch1 import _FakeBus, _FakeRedis, _make_run
from test_turn_orchestrator_ws_frames import _hub_client_patches, _thought

SOMEONE = "person-1b4e28ba-2fa1-5d2b-883f-0016d3cca427"
LISTENERS = [ListenerV1(kind="someone", people=[SOMEONE]), ListenerV1(kind="several", people=["juniper", SOMEONE]),
             ListenerV1(kind="unknown"), ListenerV1(kind="public")]


def mark(name: str) -> str:
    return f"MARK-{name}-END"


MESSAGE = "00000000-0000-4000-8000-000000000801"


class _Settings:
    """Hub's own settings, with the switch set."""

    def __init__(self, on: bool) -> None:
        from scripts.settings import settings

        self._real, self.HUB_LISTENER_FENCE_ENABLED = settings, on

    def __getattr__(self, name):
        return getattr(self._real, name)


def applied(req):
    return req.listener.kind if req.listener else None


async def turn(monkeypatch, *, fence_on=True, hears=None, thought_says=applied, run_says=applied, **more) -> SimpleNamespace:
    """``hears``: the name the stance finds in the message. ``thought_says``, ``run_says``: whom those services say they fenced for."""
    bus = _FakeBus(redis=_FakeRedis())
    bus.enabled = True
    await keep_chat_turn_fact(bus, fact=FACT_FIRST_REPLY, chat_correlation_id=MESSAGE, value=mark("first_reply"))
    harness = AsyncMock(side_effect=lambda req, **_k: _make_run("a reply").model_copy(update={"listener_applied": run_says(req)}))
    sent, told = [], []
    patches = _hub_client_patches(thought=_thought(), harness_run=harness)
    import scripts.autopilot_lines as lines
    import scripts.chat_history_rehydrate as rehydrate

    now = datetime(2026, 12, 30, tzinfo=timezone.utc)
    for name, value in {
        "_run_pre_turn_appraisal": AsyncMock(return_value=(TurnAppraisalBundleV1(correlation_id=MESSAGE, paradigms={}), {"status": "ok"})),
        "_repair_pressure_contract": lambda bundle: {"mode": "repair_concrete", "rules": [mark("pre_turn_appraisal")]} if bundle else None,
        "_build_situation_prompt_fragment": AsyncMock(return_value={"compact_text": mark("full_situation")}),
        "_situation_with_outreach_provenance": AsyncMock(side_effect=lambda text, *a, **k: text + mark("outreach_provenance")),
        "_situation_with_game_sitting": AsyncMock(side_effect=lambda text, *a, **k: text + mark("game_sitting")),
        "_situation_with_wants": AsyncMock(side_effect=lambda text, *a, **k: text + mark("held_wants")),
        "_build_prime_block": AsyncMock(return_value=SimpleNamespace(text=mark("prime"))),
        "_prime_block_counts": lambda block: {},
        "_promise_ledger_applies": lambda *a, **k: True,
        "_settles_earlier_lines": lambda *a, **k: True,
        "time_and_cabinet_text": AsyncMock(return_value=mark("time_and_cabinet")),
        "_maybe_splice_role_teach_disclosure": lambda text, *, enabled, **k: text + (" role-teach" if enabled else ""),
        "refs_to_stage": lambda *a, **k: ["ref"],
        "stage_attachments": lambda refs, **k: refs,
        "harness_attachment_fields": lambda item: {"path": mark("attachments"), "mime": "image/png", "sha256": "0" * 64},
    }.items():
        monkeypatch.setattr(orch, name, value)
    with patches[0], patches[1] as react, patches[2]:
        result = type(react.return_value)
        react.side_effect = lambda req, **_k: result(thought=_thought().model_copy(update={
            "listener_applied": thought_says(req), "spoken_name": hears}))
        monkeypatch.setattr(orch, "build_hub_association_bundle", lambda **k: HubAssociationBundleV1(
            correlation_id=mark("association"), broadcast=None, broadcast_stale=True, read_source="felt_state_reader"))
        monkeypatch.setattr("orion.hub.promise_ledger.promise_view_for_turn", AsyncMock(return_value=SimpleNamespace(
            open_promises=[{"id": "p", "quote": mark("open_promises")}], offer_quotes=[mark("open_promises")])))
        monkeypatch.setattr(lines.autopilot_lines, "to_settle", AsyncMock(return_value=[
            HarnessEarlierLineV1(line=mark("earlier_lines"), said_at="2026-12-30T10:00:00Z", turn_end="stopped")]))
        monkeypatch.setattr(lines.autopilot_lines, "answered", lambda *a, **k: None)

        def rows(ids, **k):
            sent.append((sorted(ids), k))
            return [{"speaker": s, "prompt": f"{mark('their_exchanges')} {s}", "response": "ok", "created_at": now} for s in (SOMEONE, "juniper")]

        monkeypatch.setattr(rehydrate, "fetch_exchange_rows", rows)
        frames = await orch.execute_unified_turn(**{**dict(
            bus=bus, correlation_id=MESSAGE, session_id="s", user_message="THE MESSAGE", payload={"mode": "orion"}, utterance_origin="juniper",
            emit_observation_fn=lambda **kw: told.append(kw), settings=_Settings(fence_on), reading_context="unified_chat",
            continuity_messages=[{"role": "user", "content": mark("session_recent_lines")}, {"role": "user", "content": "THE MESSAGE"}],
            mind_appraisal_text=mark("curiosity_run"), retrieval_query=mark("recall"), workspace=mark("tools"),
        ), **more})
        for task in [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]:    # what it publishes beside the reply
            await asyncio.wait({task}, timeout=2)
    stance, run = react.await_args.args[0], harness.await_args.args[0] if harness.await_args else None
    return SimpleNamespace(stance=stance, run=run, rows=sent, text=stance.model_dump_json() + (run.model_dump_json() if run else ""), frames=frames,
                           stances=[c.args[0] for c in react.await_args_list], published=bus.published, observed=told)


HUB = {"session_recent_lines", "full_situation", "outreach_provenance", "game_sitting", "held_wants", "prime", "pre_turn_appraisal", "association",
       "curiosity_run", "open_promises", "earlier_lines", "first_reply", "attachments", "recall", "tools"}
FOR_OTHERS = {"time_and_cabinet", "their_exchanges"}    # their own build, in place of Juniper's situation and lines


def test_every_producer_of_hub_has_a_marker():
    assert {p.name for p in PRODUCERS if any(s.startswith("hub:") for s in p.slots)} <= HUB


@pytest.mark.asyncio
@pytest.mark.parametrize("more", [
    {}, {"listener": juniper_alone(), "utterance_origin": None}, {"fence_on": False}])
async def test_for_juniper_every_marker_leaves_hub(monkeypatch, more):
    out = await turn(monkeypatch, **more)
    gated_by_origin = set() if more.get("utterance_origin", "juniper") else {"first_reply", "earlier_lines"}    # as before the fence
    assert {n for n in HUB | FOR_OTHERS if mark(n) in out.text} == HUB - gated_by_origin
    assert out.run.user_message == "THE MESSAGE role-teach" and out.rows == []
    assert out.stance.listener is None and out.run.listener is None and out.run.permissions.read_memory is True


@pytest.mark.asyncio
@pytest.mark.parametrize("listener", LISTENERS, ids=lambda v: v.kind)
async def test_for_anybody_else_only_what_the_list_allows(monkeypatch, caplog, listener):
    with caplog.at_level("INFO", logger="orion.common_ground.fence"):
        out = await turn(monkeypatch, listener=listener)
    allowed = {p.name for p in PRODUCERS if listener.kind in p.listeners} - {"at_the_door"} - (
        set() if listener.kind == "someone" else {"their_exchanges"})
    assert {n for n in HUB | FOR_OTHERS if mark(n) in out.text} == allowed
    assert out.run.user_message == "THE MESSAGE" and out.run.reading_binding is None and out.run.permissions.read_memory is False
    assert out.stance.listener == out.run.listener == listener
    assert f"{mark('their_exchanges')} juniper" not in out.text
    assert orch.time_and_cabinet_text.await_args.kwargs["cabinet"] is (listener.kind in ("someone", "several"))
    line = next(r.getMessage() for r in caplog.records if " gate=hub " in r.getMessage())
    for name in ("session_recent_lines:1", "recall:1", "full_situation:1", "prime:1", "attachments:1", "tools:2"):
        assert name in line


@pytest.mark.asyncio
async def test_their_rows_are_asked_for_by_every_id_they_are_stored_under(monkeypatch):
    out = await turn(monkeypatch, listener=LISTENERS[0], stored_ids=lambda person: ["reddit:somebody"])
    ((ids, kw),) = out.rows
    assert ids == [SOMEONE, "reddit:somebody"] and kw["exclude_correlation_id"] == MESSAGE


@pytest.mark.asyncio
async def test_a_door_that_does_not_say_who_is_there_is_unknown_once_the_switch_is_on(monkeypatch):
    assert (await turn(monkeypatch, utterance_origin=None)).run.listener == ListenerV1(kind="unknown")
    assert (await turn(monkeypatch, utterance_origin=None, fence_on=False)).run.listener is None


@pytest.mark.asyncio
async def test_the_named_door_keeps_the_full_context(monkeypatch):
    out = await turn(monkeypatch, listener=LISTENERS[3], door="callsyne")
    assert out.run.listener is None and mark("prime") in out.text


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["orion"])
async def test_orions_own_runs_are_not_fenced(monkeypatch, origin):
    out = await turn(monkeypatch, utterance_origin=origin)
    assert out.run.listener is None and mark("prime") in out.text


def test_a_stored_car_row_without_a_decision_is_nobodys_while_the_switch_is_on(monkeypatch):
    from scripts import chat_history

    for on, speaker in ((False, "juniper"), (True, "unknown")):
        monkeypatch.setattr(chat_history.settings, "HUB_LISTENER_FENCE_ENABLED", on, raising=False)
        turn = chat_history.build_chat_turn_envelope(
            prompt="hello", response="hi", session_id="s", correlation_id="11111111-1111-4111-8111-111111111111", user_id=None,
            source_label="hub_orion", spark_meta=None, turn_origin="car_voice")
        line = chat_history.build_chat_history_envelope(content="hello", role="user", session_id="s", correlation_id=None, speaker="user", turn_origin="car_voice")
        assert (turn.payload.speaker, line.payload.said.speaker) == (speaker, speaker)


# ---- other people's words that Juniper brought (orion/schemas/carried.py) ------------------------------------------------

BROUGHT = {"carrier": "juniper", "parts": [
    {"n": 1, "speaker": "reddit:pear_fan", "speaker_basis": "carrier_said", "words": "own", "text": mark("words_juniper_brought")}]}


def with_brought_words(monkeypatch, **more):
    """They come with the message itself, and with an earlier message of her thread."""
    from scripts.cortex_request_builder import build_continuity_messages

    class Governor:    # its /health. By the library: turn() loads Hub's own modules anew
        __init__ = lambda self, **_kw: None
        __aenter__ = AsyncMock(return_value=SimpleNamespace(get=AsyncMock(
            return_value=SimpleNamespace(status_code=200, json=lambda: {"carried_words": True}))))
        __aexit__ = AsyncMock(return_value=None)
    monkeypatch.setattr("httpx.AsyncClient", Governor)
    history = [{"role": "user", "content": "an earlier one", "carried": BROUGHT}, {"role": "user", "content": "THE MESSAGE"}]
    return turn(monkeypatch, client_meta={"carried": BROUGHT}, **{
        "continuity_messages": build_continuity_messages(history=history, latest_user_prompt="THE MESSAGE", turns=10, keep_timestamps=True), **more})


@pytest.mark.asyncio
async def test_juniper_reads_the_words_she_brought(monkeypatch):
    out = await with_brought_words(monkeypatch)
    words = mark("words_juniper_brought")
    assert words in out.run.user_message and words in out.stance.stance_inputs["words_juniper_brought"]
    assert [words in t.content for t in out.run.recent_turns if t.role == "brought"] == [True] and words in str(out.published)


@pytest.mark.asyncio
@pytest.mark.parametrize("listener", LISTENERS, ids=lambda v: v.kind)
async def test_nobody_else_hears_the_words_she_brought(monkeypatch, caplog, listener):
    with caplog.at_level("INFO", logger="orion.common_ground.fence"):
        out = await with_brought_words(monkeypatch, listener=listener)
    for where in (out.text, str(out.published), str(out.frames)):
        assert mark("words_juniper_brought") not in where and "pear_fan" not in where
    assert out.run.user_message == "THE MESSAGE" and "words_juniper_brought:1" in next(
        r.getMessage() for r in caplog.records if " gate=hub " in r.getMessage())
