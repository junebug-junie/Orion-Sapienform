"""Her message on a durable run, from her page and back, through the real websocket_endpoint and the real Hub side of an
attempt (CuriosityInvestigation._turn_result_for).

Design: docs/superpowers/specs/2026-12-23-durable-chat-cutover-design.md, stage C. The tests play durable-runs: each
"await hub.attempt(...)" is one turn request, and "script" is what the turn sends. The database is a small stand-in; its
SQL is tested in test_chat_turn_path_pg.py.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

import scripts.durable_chat_delivery as delivery
import scripts.websocket_handler as wh
from orion.hub.durable_chat_reply import SavedReply
from orion.schemas.chat_turn_run import CHAT_ORION_TURN_TAG, chat_turn_run_id
from orion.schemas.durable_run import CuriosityTurnRequestV1
from test_durable_chat_turn_patch1 import _FakeBus, _FakeRedis, _hold, _make_curiosity, _make_run
from test_turn_lanes import _msg, _quiet, _until, hub  # noqa: F401 -- hub is the fixture

ACCEPTED = {"accepted": True, "live_may_answer": False, "attempts": 1, "error": None}
FINAL = {"type": "final", "llm_response": "It is up."}


def _hers(text: str = "is the camera up?", **extra: Any) -> dict:
    return _msg(text, **{"no_write": False, **extra})


class _World:
    """durable-runs, the database and the model, as Hub meets them."""

    def __init__(self) -> None:
        self.briefs: list[Any] = []
        self.submitted: Any = ACCEPTED
        self.may_submit = asyncio.Event()
        self.may_submit.set()
        self.run: dict | None = {"status": "running"}
        self.run_cancels: list[str] = []
        self.turn_cancels: list[str] = []
        self.settled: list[dict] = []
        self.spoken: list[dict] = []
        self.live: list[str] = []
        self.turns: list[dict] = []
        self.results: list[Any] = []
        self.script: Any = None
        # chat_turn_path and chat_history_log, for the one message of a test
        self.shown: dict | None = None
        self.closed: str | None = None
        self.told = 0
        self.saved: SavedReply | None = None

    # --- chat_turn_path ---
    async def begin(self, _pool, **_kw):
        return "chat_message_closed" if self.closed else None

    async def mark_shown(self, _pool, *, turn_id, attempt, text, **_kw):
        if self.closed or (self.shown and self.shown["shown_turn_id"] != turn_id):
            return False
        self.shown = {"shown_turn_id": turn_id, "shown_attempt": attempt, "shown_text": text}
        return True

    async def unmark_shown(self, _pool, *, turn_id, **_kw):
        self.shown = None

    async def shown_reply(self, _pool, **_kw):
        return self.shown

    async def close(self, _pool, *, reason, **_kw):
        self.closed = self.closed or reason
        return True

    async def mark_told(self, _pool, **_kw):
        self.told += 1

    async def saved_reply(self, _pool, **_kw):
        return self.saved

    # --- durable-runs ---
    async def submit(self, _bus, _pool, brief, *, deadline_at, **_kw):
        self.briefs.append(brief)
        self.deadline = deadline_at
        await self.may_submit.wait()
        return self.submitted

    async def get_run(self, _run_id):
        if isinstance(self.run, Exception):
            raise self.run
        return self.run

    async def cancel(self, run_id):
        self.run_cancels.append(run_id)

    async def attempt(self, n: int = 1, *frames: dict, remains: bool = True, script: Any = None, **request: Any):
        """One turn request from durable-runs. The turn sends these frames, or does what "script" does."""
        async def _send(page):
            for frame in frames:
                await page.send_json(dict(frame))
            await page.send_json({"state": "idle"})
            return [dict(f) for f in frames]

        self.script, brief = script or _send, self.briefs[0]
        result = await self.ci._turn_result_for(CuriosityTurnRequestV1(**{**dict(
            run_id=chat_turn_run_id(brief.chat_correlation_id), correlation_id=f"attempt-{n}", prompt=brief.message,
            timeout_sec=300.0, session_id=brief.session_id, source_tag=CHAT_ORION_TURN_TAG, require_lookup=False,
            persist_as="chat", chat_correlation_id=brief.chat_correlation_id, chat_sent_at=brief.sent_at,
            chat_utterance_origin="juniper", chat_client_meta=brief.client_meta, chat_retry_remains=remains,
            chat_max_attempts=3, attempt=n, gpu_lease=_hold(brief.chat_correlation_id)), **request}), hold_lock=False)
        self.results.append(result)
        return result

    # --- the model ---
    async def turn(self, page, **kw):
        if isinstance(page, delivery.AttemptPage):
            self.turns.append(kw)
            return await self.script(page)
        self.live.append(kw["correlation_id"])
        frame = {"type": "final", "correlation_id": kw["correlation_id"], "llm_response": "live reply"}
        await page.send_json(frame)
        return [frame]


@pytest.fixture
def durable(hub, monkeypatch):  # noqa: F811
    import orion.hub.turn_orchestrator as orch
    import scripts.curiosity_investigation as ci_mod

    def run(scenario) -> None:
        async def _with_world(page, _model):
            world = _World()
            bus = _FakeBus(redis=_FakeRedis())
            world.ci = ci = _make_curiosity(chat_durable_enabled=True, pool=object())
            ci._bus = bus
            ci._turn_listener_task = asyncio.create_task(asyncio.sleep(3600))
            ci._build_chat_continuity_messages = AsyncMock(return_value=[{"role": "user", "content": "from the database"}])
            monkeypatch.setattr(hub.main, "bus", bus, raising=False)
            monkeypatch.setattr(hub.main, "curiosity_investigation", ci, raising=False)
            monkeypatch.setattr(wh, "_durable_chat_stores", lambda: {"pool": world.pool, "runs": world})
            world.pool = object()
            monkeypatch.setattr(wh, "reply_stamp_for_session", AsyncMock(return_value={"in_reply_to": "outreach-1"}))
            monkeypatch.setattr(wh, "blend_history_with_other_chats", AsyncMock(side_effect=lambda history, **_k: history))
            monkeypatch.setattr(wh, "dispatch_tts_reply", lambda **kw: bool(world.spoken.append(kw)))
            monkeypatch.setattr(orch, "run_unified_turn", world.turn)
            monkeypatch.setattr(orch, "settle_saved_reply", AsyncMock(side_effect=lambda **kw: world.settled.append(kw)))
            monkeypatch.setattr(delivery, "submit_durable_chat_turn", world.submit)
            monkeypatch.setattr(delivery, "RUN_POLL_SEC", 0.01)
            monkeypatch.setattr(ci_mod, "validate_hold_ref", AsyncMock())
            monkeypatch.setattr(ci_mod, "begin_durable_turn", world.begin)
            monkeypatch.setattr(ci_mod, "shown_reply", world.shown_reply)
            for name in ("mark_shown", "unmark_shown", "mark_told"):
                monkeypatch.setattr(delivery.path, name, getattr(world, name))
            monkeypatch.setattr(delivery.path, "close_message", world.close)
            for module in (ci_mod, delivery):
                monkeypatch.setattr(module, "saved_reply", world.saved_reply)
                monkeypatch.setattr(module, "attempt_run", AsyncMock(
                    side_effect=lambda _pool, turn_id: _make_run("It is up.") if turn_id else None))

            async def _cancel_turn(*, correlation_id, **_kw):
                world.turn_cancels.append(correlation_id)
            monkeypatch.setattr(delivery, "cancel_in_flight_turn", _cancel_turn)
            monkeypatch.setattr(wh, "cancel_in_flight_turn", _cancel_turn)
            try:
                await scenario(page, world)
                await _until(lambda: not delivery._MESSAGES)
            finally:
                ci._turn_listener_task.cancel()
        hub(_with_world)
    return run


async def _sent(page, world, **extra: Any) -> str:
    """She writes, and the run is submitted. Returns the message id."""
    page.send(_hers(**extra))
    await _until(lambda: world.briefs)
    await asyncio.sleep(0.01)
    return world.briefs[0].chat_correlation_id


def _finals(page) -> list[dict]:
    return [f for f in page.frames if f.get("type") == "final"]


def _typed(page, kind: str) -> list[dict]:
    return [f for f in page.frames if f.get("type") == kind]


async def _over(page, turn: str = "is the camera up?") -> dict:
    await _until(lambda: turn in page.closed())
    assert page.closed().count(turn) == 1
    return next(f for f in page.frames if f.get("kind") == "turn_closed")


# --- a reply ---------------------------------------------------------------


def test_the_reply_of_an_attempt_reaches_her_page_under_the_messages_id(durable):
    async def scenario(page, world):
        chat_id = await _sent(page, world, presence_context={"where": "office"})
        await _quiet()
        assert page.closed() == [], "the lane waits for the message's end"
        await world.attempt(1, {"kind": "claude_step", "correlation_id": "attempt-1"}, FINAL,
                            {"kind": "cockpit_hop", "correlation_id": "attempt-1"})
        closed = await _over(page)
        assert (closed["correlation_id"], closed["stopped"]) == (chat_id, False)
        mine = [f for f in page.frames if f.get("attempt") == 1]
        assert [f.get("type") or f.get("kind") for f in mine] == ["claude_step", "final", "cockpit_hop"]
        assert {(f["correlation_id"], f["attempt_correlation_id"]) for f in mine} == {(chat_id, "attempt-1")}
        assert len([f for f in page.frames if f.get("state") == "idle"]) == 1
        assert world.shown == {"shown_turn_id": "attempt-1", "shown_attempt": 1, "shown_text": "It is up."}
        assert world.live == [] and len(world.briefs) == 1
        # What only this Hub knows reaches the attempt.
        turn = world.turns[0]
        assert turn["payload"]["presence_context"] == {"where": "office"}
        assert [m["content"] for m in turn["continuity_messages"]][-1] == "is the camera up?"
        assert turn["client_meta"] == {"in_reply_to": "outreach-1"}
        # The reply is in the conversation: her next message sees it.
        world.briefs.clear()
        world.shown = None    # the stand-in holds one message
        page.send(_hers("and now?"))
        await _until(lambda: world.briefs)
        await world.attempt(1, {"type": "final", "llm_response": "Still up."})
        await _over(page, "and now?")
        seen = [(m["role"], m["content"]) for m in world.turns[1]["continuity_messages"] if m["role"] != "system"]
        assert seen == [("user", "is the camera up?"), ("assistant", "It is up."), ("user", "and now?")]
    durable(scenario)


def test_the_run_is_given_her_message_and_time_to_wait_and_to_answer(durable):
    async def scenario(page, world):
        await _sent(page, world, llm_route="deep.thinker.v1", mode="agent")
        brief = world.briefs[0]
        assert (brief.message, brief.mode, brief.session_id) == ("is the camera up?", "agent", "sid-lanes")
        assert "deep.thinker.v1" in brief.fcc_model_label
        assert (world.deadline - brief.sent_at).total_seconds() == delivery.QUEUE_MAX_SEC + brief.timeout_sec
        assert brief.timeout_sec <= delivery.ATTEMPT_MAX_SEC
        await world.attempt(1, FINAL)
        await _over(page)
    durable(scenario)


@pytest.mark.parametrize("path", ["durable", "live"])
def test_a_durable_reply_is_claimed_before_it_is_spoken(durable, path):
    async def scenario(page, world):
        if path == "live":
            world.submitted = {**ACCEPTED, "accepted": False, "live_may_answer": True}
        await _sent(page, world)
        if path == "durable":
            await world.attempt(1, FINAL)
        await _over(page)
        assert [(s["text"], s["bus"] is not None) for s in world.spoken] == [
            ("It is up.", True) if path == "durable" else ("live reply", False)]
    durable(scenario)


# --- attempts that give no reply -------------------------------------------


def test_a_failed_attempt_says_it_is_tried_again_and_the_next_reply_is_shown(durable):
    async def scenario(page, world):
        chat_id = await _sent(page, world)
        await world.attempt(1, {"type": "turn_error", "correlation_id": "attempt-1", "error": "governor_gone"})
        await _quiet()
        retry = _typed(page, "turn_retry")
        assert [(r["correlation_id"], r["attempt"], r["next_attempt"], r["max_attempts"], r["reason"]) for r in retry] == [
            (chat_id, 1, 2, 3, "governor_gone")]
        assert _typed(page, "turn_error") == [] and page.closed() == []
        await world.attempt(2, FINAL)
        await _over(page)
        assert [f["attempt"] for f in _finals(page)] == [2] and _typed(page, "turn_error") == []
    durable(scenario)


def test_an_attempt_that_crashed_says_it_is_tried_again_too(durable):
    async def scenario(page, world):
        await _sent(page, world)

        async def _crash(_page):
            raise RuntimeError("bus gone")
        assert not (await world.attempt(1, script=_crash)).ok
        assert [r["reason"] for r in _typed(page, "turn_retry")] == ["RuntimeError"]
        await world.attempt(2, FINAL)
        await _over(page)
    durable(scenario)


def test_a_reply_that_will_be_asked_for_again_is_not_shown(durable):
    async def scenario(page, world):
        await _sent(page, world)
        await world.attempt(1, {"type": "final", "llm_response": "I was cut", "chat_withheld": "cut_short_will_retry"})
        await _quiet()
        assert _finals(page) == [] and world.shown is None and page.closed() == []
        assert [r["reason"] for r in _typed(page, "turn_retry")] == ["cut_short_will_retry"]
        # The retry's prompt is another text, so it reads the conversation from the database.
        await world.attempt(2, FINAL, prompt="You were cut short. is the camera up?", chat_user_message="is the camera up?")
        await _over(page)
        assert world.turns[1]["continuity_messages"] == [{"role": "user", "content": "from the database"}]
        assert [f["llm_response"] for f in _finals(page)] == ["It is up."]
        assert all("chat_withheld" not in f for f in page.frames)
    durable(scenario)


@pytest.mark.parametrize("disposition, ends", [("defer", True), ("refuse", True), (None, False)])
def test_orions_no_ends_the_message_and_a_timeout_does_not(durable, disposition, ends):
    async def scenario(page, world):
        await _sent(page, world)
        result = await world.attempt(1, {"type": "turn_deferred", "disposition": disposition, "reason": "not now"})
        if ends:
            await _over(page)
            assert (result.ok, result.error, world.closed) == (False, "chat_message_closed", "declined")
            assert [f["reason"] for f in _typed(page, "turn_deferred")] == ["not now"] and _typed(page, "turn_retry") == []
        else:
            await _quiet()
            assert world.closed is None and page.closed() == [] and len(_typed(page, "turn_retry")) == 1
            assert _typed(page, "turn_deferred") == []
            await world.attempt(2, FINAL)
            await _over(page)
        assert world.live == []
    durable(scenario)


# --- Stop -------------------------------------------------------------------


async def _stop(page) -> None:
    await wh.cancel_turns_for_connection(page.connection_id, bus=object(), client_turn_id="is the camera up?")


def test_stop_before_the_run_is_confirmed_ends_it_again_once_it_is(durable):
    async def scenario(page, world):
        world.may_submit.clear()
        world.submitted = {**ACCEPTED, "accepted": False, "live_may_answer": True}
        chat_id = await _sent(page, world)
        await _stop(page)
        assert (await _over(page))["stopped"] is True
        await _until(lambda: world.run_cancels == [chat_turn_run_id(chat_id)])
        world.closed = None    # the claim was written after the first stop, so that one closed nothing
        world.may_submit.set()
        await _until(lambda: world.run_cancels == [chat_turn_run_id(chat_id)] * 2)
        assert world.closed == "stopped" and world.live == []
    durable(scenario)


def test_stop_as_the_turn_starts_makes_no_run_and_no_live_turn(durable, monkeypatch):
    real = wh._safe_ws_send_json

    async def scenario(page, world):
        async def _send(websocket, payload):
            await real(websocket, payload)
            if payload.get("kind") == "turn_started":
                await _stop(page)
        monkeypatch.setattr(wh, "_safe_ws_send_json", _send)
        page.send(_hers())
        assert (await _over(page))["stopped"] is True
        assert world.briefs == [] and world.live == []
    durable(scenario)


def test_stop_during_an_attempt_ends_the_attempt_and_the_run(durable):
    async def scenario(page, world):
        chat_id = await _sent(page, world)
        go_on = asyncio.Event()

        async def _late(attempt_page):
            await go_on.wait()
            await attempt_page.send_json(dict(FINAL))
            return [dict(FINAL)]
        attempt = asyncio.create_task(world.attempt(1, script=_late))
        await _until(lambda: world.turns)
        await _stop(page)
        assert (await _over(page))["stopped"] is True
        assert world.turn_cancels == ["attempt-1"] and world.closed == "stopped"
        await _until(lambda: world.run_cancels == [chat_turn_run_id(chat_id)])
        go_on.set()
        await attempt
        assert _finals(page) == [] and world.shown is None and world.live == []
        assert (await world.attempt(2, FINAL)).error == "chat_message_closed"
    durable(scenario)


def test_stop_after_the_reply_is_on_her_page_changes_nothing(durable):
    async def scenario(page, world):
        await _sent(page, world)
        go_on = asyncio.Event()

        async def _slow_end(attempt_page):
            await attempt_page.send_json(dict(FINAL))
            await go_on.wait()
            return [dict(FINAL)]
        attempt = asyncio.create_task(world.attempt(1, script=_slow_end))
        await _until(lambda: _finals(page))
        await _stop(page)
        go_on.set()
        await attempt
        assert (await _over(page))["stopped"] is False
        assert world.closed is None and world.run_cancels == [] and world.turn_cancels == []
    durable(scenario)


# --- who answers ------------------------------------------------------------


def test_live_chat_answers_when_the_submit_says_it_may(durable):
    async def scenario(page, world):
        world.submitted = {**ACCEPTED, "accepted": False, "live_may_answer": True}
        chat_id = await _sent(page, world)
        await _over(page)
        assert world.live == [chat_id] and [f["llm_response"] for f in _finals(page)] == ["live reply"]
    durable(scenario)


@pytest.mark.parametrize("why", ["no_write", "no_database", "listener_down", "setting_off"])
def test_what_can_not_be_durable_stays_on_live_chat(durable, why):
    async def scenario(page, world):
        if why == "no_database":
            world.pool = None
        elif why == "listener_down":
            world.ci._turn_listener_task.cancel()
            await asyncio.sleep(0)
        elif why == "setting_off":
            world.ci.chat_durable_enabled = False
        page.send(_hers(no_write=why == "no_write"))
        await _until(lambda: world.live)
        await _quiet()
        assert len(world.live) == 1 and world.briefs == []
    durable(scenario)


@pytest.mark.parametrize("speaker, surface, applies", [
    ("juniper", "hub_desktop", True), ("juniper", "retro", False), (None, "hub_desktop", False), ("juniper", "car", False)])
def test_guests_the_game_page_and_the_car_stay_on_live_chat(monkeypatch, speaker, surface, applies):
    import scripts.main as hub_main

    monkeypatch.setattr(hub_main, "curiosity_investigation", SimpleNamespace(chat_turns_served=True), raising=False)
    monkeypatch.setattr(wh, "_durable_chat_stores", lambda: {"pool": object(), "runs": None})
    monkeypatch.setattr(wh.explore_talk, "is_car_socket", lambda _id: surface == "car")
    assert wh._durable_chat_applies(data={"surface_context": {"surface": surface}}, bus=object(), speaker=speaker,
                                    connection_id="c1", no_write=False, session_id="s1") is applies


# --- a run that ends ---------------------------------------------------------


def test_a_failed_run_shows_the_last_error_once_and_says_she_was_told(durable):
    async def scenario(page, world):
        await _sent(page, world)
        await world.attempt(3, {"type": "turn_error", "error": "governor_gone", "partial_draft": "half"}, remains=False)
        await _quiet()
        assert page.closed() == [] and _typed(page, "turn_retry") == []
        world.run = {"status": "failed", "error": "attempts exhausted"}
        await _over(page)
        assert [(f["error"], f["partial_draft"]) for f in _typed(page, "turn_error")] == [("governor_gone", "half")]
        assert world.told == 1 and world.live == []
    durable(scenario)


@pytest.mark.parametrize("case, error", [
    ("failed", "deadline_exceeded"), ("cancelled", "durable_run_cancelled"), ("missing", "durable_run_never_registered"),
    ("unreachable", "durable_runs_unreachable: down"), ("refused", "durable_chat_refused: chat_message_other_session")])
def test_a_message_no_attempt_reached_still_ends_with_a_visible_error(durable, monkeypatch, case, error):
    async def scenario(page, world):
        world.run = {"failed": {"status": "failed", "error": "deadline_exceeded"}, "cancelled": {"status": "cancelled"},
                     "unreachable": ConnectionError("down")}.get(case)
        if case == "missing":
            monkeypatch.setattr(delivery, "RUN_MISSING_SEC", 0.05)
        if case == "unreachable":    # past the deadline and its grace
            monkeypatch.setattr(delivery, "QUEUE_MAX_SEC", -1e6)
        if case == "refused":
            world.submitted = {"accepted": False, "live_may_answer": False, "attempts": 0, "error": "chat_message_other_session"}
        page.send(_hers())
        await _over(page)
        assert [f["error"] for f in _typed(page, "turn_error")] == [error]
        assert world.told == 1 and world.live == []
    durable(scenario)


def test_durable_runs_restarting_is_not_the_end_of_the_message(durable):
    async def scenario(page, world):
        world.run = ConnectionError("restarting")
        await _sent(page, world)
        await _quiet()
        assert page.closed() == []
        await world.attempt(1, FINAL)
        await _over(page)
        assert _typed(page, "turn_error") == []
    durable(scenario)


def test_a_run_that_ends_with_an_unfinished_reply_saves_it_and_shows_it_as_one(durable):
    async def scenario(page, world):
        chat_id = await _sent(page, world)
        world.run = {"status": "completed", "harness_steps": {"turn": {
            "text": "I got this far", "cut_short": True, "attempts": 3, "turn_correlation_id": "attempt-3"}}}
        await _over(page)
        assert [(f["llm_response"], f["cut_short"], f["correlation_id"]) for f in _finals(page)] == [
            ("I got this far", True, chat_id)]
        saved = world.settled[0]
        assert (saved["persist_correlation_id"], saved["turn_id"], saved["in_history"]) == (chat_id, "attempt-3", False)
        assert (saved["run"].final_text, saved["user_message"]) == ("I got this far", "is the camera up?")
        assert saved["client_meta"] == {"in_reply_to": "outreach-1"} and len(world.settled) == 1
        assert world.shown["shown_text"] == "I got this far"
    durable(scenario)


def test_a_saved_reply_wins_over_the_runs_unfinished_text(durable):
    async def scenario(page, world):
        await _sent(page, world)
        world.saved = SavedReply(text="It is up.", turn_id="attempt-2", attempt=2)
        world.run = {"status": "completed", "harness_steps": {"turn": {"text": "I got this far", "cut_short": True}}}
        await _over(page)
        assert [f["llm_response"] for f in _finals(page)] == ["It is up."] and world.settled == []
    durable(scenario)


# --- shown once ---------------------------------------------------------------


def test_a_page_that_left_did_not_read_the_reply(durable):
    async def scenario(page, world):
        await _sent(page, world)
        page.leave()
        await _until(lambda: page.client_state.name == "DISCONNECTED")
        assert (await world.attempt(1, FINAL)).ok
        assert world.shown is None and _finals(page) == []
    durable(scenario)


def test_a_reply_she_read_is_saved_again_and_never_asked_for_twice(durable):
    async def scenario(page, world):
        chat_id = await _sent(page, world)
        await world.attempt(1, FINAL)
        await _over(page)
        # The save was lost and so was the answer to durable-runs, which asks again.
        result = await world.attempt(2, {"type": "final", "llm_response": "Another reply."})
        assert (result.ok, result.text) == (True, "It is up.")
        assert len(world.turns) == 1
        assert [(s["persist_correlation_id"], s["turn_id"], s["in_history"], s["run"].final_text) for s in world.settled] == [
            (chat_id, "attempt-1", False, "It is up.")]
        assert len(_finals(page)) == 1
    durable(scenario)


def test_a_later_attempts_other_reply_never_replaces_the_one_she_read(durable, monkeypatch):
    async def scenario(page, world):
        await _sent(page, world)
        world.shown = {"shown_turn_id": "attempt-1", "shown_attempt": 1, "shown_text": "It is up."}

        async def _not_yet(_pool, **_kw):
            return None    # it was not there when attempt 2 looked
        monkeypatch.setattr("scripts.curiosity_investigation.shown_reply", _not_yet)
        await world.attempt(2, {"type": "final", "llm_response": "Another reply."})
        assert _finals(page) == []
        world.saved = SavedReply(text="It is up.", turn_id="attempt-1", attempt=1)
        world.run = {"status": "completed"}
        await _over(page)
        assert [f["llm_response"] for f in _finals(page)] == ["It is up."]
    durable(scenario)


def test_an_attempt_nobody_waits_for_still_answers(durable):
    """Hub restarted, and she has not come back: the reply is saved, and not recorded as read."""
    async def scenario(page, world):
        world.briefs = [SimpleNamespace(chat_correlation_id="8f138a84-9520-4abc-8def-0123456789ab", message="hello",
                                        session_id="sid-lanes", sent_at="2026-12-23T11:00:00+00:00", client_meta={"a": 1})]
        result = await world.attempt(1, FINAL)
        assert (result.ok, result.text, world.shown) == (True, "It is up.", None)
        assert world.turns[0]["continuity_messages"] == [{"role": "user", "content": "from the database"}]
        assert world.turns[0]["client_meta"] == {"a": 1}
    durable(scenario)


@pytest.mark.parametrize("durable_turn, grounding, marked", [
    (True, "cut_short", True), (False, "cut_short", False), (True, "grounded", False)])
def test_a_turn_says_on_its_final_frame_that_the_text_is_not_the_reply(monkeypatch, durable_turn, grounding, marked):
    import orion.hub.turn_orchestrator as orch

    monkeypatch.setattr(orch, "is_cut_short_code", lambda code: code == "cut_short")
    frames = orch._with_withheld_mark([{"type": "final"}, {"type": "x"}],
                                      _make_run("half").model_copy(update={"grounding_status": grounding}),
                                      durable=durable_turn, retry_remains=True)
    assert [f.get("chat_withheld") for f in frames] == ["cut_short_will_retry" if marked else None, None]
