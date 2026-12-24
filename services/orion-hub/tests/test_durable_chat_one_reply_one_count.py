"""One message: one model reply, and she is heard once, however many attempts its run takes (issues #5664, #5669).

Design: docs/superpowers/specs/2026-12-23-durable-chat-cutover-design.md, parts 6 and 7.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from orion.grammar.promise_view import PromiseView
from orion.hub import chat_turn_idempotency as idem
from orion.hub import turn_orchestrator
from orion.schemas.chat_turn_run import CHAT_ORION_TURN_TAG, chat_turn_run_id
from orion.schemas.durable_run import CuriosityTurnRequestV1
from orion.schemas.harness_finalize import HarnessRunRequestV1, PromiseV1
from test_durable_chat_turn_patch1 import SENT_AT, _FakeBus, _FakeRedis, _make_curiosity, _make_run

SAVED = "I will check the camera logs tonight."


class _Db:
    """chat_turn_path, chat_history_log and harness_turn_trace as Hub reads them. The SQL is tested on Postgres."""

    def __init__(self, *, saved: Any = None, run: Any = None, saved_after: int = 0, down: bool = False) -> None:
        self.saved, self.run, self.saved_after, self.down = saved, run, saved_after, down
        self.reads = 0

    def acquire(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    async def fetchval(self, _sql, *_args):
        return 1    # begin_durable_turn: this run may answer

    async def fetchrow(self, sql, *args):
        if "harness_turn_trace" in sql:
            return {"run_artifact": self.run.model_dump_json()} if self.run is not None and args[0] == "attempt-1" else None
        if self.down:
            raise ConnectionError("db down")
        self.reads += 1
        if self.saved is None or self.reads <= self.saved_after:
            return None
        return {"response": self.saved, "reply_turn_id": "attempt-1", "reply_attempt": 1}


def _request(chat_corr: str, **kw: Any) -> CuriosityTurnRequestV1:
    return CuriosityTurnRequestV1(**{**dict(
        run_id=chat_turn_run_id(chat_corr), correlation_id="attempt-2", prompt="Is the camera up?", timeout_sec=300.0,
        session_id="sess-1", source_tag=CHAT_ORION_TURN_TAG, persist_as="chat", chat_correlation_id=chat_corr,
        chat_sent_at=SENT_AT, chat_utterance_origin="juniper", chat_surface_context={"surface": "hub_desktop"},
        attempt=2), **kw})


@pytest.fixture
def world(monkeypatch):
    """A Hub whose model, bus and database are watched."""
    import scripts.chat_history as chat_history_mod
    import scripts.curiosity_investigation as ci_mod

    seen = SimpleNamespace(history=[], pictures=[], turns=[], acts=[], promises=[])

    async def _history(_bus, envs, **_kw):
        seen.history.append([str(e.payload.content) for e in envs])
        seen.pictures.extend((e.payload.client_meta or {}).get("attachments") for e in envs)

    async def _turn(_bus, env, **_kw):
        seen.turns.append(env.payload)

    async def _act(_bus, event, **_kw):
        seen.acts.append(event.act.act_id)

    async def _promises(_bus, *, correlation_id, turn_id, reflection, **_kw):
        seen.promises.append((correlation_id, turn_id, [p.quote for p in reflection.promises_made]))
        return {"published": 1, "failed": 0}

    monkeypatch.setattr(chat_history_mod, "publish_chat_history", _history)
    monkeypatch.setattr(chat_history_mod, "publish_chat_turn", _turn)
    monkeypatch.setattr("orion.grammar.publish.publish_grammar_event", _act)
    monkeypatch.setattr("orion.hub.promise_ledger.publish_promise_acts", _promises)
    monkeypatch.setattr("orion.hub.promise_ledger.promise_view_for_turn", AsyncMock(return_value=PromiseView()))
    monkeypatch.setattr(ci_mod, "SAVED_REPLY_POLL_SEC", 0.0)
    monkeypatch.setattr(ci_mod, "SAVED_REPLY_WAIT_SEC", 0.05)

    def hub(db: _Db, redis: _FakeRedis | None = None):
        ci = _make_curiosity(chat_durable_enabled=True, pool=db)
        ci._bus = _FakeBus(redis=redis or _FakeRedis())
        ci._generate = AsyncMock(return_value=("a second, different reply", {}))
        ci._build_chat_continuity_messages = AsyncMock(return_value=[])
        return ci

    seen.hub = hub
    return seen


def _attempt_1_run():
    run = _make_run(SAVED)
    promise = PromiseV1(quote=SAVED, offer=False, doer="orion", force="commits", act="check the camera logs",
                        done_when="it is in a later reply")
    return run.model_copy(update={"reflection": run.reflection.model_copy(update={"promises_made": [promise]})})


@pytest.mark.asyncio
async def test_a_retry_hands_back_the_saved_reply_and_opens_its_promises_without_a_model_call(world):
    """Hub saved reply 1 and died before it told durable-runs, and before the acts were opened."""
    chat_corr, redis = str(uuid4()), _FakeRedis()
    ci = world.hub(_Db(saved=SAVED, run=_attempt_1_run()), redis)
    result = await ci._turn_result_for(_request(chat_corr), hold_lock=False)
    assert (result.ok, result.text, result.correlation_id) == (True, SAVED, "attempt-2")
    ci._generate.assert_not_awaited()
    assert len(world.acts) == 1                                     # the reply act
    assert world.promises == [(chat_corr, "attempt-1", [SAVED])]    # under the attempt that made the promise
    assert world.history == [] and world.turns == []                # already saved
    # A third attempt opens nothing twice.
    await world.hub(_Db(saved=SAVED, run=_attempt_1_run()), redis)._turn_result_for(
        _request(chat_corr, correlation_id="attempt-3", attempt=3), hold_lock=False)
    assert len(world.acts) == 1 and len(world.promises) == 1


@pytest.mark.asyncio
async def test_a_retry_waits_for_a_reply_that_is_on_its_way_to_the_table(world):
    chat_corr = str(uuid4())
    ci = world.hub(_Db(saved=SAVED, run=_attempt_1_run(), saved_after=2))
    await idem.claim_chat_turn_effect(ci._bus, effect=idem.EFFECT_CHAT_TURN, chat_correlation_id=chat_corr)
    result = await ci._turn_result_for(_request(chat_corr), hold_lock=False)
    assert (result.ok, result.text) == (True, SAVED)
    ci._generate.assert_not_awaited()
    assert world.history == []


@pytest.mark.asyncio
async def test_a_published_reply_that_never_reached_the_table_is_written_again(world):
    """The writer was down when it was published. The attempt's own record still has it."""
    chat_corr = str(uuid4())
    ci = world.hub(_Db(run=_attempt_1_run()))
    await idem.claim_chat_turn_effect(ci._bus, effect=idem.EFFECT_CHAT_TURN, chat_correlation_id=chat_corr)
    await idem.keep_chat_turn_fact(ci._bus, fact=idem.FACT_SAVED_TURN, chat_correlation_id=chat_corr, value="attempt-1")
    picture = {"origin": "daydream", "sha256": "a" * 64, "caption": "An orrery"}
    await idem.keep_chat_turn_fact(ci._bus, fact=idem.FACT_SHOWN_PICTURES, chat_correlation_id=chat_corr, value=[picture])
    result = await ci._turn_result_for(_request(chat_corr), hold_lock=False)
    assert (result.ok, result.text) == (True, SAVED)
    ci._generate.assert_not_awaited()
    assert world.history == [["Is the camera up?", SAVED]] and world.pictures == [[picture], [picture]]
    assert (world.turns[0].id, world.turns[0].reply_turn_id, world.turns[0].reply_attempt) == (chat_corr, "attempt-1", 1)


@pytest.mark.asyncio
async def test_a_reply_lost_everywhere_is_asked_for_again_and_can_be_saved(world):
    chat_corr = str(uuid4())
    ci = world.hub(_Db())
    await idem.claim_chat_turn_effect(ci._bus, effect=idem.EFFECT_CHAT_TURN, chat_correlation_id=chat_corr)
    assert (await ci._turn_result_for(_request(chat_corr), hold_lock=False)).ok
    ci._generate.assert_awaited_once()
    assert not await idem.chat_turn_effect_done(ci._bus, effect=idem.EFFECT_CHAT_TURN, chat_correlation_id=chat_corr)


@pytest.mark.asyncio
async def test_the_model_does_not_run_when_nobody_can_say_whether_a_reply_exists(world):
    ci = world.hub(_Db(down=True))
    result = await ci._turn_result_for(_request(str(uuid4())), hold_lock=False)
    assert (result.ok, result.error) == (False, "chat_message_path_unreadable")
    ci._generate.assert_not_awaited()


class _Stop(Exception):
    pass


@pytest.fixture
def heard(monkeypatch):
    """Everything that counts "Juniper wrote", recorded while the real turn body runs up to its model call."""
    seen = SimpleNamespace(observed=[], traces=[], clock=[], ingress=[], thoughts=["proceed"], request=None, phases=[])

    async def _grammar(**kw):
        seen.traces.append((kw["correlation_id"], kw["user_message"], kw["stance_disposition"]))

    async def _situation(**kw):
        seen.clock.append(kw["record_user_turn"])
        return {"conversation_phase": {"phase_change": "resumed" if kw["record_user_turn"] else "none"}}

    async def _cockpit(frames, **_kw):
        seen.ingress += [f["hop"]["raw"] for f in frames if (f.get("hop") or {}).get("stage") == "ingress"]

    class _Thought:
        def __init__(self, _bus):
            pass

        async def react(self, _req, *, correlation_id):
            kind = seen.thoughts.pop(0)
            if kind == "timeout":
                return SimpleNamespace(thought=None, failure_reason="stance_react_timeout")
            failed = kind if kind not in ("proceed", "defer") else None
            return SimpleNamespace(failure_reason=None, thought=SimpleNamespace(
                disposition="defer" if failed else kind, disposition_reasons=[failed] if failed else [],
                boundary_register=False, stance_failed=bool(failed)))

    monkeypatch.setattr(turn_orchestrator, "_run_pre_turn_appraisal", AsyncMock(return_value=(None, {})))
    monkeypatch.setattr(turn_orchestrator, "_publish_unified_turn_chat_grammar", _grammar)
    monkeypatch.setattr(turn_orchestrator, "_build_situation_prompt_fragment", _situation)
    monkeypatch.setattr(turn_orchestrator, "_deliver_cockpit_frames", _cockpit)
    monkeypatch.setattr("scripts.thought_client.ThoughtClient", _Thought)
    monkeypatch.setattr(turn_orchestrator, "_thought_as_cockpit_dict", lambda *_a, **_k: {})
    monkeypatch.setattr(turn_orchestrator, "_build_prime_block", AsyncMock(return_value=None))
    monkeypatch.setattr(turn_orchestrator, "_situation_with_outreach_provenance", AsyncMock(side_effect=_Stop))

    async def attempt(redis, corr, chat_corr, *, stored=None, message="is the camera up?", remains=True):
        try:
            return await turn_orchestrator.execute_unified_turn(
                bus=_FakeBus(redis=redis), correlation_id=corr, session_id="sess-1", user_message=message,
                payload={"mode": "orion", "surface_context": {"surface": "hub_desktop"}}, utterance_origin="juniper",
                stored_user_message=stored, persist_correlation_id=chat_corr, chat_retry_remains=remains,
                user_sent_at=SENT_AT.isoformat(),
                emit_observation_fn=lambda *, surface_text, source_id: seen.observed.append(surface_text))
        except _Stop:
            return None

    seen.attempt = attempt
    return seen


@pytest.mark.asyncio
async def test_three_attempts_hear_her_once_and_under_the_messages_own_id(heard):
    redis, chat_corr = _FakeRedis(), str(uuid4())
    heard.thoughts = ["proceed"] * 3
    await heard.attempt(redis, "attempt-1", chat_corr)
    await heard.attempt(redis, "attempt-2", chat_corr, message="I am so sorry.\nis the camera up?", stored="is the camera up?")
    await heard.attempt(redis, "attempt-3", chat_corr)
    assert heard.observed == ["is the camera up?"]
    assert heard.traces == [(chat_corr, "is the camera up?", "proceed")]
    assert heard.clock == [True, False, False]
    # Every attempt keeps its own cockpit record, and each says which message it is and when she sent it.
    assert [(r["chat_correlation_id"], r["sent_at"], r["user_message"]) for r in heard.ingress] == [
        (chat_corr, SENT_AT.isoformat(), "is the camera up?")] * 3


@pytest.mark.asyncio
async def test_a_live_turn_is_heard_every_time_and_its_ingress_is_unchanged(heard):
    heard.thoughts = ["proceed", "proceed"]
    redis = _FakeRedis()
    await heard.attempt(redis, "m1", None)
    await heard.attempt(redis, "m2", None)
    assert [t[0] for t in heard.traces] == ["m1", "m2"] and heard.clock == [True, True]
    assert all("chat_correlation_id" not in r and "sent_at" not in r for r in heard.ingress)
    assert redis.keys == {}


@pytest.mark.asyncio
async def test_a_stance_that_timed_out_and_is_tried_again_leaves_the_trace_to_the_retry(heard):
    redis, chat_corr = _FakeRedis(), str(uuid4())
    heard.thoughts = ["timeout", "proceed"]
    await heard.attempt(redis, "attempt-1", chat_corr)
    assert heard.traces == [] and heard.clock == []
    await heard.attempt(redis, "attempt-2", chat_corr)
    assert [t[2] for t in heard.traces] == ["proceed"] and heard.clock == [True]


@pytest.mark.asyncio
async def test_the_last_attempts_stance_timeout_is_still_recorded(heard):
    heard.thoughts = ["timeout"]
    await heard.attempt(_FakeRedis(), "attempt-3", "m1", remains=False)
    assert heard.traces == [("m1", "is the camera up?", "stance_timeout")]


@pytest.mark.parametrize("failure, traces", [
    ("stance_react_failed: gpu_pool_unavailable:shed:cabinet_hot", []),    # durable-runs runs this attempt again
    ("stance_react_failed: no thought", ["defer"])])
@pytest.mark.asyncio
async def test_a_card_the_last_attempts_stance_did_not_get_is_not_recorded_as_a_deferral(heard, failure, traces):
    heard.thoughts = [failure]
    await heard.attempt(_FakeRedis(), "attempt-3", "m1", remains=False)
    assert [t[2] for t in heard.traces] == traces


@pytest.mark.asyncio
async def test_a_kept_fact_survives_a_hub_restart():
    redis = _FakeRedis()
    await idem.keep_chat_turn_fact(_FakeBus(redis=redis), fact="f", chat_correlation_id="m1", value={"a": 1})
    assert await idem.chat_turn_fact(_FakeBus(redis=redis), fact="f", chat_correlation_id="m1") == {"a": 1}
    assert await idem.chat_turn_fact(_FakeBus(redis=redis), fact="f", chat_correlation_id="m2") is None


def test_the_harness_request_can_carry_what_she_typed():
    assert "heard_message" in HarnessRunRequestV1.model_fields
