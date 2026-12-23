"""Durable chat turns Patch 1 tests: Hub persist_as="chat", idempotent writes, and submit retries.

Design: docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md.
"""

from __future__ import annotations

import asyncio
import logging
from uuid import uuid4
import sys
from pathlib import Path
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
if str(HUB_ROOT) not in sys.path:
    sys.path.insert(0, str(HUB_ROOT))

from orion.core.bus.bus_schemas import AttachmentRefV1, BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.grammar.promise_view import PromiseView
from orion.gpu_pool.client import durable_run_holder
from orion.hub import turn_orchestrator
from orion.hub.durable_chat_submit import (
    build_durable_chat_run_request,
    chat_turn_preferred_lane,
    submit_durable_chat_turn,
)
from orion.schemas.chat_turn_run import (
    CHAT_ORION_TURN_TAG,
    CHAT_ORION_TURN_WORKFLOW,
    ChatOrionTurnBriefV1,
    chat_turn_run_id,
)
from orion.schemas.cortex.contracts import CortexClientResult
from orion.schemas.durable_run import CuriosityTurnRequestV1
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.harness_finalize import FinalizeReflectionV1, HarnessRunV1, PromiseV1

SENT_AT = datetime(2026, 12, 22, 11, 0, tzinfo=timezone.utc)


class _FakeRedis:
    """Minimal async Redis SET NX EX + DELETE double shared across simulated Hub restarts."""

    def __init__(self) -> None:
        self.keys: dict[str, str] = {}

    async def set(self, key: str, value: str, *, nx: bool = False, ex: int | None = None):
        if nx and key in self.keys:
            return None
        self.keys[key] = value
        return True

    async def get(self, key: str):
        return self.keys.get(key)

    async def delete(self, key: str) -> int:
        return 1 if self.keys.pop(key, None) is not None else 0


class _FakeBus:
    def __init__(self, redis: _FakeRedis | None = None) -> None:
        self.redis = redis
        self.codec = OrionCodec()
        self.published: list[tuple[str, Any]] = []

    async def publish(self, channel: str, envelope: Any) -> None:
        self.published.append((channel, envelope))


def _make_run(text: str = "Here is my reply.") -> HarnessRunV1:
    reflection = FinalizeReflectionV1(
        correlation_id="attempt-1",
        thought_event_id="th-1",
        substrate_appraisal_id="sub-1",
        draft_hash="deadbeef",
        tone="direct",
        strain_refs=[],
        alignment_verdict="aligned",
        strain_unresolved=False,
        imperative="be direct",
        alignment_notes=["checked"],
    )
    return HarnessRunV1(
        run_id="hrun-1",
        correlation_id="attempt-1",
        session_id="sess-1",
        mode="orion",
        step_count=1,
        grounding_status="grounded",
        compliance_verdict="completed",
        finalize_ran=True,
        final_text=text,
        reflection=reflection,
    )


def _path_row(path: str) -> dict[str, Any]:
    return {"path": path, "session_id": "sess-1", "fresh": True, "answered_by_another": False}


class _PathPool:
    """chat_turn_path as the Hub code sees it. The SQL itself is tested in test_chat_turn_path_pg.py."""

    def __init__(self, *, begun: Any = 1, row: Any = None, taken: Any = 1, error: Exception | None = None) -> None:
        self.begun, self.row, self.taken, self.error = begun, row, taken, error
        self.asked: list[tuple] = []

    def acquire(self):
        return self

    async def __aenter__(self):
        if self.error is not None:
            raise self.error
        return self

    async def __aexit__(self, *_exc):
        return False

    async def execute(self, _sql, *args):
        self.asked.append(("claim", *args))

    async def fetchrow(self, _sql, *_args):
        return self.row

    async def fetchval(self, sql, *args):
        kind = "take_over" if "taken_live_at" in sql else "begin"
        self.asked.append((kind, *args))
        if kind == "take_over" and isinstance(self.taken, Exception):
            raise self.taken
        return self.taken if kind == "take_over" else self.begun


def _make_curiosity(*, chat_durable_enabled: bool, pool: Any = None) -> Any:
    from scripts.curiosity_investigation import CuriosityInvestigation

    ci = CuriosityInvestigation(
        enabled=False,
        tick_interval_sec=300.0,
        min_cooldown_sec=0.0,
        daily_cap=5,
        timeout_sec=300.0,
        session_id="orion_curiosity",
        pool_provider=lambda: pool,
        source_ref=ServiceRef(name="hub", version="0.4.0", node="athena"),
        chat_durable_enabled=chat_durable_enabled,
    )
    ci._bus = _FakeBus()
    return ci


@pytest.mark.asyncio
async def test_persist_as_chat_is_refused_when_hub_chat_durable_disabled(monkeypatch):
    ci = _make_curiosity(chat_durable_enabled=False)
    gen = AsyncMock(return_value=("should not run", {}))
    monkeypatch.setattr(ci, "_generate", gen)

    req = CuriosityTurnRequestV1(
        run_id=chat_turn_run_id("00000000-0000-4000-8000-000000000001"),
        correlation_id="attempt-1",
        prompt="Hello Orion",
        timeout_sec=300.0,
        session_id="sess-1",
        source_tag=CHAT_ORION_TURN_TAG,
        require_lookup=False,
        persist_as="chat",
        chat_correlation_id="00000000-0000-4000-8000-000000000001",
        chat_sent_at=SENT_AT,
    )
    result = await ci._turn_result_for(req, hold_lock=False)
    assert result.ok is False
    assert result.error == "chat_durable_disabled"
    gen.assert_not_awaited()


@pytest.mark.asyncio
async def test_persist_as_absent_keeps_no_write_on_unified_turn(monkeypatch):
    ci = _make_curiosity(chat_durable_enabled=True)
    captured: dict[str, Any] = {}

    async def _fake_execute(**kwargs):
        captured.update(kwargs)
        return [{"type": "final", "llm_response": "Curiosity notes.", "harness_step_count": 4}]

    monkeypatch.setattr(turn_orchestrator, "execute_unified_turn", _fake_execute)
    text, _debug = await ci._generate(
        "Investigate something.",
        "corr-curiosity-1",
        source="curiosity",
        require_lookup=True,
    )
    assert text == "Curiosity notes."
    assert captured["payload"]["no_write"] is True
    assert captured["utterance_origin"] == "orion"
    assert "persist_correlation_id" not in captured


def _hold(chat_corr: str, *, holder: str | None = None) -> GpuLeaseRefV1:
    return GpuLeaseRefV1(lease_id="hold-1", generation=1, role="chat",
                         holder=holder or durable_run_holder(chat_turn_run_id(chat_corr)))


@pytest.mark.asyncio
@pytest.mark.parametrize("hold", ["none", "another_run", "ended"])
async def test_a_chat_turn_without_its_own_live_gpu_hold_never_runs(monkeypatch, hold):
    """The request's own fields can be forged; the GPU pool's answer is not the sender's to give."""
    ci, chat_corr = _make_curiosity(chat_durable_enabled=True), str(uuid4())
    gen = AsyncMock(return_value=("should not run", {}))
    monkeypatch.setattr(ci, "_generate", gen)
    monkeypatch.setattr("orion.gpu_pool.client.lease_status",
                        AsyncMock(return_value=SimpleNamespace(status="released", reason=None, grant=None)))
    ref = {"none": None, "ended": _hold(chat_corr),
           "another_run": _hold(chat_corr, holder="durable-runs:session-roundup-1")}[hold]
    req = CuriosityTurnRequestV1(
        run_id=chat_turn_run_id(chat_corr), correlation_id="attempt-1", prompt="Hello", timeout_sec=300.0,
        session_id="sess-1", source_tag=CHAT_ORION_TURN_TAG, persist_as="chat", chat_correlation_id=chat_corr, chat_sent_at=SENT_AT,
        gpu_lease=ref)
    if hold == "none":
        res = await ci._turn_result_for(req, hold_lock=False)
        assert (res.ok, res.error) == (False, "chat_durable_no_gpu_hold")
    else:
        with pytest.raises(ValueError, match="gpu lease rejected"):
            await ci._turn_result_for(req, hold_lock=False)
    gen.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", ["is the camera up?", None])
async def test_a_retry_never_reads_orions_cut_text_as_junipers_words(monkeypatch, stored):
    """The retry prompt carries Orion's own cut text. Only Juniper's message is observed and appraised."""
    class _Stop(Exception):
        pass

    seen: dict[str, Any] = {}

    async def _appraise(**kw):
        seen["appraised"] = kw["user_message"]
        raise _Stop

    monkeypatch.setattr(turn_orchestrator, "_run_pre_turn_appraisal", _appraise)
    sent = "Your earlier attempt was cut short. I am so sorry, I failed.\n--- The turn ---\nis the camera up?"
    with pytest.raises(_Stop):
        await turn_orchestrator.execute_unified_turn(
            bus=_FakeBus(), correlation_id="attempt-2", session_id="sess-1", user_message=sent,
            payload={"mode": "orion"}, stored_user_message=stored,
            emit_observation_fn=lambda *, surface_text, source_id: seen.update(observed=surface_text))
    assert seen == {"observed": stored or sent, "appraised": stored or sent}


@pytest.mark.asyncio
async def test_a_retrys_stance_judges_junipers_message_and_sees_it_once(monkeypatch):
    class _Stop(Exception):
        pass

    seen: dict[str, Any] = {}

    def _stance_request(**kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(turn_orchestrator, "_run_pre_turn_appraisal", AsyncMock(return_value=(None, {})))
    monkeypatch.setattr(turn_orchestrator, "StanceReactRequestV1", _stance_request)
    with pytest.raises(_Stop):
        await turn_orchestrator.execute_unified_turn(
            bus=_FakeBus(), correlation_id="attempt-2", session_id="sess-1",
            user_message="Your earlier attempt was cut short. I am so sorry, I failed.\nis the camera up?",
            payload={"mode": "orion"}, stored_user_message="is the camera up?",
            continuity_messages=[{"role": "assistant", "content": "Morning."},
                                 {"role": "user", "content": "is the camera up?"}],
            emit_observation_fn=lambda **_kw: None)
    assert seen["user_message"] == seen["stance_inputs"]["user_message"] == "is the camera up?"
    recent = str(seen["stance_inputs"]["recent_conversation"])
    assert "Morning." in recent and "is the camera up?" not in recent


@pytest.mark.asyncio
@pytest.mark.parametrize("pool, reason", [
    (None, "chat_message_path_unreadable"),
    (_PathPool(error=ConnectionError("db down")), "chat_message_path_unreadable"),
    (_PathPool(begun=None), "chat_message_unknown"),
    (_PathPool(begun=None, row=_path_row("live")), "chat_message_given_to_live"),
])
async def test_a_durable_turn_that_does_not_hold_its_message_never_runs(monkeypatch, pool, reason):
    """Issue #5683. Not even when Hub still has a good result for it in memory."""
    ci, chat_corr = _make_curiosity(chat_durable_enabled=True, pool=_PathPool()), str(uuid4())
    gen = AsyncMock(return_value=("a reply", {}))
    monkeypatch.setattr(ci, "_generate", gen)
    monkeypatch.setattr(ci, "_build_chat_continuity_messages", AsyncMock(return_value=[]))
    monkeypatch.setattr("scripts.curiosity_investigation.validate_hold_ref", AsyncMock())
    req = CuriosityTurnRequestV1(
        run_id=chat_turn_run_id(chat_corr), correlation_id="attempt-1", prompt="Hello", timeout_sec=300.0,
        session_id="sess-1", source_tag=CHAT_ORION_TURN_TAG, persist_as="chat", chat_correlation_id=chat_corr, chat_sent_at=SENT_AT,
        gpu_lease=_hold(chat_corr))
    assert (await ci._turn_result_for(req, hold_lock=False)).ok is True
    ci._pool_provider = lambda: pool
    res = await ci._turn_result_for(req, hold_lock=False)
    assert (res.ok, res.error, res.text) == (False, reason, "")
    assert gen.await_count == 1


@pytest.mark.asyncio
async def test_a_forged_turn_never_marks_a_message_as_begun(monkeypatch):
    """Marked as begun, live chat could no longer answer it."""
    pool = _PathPool()
    ci, chat_corr = _make_curiosity(chat_durable_enabled=True, pool=pool), str(uuid4())
    monkeypatch.setattr("orion.gpu_pool.client.lease_status",
                        AsyncMock(return_value=SimpleNamespace(status="released", reason=None, grant=None)))
    req = CuriosityTurnRequestV1(
        run_id=chat_turn_run_id(chat_corr), correlation_id="attempt-1", prompt="Hello", timeout_sec=300.0,
        session_id="sess-1", source_tag=CHAT_ORION_TURN_TAG, persist_as="chat", chat_correlation_id=chat_corr, chat_sent_at=SENT_AT,
        gpu_lease=_hold(chat_corr))
    with pytest.raises(ValueError, match="gpu lease rejected"):
        await ci._turn_result_for(req, hold_lock=False)
    assert pool.asked == []


@pytest.mark.asyncio
async def test_persist_as_chat_wires_chat_metadata_continuity_and_persist_id(monkeypatch):
    pool = _PathPool()
    ci = _make_curiosity(chat_durable_enabled=True, pool=pool)
    captured: dict[str, Any] = {}

    async def _fake_execute(**kwargs):
        captured.update(kwargs)
        return [{"type": "final", "llm_response": "Real chat reply.", "harness_step_count": 1}]

    monkeypatch.setattr(turn_orchestrator, "execute_unified_turn", _fake_execute)
    monkeypatch.setattr(
        ci,
        "_build_chat_continuity_messages",
        AsyncMock(return_value=[{"role": "user", "content": "earlier"}]),
    )
    att = AttachmentRefV1(
        sha256="c" * 64,
        mime="image/png",
        bytes=512,
        source_url="http://100.92.216.81:8080/api/chat/attachments/att-7",
        filename="img.png",
    )
    req = CuriosityTurnRequestV1(
        run_id=chat_turn_run_id("00000000-0000-4000-8000-000000000002"),
        correlation_id="attempt-2-corr",
        prompt="[Cut short carry]\nOriginal question",
        timeout_sec=300.0,
        session_id="sess-juniper",
        source_tag=CHAT_ORION_TURN_TAG,
        require_lookup=False,
        persist_as="chat",
        chat_correlation_id="00000000-0000-4000-8000-000000000002",
        chat_mode="agent",
        chat_client_meta={"in_reply_to": "m-1"},
        chat_attachments=[att],
        chat_user_id="juniper",
        chat_surface_context={"surface": "hub_chat"},
        chat_utterance_origin="juniper",
        chat_turn_origin="typed",
        chat_history_source="hub_orion",
        chat_caller_outside_docker=True,
        chat_user_message="Original question",
        chat_retry_remains=True,
        chat_sent_at=SENT_AT,
        attempt=2,
        gpu_lease=_hold("00000000-0000-4000-8000-000000000002"),
    )
    monkeypatch.setattr("scripts.curiosity_investigation.validate_hold_ref", AsyncMock())
    res = await ci._turn_result_for(req, hold_lock=False)
    assert res.ok is True
    assert res.text == "Real chat reply."
    assert "no_write" not in captured["payload"]
    assert captured["payload"]["mode"] == "agent"
    assert captured["payload"]["user_id"] == "juniper"
    assert captured["payload"]["surface_context"] == {"surface": "hub_chat"}
    assert captured["payload"]["attachments"][0]["sha256"] == "c" * 64
    assert captured["payload"]["gpu_lease"]["holder"] == "durable-runs:chat-00000000-0000-4000-8000-000000000002"
    assert captured["payload"]["resume_key"] == f"{chat_turn_run_id('00000000-0000-4000-8000-000000000002')}:chat"
    assert captured["correlation_id"] == "attempt-2-corr"
    # Bound as live chat is, so the reading and introspect tools work.
    assert captured["reading_context"] == "unified_chat"
    assert captured["persist_correlation_id"] == "00000000-0000-4000-8000-000000000002"
    assert captured["stored_user_message"] == "Original question"
    assert captured["chat_retry_remains"] is True
    assert captured["persist_attempt"] == 2
    # Attempt 2 still saves her message at the time she sent it (issue #5805).
    assert captured["user_sent_at"] == SENT_AT.isoformat()
    assert pool.asked[0][:3] == ("begin", "00000000-0000-4000-8000-000000000002", "sess-juniper")
    assert captured["utterance_origin"] == "juniper"
    assert captured["client_meta"] == {"in_reply_to": "m-1"}
    assert captured["turn_origin"] == "typed"
    assert captured["caller_outside_docker"] is True
    assert captured["continuity_messages"] == [{"role": "user", "content": "earlier"}]


@pytest.mark.asyncio
async def test_idempotent_writes_across_retries_and_simulated_hub_restart(monkeypatch, caplog):
    """Patch 1 exit gate: replaying persistence for the same chat_correlation_id (even after a
    simulated Hub restart with a fresh bus sharing Redis) writes one chat_history_log id, one
    chat_turn envelope, one reply say act, and one promise act publish."""
    import scripts.chat_history as chat_history_mod

    redis = _FakeRedis()
    chat_corr = "8f138a84-9520-4abc-8def-0123456789ab"
    run = _make_run("I will check the logs tonight.")

    history_calls: list[list[Any]] = []
    turn_calls: list[Any] = []
    grammar_events: list[Any] = []
    promise_calls: list[str] = []

    async def _rec_history(bus, envs, **_kw):
        history_calls.append(list(envs))

    async def _rec_turn(bus, env, **_kw):
        turn_calls.append(env)

    async def _rec_grammar(bus, event, *, source_name="orion-hub"):
        grammar_events.append(event)

    async def _rec_promises(bus, *, correlation_id, **kwargs):
        promise_calls.append(correlation_id)
        return {"opened": 1, "kept": 0}

    monkeypatch.setattr(chat_history_mod, "publish_chat_history", _rec_history)
    monkeypatch.setattr(chat_history_mod, "publish_chat_turn", _rec_turn)
    monkeypatch.setattr("orion.grammar.publish.publish_grammar_event", _rec_grammar)
    monkeypatch.setattr("orion.hub.promise_ledger.publish_promise_acts", _rec_promises)

    # Attempt 1 on Hub process #1
    bus1 = _FakeBus(redis=redis)
    with caplog.at_level(logging.INFO):
        await turn_orchestrator._publish_unified_turn_chat_history(
            bus=bus1,
            correlation_id="attempt-1-corr",
            persist_correlation_id=chat_corr,
            stored_user_message="Can you check the logs?",
            session_id="sess-1",
            user_message="[Cut short carry]\nCan you check the logs?",
            response_text=run.final_text,
            payload={"mode": "orion", "user_id": "juniper"},
            run=run,
            source_label="hub_orion",
            promise_view=PromiseView(),
        )
        if turn_orchestrator._PROMISE_ACT_TASKS:
            await asyncio.gather(*list(turn_orchestrator._PROMISE_ACT_TASKS))

        # Attempt 2 on a brand-new Hub process (fresh bus instance, same Redis)
        bus2 = _FakeBus(redis=redis)
        await turn_orchestrator._publish_unified_turn_chat_history(
            bus=bus2,
            correlation_id="attempt-2-corr",
            persist_correlation_id=chat_corr,
            stored_user_message="Can you check the logs?",
            session_id="sess-1",
            user_message="[Cut short carry]\nCan you check the logs?",
            response_text=run.final_text,
            payload={"mode": "orion", "user_id": "juniper"},
            run=run,
            source_label="hub_orion",
            promise_view=PromiseView(),
        )
        if turn_orchestrator._PROMISE_ACT_TASKS:
            await asyncio.gather(*list(turn_orchestrator._PROMISE_ACT_TASKS))

    # chat_history_log envelopes always key on chat_corr (sql-writer upserts one row) and store
    # Juniper's original message, not the retry preamble.
    # The second attempt finds the reply already saved and does not write it again.
    assert len(history_calls) == 1
    for pair in history_calls:
        user_env, asst_env = pair
        assert str(user_env.correlation_id) == chat_corr
        assert str(asst_env.correlation_id) == chat_corr
        assert user_env.payload.message_id == f"{chat_corr}:user"
        assert asst_env.payload.message_id == f"{chat_corr}:assistant"
        assert user_env.payload.content == "Can you check the logs?"

    # One chat_turn envelope, one reply say act, one promise-acts publish.
    assert len(turn_calls) == 1
    assert str(turn_calls[0].correlation_id) == chat_corr
    assert turn_calls[0].payload.id == chat_corr
    assert turn_calls[0].payload.prompt == "Can you check the logs?"
    assert len(grammar_events) == 1
    assert grammar_events[0].correlation_id == chat_corr
    assert promise_calls == [chat_corr]
    assert any(
        f"promise_ledger corr={chat_corr} outcome=skipped reason=reply_already_saved" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_text", "status", "retry_remains", "saved"),
    [
        ("[Cut short - not a finished answer.] Found so far: ...", "fcc_timeout", True, ["final"]),
        # Last attempt: the honest cut-short text is all there is, so it is saved.
        ("[Cut short - not a finished answer.] Found so far: ...", "fcc_timeout", False, ["first"]),
        # A finished reply is saved whether or not a retry was possible.
        ("All done.", "grounded", True, ["first"]),
        # Text _generate rejects is never a reply, even with no retry left.
        ("Error: RPC timeout waiting for the gateway", "grounded", False, ["final"]),
    ],
)
async def test_only_a_reply_that_stands_is_saved(monkeypatch, first_text, status, retry_remains, saved):
    """Attempt 1 and attempt 2 say different things: every store must hold the same, right one."""
    import scripts.chat_history as chat_history_mod

    chat_corr = "1f138a84-9520-4abc-8def-0123456789ab"
    final_text = "Finished: the camera lost its DHCP lease."
    history: list[str] = []
    turns: list[str] = []
    says: list[Any] = []
    promises: list[str] = []

    async def _rec_history(bus, envs, **_kw):
        history.append(envs[-1].payload.content)

    async def _rec_turn(bus, env, **_kw):
        turns.append(env.payload.response)

    async def _rec_grammar(bus, event, *, source_name="orion-hub"):
        says.append(event)

    async def _rec_promises(bus, *, correlation_id, **kwargs):
        promises.append(correlation_id)
        return {"opened": 0, "kept": 0}

    monkeypatch.setattr(chat_history_mod, "publish_chat_history", _rec_history)
    monkeypatch.setattr(chat_history_mod, "publish_chat_turn", _rec_turn)
    monkeypatch.setattr("orion.grammar.publish.publish_grammar_event", _rec_grammar)
    monkeypatch.setattr("orion.hub.promise_ledger.publish_promise_acts", _rec_promises)

    redis = _FakeRedis()

    async def _attempt(n: int, text: str, grounding: str, remains: bool) -> None:
        run = _make_run(text).model_copy(update={"grounding_status": grounding})
        await turn_orchestrator._publish_unified_turn_chat_history(
            bus=_FakeBus(redis=redis), correlation_id=f"attempt-{n}", persist_correlation_id=chat_corr,
            session_id="sess-1", user_message="What happened?", response_text=text,
            payload={"mode": "orion"}, run=run, promise_view=PromiseView(), chat_retry_remains=remains,
        )
        if turn_orchestrator._PROMISE_ACT_TASKS:
            await asyncio.gather(*list(turn_orchestrator._PROMISE_ACT_TASKS))

    await _attempt(1, first_text, status, retry_remains)
    if saved == ["final"]:
        assert (history, turns, says, promises, redis.keys) == ([], [], [], [], {})
    await _attempt(2, final_text, "grounded", False)

    expected = [first_text if s == "first" else final_text for s in saved]
    assert history == expected
    assert turns == expected
    assert len(says) == 1
    assert promises == [chat_corr]


@pytest.mark.asyncio
async def test_continuity_leaves_out_this_turns_own_row(monkeypatch):
    import scripts.chat_history_rehydrate as rehydrate_mod

    seen: dict[str, Any] = {}

    def _fetch(session_id, **kwargs):
        seen.update(kwargs)
        return [{"prompt": "is the camera up?", "response": "Yes, since noon.", "created_at": None}]

    monkeypatch.setattr(rehydrate_mod, "fetch_recent_rows", _fetch)
    ci = _make_curiosity(chat_durable_enabled=True)
    messages = await ci._build_chat_continuity_messages(
        session_id="sess-1", user_message="hi", correlation_id="00000000-0000-4000-8000-000000000009"
    )
    # The builder swallows its own failures, so prove the earlier turn really came through.
    assert "Yes, since noon." in [m["content"] for m in messages or []]
    assert seen["exclude_correlation_id"] == "00000000-0000-4000-8000-000000000009"


@pytest.mark.asyncio
async def test_tts_idempotency_across_same_process_and_hub_restart():
    from scripts import websocket_handler as ws

    redis = _FakeRedis()
    bus1 = _FakeBus(redis=redis)
    bus2 = _FakeBus(redis=redis)
    client = MagicMock()
    client.speak = AsyncMock(
        return_value=SimpleNamespace(
            audio_b64="AAAA",
            content_type="audio/wav",
            duration_sec=0.5,
            metadata={},
        )
    )
    q = asyncio.Queue()

    first = ws.dispatch_tts_reply(
        text="Hello Juniper.",
        disable_tts=False,
        tts_client=client,
        tts_q=q,
        correlation_id="chat-tts-1",
        session_id="sess-1",
        lane="orion",
        bus=bus1,
    )
    assert first is True
    # Second dispatch in the same process is skipped immediately.
    second = ws.dispatch_tts_reply(
        text="Hello Juniper.",
        disable_tts=False,
        tts_client=client,
        tts_q=q,
        correlation_id="chat-tts-1",
        session_id="sess-1",
        lane="orion",
        bus=bus1,
    )
    assert second is False
    if ws._TTS_DISPATCH_INFLIGHT:
        await asyncio.gather(*list(ws._TTS_DISPATCH_INFLIGHT))
    assert client.speak.await_count == 1

    # Simulated Hub restart (new bus2 sharing Redis): Redis guard blocks duplicate synthesis.
    third = ws.dispatch_tts_reply(
        text="Hello Juniper.",
        disable_tts=False,
        tts_client=client,
        tts_q=q,
        correlation_id="chat-tts-1",
        session_id="sess-1",
        lane="orion",
        bus=bus2,
    )
    assert third is True
    if ws._TTS_DISPATCH_INFLIGHT:
        await asyncio.gather(*list(ws._TTS_DISPATCH_INFLIGHT))
    assert client.speak.await_count == 1


@pytest.mark.asyncio
async def test_tts_claim_released_when_first_chunk_fails_so_retry_can_speak():
    from scripts import websocket_handler as ws

    redis = _FakeRedis()
    bus = _FakeBus(redis=redis)
    q = asyncio.Queue()

    failing_client = MagicMock()
    failing_client.speak = AsyncMock(side_effect=RuntimeError("tts down"))
    assert ws.dispatch_tts_reply(
        text="Try again.",
        disable_tts=False,
        tts_client=failing_client,
        tts_q=q,
        correlation_id="chat-tts-fail",
        session_id="sess-1",
        lane="orion",
        bus=bus,
    )
    if ws._TTS_DISPATCH_INFLIGHT:
        await asyncio.gather(*list(ws._TTS_DISPATCH_INFLIGHT))

    ok_client = MagicMock()
    ok_client.speak = AsyncMock(
        return_value=SimpleNamespace(
            audio_b64="BBBB",
            content_type="audio/wav",
            duration_sec=0.5,
            metadata={},
        )
    )
    assert ws.dispatch_tts_reply(
        text="Try again.",
        disable_tts=False,
        tts_client=ok_client,
        tts_q=q,
        correlation_id="chat-tts-fail",
        session_id="sess-1",
        lane="orion",
        bus=bus,
    )
    if ws._TTS_DISPATCH_INFLIGHT:
        await asyncio.gather(*list(ws._TTS_DISPATCH_INFLIGHT))
    assert ok_client.speak.await_count == 1


def test_preferred_lane_and_submit_request_builder():
    assert chat_turn_preferred_lane(mode="orion", fcc_model_label=None) == "chat"
    assert chat_turn_preferred_lane(mode="agent", fcc_model_label=None) == "agent"
    assert chat_turn_preferred_lane(mode="orion", fcc_model_label="llamacpp/deep.thinker.v1") == "deep.thinker.v1"

    brief = ChatOrionTurnBriefV1(
        chat=CHAT_ORION_TURN_WORKFLOW,
        chat_correlation_id="00000000-0000-4000-8000-000000000099",
        session_id="sess-1",
        message="hello",
        sent_at=SENT_AT,
        mode="orion",
        timeout_sec=900.0,
    )
    deadline = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
    req = build_durable_chat_run_request(brief, deadline_at=deadline)
    assert req.admission.deadline_at == deadline
    assert req.run_id == "chat-00000000-0000-4000-8000-000000000099"
    assert req.workflow == CHAT_ORION_TURN_WORKFLOW
    assert req.admission is not None
    assert req.admission.resource == "llm.route.chat"
    assert req.admission.priority == "interactive"


@pytest.mark.asyncio
async def test_submit_durable_chat_turn_retries_on_cortex_orch_restart_with_identical_payload():
    codec = OrionCodec()
    chat_corr = "7dcc3944-29bb-5d8f-915f-90f4e6968d47"
    brief = ChatOrionTurnBriefV1(
        chat=CHAT_ORION_TURN_WORKFLOW,
        chat_correlation_id=chat_corr,
        session_id="sess-1",
        message="Are you still there?",
        sent_at=SENT_AT,
        timeout_sec=900.0,
    )
    sent_payloads: list[dict[str, Any]] = []
    calls = 0

    class _RetryingBus:
        def __init__(self) -> None:
            self.codec = codec

        async def rpc_request(self, channel, envelope, *, reply_channel, timeout_sec):
            nonlocal calls
            calls += 1
            sent_payloads.append(envelope.payload["context"]["metadata"]["durable_run"])
            if calls == 1:
                raise TimeoutError("cortex-orch restarting")
            res = CortexClientResult(
                ok=True,
                mode="brain",
                verb=f"durable:{CHAT_ORION_TURN_WORKFLOW}",
                status="accepted",
                correlation_id=chat_corr,
                metadata={
                    "durable_run": {
                        "run_id": chat_turn_run_id(chat_corr),
                        "status": "waiting_resource",
                        "workflow": CHAT_ORION_TURN_WORKFLOW,
                    }
                },
            )
            return {
                "data": codec.encode(
                    BaseEnvelope(
                        kind="cortex.orch.result",
                        source=ServiceRef(name="orion-cortex-orch"),
                        correlation_id=envelope.correlation_id,
                        payload=res.model_dump(mode="json"),
                    )
                )
            }

    outcome = await submit_durable_chat_turn(
        _RetryingBus(),
        _PathPool(row=_path_row("durable")),
        brief,
        source=ServiceRef(name="hub", version="0.4.0", node="athena"),
        deadline_at=datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc),
        max_attempts=3,
        retry_delay_sec=0.0,
    )
    assert outcome["accepted"] is True
    assert outcome["live_may_answer"] is False
    assert outcome["attempts"] == 2
    assert outcome["run_id"] == chat_turn_run_id(chat_corr)
    assert outcome["metadata"]["durable_run"]["status"] == "waiting_resource"
    assert len(sent_payloads) == 2
    assert sent_payloads[0] == sent_payloads[1]


class _FlakyBus(_FakeBus):
    """The real publishers run over this bus; it fails until told not to."""

    def __init__(self, *, redis: Any, error: BaseException | None, fail_at: int | None = None) -> None:
        super().__init__(redis=redis)
        self.enabled = True
        self.error = error
        self.fail_at = fail_at    # only this publish fails (0-based); None: every one
        self.calls = 0
        self.sent: list[Any] = []

    async def publish(self, channel: str, envelope: Any) -> None:
        n, self.calls = self.calls, self.calls + 1
        if self.error is not None and self.fail_at in (None, n):
            raise self.error
        self.sent.append(envelope)


async def _persist(bus: Any, chat_corr: str) -> None:
    run = _make_run("The logs are clean.")
    await turn_orchestrator._publish_unified_turn_chat_history(
        bus=bus, correlation_id="attempt", persist_correlation_id=chat_corr, stored_user_message="Check?",
        session_id="sess-1", user_message="Check?", response_text=run.final_text,
        payload={"mode": "orion", "user_id": "juniper"}, run=run, source_label="hub_orion", promise_view=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ConnectionError("redis gone"), asyncio.CancelledError()])
@pytest.mark.parametrize("fail_at", [None, 0, 1, 2])    # all, the user line, the reply, the turn envelope
async def test_a_failed_or_cancelled_save_fails_the_attempt_and_the_retry_saves(monkeypatch, error, fail_at):
    """Through the REAL publishers: they used to swallow the error, so the run completed with nothing saved
    and the claim stayed held against the retry."""
    import scripts.chat_history as chat_history_mod

    monkeypatch.setattr(chat_history_mod.settings, "PUBLISH_CHAT_HISTORY_LOG", True)
    redis, chat_corr = _FakeRedis(), str(uuid4())
    with pytest.raises(type(error)):
        await _persist(_FlakyBus(redis=redis, error=error, fail_at=fail_at), chat_corr)
    retry = _FlakyBus(redis=redis, error=None)
    await _persist(retry, chat_corr)
    kinds = [getattr(e, "kind", None) for e in retry.sent]
    assert kinds.count("chat.history.message.v1") == 2 and kinds.count("chat.history") == 1
    turn = next(e for e in retry.sent if e.kind == "chat.history")
    assert "continued_from_cut_short" in str(turn.payload)    # the saved row says it follows an unseen attempt
    again = _FlakyBus(redis=redis, error=None)
    await _persist(again, chat_corr)
    assert again.sent == []


@pytest.mark.asyncio
async def test_a_disconnected_bus_never_makes_a_claim_raise():
    """``OrionBusAsync.redis`` raises when not connected; live chat claims go through here too."""
    from orion.hub import chat_turn_idempotency as idem

    class _Down:
        @property
        def redis(self):
            raise RuntimeError("not connected")

    bus, kw = _Down(), {"effect": idem.EFFECT_TTS, "chat_correlation_id": str(uuid4())}
    assert await idem.chat_turn_effect_done(bus, **kw) is False
    assert await idem.claim_chat_turn_effect(bus, **kw) is True
    assert await idem.claim_chat_turn_effect(bus, **kw) is False
    await idem.release_chat_turn_effect(bus, **kw)
    assert await idem.claim_chat_turn_effect(bus, **kw) is True


@pytest.mark.asyncio
async def test_a_resent_turn_never_opens_promises_from_a_reply_nobody_saw(monkeypatch):
    """Hub saved reply 1 and died. Reply 2 is not saved, so its promises were never made to Juniper."""
    from orion.hub import chat_turn_idempotency as idem

    monkeypatch.setattr("orion.grammar.publish.publish_grammar_event", AsyncMock())
    promises = AsyncMock(return_value={"published": 1, "failed": 0})
    monkeypatch.setattr("orion.hub.promise_ledger.publish_promise_acts", promises)
    chat_corr, run = str(uuid4()), _make_run("Reply 2: I will also check the camera.")
    run = run.model_copy(update={"reflection": SimpleNamespace(imperative="", alignment_notes=[])})
    for saved_before in (False, True):
        bus = _FlakyBus(redis=_FakeRedis(), error=None)
        if saved_before:
            await idem.claim_chat_turn_effect(bus, effect=idem.EFFECT_CHAT_TURN, chat_correlation_id=chat_corr)
        promises.reset_mock()
        await turn_orchestrator._publish_unified_turn_chat_history(
            bus=bus, correlation_id="attempt", persist_correlation_id=chat_corr, session_id="sess-1",
            user_message="Check?", response_text=run.final_text, payload={"mode": "orion"}, run=run,
            source_label="hub_orion", promise_view=SimpleNamespace(offers=[], open_promises=[]))
        await asyncio.gather(*list(turn_orchestrator._PROMISE_ACT_TASKS))
        assert promises.await_count == (0 if saved_before else 1)


_ACT_KW = dict(session_id="sess-1", source_label="hub_orion", client_meta=None)


@pytest.mark.asyncio
async def test_a_partly_failed_promise_batch_is_not_marked_done_and_reopens_under_the_same_ids(monkeypatch):
    """First pass: one act out, one failed. A second pass sends both again; the ledger keeps the first open."""
    from orion.grammar.promise_acts import promise_act_id, promise_ref

    chat_corr, redis, sent = str(uuid4()), _FakeRedis(), []

    async def _publish(_bus, event, **_kw):
        sent.append(event.act.act_id)
        if len(sent) == 2:
            raise ConnectionError("bus blip")

    monkeypatch.setattr("orion.grammar.publish.publish_grammar_event", _publish)
    reflection = _make_run().reflection.model_copy(
        update={"promises_made": [
            PromiseV1(quote=q, offer=False, doer="orion", force="commits", act=q, done_when="it is in a later reply")
            for q in ("I will check the camera logs tonight.", "I will send you the closet readings tomorrow.")]})

    async def _run():
        return await turn_orchestrator._publish_promise_acts(
            _FakeBus(redis=redis), correlation_id=chat_corr, durable=True, reflection=reflection,
            promise_view=SimpleNamespace(offers=[], open_promises=[]), **_ACT_KW)

    first = await _run()
    assert (first["published"], first["failed"]) == (1, 1) and redis.keys == {}
    second = await _run()
    assert (second["published"], second["failed"]) == (2, 0) and redis.keys
    assert sent[:2] == sent[2:] == [promise_act_id(promise_ref(chat_corr, i)) for i in (0, 1)]
    assert await _run() is None


@pytest.mark.asyncio
async def test_a_later_attempt_opens_its_own_promises_and_a_resend_of_the_same_one_does_not(monkeypatch):
    """The saved reply can be a later attempt's. Its promises must open although an earlier attempt's did."""
    publish = AsyncMock(return_value={"published": 1, "failed": 0})
    monkeypatch.setattr("orion.hub.promise_ledger.publish_promise_acts", publish)
    bus, chat_corr = _FakeBus(redis=_FakeRedis()), str(uuid4())
    for attempt in ("t1", "t2", "t2"):
        await turn_orchestrator._publish_promise_acts(
            bus, correlation_id=chat_corr, turn_id=attempt, durable=True, reflection=object(),
            promise_view=SimpleNamespace(offers=[], open_promises=[]), **_ACT_KW)
    assert [c.kwargs["turn_id"] for c in publish.await_args_list] == ["t1", "t2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("effect", ["say", "promise"])
async def test_an_act_is_marked_done_only_after_it_is_published(monkeypatch, effect):
    """Hub killed mid-publish (nothing runs to give a claim back): the re-sent turn must still open the act.
    The act ledger keeps the first open of an act id, so a second open is harmless; a lost one is not."""
    calls: list[str] = []
    redis, chat_corr = _FakeRedis(), str(uuid4())

    async def _publish(*_a, **_kw):
        calls.append(effect)
        assert redis.keys == {}    # a kill here leaves no claim behind
        if len(calls) == 1:
            raise asyncio.CancelledError()
        return {"published": 1, "failed": 0}

    if effect == "say":
        monkeypatch.setattr("orion.grammar.publish.publish_grammar_event", _publish)
        run = lambda: turn_orchestrator._publish_reply_say_act(    # noqa: E731
            _FakeBus(redis=redis), correlation_id=chat_corr, durable=True, **_ACT_KW)
    else:
        monkeypatch.setattr("orion.hub.promise_ledger.publish_promise_acts", _publish)
        run = lambda: turn_orchestrator._publish_promise_acts(    # noqa: E731
            _FakeBus(redis=redis), correlation_id=chat_corr, durable=True, reflection=object(),
            promise_view=SimpleNamespace(offers=[], open_promises=[]), **_ACT_KW)
    with pytest.raises(asyncio.CancelledError):
        await run()
    assert await run()
    assert not await run()    # done: the third delivery opens nothing
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_live_chat_never_touches_the_claims(monkeypatch):
    """Patch 1 adds no Redis call to the chat Juniper uses today."""
    from scripts import websocket_handler as ws

    class _NoRedis:
        def __getattr__(self, name):
            raise AssertionError(f"live chat called redis.{name}")

    monkeypatch.setattr("orion.grammar.publish.publish_grammar_event", AsyncMock())
    monkeypatch.setattr("orion.hub.promise_ledger.publish_promise_acts", AsyncMock(return_value={"published": 1}))
    bus, corr = _FakeBus(redis=_NoRedis()), str(uuid4())
    assert await turn_orchestrator._publish_reply_say_act(bus, correlation_id=corr, **_ACT_KW)
    assert await turn_orchestrator._publish_promise_acts(
        bus, correlation_id=corr, reflection=object(), promise_view=SimpleNamespace(offers=[], open_promises=[]), **_ACT_KW)
    import ast, inspect
    calls = [n for n in ast.walk(ast.parse(inspect.getsource(ws)))
             if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "dispatch_tts_reply"]
    # Only a durable message claims its speech.
    given = [ast.unparse(k.value) for c in calls for k in c.keywords if k.arg == "bus"]
    assert calls and sorted(given) == ["bus", "bus if durable_frames is not None else None"]    # "bus": a resumed durable message


@pytest.mark.asyncio
async def test_claims_on_a_real_redis():
    """``SET NX EX`` and its release on a real server when ORION_TEST_REDIS_URL is set, else on fakeredis."""
    import os

    from orion.hub import chat_turn_idempotency as idem

    url = os.environ.get("ORION_TEST_REDIS_URL")
    if url:
        import redis.asyncio as aioredis
        client = aioredis.from_url(url)
    else:
        client = pytest.importorskip("fakeredis").FakeAsyncRedis()
    kw = {"effect": idem.EFFECT_CHAT_TURN, "chat_correlation_id": str(uuid4())}
    key = idem.idempotency_redis_key(kw["effect"], kw["chat_correlation_id"])
    try:
        assert await idem.claim_chat_turn_effect_redis(_FakeBus(redis=client), **kw) is True
        assert 0 < await client.ttl(key) <= idem.DEFAULT_TTL_SEC
        assert await idem.claim_chat_turn_effect_redis(_FakeBus(redis=client), **kw) is False
        assert await idem.chat_turn_effect_done(_FakeBus(redis=client), **kw) is True    # another Hub process
        await idem.release_chat_turn_effect(_FakeBus(redis=client), **kw)
        assert await client.exists(key) == 0
        assert await idem.claim_chat_turn_effect(_FakeBus(redis=client), **kw) is True
    finally:
        await client.delete(key)
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("case, bus_up, pool, live_may_answer, sends", [
    ("no bus: nothing was sent", False, _PathPool(), True, 0),
    ("the claim failed: nothing was sent", True, _PathPool(error=ConnectionError("db down")), True, 0),
    ("another path holds it", True, _PathPool(row=_path_row("live")), False, 0),
    ("no receipt, live takes it", True, _PathPool(row=_path_row("durable")), True, 2),
    ("no receipt, the turn began", True,
     _PathPool(row=_path_row("durable"), taken=None), False, 2),
    ("no receipt, the database can not say", True,
     _PathPool(row=_path_row("durable"), taken=ConnectionError("db down")), False, 2),
])
async def test_a_failed_submit_says_whether_live_chat_may_answer(case, bus_up, pool, live_may_answer, sends):
    class _Silent:
        codec, sent = OrionCodec(), 0

        async def rpc_request(self, *_a, **_kw):
            self.sent += 1
            raise TimeoutError("no receipt")

    bus = _Silent() if bus_up else None
    brief = ChatOrionTurnBriefV1(chat=CHAT_ORION_TURN_WORKFLOW, chat_correlation_id=str(uuid4()),
                                 session_id="sess-1", message="hello", sent_at=SENT_AT, timeout_sec=900.0)
    out = await submit_durable_chat_turn(
        bus, pool, brief, source=ServiceRef(name="hub", version="0.4.0", node="athena"),
        deadline_at=datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc), max_attempts=2, retry_delay_sec=0.0)
    assert (out["accepted"], out["live_may_answer"]) == (False, live_may_answer), case
    assert (bus.sent if bus else 0) == sends


@pytest.mark.asyncio
@pytest.mark.parametrize("durable", [True, False])
async def test_every_saved_event_names_the_run_that_wrote_it(monkeypatch, durable):
    """orion-sql-writer decides from the run and the attempt, and stores which turn the text came from (issue #5655).
    Live chat sends none of the three."""
    import scripts.chat_history as chat_history_mod

    monkeypatch.setattr(chat_history_mod.settings, "PUBLISH_CHAT_HISTORY_LOG", True)
    bus, chat_corr, run = _FlakyBus(redis=_FakeRedis(), error=None), str(uuid4()), _make_run("The logs are clean.")
    extra = {"persist_correlation_id": chat_corr, "persist_attempt": 3} if durable else {}
    await turn_orchestrator._publish_unified_turn_chat_history(
        bus=bus, correlation_id="attempt-3" if durable else chat_corr, session_id="sess-1", user_message="Check?",
        response_text=run.final_text, payload={"mode": "orion"}, run=run, source_label="test", **extra)
    sent = [e.payload for e in bus.sent if e.kind in ("chat.history.message.v1", "chat.history")]
    want = (chat_turn_run_id(chat_corr), 3, "attempt-3") if durable else (None, None, None)
    assert len(sent) == 3 and {(p.reply_run_id, p.reply_attempt, p.reply_turn_id) for p in sent} == {want}
