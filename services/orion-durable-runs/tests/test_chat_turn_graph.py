"""chat.orion_turn: durable Hub chat turn workflow tests (Patch 1).

Design: docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("langgraph")

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import ValidationError

from app.admitted_graph import AdmissionDeps
from app.admission_runtime import (
    HARNESS_STEP_WORKFLOWS,
    MAX_CONCURRENT_INTERACTIVE_DRIVERS,
    WORK_NODES,
    AdmissionRuntime,
)
from app.harness_smoke_graph import (
    CUT_SHORT_CONTINUE_NOTE,
    CUT_SHORT_ERROR,
    CUT_SHORT_UNSAVED_CODE,
    build_chat_turn_graph,
    chat_turn_finish_detail,
)
from app.harness_step import harness_step_correlation_id
from app.run_acts import run_act_family
from orion.core.bus.bus_schemas import AttachmentRefV1
from orion.schemas.chat_turn_run import (
    CHAT_ORION_TURN_STEP_KEY,
    CHAT_ORION_TURN_TAG,
    CHAT_ORION_TURN_WORKFLOW,
    ChatOrionTurnBriefV1,
    chat_turn_run_id,
)
from orion.schemas.durable_run import (
    CuriosityTurnRequestV1,
    CuriosityTurnResultV1,
    DurableRunRequestV1,
)
from orion.schemas.registry import resolve
from orion.schemas.resource_admission import ResourceRequirementV1
from app.admitted_graph import GRANTED, WAITING
from app.pool_hold import NO_HOLD
from tests.test_harness_smoke_graph import World as _HeldWorld
from tests.test_urgent_preemption import bare_runtime

CHAT_CORR = "9f138a84-9520-4abc-8def-0123456789ab"
RUN_ID = chat_turn_run_id(CHAT_CORR)
CFG = {"configurable": {"thread_id": RUN_ID}}
SENT_AT = datetime(2026, 12, 22, 11, 0, tzinfo=timezone.utc)
REPLY = "Here is what I found after checking the logs."
CUT_TEXT = "[Cut short - not a finished answer.] I stopped after 40 steps. Found so far: ..."


class World(_HeldWorld):
    """A chat run holds no GPU: once it may start, its lease is the marker."""

    async def lease(self, state):
        if self.granted:
            return GRANTED, {"status": "admitted", "lease": dict(NO_HOLD), "hold": None}
        return WAITING, {"status": "waiting_resource", "lease": None}

    async def execute(self, state, node):
        assert state["lease"] == NO_HOLD
        return await node(state)

    async def release(self, state, reason, keep_requeued=False):
        self.granted = False
        return await super().release(state, reason, keep_requeued)


def _graph(world, saver):
    return build_chat_turn_graph(
        world.turn,
        AdmissionDeps(
            world.register,
            world.lease,
            world.execute,
            world.release,
            world.event,
            now=lambda: world.now,
            max_attempts=world.max_attempts,
            retry_base_seconds=10.0,
        ),
        saver,
    )


def _initial(*, attachments=None):
    brief = {
        "chat": CHAT_ORION_TURN_WORKFLOW,
        "chat_correlation_id": CHAT_CORR,
        "session_id": "sess-juniper",
        "message": "Check what happened to the walkway camera.",
        "sent_at": SENT_AT.isoformat(),
        "mode": "orion",
        "fcc_model_label": "llamacpp:chat",
        "client_meta": {"in_reply_to": "msg-0", "in_reply_to_source": "outreach"},
        "attachments": attachments or [],
        "timeout_sec": 900.0,
        "user_id": "juniper",
        "surface_context": {"surface": "hub_chat"},
        "utterance_origin": "juniper",
        "turn_origin": "typed",
        "chat_history_source": "hub_orion",
        "caller_outside_docker": True,
        "disable_tts": False,
    }
    return {
        "run_id": RUN_ID,
        "correlation_id": CHAT_CORR,
        "workflow": CHAT_ORION_TURN_WORKFLOW,
        "attempt": 0,
        "admission": {
            "resource": "llm.route.chat",
            "preferred_lane": "chat",
            "priority": "interactive",
            "lease_scope": "call",
        },
        "brief": brief,
    }


def test_schema_contract_and_deterministic_run_id():
    assert RUN_ID == f"chat-{CHAT_CORR}"
    assert resolve("ChatOrionTurnBriefV1") is ChatOrionTurnBriefV1
    att = AttachmentRefV1(
        sha256="a" * 64,
        mime="image/png",
        bytes=1234,
        source_url="http://100.92.216.81:8080/api/chat/attachments/att-1",
        filename="shot.png",
    )
    req = DurableRunRequestV1(
        run_id=RUN_ID,
        workflow=CHAT_ORION_TURN_WORKFLOW,
        correlation_id=CHAT_CORR,
        brief=ChatOrionTurnBriefV1(
            chat=CHAT_ORION_TURN_WORKFLOW,
            chat_correlation_id=CHAT_CORR,
            session_id="sess-juniper",
            message="Look at this screenshot.",
            sent_at=SENT_AT,
            attachments=[att],
            timeout_sec=900.0,
        ),
        admission=ResourceRequirementV1(
            resource="llm.route.chat",
            preferred_lane="chat",
            priority="interactive",
            lease_scope="call",
            deadline_at=datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc),
        ),
    )
    assert req.brief.chat == CHAT_ORION_TURN_WORKFLOW
    assert req.admission is not None and req.admission.priority == "interactive"
    assert req.brief.attachments[0].sha256 == "a" * 64

    # Only a chat run holds no GPU: every other graph reads its hold's ref.
    held = req.model_dump(mode="json")
    held["admission"]["lease_scope"] = "run"
    with pytest.raises(ValidationError, match="lease_scope is 'call' for chat"):
        DurableRunRequestV1.model_validate(held)

    # Mismatched run_id is rejected so submit retries can never create duplicates.
    with pytest.raises(ValidationError, match="run_id must be"):
        DurableRunRequestV1(
            run_id="chat-other-id",
            workflow=CHAT_ORION_TURN_WORKFLOW,
            correlation_id=CHAT_CORR,
            brief=ChatOrionTurnBriefV1(
                chat=CHAT_ORION_TURN_WORKFLOW,
                chat_correlation_id=CHAT_CORR,
                session_id="sess-juniper",
                message="hi",
                sent_at=SENT_AT,
                timeout_sec=900.0,
            ),
            admission=ResourceRequirementV1(
                resource="llm.route.chat",
                preferred_lane="chat",
                priority="interactive",
            ),
        )

    # No deadline is rejected: a run that never gets a GPU would wait forever.
    no_deadline = req.model_dump(mode="json")
    no_deadline["admission"]["deadline_at"] = None
    with pytest.raises(ValidationError, match="require admission.deadline_at"):
        DurableRunRequestV1.model_validate(no_deadline)

    # Missing admission is rejected.
    with pytest.raises(ValidationError, match="require durable resource admission"):
        DurableRunRequestV1(
            run_id=RUN_ID,
            workflow=CHAT_ORION_TURN_WORKFLOW,
            correlation_id=CHAT_CORR,
            brief=ChatOrionTurnBriefV1(
                chat=CHAT_ORION_TURN_WORKFLOW,
                chat_correlation_id=CHAT_CORR,
                session_id="sess-juniper",
                message="hi",
                sent_at=SENT_AT,
                timeout_sec=900.0,
            ),
        )


def test_curiosity_turn_request_omits_unset_chat_fields_on_the_wire():
    plain = CuriosityTurnRequestV1(
        run_id="r1",
        correlation_id="c1",
        prompt="investigate",
        timeout_sec=300.0,
        source_tag="curiosity",
    )
    dumped = plain.model_dump(mode="json")
    assert "persist_as" not in dumped
    assert "chat_correlation_id" not in dumped
    assert "chat_attachments" not in dumped
    assert "chat_user_message" not in dumped
    assert "chat_sent_at" not in dumped

    with pytest.raises(ValidationError, match="chat_correlation_id"):
        CuriosityTurnRequestV1(
            run_id="r1",
            correlation_id="c1",
            prompt="hi",
            timeout_sec=300.0,
            source_tag="chat",
            persist_as="chat",
        )


@pytest.mark.parametrize("change", [{"run_id": "session-roundup-1"}, {"source_tag": "session_roundup:r1"}])
def test_only_the_chat_run_of_that_message_may_write_chat_rows(change):
    """A round-up, consult or curiosity run must never save as Juniper's chat (Orion, PR #5657 question 1)."""
    chat_corr = "00000000-0000-4000-8000-000000000001"
    ok = {"run_id": f"chat-{chat_corr}", "correlation_id": "c1", "prompt": "hi", "timeout_sec": 300.0,
          "source_tag": "chat", "persist_as": "chat", "chat_correlation_id": chat_corr,
          "chat_sent_at": SENT_AT.isoformat()}
    CuriosityTurnRequestV1(**ok)
    with pytest.raises(ValidationError, match="only for the chat.orion_turn run"):
        CuriosityTurnRequestV1(**{**ok, **change})


@pytest.mark.parametrize("sent_at", [None, "2026-12-22T11:00:00"])
def test_a_chat_turn_without_a_real_send_time_is_refused(sent_at):
    """Without it a retry saves her message at the attempt's start (issue #5805). A time with no zone is refused too."""
    brief = {**_initial()["brief"], "sent_at": sent_at}
    with pytest.raises(ValidationError, match="sent_at"):
        ChatOrionTurnBriefV1.model_validate({k: v for k, v in brief.items() if v is not None})
    with pytest.raises(ValidationError, match="chat_sent_at"):
        CuriosityTurnRequestV1(run_id=RUN_ID, correlation_id="c1", prompt="hi", timeout_sec=300.0, source_tag="chat",
                               persist_as="chat", chat_correlation_id=CHAT_CORR, chat_sent_at=sent_at)


def test_a_chat_retry_is_told_juniper_never_saw_the_cut_attempt():
    async def scenario():
        world, saver = CutWorld(replies=[("cut", CUT_TEXT), REPLY]), InMemorySaver()
        initial = await _parked_with_a_withheld_cut_short_reply(world, saver)
        world.now += timedelta(seconds=600)
        world.grant()
        for _ in range(4):
            if len(world.turns) > 1:
                break
            await asyncio.wait_for(_graph(world, saver).ainvoke(Command(resume=True), CFG), 2)
        retry = world.turns[1]
        assert "Juniper has not seen any of it" in retry.prompt and CUT_TEXT in retry.prompt
        assert retry.chat_user_message == initial["brief"]["message"]

    asyncio.run(scenario())


def test_a_full_pending_page_is_logged_once_with_the_priorities(caplog):
    async def scenario():
        rt = bare_runtime(None)
        rows = [{"run_id": f"chat-{i}", "control": "paused", "request": {"admission": {"priority": "interactive"}}}
                for i in range(100)]
        rt.store = SimpleNamespace(list_pending=AsyncMock(return_value=rows), pending_outbox=AsyncMock(return_value=[]),
                                   outreach_holds_pending=AsyncMock(return_value=[]),
                                   abandons_pending=AsyncMock(return_value=[]))
        await rt.reconcile()
        await rt.reconcile()

    with caplog.at_level("WARNING"):
        asyncio.run(scenario())
    lines = [r.getMessage() for r in caplog.records if "durable_pending_page_full" in r.getMessage()]
    assert len(lines) == 1 and "'interactive': 100" in lines[0]


def test_chat_turn_graph_passes_persist_as_chat_and_metadata():
    async def scenario():
        world, saver = World(replies=[REPLY]), InMemorySaver()
        world.grant()
        att = {
            "sha256": "b" * 64,
            "mime": "image/jpeg",
            "bytes": 2048,
            "source_url": "http://100.92.216.81:8080/api/chat/attachments/att-1",
            "filename": "cam.jpg",
        }
        result = await asyncio.wait_for(_graph(world, saver).ainvoke(_initial(attachments=[att]), CFG), 2)
        assert result["status"] == "completed"
        [req] = world.turns
        assert req.persist_as == "chat"
        assert req.chat_correlation_id == CHAT_CORR
        assert req.session_id == "sess-juniper"
        assert req.source_tag == CHAT_ORION_TURN_TAG
        assert req.require_lookup is False
        assert req.chat_mode == "orion"
        assert req.chat_user_id == "juniper"
        assert req.chat_surface_context == {"surface": "hub_chat"}
        assert req.chat_utterance_origin == "juniper"
        assert req.chat_turn_origin == "typed"
        assert req.chat_history_source == "hub_orion"
        assert req.chat_caller_outside_docker is True
        assert req.chat_user_message is None
        assert req.chat_attachments is not None and req.chat_attachments[0].sha256 == "b" * 64
        assert req.gpu_lease is None and req.fcc_model_label == "llamacpp:chat"    # as live chat asks
        assert req.timeout_sec == pytest.approx(870.0)
        assert result["steps"][CHAT_ORION_TURN_STEP_KEY]["text"] == REPLY
        detail = chat_turn_finish_detail(result)
        assert detail["line"] == "chat_orion_turn"
        assert detail["chat_correlation_id"] == CHAT_CORR
        assert detail["session_id"] == "sess-juniper"

    asyncio.run(scenario())


class CutWorld(World):
    async def turn(self, req):
        if self.replies and isinstance(self.replies[0], tuple) and self.replies[0][0] == "cut":
            self.turns.append(req)
            _, text = self.replies.pop(0)
            return CuriosityTurnResultV1(
                run_id=req.run_id,
                correlation_id=req.correlation_id,
                text=text,
                ok=True,
                debug={"harness_grounding_status": "fcc_timeout", "fcc_elapsed_sec": 540.0},
            )
        return await super().turn(req)


async def _resume_after_backoff(world, saver):
    snap = await _graph(world, saver).aget_state(CFG)
    assert snap.next == ("retry_wait",)
    world.now = datetime.fromisoformat(snap.values["retry_at"]) + timedelta(seconds=1)
    world.grant()
    return await asyncio.wait_for(_graph(world, saver).ainvoke(Command(resume=True), CFG), 2)


def test_cut_short_chat_turn_retries_and_preserves_original_user_message():
    async def scenario():
        world, saver = CutWorld(replies=[("cut", CUT_TEXT), REPLY]), InMemorySaver()
        world.grant()
        await asyncio.wait_for(_graph(world, saver).ainvoke(_initial(), CFG), 2)
        snap = await _graph(world, saver).aget_state(CFG)
        assert CUT_SHORT_ERROR in snap.values["last_error"]
        assert CHAT_ORION_TURN_STEP_KEY not in (snap.values.get("steps") or {})
        result = await _resume_after_backoff(world, saver)
        assert result["status"] == "completed"
        first, second = world.turns
        assert first.attempt == 1 and second.attempt == 2
        assert first.chat_user_message is None
        assert second.prompt.startswith(CUT_SHORT_CONTINUE_NOTE)
        assert CUT_TEXT in second.prompt
        assert second.chat_user_message == "Check what happened to the walkway camera."
        assert first.chat_sent_at == second.chat_sent_at == SENT_AT    # not the attempt's start (issue #5805)
        assert result["steps"][CHAT_ORION_TURN_STEP_KEY]["text"] == REPLY

    asyncio.run(scenario())


def test_hub_is_told_whether_a_cut_short_reply_will_be_retried():
    """Hub saves inside the turn, so every attempt must say up front if its cut-short text is final."""
    async def scenario():
        world, saver = CutWorld(replies=[("cut", CUT_TEXT)] * 3), InMemorySaver()
        world.max_attempts = 3
        world.grant()
        await asyncio.wait_for(_graph(world, saver).ainvoke(_initial(), CFG), 2)
        await _resume_after_backoff(world, saver)
        result = await _resume_after_backoff(world, saver)
        assert result["status"] == "completed"
        assert result["steps"][CHAT_ORION_TURN_STEP_KEY]["cut_short"] == "fcc_timeout"
        assert [t.chat_retry_remains for t in world.turns] == [True, True, False]

    asyncio.run(scenario())


def test_no_cut_short_retry_when_hub_was_told_the_reply_is_final():
    """A deadline with room for a retry now but not after a full attempt: Hub was told "final" and saved
    the text, so the graph must keep it too, however early the turn ended."""
    async def scenario():
        world, saver = CutWorld(replies=[("cut", CUT_TEXT), REPLY]), InMemorySaver()
        world.grant()
        state = _initial()
        state["admission"]["deadline_at"] = (world.now + timedelta(seconds=1200)).isoformat()
        result = await asyncio.wait_for(_graph(world, saver).ainvoke(state, CFG), 2)
        assert result["status"] == "completed"
        assert [t.chat_retry_remains for t in world.turns] == [False]
        assert result["steps"][CHAT_ORION_TURN_STEP_KEY]["cut_short"] == "fcc_timeout"

    asyncio.run(scenario())


def test_failed_chat_turn_is_retried_and_completed_step_is_checkpointed():
    async def scenario():
        world, saver = World(replies=[("fail", "governor_restarted"), REPLY]), InMemorySaver()
        world.grant()
        await asyncio.wait_for(_graph(world, saver).ainvoke(_initial(), CFG), 2)
        snap = await _graph(world, saver).aget_state(CFG)
        assert snap.next == ("retry_wait",)
        result = await _resume_after_backoff(world, saver)
        assert result["status"] == "completed"
        assert len(world.turns) == 2

    asyncio.run(scenario())


def test_admission_runtime_registers_chat_workflow_and_excludes_act_family():
    assert WORK_NODES[CHAT_ORION_TURN_WORKFLOW] == {"harness_step"}
    assert HARNESS_STEP_WORKFLOWS[CHAT_ORION_TURN_WORKFLOW] == CHAT_ORION_TURN_STEP_KEY
    assert run_act_family({"workflow": CHAT_ORION_TURN_WORKFLOW}) is None

    runtime = object.__new__(AdmissionRuntime)
    runtime.runner = SimpleNamespace(_publish=AsyncMock(return_value=True), _corr_for_admission=lambda v: v)
    detail = runtime._finish_detail_for(
        CHAT_ORION_TURN_WORKFLOW,
        {
            "brief": {"chat_correlation_id": CHAT_CORR, "session_id": "sess-juniper"},
            "steps": {CHAT_ORION_TURN_STEP_KEY: {"text": "ok", "turn_correlation_id": "c-1"}},
        },
    )
    assert detail["line"] == "chat_orion_turn"
    assert detail["chat_correlation_id"] == CHAT_CORR
    assert detail["turn_correlation_id"] == "c-1"
    state = {**_initial(), "lease": dict(NO_HOLD), "hold_seq": 1}
    assert harness_step_correlation_id(state, CHAT_ORION_TURN_STEP_KEY)


def test_interactive_drivers_outrank_system_and_background_and_have_own_cap():
    async def scenario():
        started: list[str] = []

        class _FakeStore:
            def __init__(self, rows):
                self._rows = rows

            async def list_pending(self):
                return list(self._rows)

            async def outreach_holds_pending(self, _max_sec):
                return []

            async def abandons_pending(self):
                return []

            async def pending_outbox(self):
                return []

        now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
        rows = [
            {"run_id": "bg-1", "workflow": "curiosity.investigate", "request": {"admission": {"priority": "background"}}, "created_at": now},
            {"run_id": "sys-1", "workflow": "session_roundup.orion_turn", "request": {"admission": {"priority": "system"}}, "created_at": now},
            {"run_id": "chat-1", "workflow": CHAT_ORION_TURN_WORKFLOW, "request": {"admission": {"priority": "interactive"}}, "created_at": now},
            {"run_id": "urg-1", "workflow": "curiosity.investigate", "request": {"admission": {"priority": "urgent"}}, "created_at": now},
        ]

        from app.admission_runtime import MAX_CONCURRENT_DRIVERS

        holds = SimpleNamespace(cfg=SimpleNamespace(defaults=SimpleNamespace(urgent_max_concurrent=2)))
        rt = bare_runtime(holds=holds)
        rt.store = _FakeStore(rows)
        # Saturate the background driver cap; urgent, interactive, and system must still start.
        rt.active = {f"already-bg-{i}": object() for i in range(MAX_CONCURRENT_DRIVERS)}

        async def _drive(row):
            started.append(row["run_id"])

        rt._drive = _drive
        await rt.reconcile()
        await asyncio.sleep(0)
        # Urgent starts first, interactive second, system third; background stays capped.
        assert started == ["urg-1", "chat-1", "sys-1"]
        assert MAX_CONCURRENT_INTERACTIVE_DRIVERS >= 2

    asyncio.run(scenario())


def test_hub_vanishing_mid_reply_is_resent_through_the_real_runner():
    """``Runner._run_turn`` hands back ok=False "rpc:RpcNoListener", not an exception. A fake turn that raises
    the exception hid that the re-send never fired."""
    from orion.core.bus.async_service import RpcNoListener
    from tests.test_runner_turn_contract import runner_for, turn_request

    async def scenario():
        world, saver = World(replies=[REPLY], max_attempts=1), InMemorySaver()
        runner, bus = runner_for(turn_request())
        bus.rpc_request = AsyncMock(side_effect=RpcNoListener("gone while awaiting its reply"))
        answer, first = world.turn, []

        async def turn(req):
            if not first:
                first.append(req)
                return await runner._run_turn(req)
            return await answer(req)

        world.turn = turn
        world.grant()
        parked = await asyncio.wait_for(_graph(world, saver).ainvoke(_initial(), CFG), 2)
        assert parked["listener_in_flight_resends"] == 1 and int(parked.get("attempt") or 0) == 0
        result = await _resume_after_backoff(world, saver)
        assert result["status"] == "completed"
        assert result["steps"][CHAT_ORION_TURN_STEP_KEY]["text"] == REPLY

    asyncio.run(scenario())


def test_a_withheld_cut_short_reply_survives_when_every_later_attempt_fails():
    async def scenario():
        world = CutWorld(replies=[("cut", CUT_TEXT), ("fail", "boom"), ("fail", "boom")])
        world.max_attempts = 3
        saver = InMemorySaver()
        world.grant()
        await asyncio.wait_for(_graph(world, saver).ainvoke(_initial(), CFG), 2)
        await _resume_after_backoff(world, saver)
        result = await _resume_after_backoff(world, saver)
        assert result["status"] == "completed"
        step = result["steps"][CHAT_ORION_TURN_STEP_KEY]
        assert CUT_TEXT in step["text"] and step["cut_short"] == CUT_SHORT_UNSAVED_CODE

    asyncio.run(scenario())


@pytest.mark.parametrize("refusal, status", [
    ("chat_message_given_to_live", "failed"),       # Juniper has another reply: the kept text would be a second one
    ("chat_message_closed", "failed"),              # she stopped it, or Orion declined: nothing more is said
    ("chat_message_claim_expired", "completed"),    # nobody else answered: the kept text is all there is
])
def test_a_refusal_no_retry_can_change_ends_the_run_at_once(refusal, status):
    async def scenario():
        world = CutWorld(replies=[("cut", CUT_TEXT), ("fail", refusal), REPLY])
        world.max_attempts = 5
        saver = InMemorySaver()
        world.grant()
        await asyncio.wait_for(_graph(world, saver).ainvoke(_initial(), CFG), 2)
        result = await _resume_after_backoff(world, saver)
        assert (result["status"], len(world.turns)) == (status, 2)
        assert (CHAT_ORION_TURN_STEP_KEY in (result.get("steps") or {})) is (status == "completed")

    asyncio.run(scenario())


def test_a_chat_run_with_nothing_to_keep_still_fails():
    async def scenario():
        world, saver = World(replies=[("fail", "boom")], max_attempts=1), InMemorySaver()
        world.grant()
        result = await asyncio.wait_for(_graph(world, saver).ainvoke(_initial(), CFG), 2)
        assert result["status"] == "failed" and not result.get("steps")

    asyncio.run(scenario())


def test_a_chat_id_that_is_not_a_uuid_is_refused_before_any_gpu():
    with pytest.raises(ValidationError):
        ChatOrionTurnBriefV1.model_validate({**_initial()["brief"], "chat_correlation_id": "chat-c1"})


async def _parked_with_a_withheld_cut_short_reply(world, saver, *, deadline_sec=None):
    """Attempt 1 is cut short with a retry left, so Hub saved nothing; the run waits for its retry."""
    initial = _initial()
    if deadline_sec is not None:
        initial["admission"]["deadline_at"] = (world.now + timedelta(seconds=deadline_sec)).isoformat()
    world.grant()
    await asyncio.wait_for(_graph(world, saver).ainvoke(initial, CFG), 2)
    assert world.turns[0].chat_retry_remains is True
    return initial


def _driver(world, saver, initial):
    row = {"run_id": RUN_ID, "terminal": None, "control": None,
           "request": {"workflow": CHAT_ORION_TURN_WORKFLOW, "correlation_id": "c", "brief": initial["brief"],
                       "admission": initial["admission"]}}
    rt = bare_runtime(None)
    rt.now = lambda: world.now
    rt.store = SimpleNamespace(touch=AsyncMock(), get_run=AsyncMock(return_value=row), record_event=AsyncMock(),
                               resume_failures_since_progress=AsyncMock(return_value=(9, world.now, world.now)))

    @asynccontextmanager
    async def claim(_run_id):
        yield True

    rt.claim = claim
    rt.release = AsyncMock(return_value={"lease": None, "hold": None})
    rt._open_yield = AsyncMock(return_value=None)
    rt._terminal = AsyncMock()
    rt.settings.resume_max_failures, rt.settings.resume_min_failure_span_sec = 1, 0
    rt.graphs = {CHAT_ORION_TURN_WORKFLOW: _graph(world, saver)}
    return rt, row


def _assert_kept(rt, values):
    step = values["steps"][CHAT_ORION_TURN_STEP_KEY]
    assert values["status"] == "completed" and CUT_TEXT in step["text"]
    assert step["cut_short"] == CUT_SHORT_UNSAVED_CODE
    _run, status, state = rt._terminal.call_args.args
    assert status == "completed" and state["steps"] == values["steps"]


def test_a_withheld_cut_short_reply_survives_a_deadline_that_passes_while_the_run_waits():
    """The driver ends such a run itself and skips the graph's ``failed`` node, where the text used to be kept."""
    async def scenario():
        world, saver = CutWorld(replies=[("cut", CUT_TEXT)]), InMemorySaver()
        initial = await _parked_with_a_withheld_cut_short_reply(world, saver, deadline_sec=4000)
        rt, row = _driver(world, saver, initial)
        world.now += timedelta(seconds=5000)
        await rt._drive(row)
        _assert_kept(rt, (await _graph(world, saver).aget_state(CFG)).values)

    asyncio.run(scenario())


def test_a_chat_run_that_never_gets_a_gpu_ends_at_its_deadline():
    async def scenario():
        world, saver = World(replies=[REPLY]), InMemorySaver()
        initial = _initial()
        initial["admission"]["deadline_at"] = (world.now + timedelta(seconds=600)).isoformat()
        await asyncio.wait_for(_graph(world, saver).ainvoke(initial, CFG), 2)    # never granted
        rt, row = _driver(world, saver, initial)
        world.now += timedelta(seconds=601)
        await rt._drive(row)
        assert rt._terminal.call_args.args[1] == "failed" and world.turns == []
        assert (await _graph(world, saver).aget_state(CFG)).values["last_error"] == "workflow_deadline"

    asyncio.run(scenario())


@pytest.mark.parametrize("checkpoint_writable", [True, False])
def test_a_withheld_cut_short_reply_survives_abandoned_resumes(checkpoint_writable):
    """An unwritable checkpoint still ends the row, and says failed: the text is read from the checkpoint."""
    async def scenario():
        world, saver = CutWorld(replies=[("cut", CUT_TEXT)]), InMemorySaver()
        initial = await _parked_with_a_withheld_cut_short_reply(world, saver)
        rt, _row = _driver(world, saver, initial)
        rt.event = AsyncMock()
        graph = _graph(world, saver)
        snap = await graph.aget_state(CFG)
        if not checkpoint_writable:
            graph = SimpleNamespace(aupdate_state=AsyncMock(side_effect=ConnectionError("no database")))
        await rt._resume_failed(RUN_ID, graph, CFG, snap, dict(snap.values), RuntimeError("x"),
                                CHAT_ORION_TURN_WORKFLOW)
        if checkpoint_writable:
            _assert_kept(rt, (await graph.aget_state(CFG)).values)
        else:
            assert rt._terminal.call_args.args[1] == "failed"

    asyncio.run(scenario())


NO_GPU = "stance_react_failed: gpu_pool_unavailable:shed:cabinet_hot"


@pytest.mark.parametrize("error, attempt, waits", [(NO_GPU, 0, 1), ("governor_gone", 1, None)])
def test_a_turn_the_gpu_pool_refused_waits_and_spends_no_attempt(error, attempt, waits):
    async def scenario():
        world, saver = World(replies=[("fail", error), REPLY]), InMemorySaver()
        world.grant()
        state = await asyncio.wait_for(_graph(world, saver).ainvoke(_initial(), CFG), 2)
        assert (state["status"], state.get("attempt") or 0, state.get("no_gpu_waits")) == ("retrying", attempt, waits)
        if waits:
            assert (datetime.fromisoformat(state["retry_at"]) - world.now).total_seconds() == 15
            assert state["last_error"].startswith("no_gpu_wait:1/")
        done = await asyncio.wait_for(_resume_after_backoff(world, saver), 2)
        assert (done["status"], [t.attempt for t in world.turns]) == ("completed", [1, 1 + attempt])
    asyncio.run(scenario())


@pytest.mark.parametrize("answered, attempt, waits", [(True, 1, None), (False, 0, 1), (None, 0, 1)])
def test_a_card_refused_after_a_model_answered_spends_an_attempt(answered, attempt, waits):
    """Running the turn again repeats the work that was done: free of charge, that could happen 30 times (review, finding 2)."""
    class Refused(World):
        async def turn(self, req):
            self.turns.append(req)
            return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, ok=False, text="",
                                         error="orion_response_repair exec failed: gpu_pool_unavailable:hold_not_granted:released",
                                         debug={} if answered is None else {"model_answered": answered})

    async def scenario():
        world = Refused(replies=[])
        world.grant()
        state = await asyncio.wait_for(_graph(world, InMemorySaver()).ainvoke(_initial(), CFG), 2)
        assert (state["status"], state.get("attempt") or 0, state.get("no_gpu_waits")) == ("retrying", attempt, waits)
    asyncio.run(scenario())


def test_only_the_deadline_ends_the_wait_for_a_gpu():
    from app.admitted_graph import NO_GPU_WAITS_MAX, listener_wait
    from app.harness_step import HarnessTurnNoGpu

    async def scenario():
        world = World()
        deps = AdmissionDeps(world.register, world.lease, world.execute, world.release, world.event, now=lambda: world.now)
        state = {**_initial(), "no_gpu_waits": 12}
        assert (await listener_wait(deps, state, HarnessTurnNoGpu(NO_GPU), waiting={"status": "retrying"}))["no_gpu_waits"] == 13
        late = {**state, "admission": {**state["admission"], "deadline_at": (world.now + timedelta(seconds=600)).isoformat()}}
        assert await listener_wait(deps, late, HarnessTurnNoGpu(NO_GPU), waiting={"status": "retrying"}, attempt_sec=900.0) is None
        spent = {**state, "no_gpu_waits": NO_GPU_WAITS_MAX}
        assert await listener_wait(deps, spent, HarnessTurnNoGpu(NO_GPU), waiting={"status": "retrying"}) is None
        deps.listener_wait_max_tries = 0    # the switch that turns every such wait off
        assert await listener_wait(deps, state, HarnessTurnNoGpu(NO_GPU), waiting={"status": "retrying"}) is None
    asyncio.run(scenario())
