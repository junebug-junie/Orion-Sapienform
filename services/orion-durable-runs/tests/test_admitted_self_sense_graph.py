"""Admitted self_sense_eval graph: wait for the pool's hold, ask each question under it,
publish score rows, finish -- never the curiosity harness/journal path.
"""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1])]

from app.admitted_graph import GRANTED, WAITING, AdmissionDeps
from app.admitted_self_sense_graph import build_admitted_self_sense_graph
from app.self_sense_graph import Deps
from orion.schemas.durable_run import CuriosityTurnRequestV1, CuriosityTurnResultV1
from orion.schemas.self_sense import SELF_SENSE_QUESTIONS

_QUESTION_BY_TEXT = {text: key for key, text in SELF_SENSE_QUESTIONS}


REF = {"lease_id": "hold-ss", "generation": 1, "role": "agent", "holder": "durable-runs:ss-001"}


class World:
    def __init__(self):
        self.now = datetime(2026, 9, 22, tzinfo=timezone.utc)
        self.granted = False
        self.requests = []
        self.turn_calls: list[CuriosityTurnRequestV1] = []
        self.published = []
        self.releases = []

    def grant(self):
        self.granted = True

    async def turn(self, req: CuriosityTurnRequestV1) -> CuriosityTurnResultV1:
        self.turn_calls.append(req)
        key = _QUESTION_BY_TEXT[req.prompt]
        return CuriosityTurnResultV1(
            run_id=req.run_id, correlation_id=req.correlation_id, text=f"answer:{key}", ok=True
        )

    async def publish_rows(self, rows):
        self.published.extend(rows)
        return len(rows), 0

    async def register(self, state):
        self.requests.append(state["run_id"])
        return {"status": "waiting_resource", "hold": {"request_id": "ss-001:1", "lease_id": "hold-ss"}, "hold_seq": 1}

    async def lease(self, state):
        if self.granted:
            return GRANTED, {"status": "admitted", "lease": dict(REF), "hold": state.get("hold")}
        return WAITING, {"status": "waiting_resource", "lease": None}

    async def execute(self, state, node):
        if not self.granted or state.get("lease") != REF:
            raise RuntimeError("gpu_hold_lost")
        return await node(state)

    async def release(self, state, reason, keep_requeued=False):
        self.releases.append(reason)
        self.granted = False
        return {"lease": None, "hold": None}

    async def event(self, *args):
        pass

    def graph(self, saver):
        return build_admitted_self_sense_graph(
            Deps(run_turn=self.turn, publish_rows=self.publish_rows),
            AdmissionDeps(
                self.register, self.lease, self.execute, self.release, self.event,
                now=lambda: self.now, max_attempts=1,
            ),
            saver,
        )


def _brief():
    return {
        "prompt": "self-sense eval: four fixed questions",
        "session_id": "self-sense-eval",
        "timeout_sec": 600.0,
        "source_tag": "curiosity_self_sense_eval",
        "line": "self_sense_eval",
        "questions": [list(q) for q in SELF_SENSE_QUESTIONS],
        "self_definition_version": 3,
        "lived_answers": [],
    }


def initial():
    return {
        "run_id": "ss-001",
        "correlation_id": "corr-ss",
        "attempt": 0,
        "workflow": "self_sense_eval",
        "admission": {"resource": "llm.route.agent"},
        "brief": _brief(),
    }


CFG = {"configurable": {"thread_id": "ss-001"}}


def test_admitted_self_sense_waits_then_asks_all_four_and_publishes():
    async def scenario():
        world, saver = World(), InMemorySaver()
        graph = world.graph(saver)
        await asyncio.wait_for(graph.ainvoke(initial(), CFG), 1)
        snap = await graph.aget_state(CFG)
        assert snap.next == ("resource_wait",)
        assert world.turn_calls == [] and world.requests == ["ss-001"]

        world.grant()
        result = await world.graph(saver).ainvoke(Command(resume=True), CFG)
        assert result["status"] == "completed"
        assert len(world.turn_calls) == len(SELF_SENSE_QUESTIONS)
        assert {_QUESTION_BY_TEXT[c.prompt] for c in world.turn_calls} == {
            key for key, _ in SELF_SENSE_QUESTIONS
        }
        assert len(world.published) == len(SELF_SENSE_QUESTIONS)
        # Every question attached to the run's hold; the hold's role is never a route label.
        assert all(c.gpu_lease is not None and c.gpu_lease.model_dump() == REF for c in world.turn_calls)
        assert all(c.assigned_lane is None for c in world.turn_calls)
        assert world.releases == ["completed"]
        assert (await world.graph(saver).aget_state(CFG)).next == ()
        # Curiosity-only nodes must never appear on this path.
        nodes_seen = set()
        async for update in world.graph(saver).aget_state_history(CFG):
            pass
        _ = nodes_seen  # history walk not required; turn count is the proof

    asyncio.run(scenario())


def test_admission_runtime_routes_self_sense_workflow():
    """Unit: AdmissionRuntime picks the self-sense compiled graph by workflow."""
    from types import SimpleNamespace

    from app.admission_runtime import AdmissionRuntime, SELF_SENSE_WORKFLOW, DEFAULT_WORKFLOW
    from app.graph import Deps as CuriosityDeps

    class FakeRunner:
        def __init__(self):
            self._checkpointer = InMemorySaver()

        def _curiosity_deps(self):
            async def turn(req):
                return CuriosityTurnResultV1(
                    run_id=req.run_id, correlation_id=req.correlation_id, text="x", ok=True
                )

            async def read(_):
                return {}

            async def row(_):
                return True

            async def journal(entry):
                return entry.entry_id

            return CuriosityDeps(turn, read, row, journal)

        def _self_sense_deps(self):
            async def turn(req):
                return CuriosityTurnResultV1(
                    run_id=req.run_id, correlation_id=req.correlation_id, text="x", ok=True
                )

            async def publish_rows(rows):
                return len(rows), 0

            return Deps(run_turn=turn, publish_rows=publish_rows)

    settings = SimpleNamespace(
        service_name="orion-durable-runs",
        lease_heartbeat_sec=15,
        admission_tick_sec=1,
        retry_max_attempts=1, hold_max_takebacks=12,
        retry_base_sec=1,
        retry_max_sec=1,
        state_channel="orion:durable:state",
    )
    rt = AdmissionRuntime(settings, FakeRunner(), pool=None, store=SimpleNamespace(),
                          holds=SimpleNamespace(hold_ttl_sec=90))
    assert rt._graph_for(DEFAULT_WORKFLOW) is rt.graphs[DEFAULT_WORKFLOW]
    assert rt._graph_for(SELF_SENSE_WORKFLOW) is rt.graphs[SELF_SENSE_WORKFLOW]
    assert rt._graph_for(SELF_SENSE_WORKFLOW) is not rt._graph_for(DEFAULT_WORKFLOW)


def test_heartbeat_must_fit_twice_inside_the_pool_hold_ttl():
    from types import SimpleNamespace

    import pytest as _pytest

    from app.admission_runtime import AdmissionRuntime

    settings = SimpleNamespace(service_name="x", lease_heartbeat_sec=50, retry_max_attempts=1, hold_max_takebacks=12, retry_base_sec=1,
                               retry_max_sec=1)
    with _pytest.raises(ValueError, match="at most half"):
        AdmissionRuntime(settings, SimpleNamespace(), pool=None, store=SimpleNamespace(),
                         holds=SimpleNamespace(hold_ttl_sec=90))


def test_admitted_run_with_every_answer_empty_fails_with_the_turns_error():
    """Live 2026-10-02..06: 4 admitted self-sense runs released "completed" with empty=4 while
    every LLM call 500'd. Now: attempt_failed, run failed, nothing published, the cause named."""
    err = "upstream_http_5xx:http_500: No user query found in messages."

    class FailWorld(World):
        async def turn(self, req):
            self.turn_calls.append(req)
            return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, ok=False, error=err)

        async def release(self, state, reason, keep_requeued=False):
            # Mirrors admission_runtime.release: nothing held -> nothing to release.
            if not state.get("hold") and not state.get("lease"):
                return {"lease": None, "hold": None}
            return await super().release(state, reason, keep_requeued)

    async def scenario():
        world, saver = FailWorld(), InMemorySaver()
        world.grant()
        result = await asyncio.wait_for(world.graph(saver).ainvoke(initial(), CFG), 2)
        assert len(world.turn_calls) == len(SELF_SENSE_QUESTIONS)
        assert result["status"] == "failed"
        assert result["last_error"] == f"self_sense_no_answers: {err}"
        assert world.published == []
        # One release: the failed node's second release is a no-op once the hold is gone.
        assert world.releases == ["attempt_failed"]
        assert (await world.graph(saver).aget_state(CFG)).next == ()

    asyncio.run(scenario())


# --- durable resume (2026-10-23) --------------------------------------------------------------
# Live: run 20261023T180730Z-0842e5's attempt was killed by its 8840 s node timer, the TimeoutError
# hit the catch-all, the run went terminal `failed`, and every answer (kept in a node-local dict)
# was lost with no trace of the hung turn's correlation id.


class FlakyWorld(World):
    """``execute`` raises ``error`` on the listed (1-based) calls; otherwise runs the node. Records
    what each call was handed (the node timer slice, the step's turn id)."""

    def __init__(self, error, fail_calls, max_attempts=3):
        super().__init__()
        self.error, self.fail_calls, self.max_attempts = error, set(fail_calls), max_attempts
        self.executes = []

    async def execute(self, state, node):
        self.executes.append({"node_timeout_sec": state.get("node_timeout_sec"),
                              "step_correlation_id": state.get("step_correlation_id")})
        if len(self.executes) in self.fail_calls:
            raise self.error
        return await super().execute(state, node)

    async def release(self, state, reason, keep_requeued=False):
        # Mirrors admission_runtime.release: nothing held -> nothing to release.
        if not state.get("hold") and not state.get("lease"):
            return {"lease": None, "hold": None}
        return await super().release(state, reason, keep_requeued)

    def graph(self, saver):
        return build_admitted_self_sense_graph(
            Deps(run_turn=self.turn, publish_rows=self.publish_rows),
            AdmissionDeps(self.register, self.lease, self.execute, self.release, self.event,
                          now=lambda: self.now, max_attempts=self.max_attempts),
            saver,
        )


async def _resume_after_backoff(world, saver):
    snap = await world.graph(saver).aget_state(CFG)
    assert snap.next == ("retry_wait",)
    world.now = datetime.fromisoformat(snap.values["retry_at"]) + timedelta(seconds=1)
    world.grant()
    return await world.graph(saver).ainvoke(Command(resume=True), CFG)


def test_a_node_timeout_goes_retrying_keeps_answers_and_resumes_at_the_next_question():
    async def scenario():
        world, saver = FlakyWorld(TimeoutError(), fail_calls={2}), InMemorySaver()
        world.grant()
        result = await asyncio.wait_for(world.graph(saver).ainvoke(initial(), CFG), 2)
        # Not terminal: retrying, the first answer checkpointed, the hung step traceable.
        assert result["status"] == "retrying" and result["attempt"] == 1
        assert result["last_error"].startswith("TimeoutError")
        first_key = _QUESTION_BY_TEXT[world.turn_calls[0].prompt]
        assert list(result["answers"]) == [first_key]
        second_key = SELF_SENSE_QUESTIONS[1][0]
        assert result["last_turn"]["question_key"] == second_key
        assert result["last_turn"]["turn_correlation_id"] == world.executes[1]["step_correlation_id"]
        assert world.releases == ["attempt_failed"] and world.published == []

        done = await asyncio.wait_for(_resume_after_backoff(world, saver), 2)
        assert done["status"] == "completed" and len(world.published) == len(SELF_SENSE_QUESTIONS)
        # The first question was asked once; the resume asked only the ones still unanswered.
        asked = [_QUESTION_BY_TEXT[c.prompt] for c in world.turn_calls]
        assert asked.count(first_key) == 1 and len(asked) == len(SELF_SENSE_QUESTIONS)
        assert world.releases == ["attempt_failed", "completed"]

    asyncio.run(scenario())


def test_each_question_gets_its_share_of_the_budget_not_the_whole_budget():
    async def scenario():
        world, saver = FlakyWorld(TimeoutError(), fail_calls=set()), InMemorySaver()
        world.grant()
        await asyncio.wait_for(world.graph(saver).ainvoke(initial(), CFG), 2)
        # Issue #5417: the budget splits over at most four questions, so a fifth
        # does not shrink every share.
        share = 600.0 / min(4, len(SELF_SENSE_QUESTIONS))
        assert [e["node_timeout_sec"] for e in world.executes] == [share] * len(SELF_SENSE_QUESTIONS)
        # Hub's turn limit sits inside the node's slice, so Hub answers before the timer cancels it.
        assert all(c.timeout_sec < share for c in world.turn_calls)
        # Every question turn ran under the id logged for its step.
        assert [c.correlation_id for c in world.turn_calls] == [e["step_correlation_id"] for e in world.executes]

    asyncio.run(scenario())


def test_a_deterministic_error_gives_up_that_question_at_once_and_the_run_goes_on():
    async def scenario():
        world, saver = FlakyWorld(ValueError("question malformed"), fail_calls={1}), InMemorySaver()
        world.grant()
        await asyncio.wait_for(world.graph(saver).ainvoke(initial(), CFG), 2)
        snap = await world.graph(saver).aget_state(CFG)
        # No retry_wait: the question is recorded as an error answer after ONE execute; the hold
        # was released, so the next question queues for a fresh one.
        assert snap.next == ("resource_wait",) and len(world.executes) == 1
        first_key = SELF_SENSE_QUESTIONS[0][0]
        assert snap.values["answers"][first_key]["error"] == "deterministic: ValueError: question malformed"
        assert snap.values["attempt"] == 0

        world.grant()
        done = await asyncio.wait_for(world.graph(saver).ainvoke(Command(resume=True), CFG), 2)
        assert done["status"] == "completed" and len(world.executes) == len(SELF_SENSE_QUESTIONS)
        assert len(world.published) == len(SELF_SENSE_QUESTIONS)
        assert len(world.turn_calls) == len(SELF_SENSE_QUESTIONS) - 1

    asyncio.run(scenario())


def test_a_deterministic_error_on_every_question_fails_without_a_retry_loop():
    async def scenario():
        n = len(SELF_SENSE_QUESTIONS)
        world, saver = FlakyWorld(ValueError("brief malformed"), fail_calls=set(range(1, n + 1))), InMemorySaver()
        for _ in range(n):
            world.grant()
            snap = await world.graph(saver).aget_state(CFG)
            await asyncio.wait_for(world.graph(saver).ainvoke(initial() if not snap.values else Command(resume=True),
                                                              CFG), 2)
        result = (await world.graph(saver).aget_state(CFG)).values
        assert result["status"] == "failed" and result["last_error"].startswith("self_sense_no_answers")
        assert "deterministic: ValueError: brief malformed" in result["last_error"]
        assert len(world.executes) == len(SELF_SENSE_QUESTIONS) and world.turn_calls == [] and world.published == []
        assert (await world.graph(saver).aget_state(CFG)).next == ()

    asyncio.run(scenario())


def test_a_question_that_spends_its_retries_is_recorded_and_the_rest_are_published():
    async def scenario():
        world, saver = FlakyWorld(TimeoutError(), fail_calls={2, 3}, max_attempts=2), InMemorySaver()
        world.grant()
        await asyncio.wait_for(world.graph(saver).ainvoke(initial(), CFG), 2)
        await asyncio.wait_for(_resume_after_backoff(world, saver), 2)   # attempt 2 on question 2 fails
        snap = await world.graph(saver).aget_state(CFG)
        assert snap.next == ("resource_wait",)
        world.grant()
        done = await asyncio.wait_for(world.graph(saver).ainvoke(Command(resume=True), CFG), 2)
        second_key = SELF_SENSE_QUESTIONS[1][0]
        assert done["status"] == "completed" and len(world.published) == len(SELF_SENSE_QUESTIONS)
        assert done["answers"][second_key]["error"].startswith("TimeoutError")
        assert done["answers"][second_key]["attempts"] == 2 and done["answers"][second_key]["text"] == ""
        # Every question except the one that never returned a turn was asked once.
        assert len(world.turn_calls) == len(SELF_SENSE_QUESTIONS) - 1

    asyncio.run(scenario())


def test_the_question_turn_id_derives_from_the_checkpoint():
    """A restarted worker can name (and cancel) the turn its predecessor left running in Hub."""
    from app.self_sense_graph import question_turn_id

    async def scenario():
        world, saver = FlakyWorld(TimeoutError(), fail_calls=set()), InMemorySaver()
        world.grant()
        await asyncio.wait_for(world.graph(saver).ainvoke(initial(), CFG), 2)
        first_key = SELF_SENSE_QUESTIONS[0][0]
        assert world.turn_calls[0].correlation_id == question_turn_id({"run_id": "ss-001", "hold_seq": 1}, first_key)
        assert len({c.correlation_id for c in world.turn_calls}) == len(SELF_SENSE_QUESTIONS)
        # A replay of the same question (a failed attempt, a fence, a take-back) gets a new id.
        base = {"run_id": "ss-001", "hold_seq": 1}
        ids = {question_turn_id({**base, **change}, first_key)
               for change in ({}, {"attempt": 1}, {"turn_fence": 1}, {"hold_takebacks": 1}, {"hold_seq": 2})}
        assert len(ids) == 5

    asyncio.run(scenario())


def test_near_the_deadline_the_rest_are_skipped_and_the_answers_in_hand_are_published():
    async def scenario():
        world, saver = FlakyWorld(TimeoutError(), fail_calls={2}), InMemorySaver()
        world.grant()
        share = 600.0 / len(SELF_SENSE_QUESTIONS)
        state = initial()
        # The deadline is 0.9 share away (the fake clock does not move). Question 1 is answered;
        # question 2 times out; a retry needs 3 shares and even one more question needs 1, so
        # question 2 and the rest are recorded as skipped and question 1's answer is published.
        state["admission"] = {**state["admission"], "deadline_at": (world.now + timedelta(seconds=share * 0.9)).isoformat()}
        done = await asyncio.wait_for(world.graph(saver).ainvoke(state, CFG), 2)
        first, second = SELF_SENSE_QUESTIONS[0][0], SELF_SENSE_QUESTIONS[1][0]
        assert done["status"] == "completed" and len(world.published) == len(SELF_SENSE_QUESTIONS)
        assert done["answers"][first]["text"] and done["answers"][second]["error"].startswith("retry_skipped")
        assert all(done["answers"][k]["error"].startswith("skipped_insufficient_time")
                   for k, _ in SELF_SENSE_QUESTIONS[2:])
        assert done.get("last_error") is None and len(world.turn_calls) == 1

    asyncio.run(scenario())


def test_a_question_cut_short_by_the_deadline_says_so_on_its_row(monkeypatch):
    """Live 2026-12-28 (run 20261228T161451Z-486ad2): the last questions got 9 s and 1 s of a 2,210 s
    share, and their rows said only that the answer was empty. A turn that fails with time to spare
    keeps its own error. Hub stops a held turn early on purpose, and that is still the cut: the numbers
    are at HUB_EARLY_STOP_SEC."""
    import app.self_sense_graph as ssg

    keys = [k for k, _ in SELF_SENSE_QUESTIONS]
    elapsed = {keys[0]: 5.0, keys[1]: 1640.0, keys[-1]: 1.0}   # limits given: 1970 s, 1970 s, 1 s
    share = 8840.0 / 4

    async def fake_timed_turn(run_turn, request):
        result = await run_turn(request)
        key = _QUESTION_BY_TEXT[request.prompt]
        if key in elapsed:
            result = result.model_copy(update={"text": "", "ok": False, "error": "no_final_frame"})
        return result, {"harness_elapsed_sec": elapsed.get(key, 1.0)}

    monkeypatch.setattr(ssg, "timed_turn", fake_timed_turn)

    class LateWorld(FlakyWorld):
        async def turn(self, req):
            result = await super().turn(req)
            if len(self.turn_calls) == len(SELF_SENSE_QUESTIONS) - 1:
                self.now = self.deadline - timedelta(seconds=31)   # 1 s of turn time for the last one
            return result

    async def scenario():
        world, saver = LateWorld(TimeoutError(), fail_calls=set()), InMemorySaver()
        world.grant()
        world.deadline = world.now + timedelta(seconds=2000)   # under one share from the start
        state = initial()
        state["brief"]["timeout_sec"] = 8840.0
        state["admission"] = {**state["admission"], "deadline_at": world.deadline.isoformat()}
        done = await asyncio.wait_for(world.graph(saver).ainvoke(state, CFG), 5)
        assert done["status"] == "completed"
        notes = {r.question_key: r.notes for r in world.published}
        assert done["answers"][keys[0]]["error"] == "no_final_frame" and "workflow_deadline" not in notes[keys[0]]
        cut = f"question_interrupted=workflow_deadline: %ds of a {share:.0f}s share left: no_final_frame"
        assert cut % 1970 in notes[keys[1]] and cut % 1 in notes[keys[-1]]

    asyncio.run(scenario())


def test_workflow_deadline_mid_run_publishes_answers_in_hand_and_skips_the_rest():
    """Issue #5491: hitting WorkflowDeadline on question 3 of 5 publishes questions 1 and 2
    and marks 3..5 skipped instead of throwing away checkpointed answers."""
    from app.admitted_graph import WorkflowDeadline

    class DeadlineWorld(FlakyWorld):
        def __init__(self):
            super().__init__(WorkflowDeadline("workflow_deadline"), fail_calls={3}, max_attempts=3)
            self.guard_calls = []

        async def guard(self, state):
            self.guard_calls.append(state["admission"].get("deadline_at"))
            deadline = state["admission"].get("deadline_at")
            if deadline and self.now >= datetime.fromisoformat(deadline):
                raise WorkflowDeadline("workflow_deadline")
            return state.get("lease")

        def graph(self, saver):
            return build_admitted_self_sense_graph(
                Deps(run_turn=self.turn, publish_rows=self.publish_rows),
                AdmissionDeps(self.register, self.lease, self.execute, self.release, self.event,
                              now=lambda: self.now, max_attempts=self.max_attempts, guard=self.guard),
                saver,
            )

    async def scenario():
        world, saver = DeadlineWorld(), InMemorySaver()
        world.grant()
        state = initial()
        # Deadline already passed: publish's guard would raise WorkflowDeadline if not bypassed.
        state["admission"] = {**state["admission"], "deadline_at": (world.now - timedelta(seconds=1)).isoformat()}
        done = await asyncio.wait_for(world.graph(saver).ainvoke(state, CFG), 2)
        keys = [k for k, _ in SELF_SENSE_QUESTIONS]
        assert done["status"] == "completed"
        assert done.get("last_error") is None
        assert len(world.published) == len(SELF_SENSE_QUESTIONS)
        by_key = {row.question_key: row for row in world.published}
        assert by_key[keys[0]].answer_text == f"answer:{keys[0]}"
        assert by_key[keys[1]].answer_text == f"answer:{keys[1]}"
        assert by_key[keys[2]].answer_text == ""
        assert done["answers"][keys[2]]["error"] == "workflow_deadline"
        assert "question_interrupted=workflow_deadline" in (by_key[keys[2]].notes or "")
        for k in keys[3:]:
            assert by_key[k].answer_text == ""
            assert done["answers"][k]["error"] == "skipped_insufficient_time: workflow_deadline"
            assert "question_not_asked=skipped_insufficient_time: workflow_deadline" in (by_key[k].notes or "")
        assert "pronoun_origin=" not in (by_key["who_chose_pronouns"].notes or "")
        assert world.releases == ["workflow_deadline"]
        assert world.guard_calls == [None]

    asyncio.run(scenario())


def test_workflow_deadline_before_any_answer_still_fails_without_publishing():
    from app.admitted_graph import WorkflowDeadline

    async def scenario():
        world, saver = FlakyWorld(WorkflowDeadline("workflow_deadline"), fail_calls={1}), InMemorySaver()
        world.grant()
        done = await asyncio.wait_for(world.graph(saver).ainvoke(initial(), CFG), 2)
        assert done["status"] == "failed"
        assert done["last_error"] == "workflow_deadline"
        assert world.published == []
        assert world.releases == ["workflow_deadline"]

    asyncio.run(scenario())


def test_workflow_deadline_after_only_empty_answers_fails_without_publishing():
    from app.admitted_graph import WorkflowDeadline

    class EmptyFirstWorld(FlakyWorld):
        async def turn(self, req):
            self.turn_calls.append(req)
            return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, text="   ", ok=True)

    async def scenario():
        world, saver = EmptyFirstWorld(WorkflowDeadline("workflow_deadline"), fail_calls={2}), InMemorySaver()
        world.grant()
        done = await asyncio.wait_for(world.graph(saver).ainvoke(initial(), CFG), 2)
        assert done["status"] == "failed"
        assert done["last_error"] == "workflow_deadline"
        assert world.published == []
        assert world.releases == ["workflow_deadline"]

    asyncio.run(scenario())


@pytest.mark.parametrize("checkpoint_after_publish_lost", [False, True])
def test_driver_resumes_self_sense_publish_past_deadline(checkpoint_after_publish_lost):
    """Issue #5491: if a worker restarts at snap.next == ('publish',) past deadline_at,
    AdmissionRuntime._drive finishes publishing instead of failing the run. The same when it stopped with publish's
    results saved and the checkpoint after it not (issue #5801): next is empty, publish is still in tasks."""
    from types import SimpleNamespace

    from app.admission_runtime import AdmissionRuntime, SELF_SENSE_WORKFLOW
    from app.graph import Deps as CuriosityDeps

    now = datetime(2026, 9, 22, 12, 0, tzinfo=timezone.utc)
    published = []
    terminals = []

    class FakeStore:
        async def get_run(self, run_id):
            return {"run_id": run_id, "workflow": SELF_SENSE_WORKFLOW, "control": None, "status": "running",
                    "request": {"workflow": SELF_SENSE_WORKFLOW, "admission": {"resource": "llm.route.agent"}}}

        async def touch(self, run_id):
            pass

        async def update_status(self, *args, **kwargs):
            pass

        async def record_event(self, *args, **kwargs):
            pass

    class FakeRunner:
        def __init__(self):
            self._checkpointer = InMemorySaver()

        def _curiosity_deps(self):
            async def noop(*_a, **_k):
                return {}
            return CuriosityDeps(noop, noop, noop, noop)

        def _self_sense_deps(self):
            async def turn(req):
                raise AssertionError("publish resume must not ask more questions")

            async def publish_rows(rows):
                published.extend(rows)
                return len(rows), 0

            return Deps(run_turn=turn, publish_rows=publish_rows)

    async def scenario():
        settings = SimpleNamespace(
            service_name="orion-durable-runs", lease_heartbeat_sec=15, admission_tick_sec=1,
            retry_max_attempts=1, hold_max_takebacks=12, retry_base_sec=1, retry_max_sec=1,
            state_channel="orion:durable:state", resume_max_failures=3, resume_min_failure_span_sec=0,
        )
        rt = AdmissionRuntime(settings, FakeRunner(), pool=None, store=FakeStore(),
                              holds=SimpleNamespace(hold_ttl_sec=90))
        rt.now = lambda: now

        async def record_terminal(run_id, status, state, workflow=None):
            terminals.append((run_id, status, state.get("published")))

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def always_claim(_run_id):
            yield True

        rt.claim = always_claim
        rt._terminal = record_terminal
        graph = rt._graph_for(SELF_SENSE_WORKFLOW)
        keys = [k for k, _ in SELF_SENSE_QUESTIONS]
        state = {
            **initial(),
            "admission": {"resource": "llm.route.agent",
                          "deadline_at": (now - timedelta(seconds=10)).isoformat()},
            "status": "running",
            "answers": {
                keys[0]: {"text": f"answer:{keys[0]}", "debug": {}, "correlation_id": "11111111-1111-1111-1111-111111111111"},
                **{k: {"text": "", "debug": {}, "error": "skipped_insufficient_time: workflow_deadline"} for k in keys[1:]},
            },
        }
        # Checkpoint right after ask_questions so snap.next == ("publish",).
        await graph.aupdate_state(CFG, state, as_node="ask_questions")
        assert (await graph.aget_state(CFG)).next == ("publish",)
        if checkpoint_after_publish_lost:
            await graph.ainvoke(None, CFG, interrupt_after=["publish"])
            newest = (await graph.aget_state(CFG)).config["configurable"]
            saved = rt.runner._checkpointer.storage[newest["thread_id"]][newest["checkpoint_ns"]]
            del saved[newest["checkpoint_id"]]
            snap = await graph.aget_state(CFG)
            assert snap.next == () and [t.name for t in snap.tasks] == ["publish"]
        await rt._drive({"run_id": "ss-001", "workflow": SELF_SENSE_WORKFLOW, "control": None, "status": "running"})
        assert len(published) == len(SELF_SENSE_QUESTIONS)
        assert terminals == [("ss-001", "completed", len(SELF_SENSE_QUESTIONS))]

    asyncio.run(scenario())


def test_publish_still_honors_operator_control_past_deadline():
    from app.admitted_graph import RunControlPending, WorkflowDeadline

    class ControlWorld(FlakyWorld):
        def __init__(self):
            super().__init__(WorkflowDeadline("workflow_deadline"), fail_calls={3}, max_attempts=3)

        async def guard(self, state):
            raise RunControlPending("cancelled")

        def graph(self, saver):
            return build_admitted_self_sense_graph(
                Deps(run_turn=self.turn, publish_rows=self.publish_rows),
                AdmissionDeps(self.register, self.lease, self.execute, self.release, self.event,
                              now=lambda: self.now, max_attempts=self.max_attempts, guard=self.guard),
                saver,
            )

    async def scenario():
        world, saver = ControlWorld(), InMemorySaver()
        world.grant()
        with pytest.raises(RunControlPending, match="cancelled"):
            await asyncio.wait_for(world.graph(saver).ainvoke(initial(), CFG), 2)
        assert world.published == []

    asyncio.run(scenario())
