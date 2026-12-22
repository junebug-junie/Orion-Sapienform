"""Issue #5335: durable admitted runs that resume after a kill/restart publish resumed_from_node
onto ``orion:durable:run:state`` (persisted into ``substrate_durable_run_state`` by sql-writer).

Runs fully in-memory (no external Postgres DSN required) using LangGraph's InMemorySaver and a
faithful fake registry store + outbox.
"""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypedDict
from uuid import uuid4

import pytest

pytest.importorskip("langgraph")

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.types import interrupt  # noqa: E402

from app.admission_runtime import AdmissionRuntime  # noqa: E402
from orion.schemas.durable_run import DURABLE_RUN_STATE_KIND, DurableRunStateV1  # noqa: E402
from orion.schemas.resource_admission import RESOURCE_EVENT_KIND, ResourceEventV1  # noqa: E402

T0 = datetime(2026, 12, 21, 23, 0, tzinfo=timezone.utc)


class _StepState(TypedDict, total=False):
    run_id: str
    correlation_id: str
    workflow: str
    status: str
    attempt: int
    turn_fence: int
    retry_node: str | None
    retry_at: str | None
    lease: dict | None
    hold: dict | None
    brief: dict | None
    last_error: str | None
    failed_turn_ids: list[str]
    step1_done: bool
    step2_done: bool


class _FakeStore:
    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}
        self.events: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []
        self.acked: set[str] = set()

    async def submit(self, req: dict[str, Any]) -> None:
        self.runs[req["run_id"]] = {
            "run_id": req["run_id"],
            "request": req,
            "terminal": None,
            "control": None,
            "updated_at": T0,
        }

    async def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self.runs.get(run_id)

    async def set_control(self, run_id: str, control: str | None) -> None:
        self.runs[run_id]["control"] = control

    async def touch(self, run_id: str) -> None:
        return None

    async def record_event(
        self, run_id: str, event: str, detail: dict[str, Any], *, event_id: str | None = None
    ) -> dict[str, Any]:
        eid = event_id or uuid4().hex
        if eid in self.events:
            return self.events[eid]
        req = self.runs[run_id]["request"]
        payload = ResourceEventV1(
            entry_id=eid,
            event=event,
            run_id=run_id,
            thread_id=run_id,
            correlation_id=req["correlation_id"],
            generated_at=T0,
            detail=detail,
        ).model_dump(mode="json")
        self.events[eid] = payload
        self.order.append(eid)
        return payload

    async def resume_failures_since_progress(self, run_id: str) -> tuple[int, datetime | None, datetime]:
        fails = [
            self.events[eid]
            for eid in self.order
            if self.events[eid]["run_id"] == run_id and self.events[eid]["event"] == "run.checkpoint_resume_failed"
        ]
        return len(fails), (T0 if fails else None), T0

    async def finish_projection(
        self, run_id: str, status: str, detail: dict[str, Any], *, cancelled_detail: dict[str, Any] | None = None
    ) -> str:
        self.runs[run_id]["terminal"] = status
        await self.record_event(run_id, "run." + status, detail, event_id=f"{run_id}:terminal:{status}")
        return status

    async def pending_outbox(self) -> list[dict[str, Any]]:
        return [self.events[eid] for eid in self.order if eid not in self.acked]

    async def ack_outbox(self, entry_id: str) -> None:
        self.acked.add(entry_id)

    async def history(self, run_id: str) -> list[dict[str, Any]]:
        return [self.events[eid] for eid in self.order if self.events[eid]["run_id"] == run_id]

    async def first_event_at(self, run_id: str, event: str) -> datetime | None:
        return None


class _FakeRunner:
    def __init__(self, *, fail_predicate=None) -> None:
        self.published: list[tuple[str, str, Any]] = []
        self.fail_predicate = fail_predicate

    def _corr_for_admission(self, corr: str) -> str:
        return corr

    async def _publish(self, channel: str, kind: str, model: Any, corr: Any) -> bool:
        if self.fail_predicate and self.fail_predicate(channel, kind, model):
            return False
        self.published.append((channel, kind, model))
        return True


class _FakeSettings:
    state_channel = "orion:durable:run:state"
    resume_max_failures = 5
    resume_min_failure_span_sec = 60.0


def _valid_hold_ref(run_id: str, lease_id: str = "dead-lease-1") -> dict[str, Any]:
    return {
        "lease_id": lease_id,
        "generation": 1,
        "role": "agent",
        "holder": f"durable-runs:{run_id}",
    }


def _make_runtime(
    store: _FakeStore,
    graphs: Any,
    *,
    hold_ready_fn=None,
    fail_predicate=None,
) -> tuple[AdmissionRuntime, _FakeRunner]:
    rt = object.__new__(AdmissionRuntime)
    runner = _FakeRunner(fail_predicate=fail_predicate)
    rt.store = store
    rt.runner = runner
    rt.settings = _FakeSettings()
    rt.graphs = graphs if isinstance(graphs, dict) else {"curiosity.investigate": graphs}
    rt.active = {}
    rt._wake = asyncio.Event()
    rt._step_recovery_tried = {}
    rt._local_retries = set()
    rt._local_paused_runs = set()
    rt._hints = set()
    rt._checked = {}
    rt._body_yielded = {}
    rt._body_yield_checked = set()
    rt._bus_cancel_calls = []
    rt._release_calls = []

    @asynccontextmanager
    async def _claim(_run_id: str):
        yield True

    async def _release(state: dict, reason: str) -> dict:
        rt._release_calls.append((state.get("run_id"), reason))
        return {"lease": None, "hold": None}

    async def _open_yield(_state: dict) -> bool:
        return False

    async def _hold_ready(run_id: str, state: dict) -> bool:
        if hold_ready_fn is not None:
            return await hold_ready_fn(run_id, state)
        return True

    async def _cancel_harness(state: dict, reason: str) -> None:
        rt._bus_cancel_calls.append((state.get("run_id"), reason))

    rt.claim = _claim
    rt.release = _release
    rt._open_yield = _open_yield
    rt._hold_ready = _hold_ready
    rt._cancel_harness = _cancel_harness
    rt.now = lambda: T0
    rt._driver_deadline = lambda _wf, _st: None
    rt._checkpoint_brief = lambda _wf, brief: brief
    rt._carry_past_deadline = lambda _wf, _st: False
    rt._graph_for = lambda wf: rt.graphs[wf or "curiosity.investigate"]
    rt.config = lambda run_id: {"configurable": {"thread_id": run_id}}

    async def _terminal(run_id: str, status: str, state: dict, *, workflow: str = "curiosity.investigate") -> None:
        rt._local_retries.discard(run_id)
        rt._local_paused_runs.discard(run_id)
        await store.finish_projection(run_id, status, {"workflow": workflow, "step2_done": bool(state.get("step2_done"))})

    rt._terminal = _terminal
    return rt, runner


def _req(run_id: str, workflow: str = "curiosity.investigate") -> dict[str, Any]:
    return {
        "run_id": run_id,
        "workflow": workflow,
        "correlation_id": str(uuid4()),
        "brief": {"session_id": f"sess-{run_id}"},
        "admission": {"resource": "llm.route.agent", "priority": "background"},
        "requested_at": T0.isoformat(),
    }


def _two_step_graph(
    saver: InMemorySaver,
    calls: dict[str, int],
    *,
    entered_step2: asyncio.Event | None = None,
    hold_step2: asyncio.Event | None = None,
    fail_step2_once: list[bool] | None = None,
):
    async def step1(state: _StepState) -> dict[str, Any]:
        calls["step1"] += 1
        return {"step1_done": True, "status": "running"}

    async def step2(state: _StepState) -> dict[str, Any]:
        if entered_step2 is not None and not entered_step2.is_set():
            entered_step2.set()
            if hold_step2 is not None:
                await hold_step2.wait()
        if fail_step2_once and fail_step2_once[0]:
            fail_step2_once[0] = False
            raise RuntimeError("transient_postgres_error")
        calls["step2"] += 1
        return {"step2_done": True, "status": "completed"}

    g = StateGraph(_StepState)
    g.add_node("step1", step1)
    g.add_node("step2", step2)
    g.add_edge(START, "step1")
    g.add_edge("step1", "step2")
    g.add_edge("step2", END)
    return g.compile(checkpointer=saver)


def _work_node_graph(
    saver: InMemorySaver,
    *,
    work_node: str,
    include_retry_wait: bool,
    calls: dict[str, int],
    entered_work: asyncio.Event | None = None,
    hold_work: asyncio.Event | None = None,
    interrupt_on_wait: list[bool] | None = None,
    fail_request_once: list[bool] | None = None,
):
    """Realistic admitted workflow graph with resource_request -> resource_wait -> <work_node> -> finish,
    exercising AdmissionRuntime._recover's real WORK_NODES branch (as_node='retry_wait' for
    DEFAULT_WORKFLOW, as_node='resource_request' for non-default workflows)."""

    async def retry_wait(state: _StepState) -> dict[str, Any]:
        return {"status": "retrying"}

    async def resource_request(state: _StepState) -> dict[str, Any]:
        if fail_request_once and fail_request_once[0]:
            fail_request_once[0] = False
            raise RuntimeError("transient_pool_error")
        calls["resource_request"] = calls.get("resource_request", 0) + 1
        return {"hold": {"lease_id": "dead-lease-1", "request_id": "req-1"}, "status": "waiting_resource"}

    async def resource_wait(state: _StepState) -> dict[str, Any]:
        if interrupt_on_wait and interrupt_on_wait[0]:
            interrupt_on_wait[0] = False
            interrupt({"waiting": "pool"})
        calls["resource_wait"] = calls.get("resource_wait", 0) + 1
        return {"lease": _valid_hold_ref(state["run_id"]), "status": "running"}

    async def work(state: _StepState) -> dict[str, Any]:
        if entered_work is not None and not entered_work.is_set():
            entered_work.set()
            if hold_work is not None:
                await hold_work.wait()
        calls[work_node] = calls.get(work_node, 0) + 1
        return {"lease": None, "step2_done": True, "status": "completed"}

    g = StateGraph(_StepState)
    if include_retry_wait:
        g.add_node("retry_wait", retry_wait)
        g.add_edge("retry_wait", "resource_request")
    g.add_node("resource_request", resource_request)
    g.add_node("resource_wait", resource_wait)
    g.add_node(work_node, work)
    g.add_edge(START, "resource_request")
    g.add_edge("resource_request", "resource_wait")
    g.add_edge("resource_wait", work_node)
    g.add_edge(work_node, END)
    return g.compile(checkpointer=saver)


def test_kill_between_two_steps_resumes_finishes_once_and_publishes_resumed_from_node():
    """Issue #5335 core acceptance check: kill between step1 and step2 -> fresh runtime resumes
    at step2 without re-running step1, finishes once, and publishes a DurableRunStateV1 row with
    status='resumed' and resumed_from_node='step2'."""

    async def scenario():
        saver = InMemorySaver()
        store = _FakeStore()
        calls = {"step1": 0, "step2": 0}
        entered, hold = asyncio.Event(), asyncio.Event()
        graph1 = _two_step_graph(saver, calls, entered_step2=entered, hold_step2=hold)
        rt1, _ = _make_runtime(store, graph1)

        req = _req("run-kill-between-steps")
        await store.submit(req)

        # Process 1 completes step1 (checkpointed with next=('step2',)) and is killed entering step2.
        task = asyncio.create_task(rt1._drive(await store.get_run(req["run_id"])))
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert calls == {"step1": 1, "step2": 0}
        assert (await store.get_run(req["run_id"]))["terminal"] is None
        snap = await graph1.aget_state(rt1.config(req["run_id"]))
        assert snap.next == ("step2",)

        # Process 2 boots on the same checkpointer and drives the run to completion.
        graph2 = _two_step_graph(saver, calls)
        rt2, runner2 = _make_runtime(store, graph2)
        await rt2._drive(await store.get_run(req["run_id"]))
        await rt2._publish_outbox()
        # Re-running outbox publish is idempotent (acked).
        await rt2._publish_outbox()

        assert calls == {"step1": 1, "step2": 1}  # step1 NOT re-run; finishes ONCE
        assert (await store.get_run(req["run_id"]))["terminal"] == "completed"

        state_events = [m for _, kind, m in runner2.published if kind == DURABLE_RUN_STATE_KIND]
        assert len(state_events) == 2
        resumed_ev, completed_ev = state_events
        assert isinstance(resumed_ev, DurableRunStateV1)
        assert resumed_ev.status == "resumed"
        assert resumed_ev.node == "step2"
        assert resumed_ev.resumed_from_node == "step2"
        assert resumed_ev.detail["reason"] == "checkpoint_restart"
        assert resumed_ev.detail["boot_id"] == rt2._runtime_boot_id()
        assert resumed_ev.detail["boot_id"] != rt1._runtime_boot_id()
        assert isinstance(completed_ev, DurableRunStateV1)
        assert completed_ev.status == "completed"
        assert completed_ev.resumed_from_node is None

    asyncio.run(scenario())


def test_fresh_run_and_routine_interrupt_wakes_do_not_emit_spurious_resumed_from_node():
    """A brand-new run and routine resource_wait / retry_wait / image_wait interrupt wakes must NOT
    write fake resumed_from_node rows into substrate_durable_run_state."""

    async def scenario():
        saver = InMemorySaver()
        store = _FakeStore()
        calls = {"step1": 0, "step2": 0}
        graph = _two_step_graph(saver, calls)
        rt, runner = _make_runtime(store, graph)

        # 1. Clean fresh run -> only completed DurableRunStateV1.
        req = _req("run-fresh-ok")
        await store.submit(req)
        await rt._drive(await store.get_run(req["run_id"]))
        await rt._publish_outbox()
        state_events = [m for _, kind, m in runner.published if kind == DURABLE_RUN_STATE_KIND]
        assert [e.status for e in state_events] == ["completed"]
        assert all(e.resumed_from_node is None for e in state_events)

        # 2. Routine interrupt wakes for resource_wait, retry_wait, and image_wait.
        for wait_node_name in ("resource_wait", "retry_wait", "image_wait"):
            async def prep(state: _StepState) -> dict[str, Any]:
                return {"retry_at": (T0 - timedelta(seconds=1)).isoformat(), "status": "waiting"}

            async def wait_node(state: _StepState) -> dict[str, Any]:
                interrupt({"waiting": True})
                return {"status": "completed", "step2_done": True}

            g_wait = StateGraph(_StepState)
            g_wait.add_node("prep", prep)
            g_wait.add_node(wait_node_name, wait_node)
            g_wait.add_edge(START, "prep")
            g_wait.add_edge("prep", wait_node_name)
            g_wait.add_edge(wait_node_name, END)
            rt_w, runner_w = _make_runtime(store, g_wait.compile(checkpointer=InMemorySaver()))
            req_w = _req(f"run-routine-{wait_node_name}")
            await store.submit(req_w)
            await rt_w._drive(await store.get_run(req_w["run_id"]))  # hits interrupt
            await rt_w._drive(await store.get_run(req_w["run_id"]))  # routine wake -> completes
            await rt_w._publish_outbox()
            wait_states = [m for _, kind, m in runner_w.published if kind == DURABLE_RUN_STATE_KIND]
            assert [e.status for e in wait_states] == ["completed"], wait_node_name
            assert all(e.resumed_from_node is None for e in wait_states), wait_node_name
            if wait_node_name != "image_wait":
                res_events = [
                    m for _, kind, m in runner_w.published
                    if kind == RESOURCE_EVENT_KIND and m.event == "run.resumed"
                ]
                assert len(res_events) == 1 and "resumed_from_node" not in res_events[0].detail

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("workflow", "work_node", "include_retry_wait"),
    [
        ("curiosity.investigate", "harness_turn", True),   # DEFAULT_WORKFLOW -> as_node="retry_wait"
        ("reading.turn", "reading_turn", False),           # non-default -> as_node="resource_request"
    ],
)
def test_mid_work_node_recovery_exercises_real_work_nodes_and_hold_ref(
    workflow: str, work_node: str, include_retry_wait: bool
):
    """Review M3: killing a worker mid-work-node while holding a valid hold ref triggers _recover's
    WORK_NODES branch (_cancel_harness + turn_fence + aupdate_state as_node='retry_wait'|'resource_request'),
    re-enters resource_wait interrupt, wakes cleanly, and publishes exactly ONE resumed_from_node row."""

    async def scenario():
        saver = InMemorySaver()
        store = _FakeStore()
        calls: dict[str, int] = {}
        entered, hold = asyncio.Event(), asyncio.Event()
        graph1 = _work_node_graph(
            saver,
            work_node=work_node,
            include_retry_wait=include_retry_wait,
            calls=calls,
            entered_work=entered,
            hold_work=hold,
        )
        rt1, _ = _make_runtime(store, {workflow: graph1})
        req = _req(f"run-work-recover-{work_node}", workflow=workflow)
        await store.submit(req)

        # Process 1 acquires lease in resource_wait and is killed mid-work-node.
        task = asyncio.create_task(rt1._drive(await store.get_run(req["run_id"])))
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert calls.get(work_node, 0) == 0

        # Process 2 boots: _recover fences the dead hold, rewinds to resource_request/resource_wait,
        # emits ONE resumed_from_node row for the recovered work node, and pauses at resource_wait interrupt.
        interrupt_once = [True]
        graph2 = _work_node_graph(
            saver,
            work_node=work_node,
            include_retry_wait=include_retry_wait,
            calls=calls,
            interrupt_on_wait=interrupt_once,
        )
        rt2, runner2 = _make_runtime(store, {workflow: graph2})
        await rt2._drive(await store.get_run(req["run_id"]))
        assert rt2._bus_cancel_calls == [(req["run_id"], "worker_recovery")]
        snap_mid = await graph2.aget_state(rt2.config(req["run_id"]))
        assert snap_mid.values.get("turn_fence") == 1
        assert snap_mid.next == ("resource_wait",)
        assert any(t.interrupts for t in snap_mid.tasks)

        # Tick 2 wakes resource_wait (routine grant) and completes the work node without emitting a 2nd resumed row.
        await rt2._drive(await store.get_run(req["run_id"]))
        await rt2._publish_outbox()

        assert calls[work_node] == 1
        state_events = [m for _, kind, m in runner2.published if kind == DURABLE_RUN_STATE_KIND]
        assert [e.status for e in state_events] == ["resumed", "completed"]
        assert state_events[0].resumed_from_node == work_node
        assert state_events[0].node == work_node
        assert state_events[0].detail["reason"] == "worker_recovery"
        assert state_events[0].workflow == workflow

    asyncio.run(scenario())


def test_step_uncommitted_recovery_publishes_resumed_from_node():
    """Review M3: an uncommitted checkpoint (snap.next == (), non-terminal status, pending task)
    publishes DurableRunStateV1(status='resumed', resumed_from_node=<task.name>, reason='step_uncommitted')."""

    async def scenario():
        store = _FakeStore()
        req = _req("run-uncommitted-step")
        await store.submit(req)

        class _UncommittedGraph:
            def __init__(self) -> None:
                self.step = 0

            async def aget_state(self, cfg):
                if self.step == 0:
                    return SimpleNamespace(
                        values={
                            "run_id": req["run_id"],
                            "correlation_id": req["correlation_id"],
                            "status": "retrying",
                            "attempt": 1,
                        },
                        next=(),
                        tasks=(SimpleNamespace(name="harness_turn", interrupts=()),),
                        config={"configurable": {"checkpoint_id": "ckpt-uncommitted-1"}},
                    )
                return SimpleNamespace(
                    values={
                        "run_id": req["run_id"],
                        "correlation_id": req["correlation_id"],
                        "status": "completed",
                        "step2_done": True,
                    },
                    next=(),
                    tasks=(),
                    config={"configurable": {"checkpoint_id": "ckpt-done-2"}},
                )

            async def astream(self, _resume, _cfg, **_kw):
                self.step = 1
                yield {"harness_turn": {"status": "completed"}}

        rt, runner = _make_runtime(store, _UncommittedGraph())
        await rt._drive(await store.get_run(req["run_id"]))
        await rt._publish_outbox()

        state_events = [m for _, kind, m in runner.published if kind == DURABLE_RUN_STATE_KIND]
        assert [e.status for e in state_events] == ["resumed", "completed"]
        assert state_events[0].resumed_from_node == "harness_turn"
        assert state_events[0].detail["reason"] == "step_uncommitted"

    asyncio.run(scenario())


def test_same_process_resume_failed_and_operator_pause_resume_do_not_emit_fake_restart():
    """Review M1:
    1. Same-process transient exception retry (_resume_failed) does NOT emit status='resumed'.
    2. _recover followed by _resume_failed at the same post-recovery checkpoint emits at most ONE
       resumed row (keyed by run_id:resumed:ckpt_id).
    3. Same-process operator control('pause') -> control('resume') does NOT emit status='resumed'.
    """

    async def scenario():
        # --- Case 1: same-process _resume_failed transient retry ---
        saver1 = InMemorySaver()
        store1 = _FakeStore()
        calls1 = {"step1": 0, "step2": 0}
        graph1 = _two_step_graph(saver1, calls1, fail_step2_once=[True])
        rt1, runner1 = _make_runtime(store1, graph1)
        req1 = _req("run-local-retry")
        await store1.submit(req1)

        await rt1._drive(await store1.get_run(req1["run_id"]))  # step1 ok, step2 raises -> _resume_failed
        assert calls1 == {"step1": 1, "step2": 0}
        await rt1._drive(await store1.get_run(req1["run_id"]))  # same-process retry succeeds
        await rt1._publish_outbox()
        assert calls1 == {"step1": 1, "step2": 1}
        states1 = [m for _, kind, m in runner1.published if kind == DURABLE_RUN_STATE_KIND]
        assert [e.status for e in states1] == ["completed"]

        # --- Case 2: _recover + _resume_failed at C_rec -> still exactly ONE resumed row ---
        saver2 = InMemorySaver()
        store2 = _FakeStore()
        calls2: dict[str, int] = {}
        entered2, hold2 = asyncio.Event(), asyncio.Event()
        g2a = _work_node_graph(
            saver2, work_node="harness_turn", include_retry_wait=True,
            calls=calls2, entered_work=entered2, hold_work=hold2,
        )
        rt2a, _ = _make_runtime(store2, {"curiosity.investigate": g2a})
        req2 = _req("run-recover-then-retry")
        await store2.submit(req2)
        t2 = asyncio.create_task(rt2a._drive(await store2.get_run(req2["run_id"])))
        await asyncio.wait_for(entered2.wait(), timeout=2.0)
        t2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t2

        # Process 2 recovers harness_turn -> writes C_rec -> resource_request fails once -> _resume_failed
        g2b = _work_node_graph(
            saver2, work_node="harness_turn", include_retry_wait=True,
            calls=calls2, fail_request_once=[True],
        )
        rt2b, runner2b = _make_runtime(store2, {"curiosity.investigate": g2b})
        await rt2b._drive(await store2.get_run(req2["run_id"]))  # recovers, then fails in resource_request
        await rt2b._drive(await store2.get_run(req2["run_id"]))  # same-process retry -> completes
        await rt2b._publish_outbox()
        states2 = [m for _, kind, m in runner2b.published if kind == DURABLE_RUN_STATE_KIND]
        assert [e.status for e in states2] == ["resumed", "completed"]
        assert states2[0].resumed_from_node == "harness_turn"

        # --- Case 3: operator control('pause') -> control('resume') ---
        saver3 = InMemorySaver()
        store3 = _FakeStore()
        calls3 = {"step1": 0, "step2": 0}
        entered3, hold3 = asyncio.Event(), asyncio.Event()
        g3 = _two_step_graph(saver3, calls3, entered_step2=entered3, hold_step2=hold3)
        rt3, runner3 = _make_runtime(store3, g3)
        req3 = _req("run-operator-pause")
        await store3.submit(req3)

        async def _fake_status(_rid: str) -> dict[str, Any]:
            return {"run_id": _rid}

        rt3.status = _fake_status
        t3 = asyncio.create_task(rt3._drive(await store3.get_run(req3["run_id"])))
        rt3.active[req3["run_id"]] = t3
        await asyncio.wait_for(entered3.wait(), timeout=2.0)
        await rt3.control(req3["run_id"], "pause")
        rt3.active.pop(req3["run_id"], None)
        # While paused, _drive returns early without consuming _local_paused_runs.
        await rt3._drive(await store3.get_run(req3["run_id"]))
        # Operator resumes; unblock step2 and finish.
        hold3.set()
        await rt3.control(req3["run_id"], "resume")
        await rt3._drive(await store3.get_run(req3["run_id"]))
        await rt3._publish_outbox()
        assert calls3 == {"step1": 1, "step2": 1}
        states3 = [m for _, kind, m in runner3.published if kind == DURABLE_RUN_STATE_KIND]
        assert [e.status for e in states3] == ["completed"]

    asyncio.run(scenario())


def test_publish_outbox_preserves_per_run_order_on_partial_failure():
    """Review M2: if run.resumed fails to publish (on either state_channel or RESOURCE_EVENT_CHANNEL),
    run.completed for the same run_id must NOT overtake it; other runs still drain normally."""

    async def scenario():
        store = _FakeStore()
        req_a = _req("run-order-a")
        req_b = _req("run-order-b")
        await store.submit(req_a)
        await store.submit(req_b)

        await store.record_event(
            req_a["run_id"],
            "run.resumed",
            {"node": "step2", "resumed_from_node": "step2", "reason": "checkpoint_restart"},
            event_id=f"{req_a['run_id']}:resumed:ckpt-1",
        )
        await store.finish_projection(req_a["run_id"], "completed", {"workflow": "curiosity.investigate"})
        await store.finish_projection(req_b["run_id"], "completed", {"workflow": "curiosity.investigate"})

        # Pass 1: fail state_channel publish for run_a's resumed event.
        mode = {"step": "fail_state"}

        def fail_pred(channel: str, kind: str, model: Any) -> bool:
            if model.run_id != req_a["run_id"]:
                return False
            if mode["step"] == "fail_state" and kind == DURABLE_RUN_STATE_KIND and model.status == "resumed":
                return True
            if mode["step"] == "fail_resource" and kind == RESOURCE_EVENT_KIND and model.event == "run.resumed":
                return True
            return False

        rt, runner = _make_runtime(store, {}, fail_predicate=fail_pred)
        await rt._publish_outbox()

        # run_b completed drained, run_a emitted NOTHING (completed did not overtake resumed).
        a_states = [m for _, k, m in runner.published if k == DURABLE_RUN_STATE_KIND and m.run_id == req_a["run_id"]]
        b_states = [m for _, k, m in runner.published if k == DURABLE_RUN_STATE_KIND and m.run_id == req_b["run_id"]]
        assert a_states == []
        assert [e.status for e in b_states] == ["completed"]

        # Pass 2: state_channel succeeds for run_a's resumed, RESOURCE_EVENT_CHANNEL fails -> completed STILL waits.
        mode["step"] = "fail_resource"
        await rt._publish_outbox()
        a_states = [m for _, k, m in runner.published if k == DURABLE_RUN_STATE_KIND and m.run_id == req_a["run_id"]]
        assert [e.status for e in a_states] == ["resumed"]

        # Pass 3: everything succeeds -> resumed re-publishes with identical entry_id (sql-writer PK dedupe),
        # followed strictly by completed.
        mode["step"] = "ok"
        await rt._publish_outbox()
        a_states = [m for _, k, m in runner.published if k == DURABLE_RUN_STATE_KIND and m.run_id == req_a["run_id"]]
        assert [e.status for e in a_states] == ["resumed", "resumed", "completed"]
        assert a_states[0].entry_id == a_states[1].entry_id == f"{req_a['run_id']}:resumed:ckpt-1:state"
        assert a_states[-1].status == "completed"
        assert await store.pending_outbox() == []

    asyncio.run(scenario())


def test_empty_checkpoint_id_still_suppresses_same_process_retry_and_stamps_boot_id():
    """Orion R1 Q2 & Q4: even if a checkpointer returns an empty checkpoint_id, _ckpt_key falls back
    deterministically so same-process _resume_failed retries stay suppressed and never collapse to
    a bare '{run_id}:resumed:' key."""

    async def scenario():
        store = _FakeStore()
        req = _req("run-empty-ckpt")
        await store.submit(req)

        class _EmptyCkptGraph:
            def __init__(self) -> None:
                self.failed_once = False
                self.done = False

            async def aget_state(self, _cfg):
                if self.done:
                    return SimpleNamespace(
                        values={"run_id": req["run_id"], "correlation_id": req["correlation_id"], "status": "completed", "step2_done": True},
                        next=(),
                        tasks=(),
                        config={},   # no "configurable" at all: a missing key must not raise inside _drive
                    )
                return SimpleNamespace(
                    values={"run_id": req["run_id"], "correlation_id": req["correlation_id"], "status": "running", "attempt": 1},
                    next=("step2",),
                    tasks=(),
                    config={"configurable": {"checkpoint_id": ""}},
                )

            async def astream(self, _resume, _cfg, **_kw):
                if not self.failed_once:
                    self.failed_once = True
                    raise RuntimeError("transient_db_blip")
                self.done = True
                yield {"step2": {"status": "completed"}}

        g = _EmptyCkptGraph()
        rt, runner = _make_runtime(store, g)
        # First tick: pre-existing checkpoint with empty checkpoint_id resumes (1 resumed row with fallback key + boot_id)
        # and then fails transiently in step2 -> _resume_failed records fallback ckpt_key.
        await rt._drive(await store.get_run(req["run_id"]))
        # Second tick in the SAME process: suppressed by _local_retries even with empty checkpoint_id!
        await rt._drive(await store.get_run(req["run_id"]))
        await rt._publish_outbox()

        states = [m for _, k, m in runner.published if k == DURABLE_RUN_STATE_KIND]
        assert [s.status for s in states] == ["resumed", "completed"]
        assert states[0].entry_id == f"{req['run_id']}:resumed:next:step2:1:{rt._runtime_boot_id()}:state"
        assert states[0].detail["boot_id"] == rt._runtime_boot_id()
        assert (states[0].detail["checkpoint_id"], states[0].detail["checkpoint_id_source"]) == ("", "next+attempt+boot")

        # A second restart at the same node and attempt is another boot: its row is not swallowed.
        g.failed_once, g.done, store.runs[req["run_id"]]["terminal"] = False, False, None
        rt2, runner2 = _make_runtime(store, g)
        await rt2._drive(await store.get_run(req["run_id"]))
        await rt2._publish_outbox()
        [again] = [m for _, k, m in runner2.published if k == DURABLE_RUN_STATE_KIND]
        assert again.status == "resumed" and again.detail["boot_id"] == rt2._runtime_boot_id() != rt._runtime_boot_id()

    asyncio.run(scenario())


@pytest.mark.parametrize("workflow, work_node, include_retry_wait",
                         [("curiosity.investigate", "harness_turn", True), ("reading.turn", "reading_turn", False)])
def test_failure_under_a_lease_is_a_retry_and_an_unwritten_restart_trace_is_still_owed(
        workflow: str, work_node: str, include_retry_wait: bool):
    """1. A PoolTimeout while the checkpoint names a lease: the next tick runs _recover in the SAME
    process, on a new checkpoint. That is a retry, not a restart -> no resumed row.
    2. A real restart whose trace write itself fails: the next tick still writes the one row."""

    async def scenario():
        store, calls = _FakeStore(), {}
        graph = _work_node_graph(InMemorySaver(), work_node=work_node, include_retry_wait=include_retry_wait,
                                 calls=calls)
        rt, runner = _make_runtime(store, {workflow: graph})
        real, fail_on = store.record_event, ["resource_wait"]

        async def flaky(run_id, event, detail, *, event_id=None):
            if fail_on and detail.get("node") == fail_on[0]:
                fail_on.pop()
                raise RuntimeError("PoolTimeout")
            return await real(run_id, event, detail, event_id=event_id)

        store.record_event = flaky
        req = _req("run-timeout-under-lease", workflow=workflow)
        await store.submit(req)
        await rt._drive(await store.get_run(req["run_id"]))
        assert not fail_on and (await graph.aget_state(rt.config(req["run_id"]))).values["lease"]
        await rt._drive(await store.get_run(req["run_id"]))
        await rt._publish_outbox()
        assert [m.status for _, k, m in runner.published if k == DURABLE_RUN_STATE_KIND] == ["completed"]

        # 2. Killed mid-work, restarted, and the restart's own trace write fails once.
        saver, entered, hold = InMemorySaver(), asyncio.Event(), asyncio.Event()
        kw = dict(work_node=work_node, include_retry_wait=include_retry_wait, calls={})
        rt1, _ = _make_runtime(store, {workflow: _work_node_graph(saver, entered_work=entered, hold_work=hold, **kw)})
        req = _req("run-trace-write-fails", workflow=workflow)
        await store.submit(req)
        task = asyncio.create_task(rt1._drive(await store.get_run(req["run_id"])))
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        rt2, runner2 = _make_runtime(store, {workflow: _work_node_graph(saver, **kw)})
        fail_on.append(work_node)
        await rt2._drive(await store.get_run(req["run_id"]))
        assert not fail_on
        await rt2._drive(await store.get_run(req["run_id"]))
        await rt2._publish_outbox()
        rows = [m for _, k, m in runner2.published if k == DURABLE_RUN_STATE_KIND and m.run_id == req["run_id"]]
        assert [r.status for r in rows] == ["resumed", "completed"]
        # _recover dropped the lease on the first attempt; the owed row still names the dead node.
        assert (rows[0].resumed_from_node, rows[0].detail["reason"]) == (work_node, "worker_recovery")

    asyncio.run(scenario())


def test_a_failed_trace_write_does_not_use_up_the_one_uncommitted_step_recovery():
    """The recovery of an uncommitted step is tried once per checkpoint. A PoolTimeout on the trace write
    comes before the try, so it must not count as one: the run used to end graph_ended_nonterminal."""

    async def scenario():
        store, req, ran = _FakeStore(), _req("run-uncommitted-write-fails"), []
        await store.submit(req)

        class _Graph:
            async def aget_state(self, _cfg):
                done = bool(ran)
                return SimpleNamespace(
                    values={"run_id": req["run_id"], "correlation_id": req["correlation_id"], "attempt": 1,
                            "status": "completed" if done else "retrying"},
                    next=(), tasks=() if done else (SimpleNamespace(name="harness_turn", interrupts=()),),
                    config={"configurable": {"checkpoint_id": "c2" if done else "c1"}})

            async def aupdate_state(self, *_a, **_kw):
                return None

            async def astream(self, *_a, **_kw):
                ran.append(1)
                yield {"harness_turn": {}}

        rt, runner = _make_runtime(store, _Graph())
        real, fail = store.record_event, [True]

        async def flaky(run_id, event, detail, *, event_id=None):
            if fail and detail.get("resumed_from_node"):
                fail.pop()
                raise RuntimeError("PoolTimeout")
            return await real(run_id, event, detail, event_id=event_id)

        store.record_event = flaky
        await rt._drive(await store.get_run(req["run_id"]))
        await rt._drive(await store.get_run(req["run_id"]))
        await rt._publish_outbox()
        rows = [m for _, k, m in runner.published if k == DURABLE_RUN_STATE_KIND]
        assert not fail and ran == [1]
        assert [r.status for r in rows] == ["resumed", "completed"]
        assert (rows[0].resumed_from_node, rows[0].detail["reason"]) == ("harness_turn", "step_uncommitted")

    asyncio.run(scenario())


def test_reads_that_fail_before_the_graph_runs_do_not_look_like_a_restart():
    """Two reads sit outside _drive's try: the one after a new run's first checkpoint, and the ones around
    _recover when an operator resumes a paused run. Either failing makes the next tick a retry."""

    async def scenario():
        # A brand-new run: its first checkpoint is saved, then the read of it fails.
        store = _FakeStore()
        graph = _two_step_graph(InMemorySaver(), {"step1": 0, "step2": 0})
        rt, runner = _make_runtime(store, graph)
        req = _req("run-fresh-read-fails")
        await store.submit(req)
        real_get, reads = graph.aget_state, []

        async def flaky_get(cfg):
            reads.append(1)
            if len(reads) == 2:
                raise RuntimeError("PoolTimeout")
            return await real_get(cfg)

        graph.aget_state = flaky_get
        with pytest.raises(RuntimeError):
            await rt._drive(await store.get_run(req["run_id"]))
        await rt._drive(await store.get_run(req["run_id"]))
        await rt._publish_outbox()
        assert [m.status for _, k, m in runner.published if k == DURABLE_RUN_STATE_KIND] == ["completed"]

        # Paused mid-turn, resumed by the operator, and _recover fails once.
        entered, hold = asyncio.Event(), asyncio.Event()
        graph = _work_node_graph(InMemorySaver(), work_node="harness_turn", include_retry_wait=True, calls={},
                                 entered_work=entered, hold_work=hold)
        rt, runner = _make_runtime(store, graph)
        req = _req("run-pause-recover-fails")
        await store.submit(req)
        task = asyncio.create_task(rt._drive(await store.get_run(req["run_id"])))
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        rt._paused_runs().add(req["run_id"])
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        hold.set()
        real_recover, fail = rt._recover, [True]

        async def flaky_recover(*args):
            if fail:
                fail.pop()
                raise RuntimeError("PoolTimeout")
            return await real_recover(*args)

        rt._recover = flaky_recover
        with pytest.raises(RuntimeError):
            await rt._drive(await store.get_run(req["run_id"]))
        await rt._drive(await store.get_run(req["run_id"]))
        await rt._publish_outbox()
        assert [m.status for _, k, m in runner.published if k == DURABLE_RUN_STATE_KIND] == ["completed"]

    asyncio.run(scenario())
