"""Issue #5335: durable admitted runs that resume after a kill/restart publish resumed_from_node
onto ``orion:durable:run:state`` (persisted into ``substrate_durable_run_state`` by sql-writer).

Runs fully in-memory (no external Postgres DSN required) using LangGraph's InMemorySaver and a
faithful fake registry store + outbox.
"""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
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
    lease: dict | None
    hold: dict | None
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
        }

    async def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self.runs.get(run_id)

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


class _FakeRunner:
    def __init__(self) -> None:
        self.published: list[tuple[str, str, Any]] = []

    def _corr_for_admission(self, corr: str) -> str:
        return corr

    async def _publish(self, channel: str, kind: str, model: Any, corr: Any) -> bool:
        self.published.append((channel, kind, model))
        return True


class _FakeSettings:
    state_channel = "orion:durable:run:state"
    resume_max_failures = 5
    resume_min_failure_span_sec = 60.0


def _make_runtime(store: _FakeStore, graph: Any) -> tuple[AdmissionRuntime, _FakeRunner]:
    rt = object.__new__(AdmissionRuntime)
    runner = _FakeRunner()
    rt.store = store
    rt.runner = runner
    rt.settings = _FakeSettings()
    rt.graphs = {"curiosity.investigate": graph}
    rt._step_recovery_tried = {}
    rt._body_yielded = {}
    rt._body_yield_checked = set()
    rt._bus_cancel_calls = []

    @asynccontextmanager
    async def _claim(_run_id: str):
        yield True

    async def _release(_state: dict, _reason: str) -> dict:
        return {"lease": None, "hold": None}

    async def _open_yield(_state: dict) -> bool:
        return False

    async def _hold_ready(_run_id: str, _state: dict) -> bool:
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
    rt._graph_for = lambda wf: rt.graphs[wf]
    rt.config = lambda run_id: {"configurable": {"thread_id": run_id}}

    async def _terminal(run_id: str, status: str, state: dict, *, workflow: str = "curiosity.investigate") -> None:
        await store.finish_projection(run_id, status, {"workflow": workflow, "step2_done": bool(state.get("step2_done"))})

    rt._terminal = _terminal
    return rt, runner


def _req(run_id: str) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "workflow": "curiosity.investigate",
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
    set_lease_in_step1: bool = False,
):
    async def step1(state: _StepState) -> dict[str, Any]:
        calls["step1"] += 1
        out: dict[str, Any] = {"step1_done": True, "status": "running"}
        if set_lease_in_step1:
            out["lease"] = {"lease_id": "dead-lease", "generation": 1}
        return out

    async def step2(state: _StepState) -> dict[str, Any]:
        if entered_step2 is not None and not entered_step2.is_set():
            entered_step2.set()
            if hold_step2 is not None:
                await hold_step2.wait()
        calls["step2"] += 1
        return {"step2_done": True, "status": "completed"}

    g = StateGraph(_StepState)
    g.add_node("step1", step1)
    g.add_node("step2", step2)
    g.add_edge(START, "step1")
    g.add_edge("step1", "step2")
    g.add_edge("step2", END)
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
        assert isinstance(completed_ev, DurableRunStateV1)
        assert completed_ev.status == "completed"
        assert completed_ev.resumed_from_node is None

    asyncio.run(scenario())


def test_fresh_run_and_routine_interrupt_wake_do_not_emit_spurious_resumed_from_node():
    """A brand-new run and a routine resource_wait interrupt wake must NOT write fake
    resumed_from_node rows into substrate_durable_run_state."""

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

        # 2. Routine interrupt wake (resource_wait) -> no resumed_from_node DurableRunStateV1.
        async def wait_node(state: _StepState) -> dict[str, Any]:
            interrupt({"waiting": True})
            return {"status": "completed", "step2_done": True}

        g_wait = StateGraph(_StepState)
        g_wait.add_node("resource_wait", wait_node)
        g_wait.add_edge(START, "resource_wait")
        g_wait.add_edge("resource_wait", END)
        rt_w, runner_w = _make_runtime(store, g_wait.compile(checkpointer=InMemorySaver()))
        req_w = _req("run-routine-wait")
        await store.submit(req_w)
        await rt_w._drive(await store.get_run(req_w["run_id"]))  # hits interrupt
        await rt_w._drive(await store.get_run(req_w["run_id"]))  # routine wake -> completes
        await rt_w._publish_outbox()
        wait_states = [m for _, kind, m in runner_w.published if kind == DURABLE_RUN_STATE_KIND]
        assert [e.status for e in wait_states] == ["completed"]
        assert all(e.resumed_from_node is None for e in wait_states)
        # Routine ResourceEventV1 still emitted without resumed_from_node.
        res_events = [m for _, kind, m in runner_w.published if kind == RESOURCE_EVENT_KIND and m.event == "run.resumed"]
        assert len(res_events) == 1 and "resumed_from_node" not in res_events[0].detail

    asyncio.run(scenario())


def test_mid_work_node_recovery_publishes_resumed_from_node_for_recovered_node():
    """Killing a worker while holding a lease triggers _recover and publishes resumed_from_node
    naming the recovered work node."""

    async def scenario():
        saver = InMemorySaver()
        store = _FakeStore()
        calls = {"step1": 0, "step2": 0}
        entered, hold = asyncio.Event(), asyncio.Event()
        graph1 = _two_step_graph(saver, calls, entered_step2=entered, hold_step2=hold, set_lease_in_step1=True)
        rt1, _ = _make_runtime(store, graph1)

        req = _req("run-mid-lease-crash")
        await store.submit(req)
        # Process 1 finishes step1 (acquiring a lease) and is killed entering step2.
        task = asyncio.create_task(rt1._drive(await store.get_run(req["run_id"])))
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Process 2 boots, sees the dead lease on step2 -> runs _recover -> finishes -> publishes resumed_from_node.
        graph2 = _two_step_graph(saver, calls)
        rt2, runner2 = _make_runtime(store, graph2)
        await rt2._drive(await store.get_run(req["run_id"]))
        await rt2._publish_outbox()

        state_events = [m for _, kind, m in runner2.published if kind == DURABLE_RUN_STATE_KIND]
        resumed = [e for e in state_events if e.status == "resumed"]
        assert len(resumed) == 1
        assert resumed[0].resumed_from_node == "step2"
        assert resumed[0].detail["reason"] == "worker_recovery"
        assert [e.status for e in state_events] == ["resumed", "completed"]

    asyncio.run(scenario())
