"""Durable-runs treats a car-session yield as an in-place pause, and credits the wait."""
from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from app.admission_runtime import DEFAULT_WORKFLOW
from app.admitted_graph import GRANTED, WAITING, HoldYielded, WorkflowDeadline
from app.pool_hold import BODY_SESSION
from orion.gpu_pool.body_session import extend_iso_deadline
from test_urgent_preemption import LEASE, NOW, Holds, Store, _held_state, _reply, bare_runtime


def test_a_grant_after_the_yield_extends_the_admission_deadline_once():
    async def scenario():
        deadline = (NOW + timedelta(seconds=900)).isoformat()
        state = {"run_id": "study-001", "hold": {"lease_id": "hold-1", "request_id": "r"},
                 "admission": {"deadline_at": deadline}}
        rt = bare_runtime(Holds(status=[
            _reply("queued", reason=BODY_SESSION),
            _reply("queued", reason=BODY_SESSION),
            _reply("granted"),
        ]))
        outcome, first = await rt.lease(dict(state))
        assert outcome == WAITING and first["hold"]["yielded_at"]
        rt.now = lambda: NOW + timedelta(seconds=30)
        outcome, second = await rt.lease({**state, "hold": first["hold"]})
        assert outcome == WAITING and second["hold"]["yielded_at"] == first["hold"]["yielded_at"]
        assert rt.store.names().count("run.yielded") == 1
        rt.now = lambda: NOW + timedelta(seconds=120)
        outcome, granted = await rt.lease({**state, "hold": second["hold"]})
        assert outcome == GRANTED
        assert granted["admission"]["deadline_at"] == extend_iso_deadline(
            deadline, first["hold"]["yielded_at"], NOW + timedelta(seconds=120))
        assert "yielded_at" not in granted["hold"]
        assert "run.yield_resumed" in rt.store.names()
        assert "run.preempted" not in rt.store.names()
    asyncio.run(scenario())


def test_release_of_a_yielded_hold_keeps_it_and_records_the_yield():
    async def scenario():
        rt = bare_runtime(Holds(status=_reply("queued", reason=BODY_SESSION)))
        update = await rt.release(_held_state(), BODY_SESSION, keep_requeued=True)
        assert update["lease"] is None and update["hold"]["lease_id"] == "hold-1"
        assert update["hold"]["yielded_at"]
        assert "run.yielded" in rt.store.names()
        assert "run.preempted" not in rt.store.names()
        assert rt.holds.released == []
    asyncio.run(scenario())


def test_a_requeued_body_session_is_hold_yielded_not_a_preempt():
    rt = bare_runtime(Holds(status=_reply("queued", reason=BODY_SESSION)))
    exc = rt._taken_back(LEASE, _reply("queued", reason=BODY_SESSION), {})
    assert type(exc) is HoldYielded and exc.release_reason == BODY_SESSION


def test_the_requeue_wait_accepts_body_session():
    async def scenario():
        rt = bare_runtime(Holds(status=_reply("queued", reason=BODY_SESSION)))
        assert await rt._await_requeue("hold-1", _reply("recall", reason=BODY_SESSION))
    asyncio.run(scenario())


def _past_deadline_state(*, yielded: bool):
    state = _held_state()
    state["admission"] = {"deadline_at": (NOW - timedelta(seconds=5)).isoformat()}
    state["brief"] = {"timeout_sec": 30}
    if yielded:
        state["hold"] = {**state["hold"], "yielded_at": (NOW - timedelta(seconds=30)).isoformat()}
    return state


def test_a_yielded_run_is_not_failed_on_the_old_admission_deadline():
    async def scenario():
        rt = bare_runtime(Holds([_reply("granted")]))
        assert (await rt.guard(_past_deadline_state(yielded=True)))["lease_id"] == "hold-1"
        ran = []

        async def node(state):
            ran.append(state["run_id"])
            return "ok"

        assert await rt.execute(_past_deadline_state(yielded=True), node) == "ok"
        assert ran == ["study-001"]
    asyncio.run(scenario())


def test_a_run_past_its_deadline_with_no_yield_still_fails():
    async def scenario():
        rt = bare_runtime(Holds([_reply("granted")]))
        with pytest.raises(WorkflowDeadline):
            await rt.guard(_past_deadline_state(yielded=False))
        rt2 = bare_runtime(Holds([_reply("granted")]))
        with pytest.raises(WorkflowDeadline):
            await rt2.execute(_past_deadline_state(yielded=False), lambda state: asyncio.sleep(30))
    asyncio.run(scenario())


class _DriveStore(Store):
    def __init__(self, row):
        super().__init__()
        self.row = row

    async def touch(self, run_id):
        return None

    async def get_run(self, run_id):
        return self.row


class _Snap:
    def __init__(self, values):
        self.values = values
        self.next = ("resource_wait",)
        self.tasks = [type("Task", (), {"interrupts": (object(),)})()]
        self.config = {"configurable": {"checkpoint_id": "c"}}


class _Graph:
    def __init__(self, snap):
        self.snap = snap
        self.updates = []

    async def aget_state(self, cfg):
        return self.snap

    async def aupdate_state(self, cfg, values, as_node=None):
        self.updates.append(as_node)


def _drive_runtime(state):
    row = {"run_id": state["run_id"], "request": {
        "correlation_id": "trace-001", "workflow": DEFAULT_WORKFLOW,
        "brief": state["brief"], "admission": state["admission"], "requested_at": NOW.isoformat(),
    }}
    graph = _Graph(_Snap(state))
    rt = bare_runtime(Holds(), _DriveStore(row))
    rt.graphs = {DEFAULT_WORKFLOW: graph}
    rt.released = []

    @asynccontextmanager
    async def claim(run_id):
        yield True

    async def release(state, reason, keep_requeued=False):
        rt.released.append(reason)
        return {"lease": None, "hold": None}

    async def hold_ready(run_id, state):
        return False

    async def terminal(*args, **kwargs):
        return None

    rt.claim, rt.release, rt._hold_ready, rt._terminal = claim, release, hold_ready, terminal
    rt.config = lambda run_id: {}
    rt.graph = graph
    return rt


def test_the_driver_does_not_fail_a_yielded_run_whose_deadline_passed():
    async def scenario():
        yielded = _past_deadline_state(yielded=True)
        yielded.pop("lease", None)
        held = _drive_runtime(yielded)
        await held._drive(held.store.row)
        assert held.released == [] and held.graph.updates == []
        plain_state = _past_deadline_state(yielded=False)
        plain_state.pop("lease", None)
        plain = _drive_runtime(plain_state)
        await plain._drive(plain.store.row)
        assert plain.released == ["deadline"] and plain.graph.updates == ["failed"]
    asyncio.run(scenario())


class _YieldHistory(Store):
    """The yield is older than a 40-event window of other rows. A name filter still finds it."""

    def __init__(self, stamped, *, resumed=False):
        super().__init__()
        self.stamped = stamped
        self.resumed = resumed
        self.calls = []

    async def history(self, run_id, limit=200, events=None):
        self.calls.append((limit, events))
        if events:
            rows = [{"event": "run.yielded", "detail": {"yielded_at": self.stamped}}]
            if self.resumed:
                rows.append({"event": "run.yield_resumed", "detail": {"yielded_at": self.stamped}})
            return rows
        return [{"event": "run.heartbeat", "detail": {}} for _ in range(limit)]


def test_an_open_yield_is_read_by_event_name_past_a_40_row_window():
    async def scenario():
        stamped = (NOW - timedelta(minutes=10)).isoformat()
        store = _YieldHistory(stamped)
        rt = bare_runtime(Holds(), store)
        found = await rt._open_yield({"run_id": "study-001", "hold": {"lease_id": "hold-1"}})
        assert found == stamped
        assert store.calls[0][1] == ("run.yielded", "run.yield_resumed")
        closed = _YieldHistory(stamped, resumed=True)
        rt.store = closed
        rt._yield_checked().clear()
        rt._yielded_map().clear()
        assert await rt._open_yield({"run_id": "study-001", "hold": {}}) is None
    asyncio.run(scenario())
