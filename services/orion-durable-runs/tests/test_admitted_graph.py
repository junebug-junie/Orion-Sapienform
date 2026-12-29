"""Actual LangGraph interrupts around the curiosity graph, with a fake pool and a fake clock.

The admission deps here model the GPU pool's answers (queued / granted / recalled / refused); the
real pool runtime is exercised end to end in test_pool_hold_runtime_postgres.py and
test_durable_acceptance.py.
"""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1])]

from app.admitted_graph import GONE, GRANTED, REFUSED, WAITING, AdmissionDeps, build_admitted_graph
from app.graph import Deps, finish_detail
from orion.schemas.durable_run import CuriosityTurnResultV1

HOLDER = "durable-runs:study-001"


class World:
    """A pool with one hold: ``queued`` until ``grant()``; ``recall()``/``refuse()`` change it."""

    def __init__(self):
        self.now = datetime(2026, 9, 12, tzinfo=timezone.utc)
        self.pool_status = "queued"
        self.generation = 0
        self.requests = []      # request ids asked for
        self.calls = []         # turn attempts
        self.turn_requests = []
        self.releases = []
        self.guard_status = "granted"
        self.fail = False
        self.events = []

    def grant(self):
        self.pool_status, self.generation = "granted", self.generation + 1

    def ref(self):
        return {"lease_id": "hold-1", "generation": self.generation, "role": "agent-gpu2", "holder": HOLDER}

    async def turn(self, req):
        self.calls.append(req.attempt)
        self.turn_requests.append(req)
        return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id,
                                    text="A grounded study finding." if not self.fail else "", ok=not self.fail)

    async def read(self, run_id):
        return {"graph_readable": True, "hops": [[1, "inspected evidence"]]}

    async def row(self, facts):
        return True

    async def journal(self, entry):
        return entry.entry_id

    async def register(self, state):
        hold = state.get("hold") or {}
        seq = int(state.get("hold_seq") or 0) + (0 if hold else 1)
        request_id = hold.get("request_id") or f"study-001:{seq}"
        self.requests.append(request_id)
        if self.pool_status == "released":
            self.pool_status = "queued"
        return {"status": "waiting_resource", "hold": {"request_id": request_id, "lease_id": "hold-1"}, "hold_seq": seq}

    async def lease(self, state):
        if self.pool_status == "granted":
            return GRANTED, {"status": "admitted", "lease": self.ref(), "hold": state.get("hold")}
        if self.pool_status == "queued":
            return WAITING, {"status": "waiting_resource", "lease": None}
        if self.pool_status == "refused":
            return REFUSED, {"status": "failed", "last_error": "gpu_pool_unavailable:backlog_max_age",
                             "lease": None, "hold": None}
        return GONE, {"status": "waiting_resource", "lease": None, "hold": None}

    async def execute(self, state, node):
        if self.pool_status != "granted" or state["lease"] != self.ref():
            raise RuntimeError("gpu_hold_lost")
        return await node(state)

    async def release(self, state, reason, keep_requeued=False):
        if not state.get("hold") and not state.get("lease"):
            return {"lease": None, "hold": None}   # nothing held: nothing to release (as the runtime)
        if keep_requeued and self.pool_status == "queued":
            return {"lease": None, "hold": state.get("hold")}
        self.releases.append(reason)
        self.pool_status = "released"
        return {"lease": None, "hold": None}

    async def guard(self, state):
        if not state.get("lease"):
            return None
        if self.guard_status == "recall":
            await self.release(state, "recalled")
            return None
        return state["lease"]

    async def event(self, state, name, detail):
        self.events.append((name, detail))

    async def keep(self, state):
        self.events.append(("kept_for_outreach", state["lease"]))

    def graph(self, saver, max_takebacks=0):
        return build_admitted_graph(Deps(self.turn, self.read, self.row, self.journal),
            AdmissionDeps(self.register, self.lease, self.execute, self.release, self.event,
                          now=lambda: self.now, max_attempts=2, guard=self.guard, keep_for_outreach=self.keep,
                          max_takebacks=max_takebacks), saver)


def initial():
    return {"run_id": "study-001", "correlation_id": "trace-001", "attempt": 0,
            "admission": {"resource": "llm.route.agent"},
            "brief": {"prompt": "Study evidence.", "session_id": "curiosity", "timeout_sec": 0.05}}


CFG = {"configurable": {"thread_id": "study-001"}}


def test_wait_is_checkpointed_without_turn_or_timeout_and_restart_resumes_once():
    async def scenario():
        world, saver = World(), InMemorySaver()
        graph = world.graph(saver)
        await asyncio.wait_for(graph.ainvoke(initial(), CFG), 1)
        snap = await graph.aget_state(CFG)
        assert snap.next == ("resource_wait",) and snap.tasks[0].interrupts
        assert snap.values["hold"] == {"request_id": "study-001:1", "lease_id": "hold-1"}
        assert world.calls == [] and world.requests == ["study-001:1"]
        world.now += timedelta(days=2)  # queue is independent of legacy 24h age / 50ms turn timeout
        restarted = world.graph(saver)
        world.grant()
        result = await restarted.ainvoke(Command(resume={"untrusted_grant": "ignored"}), CFG)
        assert result["status"] == "completed" and world.calls == [1]
        assert world.releases == ["completed"]
        assert (await restarted.aget_state(CFG)).next == ()
    asyncio.run(scenario())


def test_turn_carries_the_hold_ref_and_never_the_pool_role_as_a_route():
    async def scenario():
        world, saver = World(), InMemorySaver()
        world.grant()
        await world.graph(saver).ainvoke(initial(), CFG)
        [req] = world.turn_requests
        assert req.gpu_lease is not None and req.gpu_lease.model_dump() == world.ref()
        # The hold landed on agent-gpu2: that is a pool role, never a route label.
        assert req.assigned_lane is None and req.fcc_model_label is None
        assert "agent-gpu2" not in req.model_dump_json(exclude={"gpu_lease"})
    asyncio.run(scenario())


def test_door_a_reach_out_keeps_the_hold_until_hub_finishes():
    """When Orion asked to share, finish keeps the hold (durable-runs heartbeats it) and hands its
    ref to Hub in the finish detail; Hub releases it via release-outreach-lease."""
    async def scenario():
        world, saver = World(), InMemorySaver()

        async def read_reach(run_id):
            return {"graph_readable": True, "hops": [[1, "note"]],
                    "outcome": {"reach_out": True, "reach_out_why": "she should know", "continue_line": False}}

        world.read = read_reach  # type: ignore[method-assign]
        graph = world.graph(saver)
        world.grant()
        result = await graph.ainvoke(initial(), CFG)
        assert result["status"] == "completed"
        assert world.releases == [], f"hold must stay held for Door-A, got {world.releases}"
        assert ("kept_for_outreach", world.ref()) in world.events
        assert any(name == "run.outreach_pending" and detail["lease_id"] == "hold-1" for name, detail in world.events)
        detail = finish_detail(result)
        assert detail["reach_out"] is True and "resource_lease" not in detail
        assert detail["gpu_lease"] == world.ref()
    asyncio.run(scenario())


def test_recall_at_a_node_boundary_releases_the_hold_and_the_tail_continues_without_it():
    async def scenario():
        world, saver = World(), InMemorySaver()
        world.grant()

        async def read_then_recall(run_id):
            world.guard_status = "recall"   # the pool wants the seat back while the tail runs
            return {"graph_readable": True, "hops": [], "outcome": {"reach_out": True}}

        world.read = read_then_recall  # type: ignore[method-assign]
        result = await world.graph(saver).ainvoke(initial(), CFG)
        assert result["status"] == "completed" and result["journal_entry_id"]
        assert world.releases == ["recalled"]            # let go at the first boundary after recall
        assert result["lease"] is None and "gpu_lease" not in finish_detail(result)
    asyncio.run(scenario())


def test_duplicate_wakeup_cannot_fake_a_grant_or_duplicate_the_hold_request():
    async def scenario():
        world, saver = World(), InMemorySaver()
        graph = world.graph(saver)
        await graph.ainvoke(initial(), CFG)
        await graph.ainvoke(Command(resume={"lease_id": "forged"}), CFG)
        assert world.calls == []
        # The re-ask after a wakeup reuses the same request id (idempotent at the pool).
        assert set(world.requests) == {"study-001:1"}
        assert (await graph.aget_state(CFG)).tasks[0].interrupts
    asyncio.run(scenario())


def test_failure_releases_then_checkpoints_bounded_backoff_before_retry_under_a_new_request():
    async def scenario():
        world, saver = World(), InMemorySaver()
        world.grant()
        world.fail = True
        graph = world.graph(saver)
        await graph.ainvoke(initial(), CFG)
        snap = await graph.aget_state(CFG)
        assert snap.values["status"] == "retrying" and snap.next == ("retry_wait",)
        assert snap.tasks[0].interrupts and world.calls == [1]
        assert world.releases == ["attempt_failed"] and snap.values["hold"] is None
        world.now += timedelta(seconds=31)
        world.grant()
        result = await graph.ainvoke(Command(resume=True), CFG)
        assert result["status"] == "failed" and world.calls == [1, 2]
        assert world.requests == ["study-001:1", "study-001:2"]   # a released hold is never re-asked
        assert (await graph.aget_state(CFG)).next == ()
        assert "attempt_failed" in world.releases
    asyncio.run(scenario())


def test_a_hold_the_pool_refuses_fails_the_run_with_the_pool_reason():
    async def scenario():
        world, saver = World(), InMemorySaver()
        graph = world.graph(saver)
        await graph.ainvoke(initial(), CFG)
        world.pool_status = "refused"
        result = await graph.ainvoke(Command(resume=True), CFG)
        assert result["status"] == "failed" and world.calls == []
        assert result["last_error"] == "gpu_pool_unavailable:backlog_max_age"
    asyncio.run(scenario())


# --- shared failed-attempt policy (2026-10-23) -------------------------------------------------

def _policy_admission(releases, max_attempts=3):
    async def release(state, reason, keep_requeued=False):
        releases.append((reason, keep_requeued))
        return {"lease": None, "hold": None}

    async def noop(*args, **kwargs):
        return {}

    return AdmissionDeps(noop, noop, noop, release, noop,
                         now=lambda: datetime(2026, 10, 23, tzinfo=timezone.utc), max_attempts=max_attempts)


def test_failed_attempt_retries_transient_errors_and_fails_deterministic_ones_at_once():
    from pydantic import BaseModel

    from app.admitted_graph import failed_attempt, is_deterministic

    class Strict(BaseModel):
        n: int

    try:
        Strict.model_validate({"n": "not a number"})
    except Exception as exc:  # noqa: BLE001
        validation_error = exc

    for transient in (TimeoutError(), ConnectionError("bus"), RuntimeError("turn failed")):
        assert not is_deterministic(transient)
    for deterministic in (ValueError("x"), validation_error, TypeError("x"), KeyError("x")):
        assert is_deterministic(deterministic)
    from orion.cognition.model_output import ModelOutputRejected
    assert not is_deterministic(ModelOutputRejected("topic body too long"))   # a fresh sample may pass

    async def scenario():
        releases = []
        waiting = {"status": "retrying", "retry_node": None}
        update = await failed_attempt(_policy_admission(releases), {"attempt": 0}, TimeoutError(), waiting=waiting,
                                      extra={"last_turn": {"turn_correlation_id": "t-1"}})
        assert update["status"] == "retrying" and update["attempt"] == 1 and update["retry_at"]
        assert update["last_turn"] == {"turn_correlation_id": "t-1"}
        assert releases == [("attempt_failed", True)]

        releases.clear()
        update = await failed_attempt(_policy_admission(releases), {"attempt": 0}, ValueError("bad"), waiting=waiting)
        assert update["status"] == "failed" and update["last_error"] == "deterministic: ValueError: bad"
        assert releases == [("attempt_failed", False)]

        releases.clear()
        update = await failed_attempt(_policy_admission(releases), {"attempt": 0}, ModelOutputRejected("refs"),
                                      waiting=waiting)
        assert update["status"] == "retrying" and update["attempt"] == 1
        assert update["last_error"] == "ModelOutputRejected: refs"
        assert releases == [("attempt_failed", True)]

        releases.clear()
        update = await failed_attempt(_policy_admission(releases), {"attempt": 2}, TimeoutError(), waiting=waiting)
        assert update["status"] == "failed" and update["attempt"] == 3
        assert releases == [("attempt_failed", False)]

    asyncio.run(scenario())


def test_an_immediate_retry_is_not_refused_for_a_backoff_it_never_waits():
    """Reflect/compaction re-queue at once (no retry_wait node): the deadline check uses now."""
    from app.admitted_graph import failed_attempt

    async def scenario():
        releases = []
        now = datetime(2026, 10, 23, tzinfo=timezone.utc)
        # 100 s left, attempt 100 s: an immediate retry fits; one after a 30 s backoff would not.
        state = {"attempt": 0, "brief": {"timeout_sec": 100},
                 "admission": {"deadline_at": (now + timedelta(seconds=100)).isoformat()}}
        waiting = {"status": "waiting_resource"}
        update = await failed_attempt(_policy_admission(releases), state, TimeoutError(), waiting=waiting, backoff=False)
        assert update["status"] == "waiting_resource" and "retry_at" not in update
        update = await failed_attempt(_policy_admission(releases), state, TimeoutError(), waiting=waiting)
        assert update["status"] == "failed" and update["last_error"].startswith("retry_skipped_insufficient_time")

    asyncio.run(scenario())


def test_the_curiosity_graph_fails_a_deterministic_harness_error_without_retrying():
    async def scenario():
        world, saver = World(), InMemorySaver()
        world.grant()

        async def broken_turn(req):
            world.calls.append(req.attempt)
            raise TypeError("turn wiring broken")

        world.turn = broken_turn
        result = await asyncio.wait_for(world.graph(saver).ainvoke(initial(), CFG), 2)
        assert result["status"] == "failed" and world.calls == [1]
        assert result["last_error"] == "deterministic: TypeError: turn wiring broken"
        assert (await world.graph(saver).aget_state(CFG)).next == ()
    asyncio.run(scenario())


def test_a_wonder_sitting_waits_while_juniper_talks_and_spends_no_attempt():
    """She can talk for an hour: three tries a minute apart ended the sitting before she stopped."""
    from orion.schemas.wonder import WONDER_NOT_IDLE

    def wonder(world, line="wonder"):
        state = initial()
        state["brief"].update(line=line, timeout_sec=1800.0)
        state["admission"]["deadline_at"] = (world.now + timedelta(hours=6)).isoformat()
        return state

    class Talking(World):
        talking = True

        async def turn(self, req):
            if not self.talking:
                return await super().turn(req)
            self.calls.append(req.attempt)
            return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, text="", ok=False,
                                         error=f"RuntimeError: {WONDER_NOT_IDLE}")

    async def scenario():
        world, cfg = Talking(), {"configurable": {"thread_id": "w"}}
        world.grant()
        graph = world.graph(InMemorySaver())
        state = await graph.ainvoke(wonder(world), cfg)
        for n in range(1, 13):
            assert (state["status"], state["quiet_waits"], state.get("attempt") or 0) == ("retrying", n, 0)
            assert state["lease"] is None, "the GPU is handed back while it waits"
            world.now += timedelta(seconds=300)
            if n == 12:
                world.talking = False
            world.grant()
            state = await graph.ainvoke(Command(resume={"reason": "timer"}), cfg)
            if state["status"] == "waiting_resource":
                world.grant()
                state = await graph.ainvoke(Command(resume={"reason": "granted"}), cfg)
        assert state["status"] == "completed"
        assert set(world.calls) == {1}, "every try was still the first attempt"

        # Close to the deadline there is no whole attempt left to wait for, so it ends. Another line's failure is a failure.
        late = Talking()
        late.grant()
        state = wonder(late)
        state["admission"]["deadline_at"] = (late.now + timedelta(minutes=30)).isoformat()
        assert (await late.graph(InMemorySaver()).ainvoke(state, cfg))["status"] == "failed"
        other = Talking()
        other.grant()
        ended = await other.graph(InMemorySaver()).ainvoke(wonder(other, line="investigate"), cfg)
        assert (ended["attempt"], ended.get("quiet_waits")) == (1, None)

    asyncio.run(scenario())


def test_a_hub_restart_during_a_wonder_sitting_is_waited_out_three_times():
    async def scenario():
        world = World()
        world.grant()

        async def turn(req):
            world.calls.append(req.attempt)
            return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, text="", ok=False,
                                         error="rpc:RpcNoListener")

        world.turn = turn
        state = initial()
        state["brief"]["line"] = "wonder"
        for spent, want in ((0, (1, 0)), (3, (3, 1))):
            world.grant()
            parked = await world.graph(InMemorySaver()).ainvoke({**state, "listener_in_flight_resends": spent},
                                                               {"configurable": {"thread_id": f"r{spent}"}})
            assert parked["status"] == "retrying"
            assert (parked["listener_in_flight_resends"], parked.get("attempt") or 0) == want

    asyncio.run(scenario())
