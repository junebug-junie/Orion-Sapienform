"""orion_pr_fix.orion_turn: one writable turn, graded by the pull request's head commit, not by its summary."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

pytest.importorskip("langgraph")

from langgraph.checkpoint.memory import InMemorySaver

from app import run_acts
from app.admitted_graph import AdmissionDeps
from app.harness_smoke_graph import build_orion_pr_fix_graph, orion_pr_fix_finish_detail
from orion.core.bus.async_service import RpcNoListener
from orion.schemas.orion_pr_fix_run import ORION_PR_FIX_LOST_ERROR, ORION_PR_FIX_WORKFLOW
from tests.test_harness_smoke_graph import World

RUN_ID = "orion-pr-fix-pr6024-session-roundup-20261229T0400"
OLD, NEW = "a" * 40, "b" * 40


def _run(head_of, *, head_before=OLD):
    async def go():
        world = World(replies=["Fixed everything, all tests pass."])
        world.grant()
        graph = build_orion_pr_fix_graph(
            world.turn,
            AdmissionDeps(world.register, world.lease, world.execute, world.release, world.event,
                          now=lambda: world.now, max_attempts=3, retry_base_seconds=10.0),
            InMemorySaver(), head_of=head_of)
        state = {"run_id": RUN_ID, "correlation_id": "c", "workflow": ORION_PR_FIX_WORKFLOW, "attempt": 0,
                 "admission": {"resource": "llm.route.agent"},
                 "brief": {"pr_fix": ORION_PR_FIX_WORKFLOW, "run_id": RUN_ID, "thread_id": "t1", "pr_number": 6024,
                           "branch": "feat/x", "prompt": "Fix it.", "session_id": f"orion_{RUN_ID}", "timeout_sec": 900,
                           "head_before": head_before}}
        result = await asyncio.wait_for(graph.ainvoke(state, {"configurable": {"thread_id": RUN_ID}}), 5)
        assert result["status"] == "completed" and world.releases == ["completed"]
        assert world.turns[0].source_tag == f"orion_pr_fix:{RUN_ID}"
        return result
    return asyncio.run(go())


def test_a_turn_lost_mid_reply_ends_the_run_and_is_never_sent_twice():
    """Its harness may still be writing on the branch: a retry would be a second writer."""
    async def go():
        lost = RpcNoListener("no listener on hub:turn while awaiting its reply")
        world = World(replies=[lost])
        world.grant()
        graph = build_orion_pr_fix_graph(
            world.turn, AdmissionDeps(world.register, world.lease, world.execute, world.release, world.event,
                                      now=lambda: world.now, max_attempts=3, retry_base_seconds=10.0),
            InMemorySaver(), head_of=_down)
        state = {"run_id": RUN_ID, "correlation_id": "c", "workflow": ORION_PR_FIX_WORKFLOW, "attempt": 0,
                 "admission": {"resource": "llm.route.agent"},
                 "brief": {"pr_fix": ORION_PR_FIX_WORKFLOW, "run_id": RUN_ID, "thread_id": "t1", "pr_number": 6024,
                           "branch": "feat/x", "prompt": "Fix it.", "session_id": f"orion_{RUN_ID}", "timeout_sec": 900}}
        result = await asyncio.wait_for(graph.ainvoke(state, {"configurable": {"thread_id": RUN_ID}}), 5)
        assert result["status"] == "failed" and result["last_error"].startswith(f"{ORION_PR_FIX_LOST_ERROR}: ")
        assert len(world.turns) == 1 and world.releases[0] == "attempt_failed"
        assert run_acts.run_could_not_run("failed", result["last_error"], result["attempt"]) is False   # it did run
    asyncio.run(go())


def _act_outcome(state):
    family = run_acts.run_act_family(state)
    at = datetime(2026, 12, 29, tzinfo=timezone.utc)
    event = run_acts.closed_event(family, state, status="completed", opened_at=at, grant_entry_id="g:1", closed_at=at)
    return event.act.outcome


def _down(_number):
    raise OSError("github down")


@pytest.mark.parametrize(("head_of", "head_before", "produced", "note"), [
    (lambda n: NEW, OLD, True, "moved aaaaaaaaaaaa -> bbbbbbbbbbbb"),
    (lambda n: OLD, OLD, False, "no commit pushed"),
    (_down, OLD, False, "could not be read after the turn"),
    (lambda n: NEW, None, False, "could not be read before the turn"),
])
def test_only_a_moved_head_makes_the_act_produce_something(head_of, head_before, produced, note):
    state = _run(head_of, head_before=head_before)
    assert state["produced"] is produced and note in state["produced_note"]
    outcome = _act_outcome(state)
    assert outcome.value == (1.0 if produced else 0.0) and note in outcome.note
    detail = orion_pr_fix_finish_detail(state)
    assert detail["produced"] is produced and detail["head_before"] == head_before and detail["pr_number"] == 6024
