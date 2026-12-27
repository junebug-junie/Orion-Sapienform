"""One admitted reading turn; Hub retains parsing, evidence gates and landing."""

from typing import Any, TypedDict

from app.admitted_graph import (
    HoldLost, HoldRecalled, RunControlPending, WorkflowDeadline, listener_wait, replay_if_requeued, resource_nodes,
    taken_back,
)
from app.graph import turn_correlation_id
from orion.schemas.reading_turn import (
    ReadingRunBriefV1,
    ReadingTurnRequestV1,
    ReadingTurnResultV1,
)
from orion.schemas.thought import TURN_REFUSED_PREFIX


# A reading turn whose Hub listener vanished WHILE the turn ran ("while awaiting its reply") is
# re-sent after the same listener wait, at most this many times per run; past it the run fails as
# before. Safe for this workflow only: the Hub turn is read-only (payload ``no_write``, no chat
# history; reading_only motor: WebFetch/WebSearch, no Bash, no MCP) and nothing lands until Hub
# consumes the run's result later (reading_durable_turn). A duplicate costs compute plus its own
# trace rows (stance decision, grammar, cockpit) under a fresh turn correlation id -- the re-send
# runs under a new hold, so turn_correlation_id differs and a stray old reply cannot be taken.
# Known cost: the bus calls a listener gone after two zero counts ~5 s apart, and a live Hub only
# resubscribing (backoff up to 60 s) is still running the first turn. Its re-send (>= 60 s later,
# 10 s for urgent) can then run beside that original, which is outside GPU admission once the
# hold is handed back. The failure path before this did the same, later, via the seed queue.
# The cap bounds a request that itself kills Hub. Live 2026-11-03: 3 readings failed this way
# during Hub redeploys at 18:12 and 18:26 UTC.
IN_FLIGHT_RESENDS = 2


class ReadingState(TypedDict, total=False):
    run_id: str
    correlation_id: str
    workflow: str
    brief: dict
    admission: dict
    requested_at: str
    attempt: int
    hold_takebacks: int   # times the pool took the hold back mid-node (never an attempt)
    listener_waits: int   # RPCs published to nobody this run waited out (listener_wait; never an attempt)
    listener_in_flight_resends: int   # turns whose Hub vanished mid-reply, re-sent (IN_FLIGHT_RESENDS cap)
    lease: dict | None
    hold: dict | None
    hold_seq: int
    turn_fence: int
    status: str
    last_error: str | None
    result: dict | None
    harness_turn_meta: dict


def finish_detail(state):
    result = ReadingTurnResultV1.model_validate(state["result"])
    return {
        "turn_correlation_id": result.correlation_id,
        "reading_result": result.model_dump(mode="json"),
    }


def build_reading_graph(run_turn, admission, checkpointer: Any):
    from langgraph.graph import END, START, StateGraph

    resource_request, resource_wait, after_wait = resource_nodes(admission)

    async def operation(state):
        request = ReadingTurnRequestV1(
            run_id=state["run_id"],
            correlation_id=turn_correlation_id(state),
            brief=ReadingRunBriefV1.model_validate(state["brief"]),
            gpu_lease=state["lease"],
        )
        result = await run_turn(request)
        if (
            result.run_id != request.run_id
            or result.correlation_id != request.correlation_id
        ):
            raise ValueError("reading turn identity mismatch")
        if result.ok and not result.text.strip():
            raise ValueError("empty_generation")
        return {
            "result": result.model_dump(mode="json"),
            "harness_turn_meta": {"turn_correlation_id": result.correlation_id},
            "attempt": int(state.get("attempt") or 0) + 1,
            "status": "running" if result.ok else "failed",
            "last_error": None if result.ok else result.error or "empty_generation",
        }

    async def reading_turn(state):
        try:
            result = await admission.execute(dict(state), operation)
            # Orion's no is an answer, whatever the pool did after: it is never replayed.
            declined = str(result.get("last_error") or "").startswith(TURN_REFUSED_PREFIX)
            if result.get("status") == "failed" and not declined:
                # A failed turn is a result here, not an exception: an urgent preemption's too.
                replay = await replay_if_requeued(admission, dict(state), {"status": "waiting_resource"})
                if replay is not None:
                    return replay
            return result
        except RunControlPending:
            raise
        except HoldRecalled:
            return {"status": "waiting_resource", "lease": None, "hold": None}
        except WorkflowDeadline:
            released = await admission.release(dict(state), "workflow_deadline")
            return {**released, "status": "failed", "last_error": "workflow_deadline"}
        except HoldLost as exc:   # HoldPreempted too: the pool keeps its place, no attempt spent
            return await taken_back(admission, dict(state), exc.release_reason,
                                    f"{type(exc).__name__}: {exc}", {"status": "waiting_resource"})
        except Exception as exc:
            # Hub restarting in a deploy: the request reached nobody (bounded by
            # DURABLE_RUNS_LISTENER_WAIT_MAX_TRIES, live 2026-10-31) or Hub vanished mid-turn
            # (IN_FLIGHT_RESENDS, live 2026-11-03), so wait it out and replay. No attempt.
            parked = await listener_wait(admission, dict(state), exc, waiting={"status": "waiting_resource"},
                                         in_flight_resends=IN_FLIGHT_RESENDS,
                                         extra={"harness_turn_meta": {"turn_correlation_id": turn_correlation_id(state)}})
            if parked is not None:
                return parked
            # Reading's existing queue owns bounded actual-work retries. Waiting
            # and recalls never spend those attempts; do not nest another retry loop.
            released = await admission.release(dict(state), "attempt_failed")
            return {
                **released,
                "status": "failed",
                "last_error": f"turn_exception:{type(exc).__name__}: {exc}"[:500],
                "harness_turn_meta": {
                    "turn_correlation_id": turn_correlation_id(state)
                },
            }

    async def finish(state):
        released = await admission.release(dict(state), "completed")
        return {**released, "status": "completed"}

    async def failed(state):
        released = await admission.release(dict(state), "failed")
        return {**released, "status": "failed"}

    graph = StateGraph(ReadingState)
    for name, node in {
        "resource_request": resource_request,
        "resource_wait": resource_wait,
        "reading_turn": reading_turn,
        "finish": finish,
        "failed": failed,
    }.items():
        graph.add_node(name, node)
    graph.add_edge(START, "resource_request")
    graph.add_conditional_edges(
        "resource_request",
        lambda s: "failed" if s.get("status") == "failed" else "resource_wait",
    )
    graph.add_conditional_edges(
        "resource_wait",
        after_wait,
        {"granted": "reading_turn", "request": "resource_request", "failed": "failed"},
    )
    graph.add_conditional_edges(
        "reading_turn",
        lambda s: (
            "resource_request"
            if s.get("status") == "waiting_resource"
            else "failed"
            if s.get("status") == "failed"
            else "finish"
        ),
    )
    graph.add_edge("finish", END)
    graph.add_edge("failed", END)
    return graph.compile(checkpointer=checkpointer)
