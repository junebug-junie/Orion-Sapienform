"""Resource wait around the self-sense-eval graph.

Same admission shell as `admitted_graph.py` (request a GPU pool hold → wait
for the pool's grant → work under the hold → release), but the work is
`ask_questions → publish → finish`, not the curiosity harness/journal pipeline.

Live 2026-09-22: every admitted run — including `workflow=self_sense_eval` —
was driven through `build_admitted_graph` (curiosity only). Orion got the
placeholder brief.prompt ("self-sense eval: four fixed questions") as a
single investigation turn, wrote a curiosity journal, and never scored.
This module is the missing second admitted graph.

Durable (2026-10-23): ``ask_questions`` asks ONE question per node run, so each answer is
checkpointed as it lands, and a failed attempt (node timeout, transport, hung Hub turn) goes through
the shared ``failed_attempt`` policy -- ``retrying`` with backoff, then resume at the next
unanswered question -- instead of failing the run on the first exception. Live: run
20261023T180730Z-0842e5 held agent-gpu2 for its whole 8840 s budget on one hung question, then
failed with every answer lost.

    resource_request -> resource_wait -> ask_questions (xN) -> publish -> finish
                                         ask_questions (failed attempt) -> retry_wait -> resource_request
"""

from __future__ import annotations

from typing import Any

from app.admitted_graph import (
    AdmissionDeps, HoldLost, HoldRecalled, RunControlPending, WorkflowDeadline, failed_attempt,
    replay_if_requeued, resource_nodes, retry_cannot_finish, retry_wait_node, taken_back,
)
from app.graph import attempt_timeout_sec
from app.self_sense_graph import (
    TURN_REPLY_GRACE_SEC, Deps, SelfSenseRunState, _brief_questions, ask_one, make_nodes,
    next_unanswered, no_answers_error, question_share_sec, question_turn_id,
)
from orion.schemas.durable_run import SELF_SENSE_EVAL_NODES

# An empty turn that ran to within this much of its limit counts as cut by the limit. Hub itself stops
# a held turn up to 340 s early: a 330 s finalize reserve (HUB_CURIOSITY_HELD_TURN_FINALIZE_RESERVE_SEC)
# and 10 s of transit (orion/hub/turn_orchestrator.py _held_turn_budgets). The other 10 s are clock
# slack. If the reserve changes, change this with it. Only used to word an empty answer's error.
HUB_EARLY_STOP_SEC = 350.0


def build_admitted_self_sense_graph(deps: Deps, admission: AdmissionDeps, checkpointer: Any):
    from langgraph.graph import END, START, StateGraph

    original = make_nodes(deps)

    resource_request, resource_wait, after_wait = resource_nodes(admission)
    retry_wait = retry_wait_node(admission)

    async def ask_questions(state: SelfSenseRunState) -> dict:
        """ONE question per node run, so each answer is checkpointed the moment it lands: a
        timeout, a crash or a pool take-back resumes at the next unanswered question instead of
        re-asking (or losing) the ones already answered. The node's timer is the question's share
        of the brief's budget, not the whole budget (``question_share_sec``). ``attempt`` counts
        the CURRENT question's failed attempts (reset when an answer lands); a question that
        spends its budget, or fails deterministically, is recorded as an empty answer with its
        error -- the same per-question contract as a failed turn -- and the run goes on."""
        state = dict(state)
        pending = next_unanswered(state)
        if pending is None:
            return {"status": "running"}   # resumed after the last answer's checkpoint
        question_key, question = pending
        share = question_share_sec(state["brief"])
        window = attempt_timeout_sec(state, share, admission.now())   # the node timer, deadline-clamped
        turn_timeout = max(1.0, window - TURN_REPLY_GRACE_SEC)
        correlation_id = question_turn_id(state, question_key)
        last_turn = {"question_key": question_key, "turn_correlation_id": correlation_id,
                     "timeout_sec": turn_timeout}
        remaining = sum(1 for key, _ in _brief_questions(state["brief"]) if key not in (state.get("answers") or {}))

        async def operation(held):
            return {"answer": await ask_one(
                deps, held, question_key, question, correlation_id=correlation_id,
                timeout_sec=turn_timeout, attempt=int(held.get("attempt") or 0) + 1)}

        try:
            result = await admission.execute(
                {**state, "step_correlation_id": correlation_id, "node_timeout_sec": share}, operation)
        except WorkflowDeadline:
            released = await admission.release(state, "workflow_deadline")
            existing = state.get("answers") or {}
            if any(str((a or {}).get("text") or "").strip() for a in existing.values()):
                # Issue #5491: keep checkpointed answers when the deadline hits mid-run;
                # record the remaining questions as skipped and publish what we have.
                update = {**released, "last_error": "workflow_deadline", "last_turn": last_turn,
                          "attempt": int(state.get("attempt") or 0) + 1}
                return _give_up(state, update, question_key, correlation_id, skip_rest=True)
            return {**released, "status": "failed", "last_error": "workflow_deadline", "last_turn": last_turn}
        except RunControlPending:
            raise
        except HoldRecalled:
            return {"status": "waiting_resource", "lease": None, "hold": None, "last_turn": last_turn}
        except HoldLost as exc:
            # The pool took the hold back (urgent pause, recall past its grace, lost heartbeat): wait
            # for the same hold (or a fresh one if the pool ended it) and replay. Not an attempt.
            update = await taken_back(admission, state, exc.release_reason, f"{type(exc).__name__}: {exc}",
                                      {"status": "waiting_resource"})
            return {**update, "last_turn": last_turn}
        except Exception as exc:  # noqa: BLE001 -- timeout, transport, hung turn: the shared policy
            # Answers already checkpointed stay; the retry resumes at this same question. The
            # deadline check reserves a share for every question still unanswered.
            update = await failed_attempt(admission, state, exc,
                                          waiting={"status": "retrying", "retry_node": None},
                                          extra={"last_turn": last_turn}, attempt_sec=share * remaining)
            if update.get("status") != "failed":
                return update
            # This question is done trying. The run goes on unless not even one more question
            # fits before the deadline.
            if remaining > 1 and retry_cannot_finish(state, admission.now(), share):
                # Not even one more question fits before the deadline: record the rest as skipped
                # so the answers already in hand are still published.
                return _give_up(state, update, question_key, correlation_id, skip_rest=True)
            return _give_up(state, update, question_key, correlation_id)
        answer = result["answer"]
        if not answer.get("text"):
            # An empty answer may be the pool's: if it took the hold, drop this answer and replay.
            replay = await replay_if_requeued(admission, state, {"status": "waiting_resource"})
            if replay is not None:
                return {**replay, "last_turn": last_turn}
            if window < share and float(answer.get("harness_elapsed_sec") or 0.0) >= turn_timeout - HUB_EARLY_STOP_SEC:
                # The run's deadline cut this question's time and the turn used it up, so the row says
                # that, not only "empty". A turn that failed with time to spare keeps its own error.
                # Live 2026-12-28 (run 20261228T161451Z-486ad2): the last two questions got 9 s and 1 s.
                answer["error"] = (f"workflow_deadline: {turn_timeout:.0f}s of a {share:.0f}s share left: "
                                   f"{answer.get('error') or 'empty_generation'}")[:300]
        answer["attempts"] = int(state.get("attempt") or 0) + 1
        answers = {**(state.get("answers") or {}), question_key: answer}
        update = {"answers": answers, "last_turn": last_turn, "status": "running", "last_error": None,
                  "attempt": 0, "retry_at": None}
        return await _maybe_all_empty(state, update)

    def _give_up(state, update, question_key, correlation_id, *, skip_rest: bool = False) -> dict:
        """This question spent its attempts (or cannot succeed): record it as an empty answer that
        names the error, reset the per-question budget, and go on. The hold is already released, so
        the next question queues for a fresh one. ``skip_rest``: no further question fits before
        the deadline, so every remaining question is recorded as skipped and the run publishes
        what it has (or fails, when nothing has text)."""
        error = str(update.get("last_error") or "attempt_failed")[:300]
        answers = {**(state.get("answers") or {}),
                   question_key: {"text": "", "debug": {}, "correlation_id": correlation_id, "error": error,
                                  "attempts": int(update.get("attempt") or 0)}}
        if skip_rest:
            for key, _ in _brief_questions(state["brief"]):
                answers.setdefault(key, {"text": "", "debug": {},
                                         "error": f"skipped_insufficient_time: {error}"[:300]})
        if next_unanswered({**state, "answers": answers}) is None:
            no_answers = no_answers_error(answers)
            if no_answers is not None:
                return {**update, "answers": answers, "status": "failed", "last_error": no_answers}
            # Per-question errors live on the answers (finish_detail's turns), not the run.
            return {**update, "answers": answers, "status": "running", "attempt": 0, "retry_at": None,
                    "last_error": None}
        return {**update, "answers": answers, "status": "waiting_resource", "attempt": 0, "retry_at": None,
                "last_error": None}

    async def _maybe_all_empty(state, update) -> dict:
        if next_unanswered({**state, "answers": update["answers"]}) is None:
            no_answers = no_answers_error(update["answers"])
            if no_answers is not None:
                # Every question came back empty (e.g. every LLM call 500'd): nothing was measured.
                # Fail the run with the turns' own errors instead of publishing non-measurements.
                released = await admission.release(state, "attempt_failed")
                return {**update, **released, "status": "failed", "last_error": no_answers}
        return update

    def after_ask(state) -> str:
        status = state.get("status")
        if status == "waiting_resource":
            return "resource_request"
        if status == "retrying":
            return "retry_wait"
        if status == "failed":
            return "failed"
        return "ask_questions" if next_unanswered(state) is not None else "publish"

    async def publish(state: SelfSenseRunState) -> dict:
        state = dict(state)
        guard_released = False
        if admission.guard is not None:
            # Node boundary: operator control and hold heartbeat, never the deadline -- publish
            # writes to the bus and holds no GPU, so answers already in hand still publish past
            # the deadline (issue #5491).
            no_deadline = {**state, "admission": {**(state.get("admission") or {}), "deadline_at": None}}
            try:
                state["lease"] = await admission.guard(no_deadline)
                guard_released = state["lease"] is None
            except WorkflowDeadline:
                # A custom guard that ignores admission.deadline_at still cannot block publish;
                # release any still-held GPU hold instead of stranding it at the pool.
                released = await admission.release(state, "workflow_deadline")
                state.update(released)
                guard_released = True
        result = await original["publish"](state)
        if guard_released:
            result = {**result, "lease": None, "hold": None}   # let go at this boundary: persist it
        return result

    async def finish(state: SelfSenseRunState) -> dict:
        released = await admission.release(dict(state), "completed")
        return {**released, "status": "completed"}

    async def failed(state: SelfSenseRunState) -> dict:
        released = await admission.release(dict(state), "failed")
        return {**released, "status": "failed"}

    g = StateGraph(SelfSenseRunState)
    g.add_node("resource_request", resource_request)
    g.add_node("resource_wait", resource_wait)
    g.add_node("ask_questions", ask_questions)
    g.add_node("retry_wait", retry_wait)
    g.add_node("publish", publish)
    g.add_node("finish", finish)
    g.add_node("failed", failed)
    g.add_edge(START, "resource_request")
    g.add_conditional_edges("resource_request", lambda s: "failed" if s.get("status") == "failed" else "resource_wait")
    g.add_conditional_edges("resource_wait", after_wait,
                            {"granted": "ask_questions", "request": "resource_request", "failed": "failed"})
    g.add_conditional_edges("ask_questions", after_ask)
    g.add_edge("retry_wait", "resource_request")
    g.add_edge("publish", "finish")
    g.add_edge("finish", END)
    g.add_edge("failed", END)
    # Keep the contract name visible for inspectors; not used as a node list
    # walker here (admission emits events from astream updates).
    _ = SELF_SENSE_EVAL_NODES
    return g.compile(checkpointer=checkpointer)
