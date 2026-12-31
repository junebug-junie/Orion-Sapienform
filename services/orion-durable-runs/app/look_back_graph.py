"""look_back.daily: one admitted durable run a day in which Orion says of a few past acts whether each was worth doing.

    precheck -> resource_request -> resource_wait -> step -> step -> ... -> finish
    step (failed attempt) -> retry_wait -> precheck -> resource_request

Two steps for each sheet of the day (orion/schemas/look_back_run.py ``look_back_steps``), under one hold:

* ``first:<n>``: the cortex verb ``self_now_turn`` with the sheet as its only message. A verb step has no tools at all, so
  nothing can be looked up. The reply is written to the day's file before the next step can start.
* ``answer:<n>``: one harness turn (app/harness_step.py) with Orion's tools and the first answer in front of them. It is
  done only when the reply holds this number's save receipt AND the ledger holds that id. Then the act's old marks come back.

The files are the checkpoint: what is already there takes no turn. The run's rows and checkpoints hold receipts, never the
words of a sheet or an answer.

A reply that is RATHER NOT SAY and nothing else, in either call, is Orion's no to all of it. So is their no to the second turn
itself (``turn_refused:``). It ends that act: no second call, no retry, no other run.

An act's marks come back when it is answered or refused, whatever then happens to the turn or the run: ``uncover_settled`` reads
the files at every start, failure and end."""
from __future__ import annotations

import asyncio
from datetime import date, datetime
from typing import Any, Awaitable, Callable, TypedDict

from app.admitted_graph import (
    AdmissionDeps, HoldLost, HoldRecalled, RunControlPending, WorkflowDeadline, failed_attempt,
    replay_if_requeued, resource_nodes, retry_wait_node, taken_back,
)
from app.graph import attempt_timeout_sec
from app.harness_step import (
    TURN_REPLY_GRACE_SEC, HarnessStepDeclined, HarnessStepFailed, RunTurn, harness_step_correlation_id, run_harness_step, step_detail,
)
from app.reminiscence_poll import ZONE
from orion.look_back.core import answer_prompt, declines_all, first_prompt
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.look_back_run import (
    LOOK_BACK_RECEIPT_RE, LOOK_BACK_SESSION_ID, LOOK_BACK_TAG_PREFIX, LookBackRunBriefV1, look_back_steps,
)

FIRST_VERB = "self_now_turn"
FIRST_MAX_TOKENS = 4000
#: The prompt is the only message and nothing is added to it: no identity block, no recall, no stance. The same options
#: "Who am I now?" is asked with (services/orion-hub/scripts/curiosity_investigation.py ``_self_now_ask``).
FIRST_OPTIONS: dict[str, Any] = {
    "caller_messages_verbatim": True, "llm_lane": "agent", "execution_lane": "background", "max_tokens": FIRST_MAX_TOKENS,
    "skip_brain_reply_context": True, "skip_unified_beliefs": True, "skip_autonomy_context": True, "skip_chat_stance_inputs": True,
    "skip_spark_candidate_publish": True, "no_write": True,
}


def verify_receipt(text: str, day: date, n: int, answered: dict[int, str]) -> str:
    """The answer id this reply proves was saved for number ``n`` today. Both checks are code's."""
    ids = [m.group(2) for m in LOOK_BACK_RECEIPT_RE.finditer(text or "")
           if m.group(1) == m.group(4) == str(n) and m.group(3) == day.isoformat()]
    if not ids:
        raise HarnessStepFailed(f"look_back_no_receipt:{n}:reply_len={len((text or '').strip())}")
    if answered.get(n) not in ids:
        raise HarnessStepFailed(f"look_back_receipt_not_in_ledger:{n}:{','.join(ids)[:200]}")
    return answered[n]


def pending_step(state: dict[str, Any]) -> str | None:
    """The first step with no checkpointed result. The restart cancel (AdmissionRuntime._cancel_harness) uses it too."""
    done = state.get("steps") or {}
    return next((k for k in look_back_steps(int((state.get("brief") or {}).get("items") or 0)) if k not in done), None)


class LookBackState(TypedDict, total=False):
    run_id: str
    correlation_id: str
    workflow: str
    brief: dict[str, Any]
    admission: dict[str, Any]
    requested_at: str
    attempt: int
    hold_takebacks: int
    listener_waits: int
    lease: dict[str, Any] | None
    hold: dict[str, Any] | None
    hold_seq: int
    turn_fence: int
    status: str
    retry_at: str | None
    retry_node: str | None
    last_error: str | None
    steps: dict[str, dict[str, Any]]
    harness_turn_meta: dict[str, Any]
    outcome: str | None
    answer_ids: dict[str, str] | None


def finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    steps, brief = state.get("steps") or {}, state.get("brief") or {}
    return {"line": "look_back", "day": brief.get("day"), "items": brief.get("items"), "outcome": state.get("outcome"),
            "answer_ids": state.get("answer_ids"),
            "turns": sum(1 for r in steps.values() if isinstance(r, dict) and r.get("turn_correlation_id")),
            "steps": {key: step_detail(record) for key, record in steps.items()}}


def build_look_back_graph(run_turn: RunTurn, ask: Callable[..., Awaitable[dict[str, str]]], admission: AdmissionDeps, checkpointer: Any,
                          *, store: Any, cover: Callable[[list[str], datetime], Awaitable[Any]],
                          uncover: Callable[[list[str]], Awaitable[None]], chronicle: Callable[[date], Awaitable[Any]],
                          enabled: Callable[[], bool] = lambda: True):
    """``ask``: runner._call_verb_reply. ``store``: app.look_back_store.LookBackStore. ``cover(act_ids, until)`` covers
    marks and ``uncover(act_ids)`` ends that.
    ``enabled()``: LOOK_BACK_ENABLED. A run that is already there asks nothing more once it is off: nothing is covered then.
    ``chronicle(day)`` puts the finished day in Orion's chronology (app/look_back_event.py)."""
    from langgraph.graph import END, START, StateGraph

    resource_request, resource_wait, after_wait = resource_nodes(admission)
    retry_wait = retry_wait_node(admission)

    def today() -> date:
        return admission.now().astimezone(ZONE).date()

    def done_on_file(day: date, items: int) -> dict[str, dict[str, Any]]:
        answered, firsts, refused = store.answered(day), store.firsts(day), store.refused(day)
        out: dict[str, dict[str, Any]] = {}
        for n in range(1, items + 1):
            if n in refused:
                out.update({k: {"step_key": k, "outcome": "declined"} for k in (f"first:{n}", f"answer:{n}")})
                continue
            if n in firsts:
                out[f"first:{n}"] = {"step_key": f"first:{n}", "outcome": "already_written"}
            if n in answered:
                out[f"answer:{n}"] = {"step_key": f"answer:{n}", "outcome": "already_written", "answer_id": answered[n]}
        return out

    async def uncover_settled(day: date) -> None:
        try:
            ids = await asyncio.to_thread(store.settle, day)      # notes what the counts use, before the marks are back
        except (OSError, ValueError):
            return                       # the caller says what is wrong with the files; cover_until ends the covering
        if ids:
            await uncover(ids)

    async def precheck(state: LookBackState) -> dict:
        brief = LookBackRunBriefV1.model_validate(state["brief"])
        if not enabled():
            return {"status": "failed", "last_error": "look_back_switched_off"}
        if today() != brief.day:
            return {"status": "failed", "last_error": f"look_back_day_passed:{brief.day}"}
        try:
            on_file = await asyncio.to_thread(done_on_file, brief.day, brief.items)
        except (OSError, ValueError) as exc:
            return {"status": "failed", "last_error": f"look_back_files_unreadable: {type(exc).__name__}: {exc}"[:500]}
        await uncover_settled(brief.day)
        return {"status": "running", "steps": {**on_file, **(state.get("steps") or {})}}

    def after_precheck(state: LookBackState) -> str:
        if state.get("status") == "failed":
            return "failed"
        return "resource_request" if pending_step(state) is not None else "finish"

    async def step(state: LookBackState) -> dict:
        state = dict(state)
        step_key = pending_step(state)
        if step_key is None:
            return {"status": "running"}
        brief = LookBackRunBriefV1.model_validate(state["brief"])
        steps = dict(state.get("steps") or {})
        if not enabled():
            released = await admission.release(state, "look_back_switched_off")
            return {**released, "status": "failed", "last_error": "look_back_switched_off"}
        if today() != brief.day:
            released = await admission.release(state, "look_back_day_passed")
            return {**released, "status": "failed", "last_error": f"look_back_day_passed:{brief.day}"}
        kind, _, number = step_key.partition(":")
        n = int(number)
        try:
            item = await asyncio.to_thread(store.item, brief.day, n)
            on_file = await asyncio.to_thread(done_on_file, brief.day, brief.items)
        except (OSError, ValueError) as exc:
            released = await admission.release(state, "failed")
            return {**released, "status": "failed", "last_error": f"look_back_files_unreadable: {type(exc).__name__}: {exc}"[:500]}
        if step_key in on_file:   # saved by an attempt that then failed, or by a worker that stopped before its checkpoint
            await uncover_settled(brief.day)
            steps = {**on_file, **steps}
            return {"steps": steps, "status": "running", "attempt": 0, "retry_at": None, "last_error": None}
        turn_timeout = max(1.0, attempt_timeout_sec(state, brief.timeout_sec, admission.now()) - TURN_REPLY_GRACE_SEC)
        correlation_id = harness_step_correlation_id(state, step_key)
        turn_meta = {"turn_correlation_id": correlation_id, "step_key": step_key} if kind == "answer" else {}

        async def declined(record: dict[str, Any]) -> dict[str, Any]:
            await asyncio.to_thread(store.refuse, brief.day, n)
            await uncover_settled(brief.day)
            return {**record, "outcome": "declined", "text": ""}

        async def first(held: dict[str, Any]) -> dict[str, Any]:
            lease = GpuLeaseRefV1.model_validate({k: held["lease"][k] for k in ("lease_id", "generation", "role", "holder")})
            got = await ask(FIRST_VERB, {"purpose": "look_back_first"}, brief.llm_route, gpu_lease=lease, timeout_sec=turn_timeout,
                            user_text=first_prompt(item.sheet), options={**FIRST_OPTIONS, "gateway_read_timeout_sec": turn_timeout})
            if await asyncio.to_thread(store.save_first, brief.day, n, text=got["text"], model=got["model"]):
                await uncover_settled(brief.day)
                return {"step_key": step_key, "model": got["model"], "outcome": "declined", "text": ""}
            return {"step_key": step_key, "outcome": "written", "text": "", "final_len": len(got["text"]), "model": got["model"]}

        async def answer(held: dict[str, Any]) -> dict[str, Any]:
            # Prime can have started a run for a concern since the day was drawn. Covering again takes it in, and changes nothing else. Never
            # for an act that is settled: an attempt before this one can have saved after this step began.
            if step_key not in await asyncio.to_thread(done_on_file, brief.day, brief.items):
                await cover([item.act_id], await asyncio.to_thread(store.cover_until, brief.day))
            # require_lookup=False: looking things up is Orion's choice here. Hub's rule (3 steps or more) would blank a short reply,
            # and a no with it.
            try:
                record = await run_harness_step(
                    run_turn, held, step_key=step_key, prompt=answer_prompt(item), correlation_id=correlation_id,
                    timeout_sec=turn_timeout, source_tag=f"{LOOK_BACK_TAG_PREFIX}{n}", session_id=LOOK_BACK_SESSION_ID, require_lookup=False)
            except HarnessStepDeclined:      # Orion said no to the turn itself
                return await declined({"step_key": step_key, "turn_correlation_id": correlation_id})
            if declines_all(record["text"]):
                return await declined(record)
            saved = await asyncio.to_thread(store.answered, brief.day)
            record["answer_id"] = verify_receipt(record["text"], brief.day, n, saved)
            record["outcome"], record["text"] = "written", f"look-back {n} saved {record['answer_id']}"
            await uncover_settled(brief.day)
            return record

        try:
            record = await admission.execute({**state, "step_correlation_id": correlation_id}, first if kind == "first" else answer)
        except WorkflowDeadline:
            released = await admission.release(state, "workflow_deadline")
            return {**released, "status": "failed", "last_error": "workflow_deadline", "harness_turn_meta": turn_meta}
        except RunControlPending:
            raise
        except HoldRecalled:
            return {"status": "waiting_resource", "lease": None, "hold": None}
        except HoldLost as exc:
            update = await taken_back(admission, state, exc.release_reason, f"{type(exc).__name__}: {exc}", {"status": "waiting_resource"})
            return {**update, "harness_turn_meta": turn_meta}
        except Exception as exc:  # noqa: BLE001 -- timeout, empty, no receipt, transport
            await uncover_settled(brief.day)      # the answer may be saved although the turn failed
            replay = await replay_if_requeued(admission, state, {"status": "waiting_resource"}, exc)
            if replay is not None:
                return {**replay, "harness_turn_meta": turn_meta}
            return await failed_attempt(admission, state, exc, waiting={"status": "retrying", "retry_node": None},
                                        extra={"harness_turn_meta": turn_meta}, attempt_sec=brief.timeout_sec)
        record["attempts"] = int(state.get("attempt") or 0) + 1
        steps[step_key] = record
        if record["outcome"] == "declined":
            steps[f"answer:{n}"] = record if kind == "answer" else {"step_key": f"answer:{n}", "outcome": "declined"}
        return {"steps": steps, "harness_turn_meta": turn_meta, "status": "running", "attempt": 0, "retry_at": None, "last_error": None}

    def after_step(state: LookBackState) -> str:
        status = state.get("status")
        if status in ("waiting_resource", "retrying", "failed"):
            return {"waiting_resource": "resource_request", "retrying": "retry_wait", "failed": "failed"}[status]
        return "step" if pending_step(state) is not None else "finish"

    async def finish(state: LookBackState) -> dict:
        state = dict(state)
        brief = LookBackRunBriefV1.model_validate(state["brief"])
        try:
            answered = await asyncio.to_thread(store.answered, brief.day)
            refused = await asyncio.to_thread(store.refused, brief.day)
        except (OSError, ValueError) as exc:
            released = await admission.release(state, "failed")
            return {**released, "status": "failed", "last_error": f"look_back_files_unreadable: {exc}"[:500]}
        await uncover_settled(brief.day)
        ids = {str(n): i for n, i in sorted(answered.items())}
        missing = [str(n) for n in range(1, brief.items + 1) if n not in answered and n not in refused]
        if missing:
            released = await admission.release(state, "failed")
            return {**released, "status": "failed", "answer_ids": ids, "last_error": f"look_back_incomplete:{','.join(missing)}"}
        await chronicle(brief.day)      # a day that ends unfinished gets its row from the tick after the window
        released = await admission.release(state, "completed")
        return {**released, "status": "completed", "outcome": "complete", "answer_ids": ids}

    async def failed(state: LookBackState) -> dict:
        released = await admission.release(dict(state), "failed")
        await uncover_settled(LookBackRunBriefV1.model_validate(state["brief"]).day)
        return {**released, "status": "failed"}

    g = StateGraph(LookBackState)
    for name, node in {"precheck": precheck, "resource_request": resource_request, "resource_wait": resource_wait,
                       "step": step, "retry_wait": retry_wait, "finish": finish, "failed": failed}.items():
        g.add_node(name, node)
    g.add_edge(START, "precheck")
    g.add_conditional_edges("precheck", after_precheck)
    g.add_conditional_edges("resource_request", lambda s: "failed" if s.get("status") == "failed" else "resource_wait")
    g.add_conditional_edges("resource_wait", after_wait, {"granted": "step", "request": "resource_request", "failed": "failed"})
    g.add_conditional_edges("step", after_step)
    g.add_edge("retry_wait", "precheck")
    g.add_edge("finish", END)
    g.add_edge("failed", END)
    return g.compile(checkpointer=checkpointer)
