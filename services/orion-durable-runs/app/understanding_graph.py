"""``mind.understanding``: one run of Orion's standing picture (Step 1a, shadow; nothing reads it yet).

gather -> resource_request -> resource_wait -> synthesize -> verify_and_persist -> schedule_grade -> finish

* ``gather`` needs no GPU: new events, Prime's concerns, the last picture. All of it is checkpointed, so the reply is always
  judged against what the model was shown.
* ``synthesize`` is the one model call, under the run's pool hold. It checkpoints the reply as text. No new events: the model
  is not asked, and the earlier claims are only checked again.
* ``verify_and_persist`` lets the hold go, reads every cited event again, and stores one version or one miss. A kill before
  or inside it stores exactly one (app/understanding_store.py ``persist``).
* ``expect`` (only while UNDERSTANDING_EXPECTING_ENABLED, off by default; app/understanding_expect.py): between ``schedule_grade`` and
  ``finish``, the same model says what the new picture makes more or less likely. The hold is then kept until ``finish``.
* A model that keeps failing, or a reply nobody can read, ends as a ``model_error`` miss. The run then completes.
"""
from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable, Optional, TypedDict

from app.admitted_graph import (
    AdmissionDeps, HoldLost, HoldRecalled, RunControlPending, WorkflowDeadline, listener_wait, replay_if_requeued,
    resource_nodes, taken_back,
)
from app.pool_hold import is_hold_ref
from app.understanding_expect import GUESS_TIMEOUT_SEC, UnderstandingExpect
from orion.expecting.returns import judge_answers, read_with_answers
from orion.schemas.expecting import ReturnedClaimV1
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.understanding import UnderstandingClaimV1, UnderstandingRunBriefV1
from orion.understanding.prompt import PromptInputs
from orion.understanding.record import (
    UnderstandingRecord, UnderstandingReplyError, build_record, cited_ids, error_miss, read_reply,
)

logger = logging.getLogger("orion-durable-runs.understanding")

UNDERSTANDING_VERB = "mind_understanding_v1"


@dataclass(frozen=True)
class UnderstandingDeps:
    gather: Callable[[UnderstandingRunBriefV1, str], Awaitable[dict[str, Any]]]
    ask: Callable[..., Awaitable[dict[str, str]]]  # runner._call_verb_reply: {"text", "model"}
    read_events: Callable[[list[str]], Awaitable[tuple[dict[str, Any], dict[str, Any]]]]
    persist: Callable[[str, UnderstandingRecord], Awaitable[dict[str, Any]]]
    wake_grader: Callable[[], None] = lambda: None
    expect: Callable[[], Optional[UnderstandingExpect]] = lambda: None  # None: Expecting is switched off


class UnderstandingState(TypedDict, total=False):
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
    last_error: str | None
    gathered: dict[str, Any]
    reply: dict[str, Any] | None    # {"asked", "text", "model", "elapsed_ms", "role", "error"}
    result: dict[str, Any] | None   # what was stored
    expecting: dict[str, Any] | None   # only while Expecting is on: how many guesses were placed, or why none


def finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    """No claim text: this goes on the bus."""
    brief, result, reply = state.get("brief") or {}, state.get("result") or {}, state.get("reply") or {}
    gathered = state.get("gathered") or {}
    return {"line": "understanding", "trigger_kind": brief.get("trigger_kind"), "trigger_ref": brief.get("trigger_ref"),
            "outcome": result.get("outcome"), "version_id": result.get("version_id"), "miss_id": result.get("miss_id"),
            "claims": result.get("claims"), "unread_names": result.get("unread_names"),
            "events_shown": gathered.get("events_shown"), "elapsed_ms": reply.get("elapsed_ms"),
            "model": reply.get("model"), "gpu_role": reply.get("role"),
            **({"expecting": state["expecting"]} if state.get("expecting") else {}),
            **({"miss_answers": result["miss_answers"]} if result.get("miss_answers") else {})}


def build_understanding_graph(deps: UnderstandingDeps, admission: AdmissionDeps, checkpointer: Any):
    from langgraph.graph import END, START, StateGraph

    resource_request, resource_wait, after_wait = resource_nodes(admission)

    def guessing() -> Optional[UnderstandingExpect]:
        part = deps.expect()
        return part if part is not None and part.guesses_on else None

    def after_grade(state: UnderstandingState) -> str:
        return "expect" if (state.get("result") or {}).get("version_id") and guessing() is not None else "finish"

    async def gather(state: UnderstandingState) -> dict:
        got = await deps.gather(UnderstandingRunBriefV1.model_validate(state["brief"]), state["run_id"])
        return {"gathered": got, "status": "running",
                **({} if got["events_shown"] or got.get("misses") else {"reply": {"asked": False, "elapsed_ms": 0.0}})}

    async def synthesize(state: UnderstandingState) -> dict:
        brief = UnderstandingRunBriefV1.model_validate(state["brief"])

        async def operation(held: dict[str, Any]) -> dict[str, Any]:
            lease = GpuLeaseRefV1.model_validate({k: held["lease"][k] for k in ("lease_id", "generation", "role", "holder")})
            began = time.monotonic()
            got = await deps.ask(UNDERSTANDING_VERB, {"understanding_prompt": state["gathered"]["shown"]["prompt"]},
                                 brief.llm_route, gpu_lease=lease, timeout_sec=brief.timeout_sec,
                                 user_text="Bring the standing picture up to date.")
            return {"reply": {"asked": True, "text": got["text"], "model": got["model"], "role": lease.role,
                              "elapsed_ms": round((time.monotonic() - began) * 1000, 1)}}

        waiting = {"status": "waiting_resource"}
        try:
            return {**await admission.execute(dict(state), operation), "status": "running", "attempt": 0, "last_error": None}
        except WorkflowDeadline:
            released = await admission.release(dict(state), "workflow_deadline")
            return {**released, "status": "failed", "last_error": "workflow_deadline"}
        except RunControlPending:
            raise
        except HoldRecalled:
            return {**waiting, "lease": None, "hold": None}
        except HoldLost as exc:  # the pool keeps the run's place; no attempt is spent
            return await taken_back(admission, dict(state), exc.release_reason, f"{type(exc).__name__}: {exc}", waiting)
        except Exception as exc:  # noqa: BLE001 -- a real call failed: a bounded number of tries
            # Nobody was listening, or an urgent turn took the seat: ask again, and spend no attempt.
            parked = (await listener_wait(admission, dict(state), exc, waiting=waiting)
                      or await replay_if_requeued(admission, dict(state), waiting))
            if parked is not None:
                return parked
            attempt = int(state.get("attempt") or 0) + 1
            error = f"{type(exc).__name__}: {exc}"[:500]
            if attempt >= admission.max_attempts:
                return {"reply": {"asked": True, "error": error, "elapsed_ms": 0.0}, "attempt": attempt,
                        "status": "running", "last_error": error}
            released = await admission.release(dict(state), "attempt_failed", keep_requeued=True)
            return {**released, **waiting, "attempt": attempt, "last_error": error}

    async def verify_and_persist(state: UnderstandingState) -> dict:
        if admission.guard is not None:
            try:  # an operator's pause or cancel wins; a deadline does not, because the model call is already paid for
                await admission.guard(dict(state))
            except WorkflowDeadline:
                pass
        # Expecting asks its two questions under this same hold, and ``finish`` gives it back.
        released = {} if guessing() is not None else await admission.release(dict(state), "completed")
        brief = UnderstandingRunBriefV1.model_validate(state["brief"])
        got, reply = state["gathered"], state["reply"]
        as_of = datetime.fromisoformat(got["as_of"])
        previous = [UnderstandingClaimV1.model_validate(c) for c in got["previous"]]
        by_id = {c.claim_id: c for c in previous}
        shown = PromptInputs(prompt=got["shown"]["prompt"], events=got["shown"]["events"], concerns=got["shown"]["concerns"],
                             previous={h: by_id[i] for h, i in got["shown"]["previous"].items()})
        misses = got.get("misses")
        returned = [ReturnedClaimV1.model_validate(r) for r in misses["returned"]] if misses else []
        said: dict[str, Any] = {}
        answers = []
        unread = 0
        try:
            if reply.get("error"):
                raise UnderstandingReplyError(reply["error"])
            if misses and reply["asked"]:
                parsed, said = read_with_answers(reply["text"], shown, misses["ids"])
            else:
                parsed = read_reply(reply["text"] if reply["asked"] else None, shown)
        except UnderstandingReplyError as exc:
            record: UnderstandingRecord = error_miss(state["run_id"], brief, as_of=as_of, detail=str(exc), counts=got["counts"])
        else:
            unread = parsed.unread
            events, bodies = await deps.read_events(cited_ids(parsed, previous))
            record = build_record(
                state["run_id"], brief, parsed, asked=reply["asked"], as_of=as_of, previous=previous,
                parent_version_id=got["parent_version_id"], prime_state_ref=got["prime_state_ref"],
                concerns=got["concerns"], events=events, bodies=bodies,
                # Not asked: the claims left are the parent's, so its model wrote them.
                model_id=reply.get("model") if reply["asked"] else got.get("parent_model_id"),
                elapsed_ms=reply["elapsed_ms"], counts=got["counts"],
                linked_only=bool(got.get("linked_only")), settled_by={r.claim_id: r.seen_refs for r in returned})
            if misses and reply["asked"]:
                answers = judge_answers(state["run_id"], record, returned, misses["ids"], said, previous,
                                        datetime.fromisoformat(misses["read_at"]))
        stored = await (deps.persist(state["run_id"], record, answers) if answers else deps.persist(state["run_id"], record))
        logger.info("understanding_run_stored run=%s outcome=%s claims=%s", state["run_id"], stored.get("outcome"),
                    stored.get("claims"))
        return {**released, "status": "running", "result": {
            **stored, "unread_names": unread, **({"miss_answers": dict(Counter(a.answer for a in answers))} if answers else {})}}

    async def schedule_grade(state: UnderstandingState) -> dict:
        """Wakes the grader's own loop. A lost wake only costs one of its rounds: it looks for ungraded versions itself."""
        if (state.get("result") or {}).get("version_id"):
            deps.wake_grader()
        return {"status": "running"}

    async def expect(state: UnderstandingState) -> dict:
        """The picture is stored already, so nothing here may fail the run or wait for another seat."""
        part = guessing()
        if part is None:  # switched off while this run was on its way
            return {"status": "running"}
        if not is_hold_ref(state.get("lease")):
            # Its claims were only checked again, or the worker restarted and gave the seat back. Waiting for another would hold up the next picture.
            got = {"placed": 0, "why": "the run has no seat"}
            part.note(state["run_id"], got)
            return {"status": "running", "expecting": got}
        brief = UnderstandingRunBriefV1.model_validate(state["brief"])

        async def operation(held: dict[str, Any]) -> dict[str, Any]:
            lease = GpuLeaseRefV1.model_validate({k: held["lease"][k] for k in ("lease_id", "generation", "role", "holder")})
            return {"expecting": await part.guess(state["run_id"], state["result"]["version_id"], lambda prompt: deps.ask(
                UNDERSTANDING_VERB, {"understanding_prompt": prompt}, brief.llm_route, gpu_lease=lease, timeout_sec=GUESS_TIMEOUT_SEC / 2,
                user_text="Say what is more or less likely than usual."))}

        try:
            got = (await admission.execute({**state, "node_timeout_sec": GUESS_TIMEOUT_SEC}, operation))["expecting"]
        except RunControlPending:
            raise
        except Exception as exc:  # noqa: BLE001 -- a guess is worth no second try: the next picture makes its own
            got = {"placed": 0, "why": f"{type(exc).__name__}: {exc}"[:300]}
        part.note(state["run_id"], got)
        return {"status": "running", "expecting": got}

    async def finish(state: UnderstandingState) -> dict:
        return {**await admission.release(dict(state), "completed"), "status": "completed"}

    async def failed(state: UnderstandingState) -> dict:
        return {**await admission.release(dict(state), "failed"), "status": "failed"}

    def after_synthesize(state: UnderstandingState) -> str:
        return {"waiting_resource": "resource_request", "failed": "failed"}.get(state.get("status"), "verify_and_persist")

    g = StateGraph(UnderstandingState)
    for name, node in {"gather": gather, "resource_request": resource_request, "resource_wait": resource_wait,
                       "synthesize": synthesize, "verify_and_persist": verify_and_persist, "schedule_grade": schedule_grade, "expect": expect,
                       "finish": finish, "failed": failed}.items():
        g.add_node(name, node)
    g.add_edge(START, "gather")
    g.add_conditional_edges("gather", lambda s: "verify_and_persist" if s.get("reply") else "resource_request",
                            ["verify_and_persist", "resource_request"])
    g.add_conditional_edges("resource_request", lambda s: "failed" if s.get("status") == "failed" else "resource_wait",
                            ["failed", "resource_wait"])
    g.add_conditional_edges("resource_wait", after_wait,
                            {"granted": "synthesize", "request": "resource_request", "failed": "failed"})
    g.add_conditional_edges("synthesize", after_synthesize, ["resource_request", "failed", "verify_and_persist"])
    g.add_edge("verify_and_persist", "schedule_grade")
    g.add_conditional_edges("schedule_grade", after_grade, ["expect", "finish"])
    g.add_edge("expect", "finish")
    g.add_edge("finish", END)
    g.add_edge("failed", END)
    return g.compile(checkpointer=checkpointer)
