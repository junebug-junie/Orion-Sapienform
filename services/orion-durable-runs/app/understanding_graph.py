"""``mind.understanding``: one run of Orion's standing picture, and what they expect because of it. Who reads it: app/understanding_picture.py.

gather -> resource_request -> resource_wait -> synthesize -> verify_and_persist -> answer_back -> schedule_grade -> expect_menu
       -> resource_request -> resource_wait -> expect -> place_guesses -> finish

* ``gather`` needs no GPU: new events, Prime's concerns, the last picture. All of it is checkpointed, so the reply is always
  judged against what the model was shown.
* ``synthesize`` is the one model call, under the run's pool hold. It checkpoints the reply as text. Nothing new, no
  claim whose time is up and no guess that went wrong: the model is not asked, and the earlier claims are only checked again.
* ``verify_and_persist`` lets the hold go, reads every cited event again, and stores one version or one miss. A kill before
  or inside it stores exactly one (app/understanding_store.py ``persist``). The answers to misses are stored with it.
* ``answer_back`` (WAY_ROUND_ANSWERS_ENABLED, off by default) stores what Orion said about each thing that came back to them, and opens the
  pursuits they asked for there (app/mind_answers.py). It never fails the run. Off: it does nothing.
* The steps from ``expect_menu`` on are app/expecting_step.py. They can end without a guess, and never fail the run.
* A model that keeps failing, or a reply nobody can read, ends as a ``model_error`` miss. The run then completes.
"""
from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable, TypedDict

from app.admitted_graph import (
    AdmissionDeps, HoldLost, HoldRecalled, RunControlPending, WorkflowDeadline, listener_wait, replay_if_requeued,
    resource_nodes, taken_back,
)
from app.expecting_step import ExpectingDeps, expecting_detail, expecting_nodes, expecting_now
from orion.expecting.misses import Miss
from orion.feeling.shift import with_words
from orion.schemas.expecting import UnderstandingMissAnswerV1
from orion.schemas.gpu_pool import GpuLeaseRefV1
from orion.schemas.understanding import UnderstandingClaimV1, UnderstandingRunBriefV1
from orion.understanding.back import LeftMiss, back_rows
from orion.understanding.prompt import PromptInputs
from orion.understanding.self_context import SelfContext, with_own_words
from orion.understanding.record import (
    UnderstandingRecord, UnderstandingReplyError, build_run_end, cited_ids, error_miss, read_reply,
)

logger = logging.getLogger("orion-durable-runs.understanding")

UNDERSTANDING_VERB = "mind_understanding_v1"


@dataclass(frozen=True)
class UnderstandingDeps:
    gather: Callable[[UnderstandingRunBriefV1, str], Awaitable[dict[str, Any]]]
    ask: Callable[..., Awaitable[dict[str, str]]]  # runner._call_verb_reply: {"text", "model"}
    read_events: Callable[[list[str]], Awaitable[tuple[dict[str, Any], dict[str, Any]]]]
    persist: Callable[[str, UnderstandingRecord, list[UnderstandingMissAnswerV1]], Awaitable[dict[str, Any]]]
    wake_grader: Callable[[], None] = lambda: None
    lost_texts: Callable[[list[str]], Awaitable[set[str]]] | None = None  # which of these words already lost their record
    expecting: ExpectingDeps | None = None  # None: switched off
    read_self: Callable[..., Awaitable[SelfContext]] | None = None  # Orion's own words, by the ids the gather chose
    # (run id, the ids of the events it was shown, what it built). None: Step 1b is off, and nothing is counted as used.
    note_use: Callable[[str, list[str], UnderstandingRecord], Awaitable[Any]] | None = None
    # (run id, the ids of the events it was shown, which thing gave which one its seat). Only with WAY_ROUND_SEATS_ENABLED.
    note_seats: Callable[[str, list[str], dict[str, list[str]]], Awaitable[Any]] | None = None
    # (run id, one plain mind_answer row for each question that was asked). None: WAY_ROUND_ANSWERS_ENABLED is off.
    answer_back: Callable[[str, list[dict[str, Any]]], Awaitable[dict[str, int]]] | None = None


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
    back: list[dict[str, Any]]      # what was said about what came back, for answer_back. Only with WAY_ROUND_ANSWERS_ENABLED
    expect: dict[str, Any] | None   # app/expecting_step.py: the menu while guessing, then how it ended


async def prompt_to_ask(deps: UnderstandingDeps, gathered: dict[str, Any]) -> tuple[str, str | None]:
    """(the prompt, why Orion's own words are not in it after all). Only their ids are saved with the run, so they are read again now."""
    plain, own = gathered["shown"]["prompt"], gathered.get("self") or {}
    if not own.get("shown") or deps.read_self is None:
        return plain, None
    try:
        return with_own_words(own["prompt"], await deps.read_self(own["shown"], to_show=True)), None
    except Exception as exc:  # noqa: BLE001 -- the picture is then made without them, as before
        logger.warning("understanding_self_not_shown err=%s: %s", type(exc).__name__, str(exc)[:200])
        return plain, "taken_back" if type(exc).__name__ == "AnswerTakenBack" else "unread"


def self_detail(read: dict[str, Any], reply: dict[str, Any]) -> dict[str, Any]:
    """Which of Orion's own words the model was shown, by row id. Read and not shown, when the model had nothing to be asked."""
    if read.get("shown"):
        why = "not_asked" if not reply.get("asked") else "no_reply" if reply.get("error") else reply.get("self_why_not")
        return {"self_shown": None if why else read["shown"], "self_why_not": why}
    return {"self_shown": read.get("shown"), "self_why_not": read.get("why_not")}


def finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    """No claim text: this goes on the bus."""
    brief, result, reply = state.get("brief") or {}, state.get("result") or {}, state.get("reply") or {}
    gathered = state.get("gathered") or {}
    misses = (gathered.get("shown") or {}).get("misses") or {}
    return {"line": "understanding", "trigger_kind": brief.get("trigger_kind"), "trigger_ref": brief.get("trigger_ref"),
            "outcome": result.get("outcome"), "version_id": result.get("version_id"), "miss_id": result.get("miss_id"),
            "claims": result.get("claims"), "unread_names": result.get("unread_names"),
            "events_shown": gathered.get("events_shown"), "elapsed_ms": reply.get("elapsed_ms"),
            "model": reply.get("model"), "gpu_role": reply.get("role"),
            "wake_line": gathered.get("wake_line"), "misses_shown": len(misses), "miss_answers": result.get("miss_answers") or {},
            **self_detail(gathered.get("self") or {}, reply),
            **({"feeling_transitions": result["feeling_transitions"]} if result.get("feeling_transitions") else {}),
            **({"answers_back": result["answers_back"]} if result.get("answers_back") else {}),
            "expecting": expecting_detail(state)}


def build_understanding_graph(deps: UnderstandingDeps, admission: AdmissionDeps, checkpointer: Any):
    from langgraph.graph import END, START, StateGraph

    resource_request, resource_wait, after_wait = resource_nodes(admission)
    expect_menu, resource_request, resource_wait, expect, place_guesses = expecting_nodes(
        deps.expecting, admission, resource_request=resource_request, resource_wait=resource_wait)

    async def gather(state: UnderstandingState) -> dict:
        got = await deps.gather(UnderstandingRunBriefV1.model_validate(state["brief"]), state["run_id"])
        return {"gathered": got, "status": "running",
                **({} if got["ask"] else {"reply": {"asked": False, "elapsed_ms": 0.0}})}

    async def synthesize(state: UnderstandingState) -> dict:
        brief = UnderstandingRunBriefV1.model_validate(state["brief"])

        async def operation(held: dict[str, Any]) -> dict[str, Any]:
            lease = GpuLeaseRefV1.model_validate({k: held["lease"][k] for k in ("lease_id", "generation", "role", "holder")})
            prompt, no_self = await prompt_to_ask(deps, state["gathered"])
            began = time.monotonic()
            got = await deps.ask(UNDERSTANDING_VERB, {"understanding_prompt": prompt},
                                 brief.llm_route, gpu_lease=lease, timeout_sec=brief.timeout_sec,
                                 user_text="Bring the standing picture up to date.")
            return {"reply": {"asked": True, "text": got["text"], "model": got["model"], "role": lease.role, "self_why_not": no_self,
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
        released = await admission.release(dict(state), "completed")
        brief = UnderstandingRunBriefV1.model_validate(state["brief"])
        got, reply = state["gathered"], state["reply"]
        as_of = datetime.fromisoformat(got["as_of"])
        previous = [UnderstandingClaimV1.model_validate(c) for c in got["previous"]]
        by_id = {c.claim_id: c for c in previous}
        shown = PromptInputs(prompt=got["shown"]["prompt"], events=got["shown"]["events"], concerns=got["shown"]["concerns"],
                             previous={h: by_id[i] for h, i in got["shown"]["previous"].items()}, as_of=as_of,
                             # .get: a run checkpointed before 2026-12-25 has none of these
                             due=frozenset(got["shown"].get("due") or ()),
                             misses={h: Miss.read(m) for h, m in (got["shown"].get("misses") or {}).items()},
                             left={h: LeftMiss.read(m) for h, m in (got["shown"].get("left") or {}).items()},
                             asks_back=bool(got["shown"].get("asks_back")))
        unread, answers, back = 0, [], []
        try:
            if reply.get("error"):
                raise UnderstandingReplyError(reply["error"])
            parsed = read_reply(reply["text"] if reply["asked"] else None, shown)
        except UnderstandingReplyError as exc:
            record: UnderstandingRecord = error_miss(state["run_id"], brief, as_of=as_of, detail=str(exc), counts=got["counts"])
        else:
            unread = parsed.unread
            events, bodies = await deps.read_events(cited_ids(parsed, previous))
            if got.get("told"):  # judged with the words it was shown, whatever the switch says by now
                bodies = with_words(bodies, got["told"])
            seen = self_detail(got.get("self") or {}, reply)["self_shown"]
            me = await deps.read_self(seen, to_show=False) if seen and deps.read_self is not None else None
            lost = set(got.get("lost_texts") or ())
            if deps.lost_texts is not None:
                # The words of a claim that lost its record earlier cannot come back as a new claim. A standing claim leaves only
                # when its record was lost as the model was asked.
                standing = {c.claim_text for c in previous}
                lost |= await deps.lost_texts([" ".join(c.text.split()) for c in parsed.candidates or () if c.text not in standing])
            record, answers = build_run_end(
                state["run_id"], brief, parsed, asked=reply["asked"], as_of=as_of, previous=previous,
                parent_version_id=got["parent_version_id"], prime_state_ref=got["prime_state_ref"],
                concerns=got["concerns"], events=events, bodies=bodies,
                # Not asked: the claims left are the parent's, so its model wrote them.
                model_id=reply.get("model") if reply["asked"] else got.get("parent_model_id"),
                elapsed_ms=reply["elapsed_ms"], counts=got["counts"], time_up=got.get("time_up") or (), lost_texts=lost,
                misses=list(shown.misses.values()), wake_line=got.get("wake_line"),
                self_texts=me.texts() if me else ())
            if shown.asks_back and reply["asked"]:  # not asked: the questions were in no prompt
                back = back_rows(state["run_id"], misses=shown.misses, left=shown.left, said=parsed.back, native=answers, at=as_of)
        stored = await deps.persist(state["run_id"], record, answers)
        if deps.note_seats is not None and got.get("about_seats") and reply.get("asked") and not reply.get("error"):
            await deps.note_seats(state["run_id"], [str(e) for e in shown.events.values()], got["about_seats"])
        if deps.note_use is not None and stored.get("version_id"):
            await deps.note_use(state["run_id"], [str(e) for e in shown.events.values()], record)
        logger.info("understanding_run_stored run=%s outcome=%s claims=%s", state["run_id"], stored.get("outcome"),
                    stored.get("claims"))
        felt = got.get("feeling")  # only with AROUSAL_SPELL_UNDERSTANDING_ENABLED
        if felt is not None:
            logger.info("understanding_feeling run=%s arm=%s seated=%d displaced=%s", state["run_id"], felt["arm"], len(felt["seated"]),
                        ",".join(d["source_kind"] for d in felt.get("displaced") or ()) or "none")
        transitions = got.get("feeling_transitions")  # only with FEELING_UNDERSTANDING_ENABLED
        if transitions is not None:
            logger.info("understanding_feeling_transitions run=%s arm=%s in_window=%d seated=%d", state["run_id"],
                        transitions["arm"], transitions["in_window"], transitions["seated"])
        return {**released, "status": "running", **({"back": back} if back else {}), "result": {
            **stored, "unread_names": unread, "miss_answers": dict(Counter(a.answer for a in answers)),
            **({"feeling": felt} if felt is not None else {}),
            **({"feeling_transitions": transitions} if transitions is not None else {})}}

    async def answer_back(state: UnderstandingState) -> dict:
        if deps.answer_back is None or not state.get("back"):
            return {"status": "running"}
        try:
            done = await deps.answer_back(state["run_id"], state["back"])
        except Exception as exc:  # noqa: BLE001 -- the picture is stored, and goes on
            logger.warning("understanding_answer_back_failed run=%s err=%s", state["run_id"], type(exc).__name__)
            done = {"failed": len(state["back"])}
        return {"status": "running", "result": {**(state.get("result") or {}), "answers_back": done}}

    async def schedule_grade(state: UnderstandingState) -> dict:
        """Wakes the grader's own loop. A lost wake only costs one of its rounds: it looks for ungraded versions itself."""
        if (state.get("result") or {}).get("version_id"):
            deps.wake_grader()
        return {"status": "running"}

    async def finish(state: UnderstandingState) -> dict:
        return {**await admission.release(dict(state), "completed"), "status": "completed"}

    async def failed(state: UnderstandingState) -> dict:
        return {**await admission.release(dict(state), "failed"), "status": "failed"}

    def after_expect_wait(state: UnderstandingState) -> str:
        """After a shared resource step, in either phase."""
        if state.get("expect") and not expecting_now(state):
            return "over"  # no seat: the guesses ended, and the picture is stored
        return "expect" if (where := after_wait(state)) == "granted" and expecting_now(state) else where

    def after_expect(state: UnderstandingState) -> str:
        return "resource_request" if state.get("status") == "waiting_resource" else "place_guesses"

    def after_synthesize(state: UnderstandingState) -> str:
        return {"waiting_resource": "resource_request", "failed": "failed"}.get(state.get("status"), "verify_and_persist")

    g = StateGraph(UnderstandingState)
    for name, node in {"gather": gather, "resource_request": resource_request, "resource_wait": resource_wait,
                       "synthesize": synthesize, "verify_and_persist": verify_and_persist, "answer_back": answer_back, "schedule_grade": schedule_grade,
                       "expect_menu": expect_menu, "expect": expect, "place_guesses": place_guesses, "finish": finish, "failed": failed}.items():
        g.add_node(name, node)
    g.add_edge(START, "gather")
    g.add_conditional_edges("gather", lambda s: "verify_and_persist" if s.get("reply") else "resource_request",
                            ["verify_and_persist", "resource_request"])
    g.add_conditional_edges("resource_request", lambda s: "failed" if s.get("status") == "failed" else
                            "finish" if after_expect_wait(s) == "over" else "resource_wait", ["failed", "finish", "resource_wait"])
    g.add_conditional_edges("resource_wait", after_expect_wait, {
        "granted": "synthesize", "expect": "expect", "over": "finish", "request": "resource_request", "failed": "failed"})
    g.add_conditional_edges("synthesize", after_synthesize, ["resource_request", "failed", "verify_and_persist"])
    g.add_edge("verify_and_persist", "answer_back")
    g.add_edge("answer_back", "schedule_grade")
    g.add_edge("schedule_grade", "expect_menu")
    g.add_conditional_edges("expect_menu", lambda s: "resource_request" if expecting_now(s) else "finish", ["resource_request", "finish"])
    g.add_conditional_edges("expect", after_expect, ["resource_request", "place_guesses"])
    g.add_edge("place_guesses", "finish")
    g.add_edge("finish", END)
    g.add_edge("failed", END)
    return g.compile(checkpointer=checkpointer)
