"""exploration.commission: one investigation or one replicant's review that Prime asked for (issue #5159, step 7b).

    work -> work          one thing done, and its result saved
    work -> retry_wait    a gate said no, or a service was away. The state says which (``waits_for``)
    work -> finish        it has an answer
    work -> failed        it has none, and the state says why

One pass of ``work`` does one thing: plan the calls, open the row, open records, or make one model call. Each thing is saved before the next, and each can be done
again without a second effect: the plan is found by the run's id, and orion-explorer answers a request it already has with what it stored. So a restart
goes on where it stopped. A model call that was under way is billed and made again.

The run holds no GPU. Its calls ask the pool one by one (app/commission_calls.py), so it can wait for hours and block nobody. It writes nothing but the
explorer's row, and its answer stays in its state, where orion-mind reads it (app/commissions.py).

An investigation opens the records its findings rest on, says what the claim is and what would make it false, opens what could show that, and then answers
(orion/exploration/investigation.py). A review reads the finding, the words of its records and curiosity's own runs (orion/curiosity/replica/review.py).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional, TypedDict

from app.admitted_graph import retry_wait_node
from app.commission_calls import CommissionCalls, Lost, Wait
from orion.curiosity.replica import review
from orion.exploration import investigation as rules
from orion.schemas.exploration_commission import (RECORDS_MAX, CommissionRequestV1, EvidencePageV1, ExplorationCommissionBriefV1,
                                                  InvestigationAnswerV1, InvestigationEndV1, InvestigationOpenV1, InvestigationPageV1,
                                                  InvestigationStepV1, investigation_work_id)

logger = logging.getLogger("orion-durable-runs.commission")

WAIT_SEC = 300.0
TRIES = 2                               # model calls for one step
CLOSE_GIVE_UP = timedelta(hours=1)      # after the run's own end, for the explorer's row. Before the driver's deadline
USE = {"investigate": "investigation", "review": "replicant"}


class Final(Exception):
    """It can not be done, now or later, and why."""


@dataclass
class CommissionDeps:
    calls: CommissionCalls
    is_on: Callable[[str], bool]
    open_work: Callable[[InvestigationOpenV1], Awaitable[InvestigationPageV1]]          # these four raise Wait or Final
    step: Callable[[str, InvestigationStepV1], Awaitable[InvestigationPageV1]]
    end_work: Callable[[str, InvestigationEndV1], Awaitable[InvestigationPageV1]]
    evidence: Callable[[list[str]], Awaitable[EvidencePageV1]]
    curiosity_runs: Callable[[], Awaitable[dict[str, Any]]]                              # {runs, outcomes, outcomes_error}; raises Wait
    want_since: Callable[[str, CommissionRequestV1], Awaitable[datetime]]
    now: Callable[[], datetime] = field(default=lambda: datetime.now(timezone.utc))


class CommissionState(TypedDict, total=False):
    run_id: str
    correlation_id: str
    workflow: str
    brief: dict[str, Any]
    admission: dict[str, Any]
    requested_at: str
    status: str
    attempt: int
    last_error: str | None
    lease: dict[str, Any] | None
    hold: dict[str, Any] | None
    planned: bool
    to_open: list[str] | None           # chosen, and not opened yet. None: nothing chosen yet
    rounds: int                         # answers that said what to open
    enough: bool
    claim: str | None
    false_if: str | None
    before_claim: int                   # records opened before the claim was first made
    material: dict[str, Any] | None     # a review's reads
    tries: int
    problem: str | None
    served_by: str | None
    waits_for: str | None
    retry_at: str | None
    end: dict[str, Any] | None          # {state, reason}
    answer: dict[str, Any] | None
    closed: bool


def asked(state: dict[str, Any]) -> ExplorationCommissionBriefV1:
    return ExplorationCommissionBriefV1.model_validate(state["brief"])


def moved(**got: Any) -> dict[str, Any]:
    return {"tries": 0, "problem": None, "waits_for": None, "retry_at": None, "status": "running", **got}


def ended(state: str, reason: Optional[str] = None, **got: Any) -> dict[str, Any]:
    return moved(end={"state": state, "reason": reason[:300] if reason else None}, **got)


async def work_once(state: dict[str, Any], deps: CommissionDeps) -> dict[str, Any]:
    brief, now = asked(state), deps.now()
    req = brief.request
    try:
        if state.get("end"):
            return await _close(state, brief, deps)
        if not deps.is_on(req.ask):
            return ended("expired", "it was switched off")
        if now >= brief.ends_by:
            return ended("expired", f"its time ran out. It last waited for: {state.get('waits_for') or 'nothing'}")
        if not state.get("planned"):
            await deps.calls.plan(state["run_id"], USE[req.ask], rules.CALLS_PLANNED if req.ask == "investigate" else 1)
            return moved(planned=True)
        return await (_investigate if req.ask == "investigate" else _review)(state, req, deps)
    except Wait as exc:
        logger.info("commission_waits run=%s for=%s", state["run_id"], exc)
        return {"waits_for": str(exc)[:300], "retry_at": (now + timedelta(seconds=WAIT_SEC)).isoformat(), "status": "retrying"}
    except Final as exc:
        return ended("failed", str(exc))
    except (Lost, rules.Unusable) as exc:
        tries, unusable = int(state.get("tries") or 0) + 1, isinstance(exc, rules.Unusable)
        logger.info("commission_try_lost run=%s try=%s why=%s", state["run_id"], tries, exc)
        if tries >= TRIES:
            return ended("failed", f"{tries} tries at one step gave no usable answer. The last: {exc}")
        return moved(tries=tries, problem=str(exc) if unusable else None)


async def _ask(state: dict[str, Any], req: CommissionRequestV1, deps: CommissionDeps, verb: str, prompt: str) -> Any:
    return await deps.calls.ask(state["run_id"], USE[req.ask], verb, "commission_prompt", prompt,
                                want_since=await deps.want_since(state["run_id"], req), object_ref=f"prime_thought:{req.thought_id}")


async def _investigate(state: dict[str, Any], req: CommissionRequestV1, deps: CommissionDeps) -> dict[str, Any]:
    page = await deps.open_work(InvestigationOpenV1(request_id=req.request_id, finding_ids=req.finding_ids, question=req.question,
                                                    parent_request_id=req.parent_request_id))
    if page.state != "running":
        raise Final(f"its record is closed already ({page.state})")
    rests_on = {r for f in page.findings for r in f.evidence_refs}
    if state.get("to_open") is None:
        return moved(to_open=[o.ref for o in page.options if o.ref in rests_on][:rules.EVIDENCE_FIRST])
    seen = {r.ref for r in page.records}
    if todo := [r for r in state["to_open"] if r not in seen][:RECORDS_MAX - len(page.records)]:
        for ref in todo:
            page = await deps.step(page.work_id, InvestigationStepV1(n=len(page.records) + 1, ref=ref))
        return moved(to_open=[])

    rounds = int(state.get("rounds") or 0)
    tested = sum(r.status == "opened" and r.ref not in rests_on for r in page.records[int(state.get("before_claim") or 0):])
    # The claim is always asked for first, also when nothing more can be opened.
    look = rounds == 0 or (rounds < rules.ROUNDS_MAX and not state.get("enough") and bool(page.options) and len(page.records) < RECORDS_MAX)
    reply = await _ask(state, req, deps, rules.VERB, rules.build_prompt(
        page, question=req.question, claim=state.get("claim"), false_if=state.get("false_if"), last=not look, problem=state.get("problem"),
        tested=tested > 0))
    if look:
        claim, false_if, refs = rules.read_look(reply.text, page)
        before = {"before_claim": len(page.records)} if rounds == 0 else {}
        return moved(rounds=rounds + 1, claim=claim, false_if=false_if, to_open=refs, enough=not refs, served_by=reply.served_by, **before)
    answer = rules.read_answer(reply.text, page, false_if=str(state["false_if"]), looked_after_claim=tested)
    return ended("done", answer=answer.model_dump(mode="json"), served_by=reply.served_by)


async def _review(state: dict[str, Any], req: CommissionRequestV1, deps: CommissionDeps) -> dict[str, Any]:
    if not state.get("material"):
        # Curiosity's runs are all this replicant has. Unread, there is no viewpoint to ask, so it waits.
        runs, page = await deps.curiosity_runs(), await deps.evidence(req.finding_ids)
        finding = page.findings[0]
        words = [page.words[r] for r in finding.evidence_refs if page.words.get(r)]
        return moved(material={"finding": finding.label, "evidence": words[:RECORDS_MAX],
                               "evidence_wordless": len(finding.evidence_refs) - len(words), **runs})
    reply = await _ask(state, req, deps, review.VERB, review.build_prompt(
        review.ReviewInputs(now=deps.now(), question=req.question, **state["material"]), problem=state.get("problem")))
    answer, why = review.read_review(reply.text)
    if answer is None:
        raise rules.Unusable(why)
    return ended("done", answer=answer.model_dump(mode="json"), served_by=reply.served_by)


async def _close(state: dict[str, Any], brief: ExplorationCommissionBriefV1, deps: CommissionDeps) -> dict[str, Any]:
    """Close the explorer's row and give back the calls nobody made. The answer is safe in the state by now."""
    end = state["end"]
    if brief.request.ask == "investigate" and state.get("planned"):     # the row is opened after the plan. Its answer may have been lost
        answer = InvestigationAnswerV1.model_validate(state["answer"]) if end["state"] == "done" else None
        try:
            await deps.end_work(investigation_work_id(brief.request.request_id), InvestigationEndV1(state=end["state"], reason=end["reason"], answer=answer))
        except Final as exc:
            if answer is not None:      # the explorer checks the cites against its own row. Its no wins
                return ended("failed", f"the record refused the answer: {exc}", answer=None)
            logger.warning("commission_row_not_closed run=%s err=%s", state["run_id"], exc)
        except Wait as exc:
            if deps.now() < brief.ends_by + CLOSE_GIVE_UP:
                raise
            logger.warning("commission_row_not_closed run=%s err=%s", state["run_id"], exc)
    try:
        await deps.calls.give_back(state["run_id"])
    except Exception as exc:  # noqa: BLE001 -- the sweeper gives them back once the run is over
        logger.warning("commission_calls_not_given_back run=%s err=%s", state["run_id"], type(exc).__name__)
    return moved(closed=True)


def finish_detail(state: dict[str, Any]) -> dict[str, Any]:
    """Which thread, how it ended and why. The claim itself is read from GET /exploration/commissions."""
    req, end, answer = asked(state).request, state.get("end") or {}, state.get("answer") or {}
    return {"line": "exploration_commission", "ask": req.ask, "request_id": req.request_id, "thread_id": req.thread_id, "end": end.get("state"),
            "reason": end.get("reason"), "verdict": answer.get("verdict") or answer.get("stance"), "served_by": state.get("served_by")}


def build_commission_graph(admission: Any, checkpointer: Any, *, deps: CommissionDeps):
    from langgraph.graph import END, START, StateGraph

    async def work(state: CommissionState) -> dict:
        return await work_once(dict(state), deps)

    async def finish(state: CommissionState) -> dict:
        return {**await admission.release(dict(state), "completed"), "status": "completed"}

    async def failed(state: CommissionState) -> dict:
        reason = (state.get("end") or {}).get("reason") or state.get("last_error") or "it ended without an answer"
        return {**await admission.release(dict(state), "failed"), "status": "failed", "last_error": reason}

    def after(state: CommissionState) -> str:
        if state.get("closed"):
            return "finish" if state["end"]["state"] == "done" else "failed"
        return "retry_wait" if state.get("retry_at") else "work"

    g: StateGraph = StateGraph(CommissionState)
    for name, node in (("work", work), ("retry_wait", retry_wait_node(admission)), ("finish", finish), ("failed", failed)):
        g.add_node(name, node)
    g.add_edge(START, "work")
    g.add_conditional_edges("work", after, ["work", "retry_wait", "finish", "failed"])
    g.add_edge("retry_wait", "work")
    g.add_edge("finish", END)
    g.add_edge("failed", END)
    return g.compile(checkpointer=checkpointer).with_config(recursion_limit=200)


__all__ = ["CommissionDeps", "Final", "build_commission_graph", "finish_detail", "work_once"]
