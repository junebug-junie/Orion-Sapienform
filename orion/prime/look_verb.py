"""Prime asks a camera a question: both ends of the cortex verb skills.perception.prime_look.v1 (rules in orion/prime/look.py).

A look is an act Orion chooses, so it runs through cortex, like orion/exploration/commission_look.py:

1. orion-mind saves the look, opens the act and sends ``plan_request`` to orion-cortex-exec. Prime's thought does not wait.
2. The verb's adapter calls ``forward``: it checks who asked and hands the question to orion-vision-council, which has the pictures.
3. What the council says comes back as the verb's result. orion-mind reads it with ``result_of``.

No answer in time is ``unknown``: not a success, and never tried again. The verb calls no model itself.
"""

from __future__ import annotations

import urllib.error
from typing import Any, Callable, Mapping, Optional

from pydantic import ValidationError

from orion.exploration.commission_look import PRIME_TRIGGER, _post, origin_refusal
from orion.prime.look import unknown
from orion.schemas.prime_look import LOOK_PATH, REASON_CAP, PrimeLookAskV1, PrimeLookResultV1

SKILL = "skills.perception.prime_look.v1"
HOP_SEC = 5.0       # each holder answers this much before the one that waits for it gives up


def plan_request(ask: PrimeLookAskV1, *, act_id: str) -> Any:
    """What orion-mind sends. No recall and no chat stance: both would use up the time the look has."""
    from orion.cognition.plan_loader import build_plan_for_verb
    from orion.schemas.cortex.schemas import PlanExecutionArgs, PlanExecutionRequest

    return PlanExecutionRequest(
        plan=build_plan_for_verb(SKILL, mode="brain"),
        args=PlanExecutionArgs(request_id=ask.look_id, trigger_source=PRIME_TRIGGER, extra={
            "mode": "brain", "recall": {"enabled": False, "required": False}, "options": {"skip_brain_reply_context": True}}),
        context={"skill_args": {"look": ask.model_dump(mode="json")}, "act_id": act_id})


def result_of(reply: Any, *, look_id: str) -> PrimeLookResultV1:
    """The council's answer out of orion-cortex-exec's reply. Anything that can not be read, or is about another look, is unknown."""
    if not isinstance(reply, Mapping):
        return unknown(look_id, "cortex-exec sent something that is not an answer")
    body = reply.get("result")
    for step in reversed((body.get("steps") if isinstance(body, Mapping) else None) or []):
        out = ((step.get("result") if isinstance(step, Mapping) else None) or {}).get(SKILL)
        said = ((out.get("metadata") if isinstance(out, Mapping) else None) or {}).get("skill_result")
        if not isinstance(said, Mapping):
            continue
        try:
            result = PrimeLookResultV1.model_validate(said.get("look"))
        except ValidationError as exc:
            return unknown(look_id, f"the answer could not be read: {_why(exc)}")
        return result if result.look_id == look_id else unknown(look_id, "the answer was about another look")
    return unknown(look_id, str(reply.get("error") or "cortex-exec's answer does not say what became of it"))


# --- inside orion-cortex-exec -----------------------------------------------------------------------------------------------------------


def _timed_out(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError) or (isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError))


def _why(exc: Exception) -> str:
    """Which field was wrong and how, never what stood in it: a reason goes to logs."""
    if isinstance(exc, ValidationError):
        return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'the whole'}: {e['type']}" for e in exc.errors(include_input=False, include_url=False))[:200]
    return f"{type(exc).__name__}: {' '.join(str(exc).split())[:200]}"


def without_words(steps: Any) -> Any:
    """The same steps for the trace of the run (orion:cognition:trace, a table and Hub's cache), without what the camera showed. The answer is kept in
    one place, as an experience. Steps of any other verb come back as they are."""
    out = []
    for step in steps or []:
        mine = (getattr(step, "result", None) or {}).get(SKILL) if isinstance(getattr(step, "result", None), dict) else None
        said = ((mine or {}).get("metadata") or {}).get("skill_result") if isinstance(mine, dict) else None
        if isinstance(said, dict) and isinstance(said.get("look"), dict) and said["look"].get("answer"):
            look = {**said["look"], "answer": "(left out of the trace)"}
            mine = {**mine, "metadata": {**mine["metadata"], "skill_result": {**said, "look": look}}}
            step = step.model_copy(update={"result": {**step.result, SKILL: mine}})
        out.append(step)
    return out


def forward(*, args: Mapping[str, Any], origin: Optional[Mapping[str, Any]], council_url: str,
            post: Callable[[str, dict[str, Any], float], Any] = _post) -> dict[str, Any]:
    """The verb. Blocking: the adapter runs it in a thread."""
    raw = args.get("look") if isinstance(args.get("look"), Mapping) else {}
    raw_id = raw.get("look_id") if isinstance(raw.get("look_id"), str) else None

    def said(result: Optional[PrimeLookResultV1], summary: str, *, status: Optional[str] = None, reason: Optional[str] = None) -> dict[str, Any]:
        return {"skill_name": SKILL, "status": status or result.status, "reason": reason or (result.reason if result else None),
                "summary": summary, "look": result.model_dump(mode="json") if result else None}

    def refused(reason: str, summary: str) -> dict[str, Any]:
        try:
            result = PrimeLookResultV1(look_id=raw_id or "", status="refused", reason=reason[:REASON_CAP])
        except ValidationError:         # it does not even name a look
            result = None
        return said(result, summary, status="refused", reason=reason[:REASON_CAP])

    if why := origin_refusal(origin):
        return refused(f"origin_not_allowed: {why}", f"Only Prime's own thought can ask a camera this way ({why}).")
    try:
        if set(args) != {"look"}:
            raise ValueError("it takes one look and nothing else")
        ask = PrimeLookAskV1.model_validate(args["look"])
    except (ValidationError, ValueError) as exc:
        return refused(f"bad_arguments: {_why(exc)}", "That is not a question a camera can take.")
    within = ask.answer_within_sec
    passed_on = ask.model_copy(update={"answer_within_sec": max(1.0, within - HOP_SEC)})
    try:
        result = PrimeLookResultV1.model_validate(post(f"{council_url.rstrip('/')}{LOOK_PATH}", passed_on.model_dump(mode="json"), within))
        if result.look_id != ask.look_id:
            raise ValueError("orion-vision-council answered about another look")
    except urllib.error.HTTPError as exc:
        result = PrimeLookResultV1(look_id=ask.look_id, status="refused" if 400 <= exc.code < 500 else "failed",
                                   reason=f"orion-vision-council answered {exc.code}")
    except Exception as exc:  # noqa: BLE001 -- a verb answers; it never leaves its caller with a traceback
        result = (unknown(ask.look_id, "orion-vision-council did not answer in time") if _timed_out(exc) else PrimeLookResultV1(
            look_id=ask.look_id, status="failed", reason=_why(exc)))
    # The words stay out of the summary: it goes to logs.
    return said(result, f"The look at the {ask.camera} camera ended: {result.status}.")


__all__ = ["HOP_SEC", "SKILL", "forward", "plan_request", "result_of", "without_words"]
