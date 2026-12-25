"""Prime asks for an investigation or a review: both ends of the cortex verb skills.exploration.commission_work.v1 (issue #5159, step 7b).

It is an act Orion chooses, so it runs through cortex, as a commissioned look does (commission_look.py):

1. orion-mind opens the act, puts the work on Prime's agenda, and sends ``plan_request`` to orion-cortex-exec.
2. The verb's adapter calls ``forward``: it checks who asked, and posts the request to orion-durable-runs, which starts one durable run or says why not.

The same request sent twice is the same run. No answer in time is ``outcome_unknown``: orion-mind then asks orion-durable-runs whether the run is there. No model
call here.
"""

from __future__ import annotations

import urllib.error
from typing import Any, Callable, Mapping, Optional

from pydantic import ValidationError

from orion.exploration.commission_look import PRIME_TRIGGER, _post, origin_refusal
from orion.exploration.commission_look import result_of as _result_of
from orion.schemas.exploration_commission import CommissionReceiptV1, CommissionRequestV1

SKILL = "skills.exploration.commission_work.v1"
WORK_PATH = "/exploration/commissions"


def plan_request(work: CommissionRequestV1, *, act_id: str) -> Any:
    """The request orion-mind sends. No memory and no chat stance, for the reason in commission_look.plan_request."""
    from orion.cognition.plan_loader import build_plan_for_verb
    from orion.schemas.cortex.schemas import PlanExecutionArgs, PlanExecutionRequest

    return PlanExecutionRequest(
        plan=build_plan_for_verb(SKILL, mode="brain"),
        args=PlanExecutionArgs(request_id=work.request_id, trigger_source=PRIME_TRIGGER, extra={
            "mode": "brain", "recall": {"enabled": False, "required": False}, "options": {"skip_brain_reply_context": True}}),
        context={"skill_args": {"work": work.model_dump(mode="json", exclude_none=True)}, "act_id": act_id})


def result_of(reply: Any) -> tuple[str, Optional[str]]:
    """(admitted | refused | outcome_unknown, why)."""
    return _result_of(reply, SKILL)


def forward(*, args: Mapping[str, Any], origin: Optional[Mapping[str, Any]], runs_url: str, timeout_sec: float,
            post: Callable[[str, dict[str, Any], float], Any] = _post) -> dict[str, Any]:
    """The verb. Blocking: the adapter runs it in a thread."""
    def said(status: str, reason: Optional[str], summary: str, request_id: Optional[str] = None) -> dict[str, Any]:
        return {"skill_name": SKILL, "status": status, "reason": reason, "summary": summary, "request_id": request_id}

    if why := origin_refusal(origin):
        return said("refused", f"origin_not_allowed: {why}", f"Only Prime's own thought can ask for this work ({why}).")
    try:
        if set(args) != {"work"} or not isinstance(args["work"], Mapping):
            raise ValueError("it takes one piece of work and nothing else")
        work = CommissionRequestV1.model_validate(args["work"])
    except (ValidationError, ValueError) as exc:
        return said("refused", f"bad_arguments: {str(exc)[:200]}", "That is not work that can be commissioned.")
    rid = work.request_id
    try:
        answer = CommissionReceiptV1.model_validate(post(f"{runs_url.rstrip('/')}{WORK_PATH}", work.model_dump(mode="json"), timeout_sec))
        if answer.request_id != rid:
            raise ValueError("orion-durable-runs answered about other work")
    except urllib.error.HTTPError as exc:
        if 400 <= exc.code < 500:
            return said("refused", f"orion-durable-runs refused it ({exc.code})", "orion-durable-runs did not take the work.", rid)
        return said("outcome_unknown", f"orion-durable-runs failed ({exc.code})", "The run may or may not exist.", rid)
    except Exception as exc:  # noqa: BLE001 -- a verb answers; it never leaves its caller with a traceback
        return said("outcome_unknown", f"{type(exc).__name__}: {str(exc)[:200]}", "The run may or may not exist.", rid)
    if answer.status == "refused":
        return said("refused", answer.reason, f"The work was refused: {answer.reason}.", rid)
    return said("admitted", None, f"The {'investigation' if work.ask == 'investigate' else 'review'} is a durable run now.", rid)


__all__ = ["SKILL", "WORK_PATH", "forward", "plan_request", "result_of"]
