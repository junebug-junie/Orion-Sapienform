"""Prime asks an explorer to look somewhere: both ends of the cortex verb skills.exploration.commission_look.v1 (issue #5158, task D6).

A commissioned look is an act Orion chooses, so it runs through cortex (docs/superpowers/plans/2026-12-16-prime-presence-stage-d-build.md):

1. orion-mind opens the act, remembers the look it waits for, and sends ``plan_request`` to orion-cortex-exec. It holds no lock while it waits.
2. The verb's adapter calls ``forward``: it checks who asked, and posts the look back to orion-mind.
3. orion-mind puts it on the agenda, and only a look it is waiting for at that moment, as it asked for it. The caller's copy is compared, never
   stored. The same request sent twice answers ``unchanged`` and changes nothing.

No answer in time is ``outcome_unknown``: not a success, and never tried again. No model call.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Literal, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orion.schemas.agenda import CommissionedLookV1

SKILL = "skills.exploration.commission_look.v1"
PRIME_TRIGGER = "orion-mind.prime"  # who started the request, as cortex-exec passes it on. Only orion-mind's Prime loop sets it
LOOKS_PATH = "/agenda/looks"
# What a look is when it is asked for. The rest of CommissionedLookV1 is decided by orion-mind when it is stored.
ASKED_FIELDS = ("request_id", "start_ref", "domain", "why", "prefer_refs", "avoid_refs", "domains", "asked_at", "thought_id", "thread_id", "concern_id")


class LookAnswerV1(BaseModel):
    """What orion-mind did with a look that came back to it. ``unsaved``: it is on the agenda in memory and the save failed."""

    model_config = ConfigDict(extra="ignore")

    request_id: str
    status: Literal["admitted", "unchanged", "refused", "unsaved"]
    reason: Optional[str] = Field(default=None, max_length=300)


def asked(look: CommissionedLookV1) -> dict[str, Any]:
    return look.model_dump(mode="json", include=set(ASKED_FIELDS), exclude_none=True)


def plan_request(look: CommissionedLookV1, *, act_id: str) -> Any:
    """The request orion-mind sends to orion-cortex-exec. This verb needs no memory and no chat stance. Cortex-exec makes both for any plan
    that does not say no, and its recall may take 60 s: longer than the 20 s orion-mind waits, so no look would reach the agenda on a slow day."""
    from orion.cognition.plan_loader import build_plan_for_verb
    from orion.schemas.cortex.schemas import PlanExecutionArgs, PlanExecutionRequest

    return PlanExecutionRequest(
        plan=build_plan_for_verb(SKILL, mode="brain"),
        args=PlanExecutionArgs(request_id=look.request_id, trigger_source=PRIME_TRIGGER, extra={
            "mode": "brain", "recall": {"enabled": False, "required": False}, "options": {"skip_brain_reply_context": True}}),
        context={"skill_args": {"look": asked(look)}, "act_id": act_id})


def result_of(reply: Any, skill: str = SKILL) -> tuple[str, Optional[str]]:
    """(admitted | refused | outcome_unknown, why) from orion-cortex-exec's reply. The verb's own answer wins over the step's status: a
    refusal is a failed step that still says what happened. Anything that can not be read is unknown, never a success."""
    if not isinstance(reply, Mapping):
        return "outcome_unknown", "cortex-exec sent something that is not an answer"
    body = reply.get("result")
    for step in reversed((body.get("steps") if isinstance(body, Mapping) else None) or []):
        out = ((step.get("result") if isinstance(step, Mapping) else None) or {}).get(skill)
        said = ((out.get("metadata") if isinstance(out, Mapping) else None) or {}).get("skill_result")
        if isinstance(said, Mapping) and said.get("status") in ("admitted", "refused", "outcome_unknown"):
            return str(said["status"]), (str(said["reason"])[:300] if said.get("reason") else None)
    return "outcome_unknown", str(reply.get("error") or "cortex-exec's answer does not say what became of it")[:300]


# --- inside orion-cortex-exec --------------------------------------------------------------------------------------------------


def origin_refusal(origin: Optional[Mapping[str, Any]]) -> Optional[str]:
    """None when Prime's own loop sent this, else why not. Fails closed. The origin is what cortex-exec read from the request before any
    model output was merged into it."""
    if not isinstance(origin, Mapping):
        return "the request does not say who started it"
    if origin.get("capability_bridge") or origin.get("workflow_subverb") or origin.get("policy_dispatch_only"):
        return "it came through a dispatcher"
    if (trigger := origin.get("trigger_source")) != PRIME_TRIGGER:
        return f"it was started by {trigger or 'nobody named'}"
    return None


def _post(url: str, body: dict[str, Any], timeout: float) -> Any:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 -- internal service URL
        return json.loads(resp.read())


def forward(*, args: Mapping[str, Any], origin: Optional[Mapping[str, Any]], mind_url: str, timeout_sec: float,
            post: Callable[[str, dict[str, Any], float], Any] = _post) -> dict[str, Any]:
    """The verb. Blocking: the adapter runs it in a thread."""
    def said(status: str, reason: Optional[str], summary: str, request_id: Optional[str] = None) -> dict[str, Any]:
        return {"skill_name": SKILL, "status": status, "reason": reason, "summary": summary, "request_id": request_id}

    if why := origin_refusal(origin):
        return said("refused", f"origin_not_allowed: {why}", f"Only Prime's own thought can ask for a look ({why}).")
    try:
        if set(args) != {"look"} or not isinstance(args["look"], Mapping) or set(args["look"]) - set(ASKED_FIELDS):
            raise ValueError("it takes one look and nothing else")
        look = CommissionedLookV1.model_validate(args["look"])
    except (ValidationError, ValueError) as exc:
        return said("refused", f"bad_arguments: {str(exc)[:200]}", "That is not a look an explorer can take.")
    rid = look.request_id
    try:
        answer = LookAnswerV1.model_validate(post(f"{mind_url.rstrip('/')}{LOOKS_PATH}", asked(look), timeout_sec))
        if answer.request_id != rid:
            raise ValueError("orion-mind answered about another look")
    except urllib.error.HTTPError as exc:
        if 400 <= exc.code < 500:
            return said("refused", f"orion-mind refused it ({exc.code})", "orion-mind did not take the look.", rid)
        return said("outcome_unknown", f"orion-mind failed ({exc.code})", "orion-mind may or may not have the look.", rid)
    except Exception as exc:  # noqa: BLE001 -- a verb answers; it never leaves its caller with a traceback
        return said("outcome_unknown", f"{type(exc).__name__}: {str(exc)[:200]}", "orion-mind may or may not have the look.", rid)
    if answer.status in ("admitted", "unchanged"):
        return said("admitted", None, f"The look from {look.start_ref} is on Prime's agenda.", rid)
    if answer.status == "refused":
        return said("refused", answer.reason or "orion-mind gave no reason", f"The look was refused: {answer.reason or 'no reason given'}.", rid)
    return said("outcome_unknown", answer.reason or "the agenda could not be saved", "The look is on the agenda and is not saved yet.", rid)


__all__ = ["ASKED_FIELDS", "LOOKS_PATH", "LookAnswerV1", "PRIME_TRIGGER", "SKILL", "asked", "forward", "origin_refusal", "plan_request", "result_of"]
