"""The cortex verb skills.pursuit.v1: Orion opens a pursuit, says what is next, or picks one up; Juniper or Prime stops one.

Spec: docs/superpowers/specs/2026-12-25-orion-pursuit-design.md. Hub (scripts/pursuit_routes.py) checks that the turn is running now and sends
the verb. Prime's stop comes from orion-mind (``prime_stop_request``), and a stop is all Prime can send. A run that keeps Orion's standing
picture sends what Orion asked for in it (``picture_request``): it opens a pursuit about one of its claims or guesses, and says what is next. The adapter in orion-cortex-exec calls ``forward``: it checks who asked and posts the act to orion-durable-runs, which owns the
rows and answers stored or refused. No answer is ``outcome_unknown``, never stored. No model call and no retry here.

The words of an act are Orion's. They go in the request and nowhere else from here.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping, Optional

from pydantic import ValidationError

from orion.exploration.commission_look import PRIME_TRIGGER, origin_refusal as not_primes_thought
from orion.schemas.orion_pursuit import PURSUIT_SKILL, PursuitActRequestV1, PursuitAnswerV1
from orion.schemas.understanding import UNDERSTANDING_RUN_PREFIX

ACTS_PATH = "/pursuits/acts"
JUNIPER, ORION, PRIME = "juniper", "orion", "prime"
PICTURE_TRIGGER = "orion-durable-runs.understanding"    # only orion-durable-runs' picture run sets it, with WAY_ROUND_ANSWERS_ENABLED
PICTURE_ABOUT = ("mind_expectation:", "understanding_claim:")
CLIENT_TRIGGER_SOURCE = "cortex-orch"       # what cortex-orch sets on a client's request; machine dispatch sets its own
STORED, REFUSED, UNKNOWN = "stored", "refused", "outcome_unknown"


def origin_refusal(origin: Optional[Mapping[str, Any]], req: Optional[PursuitActRequestV1] = None) -> Optional[str]:
    """None when Hub sent this for a running turn or for Juniper's stop button, when Prime's own thought sent a stop, or when a picture run opens
    what Orion asked for there. Else why not. Fails closed. The mark is Hub's word."""
    if not isinstance(origin, Mapping):
        return "the request does not say who started it"
    if origin.get("trigger_source") == PRIME_TRIGGER:
        if why := not_primes_thought(origin):
            return why
        if origin.get("utterance_origin") or origin.get("options_source"):
            return "it says that both Prime and a turn started it"
        if req is not None and (req.op != "stop" or req.stopped_by != PRIME or req.turn_id is not None):
            return "Prime can stop a pursuit and nothing else"
        return None
    if origin.get("trigger_source") == PICTURE_TRIGGER:
        return _picture_refusal(origin, req)
    mark = str(origin.get("utterance_origin") or "").strip().lower()
    if mark not in (JUNIPER, ORION):
        return f"utterance_origin is {mark or 'not set'}"
    if origin.get("policy_dispatch_only") or origin.get("capability_bridge") or origin.get("workflow_subverb") or origin.get("options_source"):
        return "it came through a dispatcher"
    if (trigger := origin.get("trigger_source")) != CLIENT_TRIGGER_SOURCE:
        return f"it was started by {trigger or 'nobody named'}"
    if req is not None and req.op == "stop" and (req.stopped_by != JUNIPER or mark != JUNIPER or req.turn_id is not None):
        return "a stop comes from Juniper's button or from Prime, not from a turn"
    return None


def _picture_refusal(origin: Mapping[str, Any], req: Optional[PursuitActRequestV1]) -> Optional[str]:
    """A picture run may open a pursuit about its own claim or guess, and say what is next. It ends none, stops none and picks none up."""
    if any(origin.get(k) for k in ("capability_bridge", "workflow_subverb", "policy_dispatch_only", "options_source")):
        return "it came through a dispatcher"
    if origin.get("utterance_origin"):
        return "it says that both a picture run and a turn started it"
    if req is None:
        return None
    if not (req.turn_id or "").startswith(UNDERSTANDING_RUN_PREFIX):
        return "it names no picture run"
    if req.op == "open":
        if not (req.about_ref or "").startswith(PICTURE_ABOUT) or req.want_id is not None:
            return "a picture run opens a pursuit about one of its own claims or guesses, and about nothing else"
        return None
    if req.op == "next" and req.pursuit_id is not None and req.next in ("now", "at", "wait"):
        return None
    return "a picture run can open a pursuit and say what is next, and nothing else"


def prime_stop_request(act: PursuitActRequestV1, *, request_id: str) -> Any:
    """What orion-mind sends for Prime's stop. No recall and no chat stance: both would use up the time orion-mind waits."""
    return _request(act, request_id=request_id, trigger=PRIME_TRIGGER)


def picture_request(act: PursuitActRequestV1, *, request_id: str) -> Any:
    """What orion-durable-runs sends when Orion asked, in their picture, to go after something."""
    return _request(act, request_id=request_id, trigger=PICTURE_TRIGGER)


def _request(act: PursuitActRequestV1, *, request_id: str, trigger: str) -> Any:
    from orion.cognition.plan_loader import build_plan_for_verb
    from orion.schemas.cortex.schemas import PlanExecutionArgs, PlanExecutionRequest

    return PlanExecutionRequest(
        plan=build_plan_for_verb(PURSUIT_SKILL, mode="brain"),
        args=PlanExecutionArgs(request_id=request_id, trigger_source=trigger, extra={
            "mode": "brain", "recall": {"enabled": False, "required": False}, "options": {"skip_brain_reply_context": True}}),
        context={"skill_args": {"act": act.model_dump(mode="json", exclude_defaults=True)}})


def result_of(reply: Any) -> tuple[str, Optional[str]]:
    """(stored | refused | outcome_unknown, why) from orion-cortex-exec's reply. Anything that can not be read is unknown, never stored."""
    if not isinstance(reply, Mapping):
        return UNKNOWN, "cortex-exec sent something that is not an answer"
    body = reply.get("result")
    for step in reversed((body.get("steps") if isinstance(body, Mapping) else None) or []):
        out = ((step.get("result") if isinstance(step, Mapping) else None) or {}).get(PURSUIT_SKILL)
        said = ((out.get("metadata") if isinstance(out, Mapping) else None) or {}).get("skill_result")
        if isinstance(said, Mapping) and said.get("status") in (STORED, REFUSED, UNKNOWN):
            return str(said["status"]), (str(said["reason"])[:300] if said.get("reason") else None)
    return UNKNOWN, str(reply.get("error") or "cortex-exec's answer does not say what became of it")[:300]


def pursuit_of(reply: Any) -> Optional[str]:
    """The id of the pursuit a stored answer is about, from the same reply. None when it names none."""
    body = reply.get("result") if isinstance(reply, Mapping) else None
    for step in reversed((body.get("steps") if isinstance(body, Mapping) else None) or []):
        out = ((step.get("result") if isinstance(step, Mapping) else None) or {}).get(PURSUIT_SKILL)
        said = ((out.get("metadata") if isinstance(out, Mapping) else None) or {}).get("skill_result")
        answer = said.get("answer") if isinstance(said, Mapping) else None
        if isinstance(answer, Mapping) and answer.get("pursuit_id"):
            return str(answer["pursuit_id"])
    return None


def _post(url: str, body: dict[str, Any], timeout: float) -> Any:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 -- internal service URL
        return json.loads(resp.read())


def forward(*, args: Mapping[str, Any], origin: Optional[Mapping[str, Any]], runs_url: str, timeout_sec: float,
            post: Callable[[str, dict[str, Any], float], Any] = _post) -> dict[str, Any]:
    """The verb. Blocking: the adapter runs it in a thread."""
    def said(status: str, reason: Optional[str], summary: str, answer: Optional[PursuitAnswerV1] = None) -> dict[str, Any]:
        return {"skill_name": PURSUIT_SKILL, "status": status, "reason": reason, "summary": summary,
                "answer": answer.model_dump(mode="json") if answer else None}

    if why := origin_refusal(origin):
        return said(REFUSED, f"origin_not_allowed: {why}", f"Nothing was stored: {why}.")
    try:
        if set(args) != {"act"} or not isinstance(args["act"], Mapping):
            raise ValueError("it takes one act and nothing else")
        req = PursuitActRequestV1.model_validate(args["act"])
    except ValidationError as exc:      # its text quotes the input, so only the messages are kept
        reason = "; ".join(str(e["msg"]) for e in exc.errors(include_input=False, include_url=False))[:300]
        return said(REFUSED, f"bad_arguments: {reason}", "Nothing was stored: that is not an act of a pursuit.")
    except ValueError as exc:
        return said(REFUSED, f"bad_arguments: {exc}", "Nothing was stored: that is not an act of a pursuit.")
    if why := origin_refusal(origin, req):
        return said(REFUSED, f"origin_not_allowed: {why}", f"Nothing was stored: {why}.")
    lost = "Whether it was stored is unknown."
    try:
        answer = PursuitAnswerV1.model_validate(post(f"{runs_url.rstrip('/')}{ACTS_PATH}", req.model_dump(mode="json"), timeout_sec))
        if req.pursuit_id and answer.pursuit_id != req.pursuit_id:
            raise ValueError("orion-durable-runs answered about another pursuit")
    except urllib.error.HTTPError as exc:
        if 400 <= exc.code < 500:
            return said(REFUSED, f"orion-durable-runs refused it ({exc.code})", "Nothing was stored: orion-durable-runs did not take it.")
        return said(UNKNOWN, f"orion-durable-runs failed ({exc.code})", lost)
    except Exception as exc:  # noqa: BLE001 -- a verb answers; it never leaves its caller with a traceback
        return said(UNKNOWN, type(exc).__name__, lost)
    return said(answer.status, answer.reason, answer.summary, answer)


__all__ = ["ACTS_PATH", "JUNIPER", "ORION", "PICTURE_TRIGGER", "PRIME", "REFUSED", "STORED", "UNKNOWN", "forward", "origin_refusal", "picture_request",
           "prime_stop_request", "pursuit_of", "result_of"]
