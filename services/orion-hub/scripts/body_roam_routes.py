"""`POST /api/body/roam`: Orion's chat turn asks to start, stop or re-aim a roam.

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md ("Orion's side").
It is the roam twin of `POST /api/body/move` (body_move_routes.py) and keeps that route's rules:

1. The caller sends the id of the chat turn it runs in.
2. The route answers only callers on a Docker network (Orion's turn sandbox), and only for a turn that is
   running on this Hub now. Two kinds of turn pass, as the spec says ("from a chat turn or from their own
   run"): a turn that came from Juniper's Hub chat, and one of Orion's own runs (the Hub started it with
   origin "orion"). The route writes which one it was as utterance_origin; the verb accepts only those two.
3. The Hub sends the Cortex request for skills.body.roam.v1. The verb's own checks, the open window and
   the Pi's admission all still apply. The Pi stores the roam as started_by=orion.
4. The answer is the verb's result. No answer in time is "outcome_unknown", never "failed".

start and set_intent share the turn's move budget (one in flight, MAX_MOVES_PER_TURN sent). stop is never
held back by that budget: a stop must always get through.

This is a guard against roams nobody asked for, not a security boundary (see body_move_routes.py).
Orion's reason (why) goes to Cortex and nowhere else from here: no log line carries it.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from orion.hub import live_turns

from .body_move_routes import skill_result_from
from .docker_caller_guard import is_docker_network_caller

logger = logging.getLogger("orion-hub.body_roam")

router = APIRouter(prefix="/api/body", tags=["body"])

ROAM_VERB = "skills.body.roam.v1"
# The two values of utterance_origin the verb accepts (orion/embodiment/body_roam_verb.py).
CHAT_ORIGIN = "juniper"
OWN_RUN_ORIGIN = "orion"
RPC_TIMEOUT_SEC = 30.0


def _verb_in_this_build() -> bool:
    """True when this Hub was built from code that has the verb. Without it Cortex has nothing to run, and
    a send would come back as "outcome_unknown", which reads as if the car may have done it."""
    import orion.cognition

    return any((Path(root) / "verbs" / f"{ROAM_VERB}.yaml").is_file() for root in orion.cognition.__path__)


class BodyRoamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(..., min_length=1, max_length=200)
    op: Literal["start", "stop", "set_intent"]
    intent: Optional[str] = Field(default=None, max_length=280)
    # start needs a why; the verb checks that. dig sends none for a bare stop or a re-aim.
    why: Optional[str] = Field(default=None, max_length=280)
    max_seconds: Optional[int] = None


def _cortex_client() -> Any:
    from scripts import main as hub_main

    return getattr(hub_main, "cortex_client", None)


def _answer(status: str, reason: str, detail: str, **extra: Any) -> dict[str, Any]:
    out = {"status": status, "reason": reason, "detail": detail, "sent": False}
    out.update(extra)
    out.setdefault("summary", f"{status} ({reason}): {detail}")
    return out


# The deeper turn behind a short reply is Juniper's chat, and it may stop the car. It can not set it moving.
DEEPER_TURN_REFUSAL = ("this turn goes on behind a short reply Juniper already heard, and she may have moved on, so it can not "
                       "set the car moving. She can ask again")

# Speech from the car reaches Orion's full turn (Juniper, 2026-12-27). It brings no right to move the car with it.
# It may stop a roam: a stop sets nothing moving. It is no emergency stop, because the turn takes minutes.
CAR_TURN_REFUSAL = ("this turn came from the car, and what is said there can not start or steer the car. It can stop a roam. "
                    "Juniper can ask for more in her Hub chat; to stop the car at once she has her remote and the panel's STOP")


def turn_origin(turn: live_turns.LiveTurn) -> Optional[str]:
    """The origin mark for the verb: "juniper" for her chat turn, "orion" for Orion's own run, else None."""
    if turn.browser_turn_outside_docker or turn.deeper_turn:
        return CHAT_ORIGIN
    if turn.at_the_car:    # her words there, or a clock line: Orion's own
        return CHAT_ORIGIN if turn.origin == CHAT_ORIGIN else OWN_RUN_ORIGIN
    if turn.origin == OWN_RUN_ORIGIN:
        return OWN_RUN_ORIGIN
    return None


def build_roam_request(req: BodyRoamRequest, *, corr: str, origin: str = "juniper") -> Any:
    from orion.schemas.cortex.contracts import CortexChatRequest

    args = {"op": req.op, "intent": req.intent, "why": req.why, "max_seconds": req.max_seconds}
    return CortexChatRequest(
        prompt=f"body roam {req.op} from chat turn {req.turn_id}",
        mode="brain",
        route_intent="none",
        verb=ROAM_VERB,
        recall={"enabled": False, "required": False},
        trace_id=corr,
        metadata={
            "skill_args": {k: v for k, v in args.items() if v is not None},
            # Gate mark only, as in body_move_routes: which kind of turn the ask is inside. Not authorship.
            # The Pi stores the roam as started_by=orion either way.
            "utterance_origin": origin,
            "body_roam_turn_id": req.turn_id,
        },
    )


def _refuse(req: BodyRoamRequest, reason: str, detail: str, why_code: str) -> dict[str, Any]:
    logger.info("body_roam_refused turn=%s op=%s reason=%s why_code=%s", req.turn_id, req.op, reason, why_code)
    return _answer("refused", reason, detail, why_code=why_code)


@router.post("/roam")
async def body_roam(req: BodyRoamRequest, request: Request) -> dict[str, Any]:
    if not is_docker_network_caller(getattr(getattr(request, "client", None), "host", None)):
        return _refuse(req, "origin_not_allowed", "this route answers only Orion's turn sandbox", "caller")
    turn = live_turns.lookup(req.turn_id)
    if turn is None:
        if live_turns.is_stopped(req.turn_id):
            return _refuse(req, "origin_not_allowed", "this turn was stopped; a roam already started is not recalled",
                           "stopped")
        return _refuse(req, "origin_not_allowed", f"turn {req.turn_id} is not a chat turn running on this Hub now",
                       "not_live")
    if turn.at_the_car and req.op != "stop":
        return _refuse(req, "origin_not_allowed", CAR_TURN_REFUSAL, "said_at_the_car")
    origin = turn_origin(turn)
    if origin is None:
        return _refuse(req, "origin_not_allowed",
                       "this turn is neither Juniper's Hub chat nor one of Orion's own runs (an API or game turn)",
                       "not_orions_turn")
    if turn.deeper_turn and req.op != "stop":
        return _refuse(req, "origin_not_allowed", DEEPER_TURN_REFUSAL, "deeper_turn")
    if not _verb_in_this_build():
        return _refuse(req, "verb_not_deployed", f"{ROAM_VERB} is not in this build; nothing was sent to the car",
                       "verb_not_deployed")
    claimed = req.op != "stop"
    if claimed:
        busy = live_turns.claim_move(turn)
        if busy is not None:
            detail = ("another body request from this turn is still waiting for its outcome"
                      if busy == "one_move_at_a_time" else f"this turn already sent {live_turns.MAX_MOVES_PER_TURN} body requests")
            return _refuse(req, busy, detail, busy)
    sent = False
    corr = str(uuid.uuid4())  # the bus types correlation_id as a UUID
    try:
        client = _cortex_client()
        if client is None:
            return _answer("refused", "bus_unavailable", "the Hub has no Cortex client", why_code="bus_unavailable")
        logger.info("body_roam_ask turn=%s corr=%s op=%s origin=%s", req.turn_id, corr, req.op, origin)
        sent = True
        try:
            resp = await client.chat(build_roam_request(req, corr=corr, origin=origin), correlation_id=corr,
                                     rpc_timeout_sec=RPC_TIMEOUT_SEC)
        except (TimeoutError, asyncio.TimeoutError):
            logger.warning("body_roam_unknown turn=%s corr=%s reason=cortex_timeout", req.turn_id, corr)
            return _answer("outcome_unknown", "cortex_timeout",
                           f"no answer from Cortex within {RPC_TIMEOUT_SEC:g} s; the roam may or may not have changed",
                           sent=True, roam_corr=corr)
        except Exception as exc:  # noqa: BLE001 - one plain answer, never a 500
            logger.warning("body_roam_failed turn=%s corr=%s error=%s", req.turn_id, corr, type(exc).__name__)
            return _answer("outcome_unknown", "cortex_error",
                           f"the Cortex call failed ({type(exc).__name__}); the roam may or may not have changed",
                           sent=True, roam_corr=corr)
        skill, found_in = skill_result_from(getattr(resp, "cortex_result", None), ROAM_VERB)
        if not isinstance(skill, dict):
            logger.warning("body_roam_unknown turn=%s corr=%s reason=no_skill_result found_in=%s", req.turn_id, corr,
                           found_in)
            return _answer("outcome_unknown", "no_skill_result",
                           "Cortex answered without the verb's result; whether the roam changed is unknown",
                           sent=True, roam_corr=corr)
        sent = skill.get("sent") is not False
        logger.info("body_roam_done turn=%s corr=%s op=%s status=%s reason=%s", req.turn_id, corr, req.op,
                    skill.get("status"), skill.get("reason") or skill.get("why_code"))
        return {**skill, "roam_corr": corr}
    finally:
        if claimed:
            live_turns.finish_move(turn, sent=sent)


__all__ = ["BodyRoamRequest", "ROAM_VERB", "build_roam_request", "router"]
