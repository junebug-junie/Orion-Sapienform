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

`POST /api/body/place` is the same lane for forgetting a place of the car
(docs/superpowers/specs/2026-12-29-body-house-map-design.md, part 8): the same callers, the same two kinds of
turn, the verb skills.body.place.v1. It moves nothing, so it takes no move budget. A turn that came from the car is
refused: what somebody says beside the car must not lead to a deletion with no undo. No log line carries the place or
the code.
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
PLACE_VERB = "skills.body.place.v1"
# The verb waits 45 s for the planner when it deletes.
PLACE_RPC_TIMEOUT_SEC = 60.0


def _verb_in_this_build(verb: str = ROAM_VERB) -> bool:
    """True when this Hub was built from code that has the verb. Without it Cortex has nothing to run, and
    a send would come back as "outcome_unknown", which reads as if the car may have done it."""
    import orion.cognition

    return any((Path(root) / "verbs" / f"{verb}.yaml").is_file() for root in orion.cognition.__path__)


class BodyRoamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(..., min_length=1, max_length=200)
    op: Literal["start", "stop", "set_intent"]
    intent: Optional[str] = Field(default=None, max_length=280)
    # start needs a why; the verb checks that. dig sends none for a bare stop or a re-aim.
    why: Optional[str] = Field(default=None, max_length=280)
    max_seconds: Optional[int] = None


class BodyPlaceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(..., min_length=1, max_length=200)
    op: Literal["forget", "refuse", "unrefuse"]
    target_id: str = Field(..., min_length=1, max_length=80)
    # Without it the planner only says what would go.
    code: Optional[str] = Field(default=None, min_length=1, max_length=40)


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


PLACE_CAR_TURN_REFUSAL = ("this turn came from the car, and what is said there can not lead to a place being forgotten. You can do it "
                          "from a chat turn with Juniper or from your own run")


def build_place_request(req: BodyPlaceRequest, *, corr: str, origin: str) -> Any:
    from orion.schemas.cortex.contracts import CortexChatRequest

    args = {"op": req.op, "target_id": req.target_id, "code": req.code}
    return CortexChatRequest(
        prompt=f"body place {req.op} from chat turn {req.turn_id}",
        mode="brain",
        route_intent="none",
        verb=PLACE_VERB,
        recall={"enabled": False, "required": False},
        trace_id=corr,
        metadata={"skill_args": {k: v for k, v in args.items() if v is not None}, "utterance_origin": origin,
                  "body_place_turn_id": req.turn_id},
    )


@router.post("/place")
async def body_place(req: BodyPlaceRequest, request: Request) -> dict[str, Any]:
    """Orion forgets a place of their car, refuses it, or takes a refusal back. Two steps: see the verb."""
    def refuse(reason: str, detail: str, why_code: str) -> dict[str, Any]:
        logger.info("body_place_refused turn=%s op=%s reason=%s why_code=%s", req.turn_id, req.op, reason, why_code)
        return _answer("refused", reason, detail, why_code=why_code)

    if not is_docker_network_caller(getattr(getattr(request, "client", None), "host", None)):
        return refuse("origin_not_allowed", "this route answers only Orion's turn sandbox", "caller")
    turn = live_turns.lookup(req.turn_id)
    if turn is None:
        why = "stopped" if live_turns.is_stopped(req.turn_id) else "not_live"
        return refuse("origin_not_allowed", f"turn {req.turn_id} is not a turn running on this Hub now", why)
    if turn.at_the_car:
        return refuse("origin_not_allowed", PLACE_CAR_TURN_REFUSAL, "said_at_the_car")
    origin = turn_origin(turn)
    if origin is None:
        return refuse("origin_not_allowed",
                      "this turn is neither Juniper's Hub chat nor one of Orion's own runs (an API or game turn)",
                      "not_orions_turn")
    if not _verb_in_this_build(PLACE_VERB):
        return refuse("verb_not_deployed", f"{PLACE_VERB} is not in this build; nothing was sent", "verb_not_deployed")
    client = _cortex_client()
    if client is None:
        return refuse("bus_unavailable", "the Hub has no Cortex client; nothing was sent", "bus_unavailable")
    corr = str(uuid.uuid4())

    def lost(reason: str, detail: str) -> dict[str, Any]:
        logger.warning("body_place_unknown turn=%s corr=%s op=%s reason=%s", req.turn_id, corr, req.op, reason)
        if req.code is None:
            return _answer("no_answer", reason, f"{detail}. This was the first step, which changes nothing. Ask again later",
                           sent=True, why_code=reason, place_corr=corr)
        return _answer("outcome_unknown", reason, f"{detail}. It may or may not have happened. dig body places shows what "
                       "is there now", sent=True, why_code=reason, place_corr=corr)

    logger.info("body_place_ask turn=%s corr=%s op=%s with_code=%s origin=%s", req.turn_id, corr, req.op,
                req.code is not None, origin)
    try:
        resp = await client.chat(build_place_request(req, corr=corr, origin=origin), correlation_id=corr,
                                 rpc_timeout_sec=PLACE_RPC_TIMEOUT_SEC)
    except (TimeoutError, asyncio.TimeoutError):
        return lost("cortex_timeout", f"no answer from Cortex within {PLACE_RPC_TIMEOUT_SEC:g} s")
    except Exception as exc:  # noqa: BLE001 - one plain answer, never a 500
        return lost("cortex_error", f"the Cortex call failed ({type(exc).__name__})")
    skill, _ = skill_result_from(getattr(resp, "cortex_result", None), PLACE_VERB)
    if not isinstance(skill, dict):
        return lost("no_skill_result", "Cortex answered without the verb's result")
    logger.info("body_place_done turn=%s corr=%s op=%s status=%s why_code=%s", req.turn_id, corr, req.op,
                skill.get("status"), skill.get("why_code"))
    return {**skill, "place_corr": corr}


__all__ = ["BodyPlaceRequest", "BodyRoamRequest", "PLACE_VERB", "ROAM_VERB", "build_place_request", "build_roam_request",
           "router"]
