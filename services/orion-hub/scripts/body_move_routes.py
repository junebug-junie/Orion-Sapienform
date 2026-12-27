"""`POST /api/body/move`: Orion's chat turn asks the car body for ONE move (issue #4932).

Spec: docs/superpowers/specs/2026-12-10-body-move-chat-surface-spec.md.

Order:
1. The caller sends the turn id it runs in (`ORION_TURN_CORRELATION_ID`, set by the harness for the turn's
   Bash) and four words. `dig body move` is the caller.
2. The Hub looks the id up in its own list of running turns (orion/hub/live_turns.py). Not there, or not
   `browser_turn_outside_docker` (origin juniper, a non-game browser surface_context, a caller outside
   Docker's pools at the turn's ingress): refused `origin_not_allowed`. That flag is not proof she typed
   it; see live_turns.py for its limits.
3. One move at a time per turn, and at most MAX_MOVES_PER_TURN sent per turn.
4. The Hub sends the Cortex request for `skills.body.traverse.v1` with `utterance_origin="juniper"`
   (the verb's chat gate: this ask is inside her turn, not a claim that she chose the motion) and the
   four words in `skill_args`. The verb's own checks (origin, words,
   armed session, effort), the Pi's lease and its admission all still apply. The Pi stores the move
   as source=orion, who=orion.
5. The answer is the verb's result (status, reason, summary, action_id).

This route answers ONLY callers on a Docker network: Orion's turn runs in the harness governor there.

This is a guard against moves nobody asked for, not a security boundary: Orion's turns all run as root in
one container, turn ids appear in the Hub's logs, and issue #4359 (any turn can publish on any bus channel,
including the move request channel) is open. The barrier is on the Pi: a session Juniper armed at the car and RC activity within
ORION_BODY_RC_FRESH_S (the Pi default is 600 s). This route does not time that window. The 60 s
lease-arm proof is a different window.

Orion's reason (why) goes to Cortex and nowhere else from here: no log line carries it.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from orion.hub import live_turns

from .docker_caller_guard import is_docker_network_caller

logger = logging.getLogger("orion-hub.body_move")

router = APIRouter(prefix="/api/body", tags=["body"])

MOVE_VERB = "skills.body.traverse.v1"
# The verb waits at most duration (1 s) + 5 s for the outcome + 4 s for the witness, after a Hub read
# (5 s). cortex-exec's step timeout for the verb is 20 s.
RPC_TIMEOUT_SEC = 30.0
# Must equal orion/embodiment/body_traverse.ACTION_ID_PREFIX; test_body_move_routes pins the two.
ACTION_ID_PREFIX = "orion-"


class BodyMoveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    turn_id: str = Field(..., min_length=1, max_length=200)
    motion: str = Field(..., max_length=40)
    effort: str = Field(..., max_length=40)
    duration_ms: int
    why: str = Field(..., max_length=280)  # same cap as dig and the verb until issue #4948 sets the rule


def _cortex_client() -> Any:
    from scripts import main as hub_main

    return getattr(hub_main, "cortex_client", None)


def _answer(status: str, reason: str, detail: str, **extra: Any) -> dict[str, Any]:
    out = {"status": status, "reason": reason, "detail": detail, "sent": False, "action_id": None}
    out.update(extra)
    out.setdefault("summary", f"{status} ({reason}): {detail}")
    return out


def build_move_request(req: BodyMoveRequest, *, move_corr: str) -> Any:
    from orion.schemas.cortex.contracts import CortexChatRequest

    return CortexChatRequest(
        prompt=f"body move from chat turn {req.turn_id}",
        mode="brain",
        route_intent="none",
        verb=MOVE_VERB,
        recall={"enabled": False, "required": False},
        trace_id=move_corr,
        metadata={
            "skill_args": {"motion": req.motion, "effort": req.effort, "duration_ms": req.duration_ms,
                           "why": req.why},
            # Gate mark only (D6): the verb accepts a chat turn with Juniper and nothing else.
            # Not authorship. The Pi writes source=orion, who=orion on the stored row: that names who chose.
            "utterance_origin": "juniper",
            "body_move_turn_id": req.turn_id,
        },
    )


def _refuse(req: BodyMoveRequest, turn: Optional[live_turns.LiveTurn], reason: str, detail: str,
            why_code: str) -> dict[str, Any]:
    # One line per refusal, so asks from turns nobody asked to move the car can be counted by turn kind
    # (Orion's review of PR #4960, question 10). Never logs why.
    logger.info("body_move_refused turn=%s reason=%s why_code=%s listed=%s origin=%s browser_outside_docker=%s",
                req.turn_id, reason, why_code, turn is not None, (turn.origin or "none") if turn else "-",
                turn.browser_turn_outside_docker if turn else "-")
    # why_code in the body too, so the ask file can tell a stopped turn, a non-chat turn, the cap and a
    # non-Docker caller apart (Orion's review of PR #4967, q2).
    return _answer("refused", reason, detail, why_code=why_code)


def skill_result_from(cr: Any, verb: str = MOVE_VERB) -> tuple[Optional[dict[str, Any]], str]:
    """The verb's own result and where it was found ("step<order>" or "none").

    cortex-exec writes it in the step: steps[i].result[MOVE_VERB].metadata.skill_result (executor.py stores the
    step output before its failure check, so a refusal keeps it). cortex-orch does not lift it into
    cortex_result.metadata, so that place is not read: live 2026-12-10 a refusal (08:37Z and 08:54Z, no_session)
    and a completed move (09:08Z, orion-7908a632) both read there as no_skill_result.

    Contract: the verb's answer wins over the step's own status. A refusal is a failed step, but its skill_result
    still says what the car did (nothing). If several steps carry the verb, the one with the highest order wins."""
    steps = [s for s in (getattr(cr, "steps", None) or [])]
    steps.sort(key=lambda s: getattr(s, "order", 0) or 0)
    for step in reversed(steps):
        result = getattr(step, "result", None)
        out = result.get(verb) if isinstance(result, dict) else None
        md = out.get("metadata") if isinstance(out, dict) else None
        if isinstance(md, dict) and isinstance(md.get("skill_result"), dict):
            return md["skill_result"], f"step{getattr(step, 'order', '?')}"
    return None, "none"


@router.post("/move")
async def body_move(req: BodyMoveRequest, request: Request) -> dict[str, Any]:
    # dig runs only in the harness governor, on a Docker network. A caller on the LAN, Tailscale or the
    # host itself has no reason to call this route.
    if not is_docker_network_caller(getattr(getattr(request, "client", None), "host", None)):
        return _refuse(req, None, "origin_not_allowed", "this route answers only Orion's turn sandbox", "caller")
    turn = live_turns.lookup(req.turn_id)
    if turn is None:
        if live_turns.is_stopped(req.turn_id):
            # Stop hid the entry. A move that already passed this check is still in flight.
            return _refuse(req, None, "origin_not_allowed",
                           "this turn was stopped; a move already sent is not recalled", "stopped")
        return _refuse(req, None, "origin_not_allowed",
                       f"turn {req.turn_id} is not a chat turn running on this Hub now", "not_live")
    if turn.deeper_turn:
        from scripts.body_roam_routes import DEEPER_TURN_REFUSAL

        return _refuse(req, turn, "origin_not_allowed", DEEPER_TURN_REFUSAL, "deeper_turn")
    if turn.at_the_car:
        from scripts.body_roam_routes import CAR_TURN_REFUSAL

        return _refuse(req, turn, "origin_not_allowed", CAR_TURN_REFUSAL, "said_at_the_car")
    if not turn.browser_turn_outside_docker:
        return _refuse(req, turn, "origin_not_allowed",
                       "this turn did not come from Juniper's Hub chat (a background, API or game turn)",
                       "not_her_chat")
    busy = live_turns.claim_move(turn)
    if busy is not None:
        detail = ("another move from this turn is still waiting for its outcome" if busy == "one_move_at_a_time"
                  else f"this turn already sent {live_turns.MAX_MOVES_PER_TURN} moves")
        return _refuse(req, turn, busy, detail, busy)
    sent = False
    # A plain UUID: the bus envelope's correlation_id is typed UUID, so any prefix fails validation before
    # the request is sent (live 2026-12-10 07:57Z: every move failed with ValidationError).
    move_corr = str(uuid.uuid4())
    try:
        client = _cortex_client()
        if client is None:
            return _answer("refused", "bus_unavailable", "the Hub has no Cortex client",
                           why_code="bus_unavailable")
        # Joins the move's own id to the turn. Never logs why.
        logger.info("body_move_ask turn=%s move_corr=%s motion=%s effort=%s duration_ms=%s",
                    req.turn_id, move_corr, req.motion, req.effort, req.duration_ms)
        move_request = build_move_request(req, move_corr=move_corr)
        # From here the request may have left, so every path below counts toward the turn's cap, except a
        # skill result that says it was not sent.
        sent = True
        try:
            resp = await client.chat(move_request, correlation_id=move_corr, rpc_timeout_sec=RPC_TIMEOUT_SEC)
        except (TimeoutError, asyncio.TimeoutError):
            logger.warning("body_move_unknown turn=%s move_corr=%s reason=cortex_timeout", req.turn_id, move_corr)
            return _answer("outcome_unknown", "cortex_timeout",
                           f"no answer from Cortex within {RPC_TIMEOUT_SEC:g} s; the car may or may not have moved",
                           sent=True, move_corr=move_corr)
        except Exception as exc:  # noqa: BLE001 - one plain refusal, never a 500
            logger.warning("body_move_failed turn=%s move_corr=%s error=%s", req.turn_id, move_corr,
                           type(exc).__name__)
            return _answer("outcome_unknown", "cortex_error",
                           f"the Cortex call failed ({type(exc).__name__}); the car may or may not have moved",
                           sent=True, move_corr=move_corr)
        skill, found_in = skill_result_from(getattr(resp, "cortex_result", None))
        if not isinstance(skill, dict) or skill.get("skill_name", MOVE_VERB) != MOVE_VERB:
            logger.warning("body_move_unknown turn=%s move_corr=%s reason=no_skill_result found_in=%s",
                           req.turn_id, move_corr, found_in)
            return _answer("outcome_unknown", "no_skill_result",
                           "Cortex answered without the verb's result; whether the car moved is unknown",
                           sent=True, move_corr=move_corr)
        action_id = skill.get("action_id")
        id_ok = isinstance(action_id, str) and action_id.startswith(ACTION_ID_PREFIX)
        # A refusal before send has no action id. That is still the verb's answer, and it does not
        # spend a move. Anything else with no id that starts with orion- cannot join to the Pi row,
        # so it is not returned as a finished ask (Orion's review of PR #4967, round 2).
        if skill.get("status") != "refused" and not id_ok:
            logger.warning("body_move_unknown turn=%s move_corr=%s reason=action_id_missing found_in=%s",
                           req.turn_id, move_corr, found_in)
            return _answer("outcome_unknown", "action_id_missing",
                           "the verb's answer had no action id starting with orion-; it is not recorded as finished",
                           sent=True, move_corr=move_corr)
        if isinstance(action_id, str) and action_id and not id_ok:
            logger.warning("body_move_unknown turn=%s move_corr=%s reason=no_skill_result found_in=%s",
                           req.turn_id, move_corr, found_in)
            return _answer("outcome_unknown", "no_skill_result",
                           "Cortex answered without the verb's result; whether the car moved is unknown",
                           sent=True, move_corr=move_corr)
        sent = skill.get("sent") is not False or skill.get("status") == "outcome_unknown"
        result = dict(skill)
        result["move_corr"] = move_corr
        logger.info("body_move_done turn=%s move_corr=%s action_id=%s status=%s reason=%s found_in=%s",
                    req.turn_id, move_corr, skill.get("action_id"), skill.get("status"), skill.get("reason"),
                    found_in)
        return result
    finally:
        live_turns.finish_move(turn, sent=sent)


__all__ = ["ACTION_ID_PREFIX", "BodyMoveRequest", "MOVE_VERB", "build_move_request", "router"]
