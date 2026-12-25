"""body.traverse: Orion asks its car body for ONE bounded move (body car Phase 6 spec 6.2).

The Cortex verb skills.body.traverse.v1 is a thin wrapper over traverse() here.
No model call happens in this module. The model picks four words in the chat
turn (motion, effort, duration_ms, why); this code checks, sends one typed
request on the bus and waits for the Pi's answer.

Order (spec 6.2):
1. Origin. Only a chat turn with Juniper may ask (decision D6).
2. Arguments. No speeds, ttl, lease id, action id or body id are accepted.
3. Body state from the Hub (the same read as body.inspect). No live session:
   no_session. effort=medium while the witness is uncalibrated:
   effort_not_allowed. Both are refused here, before anything is sent.
4. One PhysicalBodyActionRequestV1 on orion:physical_body:action_request with
   a fresh action_id.
5. Wait on orion:physical_body:outcome for that action_id: duration_ms + 5 s
   for the terminal outcome, then up to 2 s more for the camera witness.
   No outcome in time is outcome_unknown. Unknown is not success.

The verb never retries: a second move is a new choice and a new action_id.
It reads no now and records no use (spec 6.2 step 3 and 6): the trouble guard
is the Pi lease, and build_now hides an organ's own items.

Orion's reason (why) goes on the request and nowhere else from here. No code
path in this module copies it to a log line or an outside system. The one log
line written at ask time carries the action_id and the four-word shape of the
move, never why: it is the only trace of an ask the Pi never answers.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional

from orion.core.bus.bus_schemas import BaseEnvelope
from orion.embodiment import body_inspect
from orion.schemas.physical_body import (
    ADMISSION_REASON_PREFIX,
    ORION_MOVE_MAX_MS,
    ORION_MOVE_MIN_MS,
    PhysicalBodyActionRequestV1,
)

logger = logging.getLogger("orion.embodiment.body_traverse")

SKILL = "skills.body.traverse.v1"
REQUEST_CHANNEL = "orion:physical_body:action_request"
OUTCOME_CHANNEL = "orion:physical_body:outcome"
MOTIONS = ("forward", "back", "spin_left", "spin_right")
EFFORTS = ("low", "medium")
ARG_KEYS = ("motion", "effort", "duration_ms", "why")
WHY_MAX_CHARS = 280
# An outcome status after which the runtime sends nothing more for the action, except the witness follow-up.
TERMINAL_STATUSES = frozenset({
    "completed", "rejected", "interrupted_manual_takeover", "stopped_by_safety", "failed", "timeout", "unknown",
})
OUTCOME_WAIT_EXTRA_S = 5.0   # terminal outcome: duration_ms + this
# Then this much more for the camera witness fields. The runtime may spend up to 1.5 s joining its pin
# thread plus a 2.0 s Retina timeout before it sends the follow-up, so 2 s here missed a slow answer.
WITNESS_WAIT_S = 4.0
POLL_S = 0.25

REFUSED = "refused"
OUTCOME_UNKNOWN = "outcome_unknown"
# The one origin that may ask (D6). The Hub sets utterance_origin="juniper" for its own chat turns
# (websocket chat and HTTP /api/chat; services/orion-hub/scripts/cortex_request_builder.py). Curiosity sets
# "orion"; orion-actions, workflows, the capability bridge and the harness set nothing or a dispatch flag.
# LIMIT: the mark is the Hub's word, not proof of a keyboard. Any client that posts to Hub /api/chat on the
# non-unified path (an eval script, a coding session) gets the same mark. The guards that do not depend on
# it are on the Pi: a lease Juniper armed at the car and RC activity in the last 600 s. The one surface that
# passes the four words (issue #4932), Hub POST /api/body/move (services/orion-hub/scripts/body_move_routes.py),
# sets the mark only after the live-turn check. The mark means the ask is inside her chat. It is not
# authorship. The Pi's source=orion names the channel. The dig ask file says chooser=orion.
CHAT_ORIGIN = "juniper"
CHAT_TRIGGER_SOURCE = "cortex-orch"
# Every action id this verb builds starts with this. The Hub route (body_move_routes.ACTION_ID_PREFIX) checks it
# to tell the verb's own answer from anything else; a test pins the two equal (Orion's review of PR #4967, q3).
ACTION_ID_PREFIX = "orion-"

JsonGet = Callable[[str, float], dict[str, Any]]


# --------------------------------------------------------------------- origin
def origin_refusal(origin: Optional[Mapping[str, Any]]) -> Optional[str]:
    """None when the caller is a chat turn with Juniper, else the plain reason it is not.

    origin is the turn_origin block cortex-exec puts on the verb's request
    (services/orion-cortex-exec/app/executor.py _plan_request_from_step_ctx). Fails closed: a missing
    block, a missing mark or any dispatch flag is a refusal.
    """
    if not isinstance(origin, Mapping):
        return "no turn origin on the request"
    mark = str(origin.get("utterance_origin") or "").strip().lower()
    if mark != CHAT_ORIGIN:
        return f"utterance_origin is {mark or 'not set'}, not {CHAT_ORIGIN}"
    if origin.get("policy_dispatch_only"):
        return "sent by dispatch machinery (policy_dispatch_only), not chosen in the chat turn"
    if origin.get("capability_bridge"):
        return "sent by the capability bridge"
    if origin.get("workflow_subverb"):
        return "sent by a workflow"
    source = str(origin.get("options_source") or "").strip()
    if source:
        return f"sent by {source}"
    trigger = str(origin.get("trigger_source") or "").strip()
    if trigger != CHAT_TRIGGER_SOURCE:
        return f"trigger_source is {trigger or 'not set'}, not {CHAT_TRIGGER_SOURCE}"
    return None


# ------------------------------------------------------------------ arguments
def parse_args(args: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """(clean args, None) or (None, what is wrong). Only the four words the model may fill are accepted."""
    if not isinstance(args, Mapping):
        return None, "arguments must be an object"
    extra = sorted(str(k) for k in args if k not in ARG_KEYS)
    if extra:
        return None, f"not accepted: {', '.join(extra)} (only {', '.join(ARG_KEYS)})"
    motion, effort, why, dur = args.get("motion"), args.get("effort"), args.get("why"), args.get("duration_ms")
    if motion not in MOTIONS:
        return None, f"motion must be one of {', '.join(MOTIONS)}"
    if effort not in EFFORTS:
        return None, f"effort must be one of {', '.join(EFFORTS)}"
    if isinstance(dur, bool) or not isinstance(dur, int):
        if isinstance(dur, float) and dur.is_integer():
            dur = int(dur)
        elif isinstance(dur, str) and dur.strip().isdigit():
            dur = int(dur.strip())
        else:
            return None, "duration_ms must be a whole number"
    if not ORION_MOVE_MIN_MS <= dur <= ORION_MOVE_MAX_MS:
        return None, f"duration_ms must be {ORION_MOVE_MIN_MS} to {ORION_MOVE_MAX_MS}"
    if not isinstance(why, str) or not why.strip():
        return None, "why must say the reason in words"
    why = why.strip()
    if len(why) > WHY_MAX_CHARS:
        return None, f"why must be at most {WHY_MAX_CHARS} characters"
    return {"motion": motion, "effort": effort, "duration_ms": dur, "why": why}, None


# ----------------------------------------------------------------- body state
def _parse_ts(v: Any) -> Optional[datetime]:
    if not isinstance(v, str) or not v:
        return None
    try:
        ts = datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def session_facts(projection: Any, *, now: datetime) -> dict[str, Any]:
    """What the Hub's body projection says about the session. ok only for a live body state holding a
    live, unexpired lease with moves left. Everything else names why in detail."""
    out: dict[str, Any] = {"ok": False, "detail": None, "lease_id": None, "session": None,
                           "witness_calibrated": False}
    if not isinstance(projection, Mapping):
        out["detail"] = "the Hub gave no body state"
        return out
    status = projection.get("status")
    state = projection.get("state") if isinstance(projection.get("state"), Mapping) else None
    camera = state.get("camera") if state and isinstance(state.get("camera"), Mapping) else {}
    value = camera.get("value") if isinstance(camera.get("value"), Mapping) else {}
    session = state.get("orion_session") if state and isinstance(state.get("orion_session"), Mapping) else None
    out["session"] = dict(session) if session else None
    if status != "live" or state is None:
        out["detail"] = f"body state is {str(status).replace('_', ' ')}, not live"
        return out
    # Calibrated only from a live state: a stale leaf proves nothing about the witness now.
    out["witness_calibrated"] = value.get("witness_calibrated") is True
    if session is None:
        out["detail"] = "no session is armed"
        return out
    lease_status = session.get("status")
    if lease_status == "pending_rc_proof":
        out["detail"] = "the session is armed but the RC proof has not been seen"
        return out
    if lease_status != "live":
        out["detail"] = f"the session ended ({session.get('ended_reason') or 'no reason given'})"
        return out
    expires = _parse_ts(session.get("expires_at"))
    if expires is None or expires <= now:
        out["detail"] = "the session has expired"
        return out
    used, most = session.get("moves_used"), session.get("moves_max")
    if not isinstance(used, int) or not isinstance(most, int) or used >= most:
        out["detail"] = "the session has no moves left"
        return out
    lease_id = session.get("lease_id")
    if not isinstance(lease_id, str) or not lease_id:
        out["detail"] = "the session carries no lease id"
        return out
    out.update(ok=True, lease_id=lease_id)
    return out


# -------------------------------------------------------------------- wording
def _secs(v: Any) -> str:
    return f"{float(v):g} s"


def guidance_for(status: str, reason: str, *, retry_after_s: Optional[float] = None,
                 witness_reason: Optional[str] = None, motion_observed: Optional[bool] = None) -> Optional[str]:
    """One plain next step for the model. Fixed rules, no model text."""
    word = reason[len(ADMISSION_REASON_PREFIX):] if reason.startswith(ADMISSION_REASON_PREFIX) else reason
    if status == OUTCOME_UNKNOWN:
        return ("I do not know whether the car moved. Unknown is not success. "
                "Read skills.body.inspect.v1 before choosing again.")
    if word == "origin_not_allowed":
        return "Only a chat turn with Juniper may ask for a move."
    if word == "bad_args":
        return "Give motion, effort, duration_ms (200 to 1000) and why. Nothing else is accepted."
    if word == "no_session":
        return "Juniper arms a session at the car first. Read skills.body.inspect.v1 to see the session."
    if word == "bus_unavailable":
        return "Nothing was sent and the car did not move. Choose again later."
    if word == "effort_not_allowed":
        return "Use effort low. Medium is refused until the camera witness is calibrated."
    if word == "rc_proof_stale":
        return "Ask Juniper to move the RC sticks once. Wait 3 s after she stops. Then choose again."
    if word == "too_soon":
        wait = _secs(retry_after_s) if retry_after_s is not None else "3 s"
        return f"Wait {wait}. Then choose again."
    # Free roam (spec 2026-12-25): after Juniper's STOP or a remote takeover the car holds Orion's single moves.
    if word == "held_after_stopped_by_juniper":
        return ("Juniper pressed STOP, so the car holds my moves. It moves for me again after she starts a roam, "
                "jogs the car, or opens a new window. Do not ask again until then.")
    if word == "held_after_rc_takeover":
        return ("Juniper took over with the remote, so the car holds my moves. It moves for me again after she "
                "starts a roam, jogs the car, or opens a new window. Do not ask again until then.")
    if word in ("lease_ended", "lease_expired", "lease_moves_used", "lease_unknown"):
        return "The session is over. Juniper arms a new one at the car."
    if word == "request_stale":
        return "The request was too old when it reached the car. Choose again."
    if status == "completed":
        if motion_observed is True:
            return "The camera saw the car move."
        if motion_observed is False:
            return "The Uno applied the output, but the camera saw no motion."
        return ("The Uno applied the output. Motion was not observed "
                f"(witness {str(witness_reason or 'not reported yet; skills.body.inspect.v1 shows it later').replace('_', ' ')}).")
    if status == "interrupted_manual_takeover":
        return "Juniper took over with the RC sticks. The session ended; she arms a new one."
    if status in ("failed", "timeout", "stopped_by_safety"):
        return "The move did not finish and the session ended. Juniper arms a new one at the car."
    return None


def summary_line(result: Mapping[str, Any]) -> str:
    """Deterministic one-line summary for final_text."""
    status, reason = str(result.get("status")), str(result.get("reason"))
    if result.get("motion"):
        what = f"move {result['motion']} {result.get('effort')} {result.get('duration_ms')} ms"
    else:
        what = "move"
    if not result.get("sent"):
        head = f"{what} not sent: {reason}"
        if result.get("detail"):
            head += f" ({result['detail']})"
    elif status == OUTCOME_UNKNOWN:
        head = f"{what}: outcome unknown ({reason})"
    else:
        head = f"{what}: {status.replace('_', ' ')} ({reason})"
    guide = result.get("guidance")
    return f"{head}. {guide}" if guide else head


def _result(*, status: str, reason: str, detail: Optional[str] = None, sent: bool = False,
            action_id: Optional[str] = None, args: Optional[Mapping[str, Any]] = None,
            session: Optional[dict] = None, outcome: Optional[Mapping[str, Any]] = None,
            last_status_seen: Optional[str] = None) -> dict[str, Any]:
    oc = outcome or {}
    witness = oc.get("witness") if isinstance(oc.get("witness"), Mapping) else {}
    retry = oc.get("retry_after_s")
    retry = float(retry) if isinstance(retry, (int, float)) and not isinstance(retry, bool) else None
    mo = oc.get("motion_observed") if isinstance(oc.get("motion_observed"), bool) else None
    out: dict[str, Any] = {
        "status": status, "reason": reason, "detail": detail, "sent": sent, "action_id": action_id,
        "motion": args.get("motion") if args else None, "effort": args.get("effort") if args else None,
        "duration_ms": args.get("duration_ms") if args else None,
        "witness_reason": oc.get("witness_reason"), "motion_observed": mo,
        "before_sha256": witness.get("before_sha256"), "after_sha256": witness.get("after_sha256"),
        "retry_after_s": retry, "last_status_seen": last_status_seen, "session": session,
    }
    out["guidance"] = guidance_for(status, reason, retry_after_s=retry, witness_reason=out["witness_reason"],
                                   motion_observed=mo)
    out["summary"] = summary_line(out)
    return out


# ------------------------------------------------------------------------ bus
def _outcome_payload(bus: Any, msg: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    try:
        decoded = bus.codec.decode(msg.get("data"))
        if not decoded.ok:
            return None
        payload = decoded.envelope.payload
    except Exception:  # noqa: BLE001 - one unreadable message must not end the wait
        return None
    return payload if isinstance(payload, dict) else None


def _envelope_correlation_id(raw: str) -> uuid.UUID:
    try:
        return uuid.UUID(str(raw))
    except ValueError:
        return uuid.uuid5(uuid.NAMESPACE_URL, str(raw))


class RequestNotSent(Exception):
    """The request never left: the outcome subscription or the catalog check failed before the publish."""


async def send_and_wait(bus: Any, *, source: Any, request: PhysicalBodyActionRequestV1,
                        terminal_wait_s: float, witness_wait_s: float = WITNESS_WAIT_S,
                        poll_s: float = POLL_S, mono: Callable[[], float] = time.monotonic,
                        ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Publish ONE request, then wait for this action_id's outcome. (terminal outcome or None, last status
    seen). The subscription opens before the publish, so the answer cannot arrive unheard. Never republishes.

    Raises RequestNotSent when nothing was published. Any other error means the request may have left."""
    envelope = BaseEnvelope(kind=request.kind, source=source,
                            correlation_id=_envelope_correlation_id(request.correlation_id),
                            payload=request.model_dump(mode="json"))
    stages = ["subscribe"]
    try:
        return await _send_and_wait(bus, envelope, request.action_id, terminal_wait_s, witness_wait_s,
                                    poll_s, mono, stages)
    except Exception as exc:
        stage = stages[0]
        # The bus refuses a payload that fails the channel catalog with ValueError before it writes.
        if stage == "subscribe" or (stage == "publish" and isinstance(exc, ValueError)):
            raise RequestNotSent(f"{stage} failed ({type(exc).__name__})") from exc
        raise


async def _send_and_wait(bus: Any, envelope: BaseEnvelope, action_id: str, terminal_wait_s: float,
                         witness_wait_s: float, poll_s: float, mono: Callable[[], float],
                         stages: list[str]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    terminal: Optional[dict[str, Any]] = None
    last: Optional[str] = None
    try:
        async with bus.subscribe(OUTCOME_CHANNEL) as pubsub:
            stages[0] = "publish"
            await bus.publish(REQUEST_CHANNEL, envelope)
            stages[0] = "wait"
            deadline = mono() + terminal_wait_s
            while True:
                left = deadline - mono()
                if left <= 0:
                    break
                msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=min(poll_s, left))
                if not msg or msg.get("type") != "message":
                    continue
                payload = _outcome_payload(bus, msg)
                if payload is None or payload.get("action_id") != action_id:
                    continue
                status = payload.get("status")
                if isinstance(status, str):
                    last = status
                if status not in TERMINAL_STATUSES:
                    continue
                has_witness = payload.get("witness_reason") is not None
                if terminal is None:
                    terminal = payload
                    if has_witness or status == "rejected":
                        break  # a refusal has nothing to witness
                    # The runtime sends the terminal outcome at once and the camera witness as a follow-up
                    # for the same action_id and status.
                    deadline = mono() + witness_wait_s
                elif has_witness:
                    terminal = payload
                    break
    except Exception:
        # A bus error after the Pi's terminal outcome was read (a dropped connection while waiting for
        # the witness, or while unsubscribing) must not turn a known result into outcome_unknown: that
        # would tell Orion "I do not know whether the car moved" and invite a second move.
        if terminal is None:
            raise
    return terminal, last


# ----------------------------------------------------------------------- verb
async def traverse(*, args: Any, origin: Optional[Mapping[str, Any]], bus: Any, source: Any,
                   correlation_id: str, hub_base_url: str, timeout_sec: float = 5.0,
                   get: JsonGet = body_inspect.http_json_get,
                   now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                   mono: Callable[[], float] = time.monotonic,
                   new_id: Callable[[], str] = lambda: uuid.uuid4().hex) -> dict[str, Any]:
    """Run the verb once. Returns the result dict of the verb's output_schema."""
    not_chat = origin_refusal(origin)
    if not_chat is not None:
        return _result(status=REFUSED, reason="origin_not_allowed", detail=not_chat)
    clean, problem = parse_args(args)
    if clean is None:
        return _result(status=REFUSED, reason="bad_args", detail=problem)
    hub = hub_base_url.rstrip("/")
    try:
        projection = await asyncio.to_thread(get, f"{hub}{body_inspect.STATE_PATH}", timeout_sec)
    except Exception as exc:  # noqa: BLE001 - any failure is "body state unknown", never a cached live
        return _result(status=REFUSED, reason="no_session", args=clean,
                       detail=f"hub unreachable, body state unknown ({type(exc).__name__})")
    facts = session_facts(projection, now=now())
    if not facts["ok"]:
        return _result(status=REFUSED, reason="no_session", detail=facts["detail"], args=clean,
                       session=facts["session"])
    if clean["effort"] == "medium" and not facts["witness_calibrated"]:
        return _result(status=REFUSED, reason="effort_not_allowed", args=clean, session=facts["session"],
                       detail="the camera witness is not calibrated")
    if bus is None or source is None:
        return _result(status=REFUSED, reason="bus_unavailable", args=clean, session=facts["session"],
                       detail="the verb has no bus to send the request on")
    action_id = f"{ACTION_ID_PREFIX}{new_id()}"
    request = PhysicalBodyActionRequestV1(
        action_id=action_id, correlation_id=str(correlation_id), motion=clean["motion"],
        effort=clean["effort"], duration_ms=clean["duration_ms"], why=clean["why"],
        orion_session_id=facts["lease_id"], requested_at=now())
    wait_s = clean["duration_ms"] / 1000.0 + OUTCOME_WAIT_EXTRA_S
    # Written before the publish. A request the Pi never hears makes no row anywhere (the acts open with the
    # outcome), so this line is how "asked, nothing came back" differs from "never asked". Never log why.
    logger.info("body_traverse_ask action_id=%s corr_id=%s lease=%s motion=%s effort=%s duration_ms=%s",
                action_id, correlation_id, facts["lease_id"], clean["motion"], clean["effort"], clean["duration_ms"])
    try:
        outcome, last = await send_and_wait(bus, source=source, request=request, terminal_wait_s=wait_s,
                                            mono=mono)
    except RequestNotSent as exc:
        return _result(status=REFUSED, reason="bus_unavailable", args=clean, session=facts["session"],
                       detail=f"the request was not sent: {exc}")
    except Exception as exc:  # noqa: BLE001 - the request may or may not have left: that is unknown
        return _result(status=OUTCOME_UNKNOWN, sent=True, action_id=action_id, args=clean,
                       session=facts["session"], reason=f"bus error while sending or waiting ({type(exc).__name__})")
    if outcome is None:
        return _result(status=OUTCOME_UNKNOWN, sent=True, action_id=action_id, args=clean,
                       session=facts["session"], last_status_seen=last,
                       reason=f"no terminal outcome within {wait_s:g} s")
    return _result(status=str(outcome.get("status")), reason=str(outcome.get("reason") or "no reason given"),
                   sent=True, action_id=action_id, args=clean, session=facts["session"], outcome=outcome,
                   last_status_seen=last)
