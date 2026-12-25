"""body.roam: Orion starts, stops or re-aims a free roam of their car body.

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md

The Cortex verb skills.body.roam.v1 is a thin wrapper over roam() here. No
model call happens in this module. The model picks an op and a few words
(intent, why, max_seconds). This code checks them, sends one typed request on
the bus and waits for the Pi's answer.

Order:
1. Origin. A chat turn with Juniper, or Orion's own run. Nothing else.
2. Arguments. Only op, intent, why and max_seconds. No speed, bias, pace,
   lease id or roam id is accepted from the model.
3. Body state from the Hub (the same read as body.inspect). The roam runs in a
   WINDOW lease Juniper opened from the Hub panel ("window:" prefix). A lease
   armed at the car ("session:") is for single moves and is refused here.
   op stop skips this step: a stop goes out whatever the Hub knows or not.
   Only when the car stays silent is the Hub asked whether a window is open
   at all: with none the car sends no regular status, and silence is normal.
4. stop and set_intent need the running roam's id. The Hub state does not
   carry it, so it is read from the roam status stream (about one a second
   while a window is open), for at most FIND_ROAM_WAIT_S.
5. One PhysicalBodyRoamRequestV1 on orion:physical_body:roam:request.
6. Wait on orion:physical_body:roam:status for the status with the same
   request_id. No answer in time is outcome_unknown. Unknown is not success.

The verb never retries and never republishes. A second ask is a new choice.

intent and why are Orion's words. They go on the request and into the result
the caller gets back, and nowhere else from here. The log lines carry the
request id and the op only.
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
from orion.embodiment.body_traverse import _envelope_correlation_id, _outcome_payload, _parse_ts
from orion.schemas.physical_body_roam import (
    ROAM_MAX_SECONDS,
    ROAM_WINDOW_LEASE_PREFIX,
    PhysicalBodyRoamRequestV1,
)

logger = logging.getLogger("orion.embodiment.body_roam_verb")

SKILL = "skills.body.roam.v1"
REQUEST_CHANNEL = "orion:physical_body:roam:request"
STATUS_CHANNEL = "orion:physical_body:roam:status"
OPS = ("start", "stop", "set_intent")
ARG_KEYS = ("op", "intent", "why", "max_seconds")
# Which of the words each op takes. A word an op does not take is refused, not dropped.
OP_KEYS = {"start": ("intent", "why", "max_seconds"), "stop": ("why",), "set_intent": ("intent", "why")}
TEXT_MAX_CHARS = 280
MAX_SECONDS_MIN = 10
CHOOSER = "orion"
SOURCE_CONTROLLER = "orion-cortex-exec"
# Every request id this verb builds starts with this, so the Hub route can tell the verb's own answer.
REQUEST_ID_PREFIX = "orion-roam-"
FIND_ROAM_WAIT_S = 3.0   # the status stream sends about one a second while a window is open
ANSWER_WAIT_S = 8.0
POLL_S = 0.25
# A status in one of these phases names no running roam.
NO_ROAM_PHASES = frozenset({"idle", "ended"})

ACCEPTED = "accepted"
REFUSED = "refused"
OUTCOME_UNKNOWN = "outcome_unknown"

# ---- origin marks. All are facts a caller already sets. cortex-exec copies them into the turn_origin
# block and never infers them (services/orion-cortex-exec/app/executor.py:3168 _turn_origin_from_ctx).
#
# (a) A chat turn with Juniper: metadata.utterance_origin == "juniper". The Hub writes it for a message
#     she typed (services/orion-hub/scripts/cortex_request_builder.py:639) and the single-move route
#     writes it after its live-turn check (services/orion-hub/scripts/body_move_routes.py:94).
# (b) Orion's own run: metadata.utterance_origin == "orion". "orion" is the second value of the same
#     mark (orion/mind/v1.py:48). Orion's own runs (curiosity, self-inquiry, session round-ups, Prime's
#     carry) are harness turns started with utterance_origin="orion"
#     (services/orion-hub/scripts/curiosity_investigation.py:7717, orion/hub/turn_orchestrator.py:2687),
#     and the Hub keeps that value for each running turn (orion/hub/turn_orchestrator.py:2739,
#     orion/hub/live_turns.py:39 LiveTurn.origin). Those runs never call Cortex themselves: they reach a
#     skill verb only through a dig command that posts to a Hub route.
#     LIMIT, 2026-12-25: no code writes utterance_origin="orion" on a Cortex request yet. The one writer
#     is to be Hub POST /api/body/roam (services/orion-hub/scripts/body_roam_routes.py), after it finds
#     the turn id in live_turns with origin "orion". Until that route exists, case (b) passes for nobody.
#
# Refused, by the marks machine dispatch sets today:
# - options.policy_dispatch_only / options.source: orion-actions (orion/journaler/worker.py:399), durable
#   runs (orion/cognition/compactor/map_reduce.py:304), workflows
#   (services/orion-cortex-orch/app/workflow_runtime.py:888).
# - metadata.capability_bridge and metadata.workflow_subverb: a nested bridge or workflow call.
# - trigger_source other than "cortex-orch": a service that calls cortex-exec directly, such as the
#   harness governor's finalize step (orion/harness/finalize.py:760) or orion-actions
#   (services/orion-actions/app/main.py:1335). A client request through cortex-orch gets "cortex-orch"
#   (services/orion-cortex-orch/app/orchestrator.py:357).
# Like the single move, the mark is the Hub's word and not proof of who chose. The guards that do not
# depend on it are on the Pi: the window Juniper opened, its speed ceiling and its clock.
CHAT_ORIGIN = "juniper"
OWN_RUN_ORIGIN = "orion"
ALLOWED_ORIGINS = (CHAT_ORIGIN, OWN_RUN_ORIGIN)
CLIENT_TRIGGER_SOURCE = "cortex-orch"

GUIDANCE = {
    ACCEPTED: "The car took the request. dig body car and the Hub panel show what the roam does.",
    OUTCOME_UNKNOWN: ("I do not know whether the car took the request. Unknown is not success. "
                      "Look at the body state before choosing again."),
    "origin_not_allowed": "Only a chat turn with Juniper or Orion's own run may ask for a roam.",
    "bad_args": ("Give op (start, stop or set_intent). start takes intent, why and an optional max_seconds "
                 "(10 to 3600). set_intent takes intent. stop takes an optional why. Nothing else is accepted."),
    "no_window": "No roam window is open. Juniper opens one from the Hub embodiment panel.",
    "not_a_window": ("The live lease is a session armed at the car. That is for single moves. "
                     "A roam needs a window Juniper opens from the Hub panel."),
    "window_expired": "The roam window has run out. Juniper opens a new one from the Hub panel.",
    "body_state_unknown": "The body state could not be read, so nothing was sent. Choose again later.",
    "bus_unavailable": "Nothing was sent. Choose again later.",
    "roam_not_heard": ("Nothing was sent. The car did not say what it is doing, so the roam's id is not known. The car "
                       "may still be roaming. Choose again, or, if the car must stop, ask Juniper to press STOP."),
    "no_roam": "No roam is running in this window, so there is nothing to stop or re-aim.",
}
PI_REFUSAL_GUIDANCE = "The car refused the request. why_code is the car's own reason word."

JsonGet = Callable[[str, float], dict[str, Any]]


# --------------------------------------------------------------------- origin
def origin_refusal(origin: Optional[Mapping[str, Any]]) -> Optional[str]:
    """None when the caller is a chat turn with Juniper or Orion's own run, else the plain reason.

    Fails closed: a missing block, a missing mark, any dispatch flag, the capability bridge and a
    workflow sub-verb are all refusals. The marks and who sets them are listed above CHAT_ORIGIN.
    """
    if not isinstance(origin, Mapping):
        return "no turn origin on the request"
    mark = str(origin.get("utterance_origin") or "").strip().lower()
    if mark not in ALLOWED_ORIGINS:
        return f"utterance_origin is {mark or 'not set'}, not {' or '.join(ALLOWED_ORIGINS)}"
    if origin.get("policy_dispatch_only"):
        return "sent by dispatch machinery (policy_dispatch_only), not chosen in a turn"
    if origin.get("capability_bridge"):
        return "sent by the capability bridge"
    if origin.get("workflow_subverb"):
        return "sent by a workflow"
    source = str(origin.get("options_source") or "").strip()
    if source:
        return f"sent by {source}"
    trigger = str(origin.get("trigger_source") or "").strip()
    if trigger != CLIENT_TRIGGER_SOURCE:
        return f"trigger_source is {trigger or 'not set'}, not {CLIENT_TRIGGER_SOURCE}"
    return None


# ------------------------------------------------------------------ arguments
def _text(value: Any, name: str) -> tuple[Optional[str], Optional[str]]:
    if not isinstance(value, str) or not value.strip():
        return None, f"{name} must say it in words"
    value = value.strip()
    if len(value) > TEXT_MAX_CHARS:
        return None, f"{name} must be at most {TEXT_MAX_CHARS} characters"
    return value, None


def parse_args(args: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """(clean args, None) or (None, what is wrong). A key set to null counts as not given."""
    if not isinstance(args, Mapping):
        return None, "arguments must be an object"
    extra = sorted(str(k) for k in args if k not in ARG_KEYS)
    if extra:
        return None, f"not accepted: {', '.join(extra)} (only {', '.join(ARG_KEYS)})"
    op = args.get("op")
    if op not in OPS:
        return None, f"op must be one of {', '.join(OPS)}"
    given = {k: v for k, v in args.items() if k != "op" and v is not None}
    unused = sorted(k for k in given if k not in OP_KEYS[op])
    if unused:
        return None, f"op {op} does not take {', '.join(unused)}"
    clean: dict[str, Any] = {"op": op, "intent": None, "why": None, "max_seconds": None}
    needed = {"start": ("intent", "why"), "set_intent": ("intent",), "stop": ()}[op]
    for name in ("intent", "why"):
        if name not in given:
            if name in needed:
                return None, f"op {op} needs {name}"
            continue
        clean[name], problem = _text(given[name], name)
        if problem:
            return None, problem
    if "max_seconds" in given:
        secs = given["max_seconds"]
        if isinstance(secs, bool) or not isinstance(secs, int):
            if isinstance(secs, float) and secs.is_integer():
                secs = int(secs)
            elif isinstance(secs, str) and secs.strip().isdigit():
                secs = int(secs.strip())
            else:
                return None, "max_seconds must be a whole number"
        if not MAX_SECONDS_MIN <= secs <= ROAM_MAX_SECONDS:
            return None, f"max_seconds must be {MAX_SECONDS_MIN} to {ROAM_MAX_SECONDS}"
        clean["max_seconds"] = secs
    return clean, None


# ----------------------------------------------------------------- body state
def window_facts(projection: Any, *, now: datetime) -> dict[str, Any]:
    """What the Hub's body projection says about the roam window. ok only for a live body state that
    holds a live, unexpired lease whose id starts with "window:". A window's budget is time, so the
    move counters of a session are not read. Everything else names a why_code and a plain detail."""
    out: dict[str, Any] = {"ok": False, "why_code": None, "detail": None, "lease_id": None}
    if not isinstance(projection, Mapping):
        out.update(why_code="body_state_unknown", detail="the Hub gave no body state")
        return out
    status = projection.get("status")
    state = projection.get("state") if isinstance(projection.get("state"), Mapping) else None
    if status != "live" or state is None:
        out.update(why_code="body_state_unknown", detail=f"body state is {str(status).replace('_', ' ')}, not live")
        return out
    lease = state.get("orion_session") if isinstance(state.get("orion_session"), Mapping) else None
    lease_id = lease.get("lease_id") if lease else None
    if lease is None or not isinstance(lease_id, str) or not lease_id:
        out.update(why_code="no_window", detail="no roam window is open")
        return out
    if not lease_id.startswith(ROAM_WINDOW_LEASE_PREFIX):
        out.update(why_code="not_a_window",
                   detail="the lease on the car is a session armed at the car, not a roam window")
        return out
    if lease.get("status") != "live":
        out.update(why_code="no_window",
                   detail=f"the roam window is not live ({lease.get('ended_reason') or lease.get('status') or 'no status'})")
        return out
    expires = _parse_ts(lease.get("expires_at"))
    if expires is None or expires <= now:
        out.update(why_code="window_expired", detail="the roam window has run out")
        return out
    out.update(ok=True, lease_id=lease_id)
    return out


# -------------------------------------------------------------------- wording
def summary_line(result: Mapping[str, Any]) -> str:
    """Deterministic one-line summary for final_text. It never carries intent or why."""
    op, status, code = result.get("op") or "request", str(result.get("status")), result.get("why_code")
    if status == ACCEPTED:
        head = f"roam {op}: accepted (roam {result.get('roam_id') or 'id not given'}, {result.get('phase') or 'phase not given'})"
    elif status == OUTCOME_UNKNOWN:
        head = f"roam {op}: outcome unknown ({result.get('detail')})"
    else:
        head = f"roam {op} {'refused by the car' if result.get('sent') else 'not sent'}: {code} ({result.get('detail')})"
    guide = result.get("guidance")
    return f"{head}. {guide}" if guide else head


def _result(*, status: str, why_code: Optional[str] = None, detail: Optional[str] = None, sent: bool = False,
            request_id: Optional[str] = None, roam_id: Optional[str] = None, phase: Optional[str] = None,
            args: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    if status == REFUSED:
        guidance = GUIDANCE.get(str(why_code)) if not sent else PI_REFUSAL_GUIDANCE
    else:
        guidance = GUIDANCE[status]
    out: dict[str, Any] = {
        "status": status, "why_code": why_code, "detail": detail, "sent": sent, "request_id": request_id,
        "roam_id": roam_id, "phase": phase, "op": args.get("op") if args else None,
        "intent": args.get("intent") if args else None, "guidance": guidance,
    }
    out["summary"] = summary_line(out)
    return out


# ------------------------------------------------------------------------ bus
async def _next_status(bus: Any, pubsub: Any, *, deadline: float, poll_s: float,
                       mono: Callable[[], float]) -> Optional[dict[str, Any]]:
    """The next readable status payload before the deadline, or None when the time is up."""
    while True:
        left = deadline - mono()
        if left <= 0:
            return None
        msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=min(poll_s, left))
        if not msg or msg.get("type") != "message":
            continue
        payload = _outcome_payload(bus, msg)
        if payload is not None:
            return payload


async def _find_roam_id(bus: Any, pubsub: Any, *, lease_id: Optional[str], wait_s: float, poll_s: float,
                        mono: Callable[[], float]) -> tuple[Optional[str], bool]:
    """(the id of the roam running in this window, or None when none shows up; did the car say anything at all).
    lease_id None: any window's roam."""
    deadline, heard = mono() + wait_s, False
    while True:
        payload = await _next_status(bus, pubsub, deadline=deadline, poll_s=poll_s, mono=mono)
        if payload is None:
            return None, heard
        heard = True
        roam_id = payload.get("roam_id")
        if payload.get("phase") in NO_ROAM_PHASES or not isinstance(roam_id, str) or not roam_id:
            continue
        if lease_id is not None and payload.get("lease_id") not in (None, lease_id):
            continue  # a roam of some other window is not ours to stop
        return roam_id, True


async def _wait_answer(bus: Any, pubsub: Any, *, request_id: str, wait_s: float, poll_s: float,
                       mono: Callable[[], float]) -> Optional[dict[str, Any]]:
    """The status that answers this request_id (accepted true or false), or None when none came in time."""
    deadline = mono() + wait_s
    while True:
        payload = await _next_status(bus, pubsub, deadline=deadline, poll_s=poll_s, mono=mono)
        if payload is None:
            return None
        if payload.get("request_id") == request_id and isinstance(payload.get("accepted"), bool):
            return payload


# ----------------------------------------------------------------------- verb
async def roam(*, args: Any, origin: Optional[Mapping[str, Any]], bus: Any, source: Any,
               correlation_id: str, hub_base_url: str, timeout_sec: float = 5.0,
               get: JsonGet = body_inspect.http_json_get,
               now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
               mono: Callable[[], float] = time.monotonic,
               new_id: Callable[[], str] = lambda: uuid.uuid4().hex) -> dict[str, Any]:
    """Run the verb once. Returns the result dict of the verb's output_schema."""
    not_allowed = origin_refusal(origin)
    if not_allowed is not None:
        return _result(status=REFUSED, why_code="origin_not_allowed", detail=not_allowed)
    clean, problem = parse_args(args)
    if clean is None:
        return _result(status=REFUSED, why_code="bad_args", detail=problem)
    op, lease_id = clean["op"], None
    state_url = f"{hub_base_url.rstrip('/')}{body_inspect.STATE_PATH}"
    if op != "stop":  # a stop must not wait on, or be refused by, what the Hub knows
        try:
            projection = await asyncio.to_thread(get, state_url, timeout_sec)
        except Exception as exc:  # noqa: BLE001 - any failure is "body state unknown", never a cached live
            return _result(status=REFUSED, why_code="body_state_unknown", args=clean,
                           detail=f"hub unreachable, body state unknown ({type(exc).__name__})")
        facts = window_facts(projection, now=now())
        if not facts["ok"]:
            return _result(status=REFUSED, why_code=facts["why_code"], detail=facts["detail"], args=clean)
        lease_id = facts["lease_id"]
    if bus is None or source is None:
        return _result(status=REFUSED, why_code="bus_unavailable", args=clean,
                       detail="the verb has no bus to send the request on")
    request_id = f"{REQUEST_ID_PREFIX}{new_id()}"
    stage, roam_id, early, answer = "subscribe", None, None, None
    try:
        # One subscription for both reads. It opens before the publish, so the answer cannot arrive unheard.
        async with bus.subscribe(STATUS_CHANNEL) as pubsub:
            if op != "start":
                stage = "find"
                roam_id, heard = await _find_roam_id(bus, pubsub, lease_id=lease_id, wait_s=FIND_ROAM_WAIT_S,
                                                     poll_s=POLL_S, mono=mono)
                if roam_id is None and not heard:
                    early = _result(status=REFUSED, why_code="roam_not_heard", args=clean,
                                    detail=f"no roam status came from the car within {FIND_ROAM_WAIT_S:g} s")
                elif roam_id is None:
                    early = _result(status=REFUSED, why_code="no_roam", args=clean,
                                    detail=f"no running roam showed on the status stream within {FIND_ROAM_WAIT_S:g} s")
            if early is None:
                request = PhysicalBodyRoamRequestV1(
                    request_id=request_id, correlation_id=str(correlation_id), op=op, chooser=CHOOSER,
                    source_controller=SOURCE_CONTROLLER, requested_at=now(),
                    lease_id=lease_id if op == "start" else None, roam_id=roam_id,
                    intent=clean["intent"], why=clean["why"], max_seconds=clean["max_seconds"])
                envelope = BaseEnvelope(kind=request.kind, source=source,
                                        correlation_id=_envelope_correlation_id(request.correlation_id),
                                        payload=request.model_dump(mode="json"))
                # Written before the publish: the only trace of an ask the Pi never answers. No intent, no why.
                logger.info("body_roam_ask request_id=%s op=%s", request_id, op)
                stage = "publish"
                await bus.publish(REQUEST_CHANNEL, envelope)
                stage = "wait"
                answer = await _wait_answer(bus, pubsub, request_id=request_id, wait_s=ANSWER_WAIT_S,
                                            poll_s=POLL_S, mono=mono)
    except Exception as exc:  # noqa: BLE001 - sorted by how far the ask got
        if early is None and answer is None:
            # The bus refuses a payload that fails the channel catalog with ValueError before it writes.
            if stage in ("subscribe", "find") or (stage == "publish" and isinstance(exc, ValueError)):
                return _result(status=REFUSED, why_code="bus_unavailable", args=clean,
                               detail=f"the request was not sent: {stage} failed ({type(exc).__name__})")
            return _result(status=OUTCOME_UNKNOWN, why_code="bus_error", sent=True, request_id=request_id,
                           roam_id=roam_id, args=clean,
                           detail=f"bus error while sending or waiting ({type(exc).__name__})")
        # A bus error after the answer was read (while unsubscribing) does not undo a known answer.
    if early is not None:
        if op == "stop" and early["why_code"] == "roam_not_heard":
            try:
                facts = window_facts(await asyncio.to_thread(get, state_url, timeout_sec), now=now())
            except Exception:  # noqa: BLE001 - the Hub does not know either: the first answer stands
                return early
            if facts["why_code"] in ("no_window", "not_a_window", "window_expired"):
                return _result(status=REFUSED, why_code=facts["why_code"], detail=facts["detail"], args=clean)
        return early
    if answer is None:
        return _result(status=OUTCOME_UNKNOWN, why_code="no_answer", sent=True, request_id=request_id,
                       roam_id=roam_id, args=clean, detail=f"no answer from the car within {ANSWER_WAIT_S:g} s")
    answered_roam = answer.get("roam_id") if isinstance(answer.get("roam_id"), str) else roam_id
    phase = answer.get("phase") if isinstance(answer.get("phase"), str) else None
    if answer["accepted"]:
        return _result(status=ACCEPTED, sent=True, request_id=request_id, roam_id=answered_roam, phase=phase,
                       args=clean)
    reason = str(answer.get("refuse_reason") or "").strip() or "no_reason_given"
    return _result(status=REFUSED, why_code=reason, sent=True, request_id=request_id, roam_id=answered_roam,
                   phase=phase, args=clean, detail=f"the car refused: {reason.replace('_', ' ')}")
