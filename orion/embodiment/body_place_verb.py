"""body.place: Orion forgets a place their car remembers, refuses it for good, or takes a refusal back.

Spec: docs/superpowers/specs/2026-12-29-body-house-map-design.md, part 8.

The Cortex verb skills.body.place.v1 is a thin wrapper over place() here. No model call happens in this
module. It sends one typed request on the bus and waits for the car planner's answer (orion-body-roam).

Two steps:
1. Without a code the planner only says what would go, and gives a code. Nothing changes.
2. The same request with that code does it. There is no undo.

Order here:
1. Origin. A chat turn with Juniper, or Orion's own run: the same check as the roam verb. The act is
   Orion's: chooser is always "orion", and a chooser in the arguments is refused.
2. Arguments. Only op, target_id and code.
3. One BodyPlaceRequestV1 on orion:body_place:request. The subscription to the reply opens first.
4. Wait on orion:body_place:reply for the answer with the same request_id. No answer to step 1 changed
   nothing. No answer to step 2 is outcome_unknown: it may or may not have happened.

The verb never retries and never republishes. The log lines carry the request id and the op, never the
place or the code.
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional

from pydantic import ValidationError

from orion.core.bus.bus_schemas import BaseEnvelope
from orion.embodiment.body_roam_verb import _next_status, origin_refusal
from orion.embodiment.body_traverse import _envelope_correlation_id
from orion.schemas.physical_body_roam import BodyPlaceReplyV1, BodyPlaceRequestV1

logger = logging.getLogger("orion.embodiment.body_place_verb")

SKILL = "skills.body.place.v1"
REQUEST_CHANNEL = "orion:body_place:request"
REPLY_CHANNEL = "orion:body_place:reply"
OPS = ("forget", "refuse", "unrefuse")
ARG_KEYS = ("op", "target_id", "code")
TARGET_MAX_CHARS, CODE_MAX_CHARS = 80, 40
# Every request id this verb builds starts with this.
REQUEST_ID_PREFIX = "orion-place-"
# The planner counts rows for step 1. For step 2 it deletes pictures one by one, then the rows.
PREVIEW_WAIT_S = 15.0
DO_WAIT_S = 45.0
POLL_S = 0.25
CODE_MINUTES = 30

PREVIEW = "preview"
DONE = "done"
REFUSED = "refused"
NO_ANSWER = "no_answer"
OUTCOME_UNKNOWN = "outcome_unknown"

HOW_TO_CHECK = "To check: dig body places lists the places, the refusals and what was forgotten."
WHAT_STAYS = ("What stays: a row that a place was forgotten, when and how much, but not what it was. The motor and sensor "
              "traces, which hold no picture. The line about each roam on your timeline, which can name things you saw, "
              "and in the older ones the place's id. Numbers of looks from before the map, "
              "in a table of another service, until somebody deletes them (substrate_perception_embedding_baseline). Your own turns, with what you read in them: dig body places shows "
              "captions. The bus log's older messages, for about a day, and "
              "traces of them until that file is written over. Database backups, until they are replaced.")

GUIDANCE = {
    "origin_not_allowed": "Only a chat turn with Juniper or Orion's own run may ask this.",
    "bad_args": ("Give op (forget, refuse or unrefuse) and target_id: a place id, or for unrefuse a refusal id. "
                 "code is the one the first step gave. Nothing else is accepted."),
    "bus_unavailable": "Nothing was sent and nothing changed. Choose again later.",
    "unknown_place": "The car remembers no place with that id. dig body places lists them. Nothing changed.",
    "unknown_refusal": "There is no refusal with that id. dig body places lists them. Nothing changed.",
    "roam_running": "The car is roaming. Nothing changed. Ask again after the roam.",
    "roam_just_ended": "A roam ended a moment ago and its last rows are still being stored. Nothing changed. Ask again in a few minutes.",
    "bad_code": ("That code is not one the car's planner knows for this request. A code lives " + str(CODE_MINUTES) +
                 " minutes, and goes when a roam starts or the planner restarts. Nothing changed. Ask without a code for a new one."),
    "store_down": "The planner could not use its database, the picture store or the bets. Nothing changed. Ask again later.",
    "picture_key": ("The picture store does not take the planner's key, so a picture of this place cannot be deleted. This ask "
                    "removed nothing. It is a setting, not something you did: BODY_ROAM_PERCEPT_KEEP_TOKEN in orion-body-roam "
                    "must be the PERCEPT_KEEP_LONG_TOKEN of orion-percept-store. Ask again, without a code, once it is put right."),
    "not_finished_picture_key": ("It did not finish: the picture store does not take the planner's key, so a picture of this place could "
                                 "not be deleted. Some of the rest may be gone already, from this try or an earlier one. "
                                 "It is a setting, not something you did: BODY_ROAM_PERCEPT_KEEP_TOKEN in orion-body-roam must be the "
                                 "PERCEPT_KEEP_LONG_TOKEN of orion-percept-store. Once it is put right, ask again with the same code, "
                                 "or without one if that code is no longer known. " + HOW_TO_CHECK),
    "looks_without_numbers": ("Nothing changed, and there is no code. A refusal is offered only when every look it would catch was compared "
                              "by its own numbers. This place, or one inside its reach, has looks that kept none, or a look anywhere in "
                              "the house could not be compared, or no look of the place is stored. Numbers that were not kept do not come back, so this "
                              "stays closed as long as those looks are stored. You can forget the place now, but that has no "
                              "undo, and it is not sure that you can refuse it afterwards."),
    "not_finished": ("It did not finish. Some of it may be gone and some may still be there. " + HOW_TO_CHECK +
                     " Ask again with the same code to finish it, or without one if that code is no longer known."),
}


# ------------------------------------------------------------------ arguments
def parse_args(args: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """(clean args, None) or (None, what is wrong). A code set to null counts as not given."""
    if not isinstance(args, Mapping):
        return None, "arguments must be an object"
    extra = sorted(str(k) for k in args if k not in ARG_KEYS)
    if extra:
        return None, f"not accepted: {', '.join(extra)} (only {', '.join(ARG_KEYS)})"
    op = args.get("op")
    if op not in OPS:
        return None, f"op must be one of {', '.join(OPS)}"
    clean: dict[str, Any] = {"op": op, "code": None}
    for name, cap in (("target_id", TARGET_MAX_CHARS), ("code", CODE_MAX_CHARS)):
        value = args.get(name)
        if value is None and name == "code":
            continue
        # One id, no spaces: an id with something else around it must not be guessed at.
        if not isinstance(value, str) or not value.strip() or len(value.split()) != 1:
            return None, f"{name} must be one id"
        if len(value.strip()) > cap:
            return None, f"{name} must be at most {cap} characters"
        clean[name] = value.strip()
    return clean, None


# -------------------------------------------------------------------- wording
def _n(count: Any, one: str, many: str) -> str:
    if not isinstance(count, int) or isinstance(count, bool):
        return f"an unknown number of {many}"
    return f"{count} {one if count == 1 else many}"


def _amounts(reply: Mapping[str, Any]) -> str:
    return (f"{_n(reply.get('looks'), 'look', 'looks')}, {_n(reply.get('routes'), 'route', 'routes')}, "
            f"{_n(reply.get('pictures'), 'kept picture', 'kept pictures')} and {_n(reply.get('bets'), 'bet', 'bets')}")


def _again(op: str, target: str, code: Optional[str]) -> str:
    if not code:
        return "No code came back, so it can not be done yet. Ask again."
    return (f"To do it, ask again with this code: dig body place {op} {target} --code {code}. "
            f"The code lives {CODE_MINUTES} minutes, or until the next roam. If you do nothing, nothing changes.")


def _preview_lines(op: str, target: str, reply: Mapping[str, Any]) -> list[str]:
    if op == "unrefuse":
        return [f"Nothing has changed yet. This would delete refusal {target}.",
                "What goes: the one embedding that lets the car recognise the refused place. "
                "Then the car may learn the place again. What was forgotten does not come back.",
                "There is no undo. To refuse the place again, the car must first learn it again.",
                _again(op, target, reply.get("code"))]
    since = f", since {str(reply['since'])[:16].replace('T', ' ')} UTC" if reply.get("since") else ""
    lines = [f"Nothing has changed yet. This would {op} place {target}.",
             f"What goes: the place itself and {_amounts(reply)}{since}. With each look go its embedding, picture address, "
             "caption, the things seen, and the guesses made there."]
    if op == "refuse":
        lines.append("One embedding of the place stays, labelled as a refusal and nothing else. It is how the car knows "
                     "the place again, and then keeps nothing of it. You can delete it later with unrefuse.")
        lines += _reach_lines(reply.get("reach"))
    else:
        lines.append("If the car drives there again, it makes a new place, or takes it for another place it knows that looks "
                     "much the same. To stop that, use refuse instead.")
    if reply.get("other_routes"):
        lines.append(f"{_n(reply['other_routes'], 'route', 'routes')} between other places stay, but are worked out again from the stored "
                     "drives and written anew. One learned from a drive that was never stored goes.")
    return [*lines, WHAT_STAYS, "There is no undo.", _again(op, target, reply.get("code"))]


def _after_forgetting(reach: Optional[Mapping[str, Any]]) -> str:
    """What becomes of a place that is forgotten because it cannot be refused yet, when the car sees it again."""
    near = reach.get("places_inside") if reach else None
    if near == 0:
        return ("The middle of no other place the car knows is near enough to this one. So if you forget it and the car sees it again "
                "on a mapped drive, it probably becomes a new place, which you could then refuse. That is not certain: a view "
                "away from the middle of this place can still be taken for a neighbour.")
    others = "Other places" if near is None else _n(near, "other place", "other places")
    return (f"{others} the car knows may look near enough to this one. If you forget it and the car sees it again, it may take it for "
            "one of those. Then it is no place of its own that you could refuse, and those may have looks without numbers too.")


def _reach_lines(reach: Optional[Mapping[str, Any]]) -> list[str]:
    """What else a refusal would cover."""
    if not reach:
        return ["It goes by likeness, and how many stored looks it would catch could not be counted."]
    r = reach
    lines = [f"It goes by likeness: this refusal would catch {r['looks_caught']} of all {r['looks_total']} stored looks. "
             "Spots that look much the same are refused with it. The car can still drive there.",
             f"Of the {_n(r['places_total'], 'other place', 'other places')} the car knows, {r['places_inside']} would "
             f"be inside the refusal. They hold {_n(r['places_inside_looks'], 'look', 'looks')}. Those stay stored, but "
             "new looks there would be refused too."]
    if r["caught_by_middle"]:
        lines.append(f"{_n(r['caught_by_middle'], 'caught look is', 'caught looks are')} without an embedding of their own, so "
                     "the middle of the place stood in for each.")
    if r["looks_not_compared"]:
        lines.append(f"{_n(r['looks_not_compared'], 'look', 'looks')} could not be compared at all.")
    if r.get("outside_by_middle"):
        lines.append(f"{_n(r['outside_by_middle'], 'look', 'looks')} without numbers of their own were taken as outside, by the middle of "
                     "their place. Some of them may be inside, so the reach may be larger than said here.")
    if r.get("stand_in_places"):
        lines.append(f"The places that keep this refusal closed: {', '.join(r['stand_in_places'])}.")
    unlike = ("How unlike it the caught looks are is not known: none of them kept its embedding."
              if r["unlike_median"] is None else
              f"How unlike it the caught looks are, where 0 is the same: {r['unlike_median']:.2f} in the middle, "
              f"{r['unlike_max']:.2f} at most.")
    measured = "" if r["cut_off_measured"] else " That cut-off is a guess. Nobody has measured it on this car yet."
    return [*lines, f"{unlike} Anything up to {r['cut_off']:.2f} is caught.{measured}"]


def _done_lines(op: str, target: str, reply: Mapping[str, Any]) -> list[str]:
    if op == "unrefuse":
        return [f"Done: refusal {target} is deleted. The car may learn that place again."]
    lines = [f"Done: place {target} is forgotten. Gone with it: {_amounts(reply)}."]
    if op == "refuse":
        lines.append(f"The car now refuses it. To take that back: dig body place unrefuse {reply.get('refusal_id') or '<refusal id>'}.")
    return [*lines, WHAT_STAYS]


def _result(*, status: str, lines: Optional[list[str]] = None, why_code: Optional[str] = None,
            detail: Optional[str] = None, sent: bool = False, request_id: Optional[str] = None,
            args: Optional[Mapping[str, Any]] = None, reply: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    if lines is None:
        guide = GUIDANCE.get(str(why_code))
        lines = [x for x in (detail, guide) if x]
    out: dict[str, Any] = {
        "status": status, "why_code": why_code, "detail": detail, "sent": sent, "request_id": request_id,
        "op": args.get("op") if args else None, "target_id": args.get("target_id") if args else None, "lines": lines}
    for key in ("looks", "routes", "pictures", "bets", "since", "reach", "code", "refusal_id"):
        out[key] = reply.get(key) if reply else None
    code = f" ({why_code})" if why_code else ""
    out["summary"] = f"body place {out['op'] or 'request'}: {status}{code}. " + " ".join(lines)
    return out


# ----------------------------------------------------------------------- verb
async def _wait_reply(bus: Any, pubsub: Any, *, request: BodyPlaceRequestV1, wait_s: float,
                      mono: Callable[[], float]) -> Optional[dict[str, Any]]:
    """The planner's answer to this request, or None when none came in time."""
    deadline = mono() + wait_s
    while True:
        payload = await _next_status(bus, pubsub, deadline=deadline, poll_s=POLL_S, mono=mono)
        if payload is None:
            return None
        if payload.get("request_id") != request.request_id:
            continue
        try:
            reply = BodyPlaceReplyV1.model_validate(payload)
        except ValidationError:
            logger.warning("body_place_reply_unreadable request_id=%s", request.request_id)
            continue
        if reply.op == request.op and reply.target_id == request.target_id:
            return reply.model_dump(mode="json")
        logger.warning("body_place_reply_for_another_ask request_id=%s", request.request_id)


async def place(*, args: Any, origin: Optional[Mapping[str, Any]], bus: Any, source: Any, correlation_id: str,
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
    if bus is None or source is None:
        return _result(status=REFUSED, why_code="bus_unavailable", args=clean,
                       detail="the verb has no bus to send the request on")
    op, target, doing = clean["op"], clean["target_id"], clean["code"] is not None
    wait_s = DO_WAIT_S if doing else PREVIEW_WAIT_S
    request = BodyPlaceRequestV1(request_id=f"{REQUEST_ID_PREFIX}{new_id()}", correlation_id=str(correlation_id), op=op,
                                 target_id=target, code=clean["code"], requested_at=now())
    envelope = BaseEnvelope(kind=request.kind, source=source,
                            correlation_id=_envelope_correlation_id(request.correlation_id),
                            payload=request.model_dump(mode="json"))
    stage, reply, broke = "subscribe", None, None
    try:
        # The subscription opens before the publish, so the answer cannot arrive unheard.
        async with bus.subscribe(REPLY_CHANNEL) as pubsub:
            # Written before the publish: the only trace of an ask nobody answers. No place, no code.
            logger.info("body_place_ask request_id=%s op=%s with_code=%s", request.request_id, op, doing)
            stage = "publish"
            await bus.publish(REQUEST_CHANNEL, envelope)
            stage = "wait"
            reply = await _wait_reply(bus, pubsub, request=request, wait_s=wait_s, mono=mono)
    except Exception as exc:  # noqa: BLE001 - sorted by how far the ask got
        # A bus error after the answer was read (while unsubscribing) does not undo a known answer.
        if reply is None:
            # The bus refuses a payload that fails the channel catalog with ValueError before it writes.
            if stage == "subscribe" or (stage == "publish" and isinstance(exc, ValueError)):
                return _result(status=REFUSED, why_code="bus_unavailable", args=clean,
                               detail=f"the request was not sent: {stage} failed ({type(exc).__name__})")
            broke = f"bus error while sending or waiting ({type(exc).__name__})"
    if reply is None:
        said = broke or f"no answer from the car's planner within {wait_s:g} s"
        common = dict(why_code="bus_error" if broke else "no_answer", detail=said, sent=True,
                      request_id=request.request_id, args=clean)
        if not doing:
            return _result(status=NO_ANSWER, lines=[said, "This was the first step, which changes nothing. Ask again later."],
                           **common)
        return _result(status=OUTCOME_UNKNOWN, lines=[said, f"It may or may not have happened. {HOW_TO_CHECK}"], **common)
    common = dict(sent=True, request_id=request.request_id, args=clean, reply=reply)
    if reply["ok"]:
        if reply["done"]:
            return _result(status=DONE, lines=_done_lines(op, target, reply), **common)
        return _result(status=PREVIEW, lines=_preview_lines(op, target, reply), **common)
    reason = str(reply["reason"]).strip()
    lines = [GUIDANCE.get(reason) or f"The car's planner refused: {reason.replace('_', ' ')}. {HOW_TO_CHECK}"]
    if reason == "looks_without_numbers":
        lines += [_after_forgetting(reply.get("reach")), *_reach_lines(reply.get("reach"))]
    status = OUTCOME_UNKNOWN if reason.startswith("not_finished") else REFUSED
    return _result(status=status, why_code=reason, lines=lines, detail=reason.replace("_", " "), **common)
