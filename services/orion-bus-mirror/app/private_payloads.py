"""What the raw log leaves out of a message.

The mirror records every message for a day or more (README, "How long a message really stays"). Orion can forget a place
their car saw, and refuse one for good. So the messages that say what the car saw, or which place it was, are recorded
without that. And Juniper can say "Don't keep what is said" for a drive: every message of such a turn carries a mark
(orion/core/bus/not_kept.py), and of those only the fact is recorded. The row stays: when, which channel, who sent it, and the fields named here.
"""
from __future__ import annotations

from typing import Any

from orion.core.bus.codec import DecodeResult
from orion.core.bus.not_kept import is_marked
from orion.vision.stream_ids import NEVER_BROADCAST_STREAM_IDS

LEFT_OUT = "left_out_by_the_mirror"
NOT_KEPT = "not_kept"
# channel -> the only payload fields that are recorded. A new field is left out until it is named here.
KEPT_FIELDS: dict[str, tuple[str, ...]] = {
    "orion:body_roam:decision": ("kind", "schema_version", "decision_id", "roam_id", "decided_at", "chosen_by", "chosen",
                                 "bias", "pace", "outcome", "timings_ms", "map_state", "place_refused"),
    "orion:body_place:request": ("kind", "schema_version", "request_id", "op", "requested_at"),
    "orion:body_place:reply": ("kind", "schema_version", "request_id", "op", "ok", "done", "reason"),
}


def _from_a_private_view(payload: Any) -> bool:
    inputs = payload.get("inputs") if isinstance(payload, dict) else None
    return isinstance(inputs, dict) and inputs.get("stream_id") in NEVER_BROADCAST_STREAM_IDS


def for_the_log(channel: str | None, decoded: DecodeResult) -> DecodeResult:
    """The message as the raw log may keep it. Nearly every message comes back as it is."""
    if is_marked(decoded.envelope.trace if decoded.ok else decoded.raw.get("trace")):
        return DecodeResult(envelope=decoded.envelope.model_copy(update={"payload": {LEFT_OUT: NOT_KEPT}}), raw={LEFT_OUT: NOT_KEPT},
                            ok=decoded.ok, error=decoded.error)
    kept = KEPT_FIELDS.get(channel or "")
    if not decoded.ok:
        # Unreadable, so nobody can say which fields are in it.
        return decoded if kept is None else DecodeResult(envelope=decoded.envelope, raw={LEFT_OUT: True}, ok=False,
                                                         error="undecodable")
    payload = decoded.envelope.payload
    if kept is None and not _from_a_private_view(payload):
        return decoded
    payload = payload if isinstance(payload, dict) else {}
    short = {k: payload[k] for k in kept or () if k in payload}
    return DecodeResult(envelope=decoded.envelope.model_copy(update={"payload": {**short, LEFT_OUT: True}}), raw={}, ok=True)
