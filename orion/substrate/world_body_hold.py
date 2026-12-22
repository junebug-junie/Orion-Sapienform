"""Car-session hold beside the turn-toward winner.

Spec: docs/superpowers/specs/2026-12-11-body-car-phase7-attention-spike.md.

The contest has one slot. A live session at the car is not a rival for that
slot. While the Pi says the session is live, the broadcast carries world:body
on three optional fields. Chat still wins the slot. A move stamps the hold.
Attention never starts or stops a motor. The go-closer loop stays out: the
car cannot measure a place.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from orion.embodiment.physical_body_freshness import classify
from orion.schemas.attention_candidate import WORLD_BODY_SOURCE_ID
from orion.schemas.physical_body import PhysicalBodyStateV1
from orion.substrate.attention.scoring import open_loop_id

PHYSICAL_BODY_STATE_CHANNEL = "orion:physical_body:state"

# How long a missed or stale reading may keep a hold that was already set.
# This is not the stamp window. The stamp window is ATTENTION_WORLD_BODY_STAMP_MAX_AGE_SEC.
HOLD_BLIP_MAX_AGE_S = 60.0

HOLD_JSON_KEYS = ("held_open_loop_id", "held_node_ids", "held_since")


@dataclass(frozen=True)
class WorldBodyHold:
    held_open_loop_id: str | None = None
    held_node_ids: tuple[str, ...] = ()
    held_since: datetime | None = None

    @property
    def is_set(self) -> bool:
        return bool(self.held_open_loop_id)


def _utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _empty() -> WorldBodyHold:
    return WorldBodyHold()


def _keep_through_blip(previous: WorldBodyHold, *, now: datetime) -> WorldBodyHold:
    """Keep a hold only while its held_since is not older than 60 seconds."""
    if not previous.held_open_loop_id or previous.held_since is None:
        return _empty()
    age = (_utc(now) - _utc(previous.held_since)).total_seconds()
    if age <= HOLD_BLIP_MAX_AGE_S:
        return previous
    return _empty()


def resolve_world_body_hold(
    *,
    previous: WorldBodyHold,
    state: PhysicalBodyStateV1 | None,
    now: datetime,
    last_received_at: datetime | None,
) -> WorldBodyHold:
    """The hold for this tick. Does not touch the contest or the motor gate.

    A fresh state (the shared 12 second rule) with status live sets the hold.
    A fresh state that is not live clears it. A missing or stale state keeps
    the previous hold only while held_since is inside 60 seconds.
    """
    if state is None:
        return _keep_through_blip(previous, now=now)
    freshness, _age = classify(state, now=now, last_received_at=last_received_at)
    if freshness != "live":
        return _keep_through_blip(previous, now=now)
    session = state.orion_session
    if session is None or session.status != "live":
        return _empty()
    return WorldBodyHold(
        held_open_loop_id=open_loop_id(f"world:body {session.lease_id}"),
        held_node_ids=(WORLD_BODY_SOURCE_ID, session.lease_id),
        held_since=state.observed_at,
    )


def apply_world_body_hold(projection: Any, hold: WorldBodyHold) -> None:
    """Write the hold onto the projection. Does not edit the frame or the winner."""
    projection.held_open_loop_id = hold.held_open_loop_id
    projection.held_node_ids = list(hold.held_node_ids)
    projection.held_since = hold.held_since


def broadcast_row(projection: Any, *, include_hold: bool) -> dict[str, Any]:
    """JSON for the broadcast row.

    Flag off omits the three keys. A present null still fails an old
    extra=forbid reader, so the keys must be absent, not null.
    """
    data = projection.model_dump(mode="json")
    if not include_hold:
        for key in HOLD_JSON_KEYS:
            data.pop(key, None)
        return data
    # The model dump leaves the keys off when this object never carried a hold.
    # The flag-on row must still write them, including null, from the fields
    # the worker just set. model_copy marks those fields as set.
    forced = projection.model_copy(
        update={
            "held_open_loop_id": projection.held_open_loop_id,
            "held_node_ids": list(projection.held_node_ids or []),
            "held_since": projection.held_since,
        }
    )
    full = forced.model_dump(mode="json")
    for key in HOLD_JSON_KEYS:
        data[key] = full[key]
    return data


def hold_loop_id_from_row(
    row: Mapping[str, Any] | None,
    *,
    opened_at: datetime,
    max_age_sec: float,
    lease_id: str | None = None,
) -> str | None:
    """The held loop id to stamp, or None.

    Uses the newest row only. Age is generated_at against the act open.
    Does not read held_since, dwell_ticks, or selected_open_loop_id.
    When lease_id is set, the row's second held node must be that same lease.
    A move in a new session must not stamp the previous session's loop.
    """
    if row is None:
        return None
    generated = row.get("generated_at")
    if not isinstance(generated, datetime):
        return None
    age = (_utc(opened_at) - _utc(generated)).total_seconds()
    if age < 0 or age > max_age_sec:
        return None
    loop_id = row.get("held_open_loop_id")
    if not loop_id:
        return None
    nodes = row.get("held_node_ids")
    if isinstance(nodes, str):
        try:
            nodes = json.loads(nodes)
        except json.JSONDecodeError:
            return None
    nodes = list(nodes or [])
    if not nodes or str(nodes[0]) != WORLD_BODY_SOURCE_ID:
        return None
    if lease_id is not None and (len(nodes) < 2 or str(nodes[1]) != str(lease_id)):
        return None
    return str(loop_id)
