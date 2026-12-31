"""Debounced room-arrival gate (pure).

Spec: docs/superpowers/specs/2026-11-03-room-arrival-attention-event-design.md
Patches 1-2. Fires once per company stretch when the room was seen empty long
enough and the person has stayed in view long enough. Restart / blind gaps
never count as an observed absence.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Sequence

DEFAULT_STREAMS: tuple[str, ...] = ("cam0",)
DEFAULT_MIN_ABSENT_SEC = 600.0
DEFAULT_MIN_SEEN_SEC = 60.0


@dataclass(frozen=True)
class RoomArrivalVerdict:
    fired: bool
    reason: str
    event_id: Optional[str] = None
    absent_before_sec: Optional[float] = None


def room_arrival_event_id(stream_id: str, appeared_at: datetime) -> str:
    """Stable id: retries are no-ops for the same stretch start."""
    if appeared_at.tzinfo is None:
        appeared_at = appeared_at.replace(tzinfo=timezone.utc)
    key = f"{stream_id}|{appeared_at.astimezone(timezone.utc).isoformat()}|room_arrival"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def room_arrival_gate(
    *,
    stream_id: str,
    from_state: Optional[str],
    to_state: str,
    appeared_at: datetime,
    confirmed_at: datetime,
    last_absent_ended_at: Optional[datetime],
    streams: Sequence[str] = DEFAULT_STREAMS,
    min_absent_sec: float = DEFAULT_MIN_ABSENT_SEC,
    min_seen_sec: float = DEFAULT_MIN_SEEN_SEC,
    already_fired_event_ids: Sequence[str] = (),
) -> RoomArrivalVerdict:
    """Decide whether this presence stretch is a room arrival worth publishing.

    Call when the stretch is still ``present`` (or at the first window that
    satisfies the seen-for rule). ``from_state`` must be the observed
    ``absent`` that opened the stretch -- ``None`` / ``unknown`` means the
    absence was not observed (restart or blind camera).
    """
    if stream_id not in set(streams):
        return RoomArrivalVerdict(False, f"stream_not_watched:{stream_id}")
    if to_state != "present":
        return RoomArrivalVerdict(False, f"not_present:{to_state}")
    if from_state != "absent":
        return RoomArrivalVerdict(False, f"absence_not_observed:{from_state!r}")
    if appeared_at.tzinfo is None:
        appeared_at = appeared_at.replace(tzinfo=timezone.utc)
    if confirmed_at.tzinfo is None:
        confirmed_at = confirmed_at.replace(tzinfo=timezone.utc)
    seen_sec = (confirmed_at - appeared_at).total_seconds()
    if seen_sec < float(min_seen_sec):
        return RoomArrivalVerdict(False, f"seen_too_brief:{seen_sec:.1f}<{min_seen_sec}")
    if last_absent_ended_at is None:
        return RoomArrivalVerdict(False, "no_observed_absence_end")
    if last_absent_ended_at.tzinfo is None:
        last_absent_ended_at = last_absent_ended_at.replace(tzinfo=timezone.utc)
    # Absence length: from the previous stretch's last sighting to this stretch's first.
    absent_before = (appeared_at - last_absent_ended_at).total_seconds()
    if absent_before < float(min_absent_sec):
        return RoomArrivalVerdict(False, f"absent_too_brief:{absent_before:.1f}<{min_absent_sec}")
    event_id = room_arrival_event_id(stream_id, appeared_at)
    if event_id in set(already_fired_event_ids):
        return RoomArrivalVerdict(False, "already_fired", event_id=event_id, absent_before_sec=absent_before)
    return RoomArrivalVerdict(True, "ok", event_id=event_id, absent_before_sec=absent_before)


__all__ = [
    "DEFAULT_MIN_ABSENT_SEC",
    "DEFAULT_MIN_SEEN_SEC",
    "DEFAULT_STREAMS",
    "RoomArrivalVerdict",
    "room_arrival_event_id",
    "room_arrival_gate",
]
