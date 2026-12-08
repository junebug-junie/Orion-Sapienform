"""Room arrival as an attention source: hold with orienting fade.

Spec: docs/superpowers/specs/2026-11-03-room-arrival-attention-event-design.md
Patches 1-2. Pure, no I/O. ``orion-substrate-runtime`` feeds it
``RoomArrivalEventV1`` and writes ``node:substrate.room_arrival``.

Producer already debounced; this module dedupes by ``event_id`` and holds the
value with ``event_fade(age, 300)`` (decision 2 option B). Camera-blind ticks
write nothing so attention reads the node absent, never "nobody came".
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from orion.attention.world_first import EVENT_ORIENTING_WINDOW_SEC, event_fade
from orion.schemas.attention_candidate import ROOM_ARRIVAL_NODE_ID

HOLD_WINDOW_SEC = float(EVENT_ORIENTING_WINDOW_SEC)  # 300 s
FADE_GRACE_SEC = 60.0  # full for 60 s, then linear to 0 at HOLD_WINDOW_SEC


@dataclass(frozen=True)
class _Held:
    epoch: float
    event_id: str
    correlation_id: str
    preceded_by_street_event_id: Optional[str] = None


@dataclass
class RoomAttentionState:
    """In-process state for one runtime: held arrivals and counters."""

    held: list[_Held] = field(default_factory=list)
    seen_event_ids: set[str] = field(default_factory=set)
    look_requested_event_ids: set[str] = field(default_factory=set)
    last_frame_at: dict[str, float] = field(default_factory=dict)
    received_total: int = 0
    invalid_total: int = 0
    accepted_total: int = 0
    duplicate_total: int = 0
    attention_wins_total: int = 0
    node_writes_total: int = 0
    ticks_unmeasured_total: int = 0
    last_event_at: float | None = None
    last_written_value: float = 0.0
    last_event: dict[str, Any] | None = None
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    def bump(self, counter: str) -> None:
        with self._lock:
            setattr(self, counter, int(getattr(self, counter)) + 1)

    def mark_look_requested(self, event_id: str) -> bool:
        """True when this is the first look request for ``event_id``."""
        if not event_id:
            return False
        with self._lock:
            if event_id in self.look_requested_event_ids:
                return False
            self.look_requested_event_ids.add(event_id)
            return True

    def frame_seen(self, stream_id: str | None, now_epoch: float) -> None:
        if stream_id:
            with self._lock:
                self.last_frame_at[str(stream_id)] = float(now_epoch)

    def accept(self, event: Any, *, now_epoch: float) -> bool:
        """Record one RoomArrivalEventV1. True when newly held."""
        with self._lock:
            self.received_total += 1
            self.last_event_at = now_epoch
            event_id = str(getattr(event, "event_id", "") or "")
            if not event_id:
                self.invalid_total += 1
                return False
            self.last_event = {
                "event_id": event_id,
                "stream_id": str(getattr(event, "stream_id", "") or ""),
                "correlation_id": str(getattr(event, "correlation_id", "") or ""),
                "at": now_epoch,
            }
            if event_id in self.seen_event_ids:
                self.duplicate_total += 1
                return False
            self.seen_event_ids.add(event_id)
            self.accepted_total += 1
            preceded = getattr(event, "preceded_by_street_event_id", None)
            self.held.append(
                _Held(
                    now_epoch,
                    event_id,
                    str(getattr(event, "correlation_id", "") or ""),
                    str(preceded) if preceded else None,
                )
            )
            # Cap memory: only orienting-window history matters.
            cutoff = now_epoch - HOLD_WINDOW_SEC * 2
            self.held = [h for h in self.held if h.epoch >= cutoff]
            if len(self.seen_event_ids) > 4096:
                # Drop the oldest half of ids that are no longer held.
                live = {h.event_id for h in self.held}
                self.seen_event_ids = live | set(list(self.seen_event_ids)[-2048:])
            return True

    def held_reading(self, now_epoch: float) -> tuple[float, list[_Held]]:
        """Strongest faded salience among arrivals still inside the orienting window."""
        with self._lock:
            live: list[_Held] = []
            best = 0.0
            for h in self.held:
                age = now_epoch - h.epoch
                if age < 0 or age >= HOLD_WINDOW_SEC:
                    continue
                strength = event_fade(age, HOLD_WINDOW_SEC, FADE_GRACE_SEC)
                if strength <= 0.0:
                    continue
                live.append(h)
                if strength > best:
                    best = strength
            return best, live

    def room_visible(self, stream_ids: Sequence[str], now_epoch: float, max_age_sec: float) -> bool:
        with self._lock:
            return any(
                now_epoch - self.last_frame_at[s] <= max_age_sec for s in stream_ids if s in self.last_frame_at
            )

    def status(self, now_epoch: float) -> dict[str, Any]:
        value, live = self.held_reading(now_epoch)
        with self._lock:
            return {
                "node_id": ROOM_ARRIVAL_NODE_ID,
                "received_total": self.received_total,
                "invalid_total": self.invalid_total,
                "accepted_total": self.accepted_total,
                "duplicate_total": self.duplicate_total,
                "attention_wins_total": self.attention_wins_total,
                "node_writes_total": self.node_writes_total,
                "ticks_unmeasured_total": self.ticks_unmeasured_total,
                "held_value": value,
                "held_event_ids": [h.event_id for h in live],
                "look_requested_event_ids": sorted(self.look_requested_event_ids)[-32:],
                "preceded_by_street_event_ids": [
                    h.preceded_by_street_event_id for h in live if h.preceded_by_street_event_id
                ],
                "last_event_age_sec": None if self.last_event_at is None else round(now_epoch - self.last_event_at, 1),
                "last_event": self.last_event,
                "camera_last_frame_age_sec": {
                    s: round(now_epoch - t, 1) for s, t in sorted(self.last_frame_at.items())
                },
            }


__all__ = [
    "FADE_GRACE_SEC",
    "HOLD_WINDOW_SEC",
    "ROOM_ARRIVAL_NODE_ID",
    "RoomAttentionState",
]
