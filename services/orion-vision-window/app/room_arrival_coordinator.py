"""In-process debounce for room arrival publishes (orion/vision/room_arrival.py gate)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Sequence, Set

from orion.vision.room_arrival import RoomArrivalVerdict, room_arrival_gate

from .presence import PresenceTracker, transition_id_for
from .room_arrival_events import _confirmed_label, build_room_arrival_event, narrative_for_snapshot


def _parse_streams(raw: str) -> tuple[str, ...]:
    out = tuple(s.strip() for s in str(raw or "").split(",") if s.strip())
    return out or ("cam0",)


@dataclass
class RoomArrivalCoordinator:
    streams: Sequence[str] = ("cam0",)
    min_absent_sec: float = 600.0
    min_seen_sec: float = 60.0
    _prev_state: dict[str, str] = field(default_factory=dict)
    _stretch_from: dict[str, Optional[str]] = field(default_factory=dict)
    _stretch_since: dict[str, float] = field(default_factory=dict)
    _last_absent_ended_at: dict[str, datetime] = field(default_factory=dict)
    _fired_event_ids: Set[str] = field(default_factory=set)

    @classmethod
    def from_settings(cls, settings: Any) -> "RoomArrivalCoordinator":
        return cls(
            streams=_parse_streams(getattr(settings, "VISION_ROOM_ARRIVAL_STREAMS", "cam0")),
            min_absent_sec=float(getattr(settings, "VISION_ROOM_ARRIVAL_MIN_ABSENT_SEC", 600.0)),
            min_seen_sec=float(getattr(settings, "VISION_ROOM_ARRIVAL_MIN_SEEN_SEC", 60.0)),
        )

    def maybe_fire(
        self,
        stream_id: str,
        snapshot: dict[str, Any],
        tracker: PresenceTracker,
        *,
        now: float,
        identity_hint: Optional[dict[str, Any]] = None,
        correlation_id: str,
        preceded_by_street_event_id: Optional[str] = None,
    ) -> tuple[Optional[Any], Optional[str], RoomArrivalVerdict]:
        """Returns (RoomArrivalEventV1 or None, narrative, verdict). Never raises."""
        state = str(snapshot.get("state") or "")
        prev = self._prev_state.get(stream_id)
        if state != prev:
            if prev in ("present", "recent") and state == "absent":
                last = tracker._last_present_ts  # noqa: SLF001 — stretch boundary timing
                if last is not None:
                    self._last_absent_ended_at[stream_id] = datetime.fromtimestamp(last, tz=timezone.utc)
            if state == "present" and prev == "absent":
                self._stretch_from[stream_id] = "absent"
                since = tracker.state_since if tracker.state_since is not None else now
                self._stretch_since[stream_id] = float(since)
            elif state in ("absent", "unknown") or prev in (None, "absent", "unknown"):
                self._stretch_from.pop(stream_id, None)
                self._stretch_since.pop(stream_id, None)
            self._prev_state[stream_id] = state

        if state != "present":
            return None, None, RoomArrivalVerdict(False, f"not_present:{state}")
        from_state = self._stretch_from.get(stream_id)
        since = self._stretch_since.get(stream_id)
        if since is None:
            since = tracker.state_since if tracker.state_since is not None else now
        appeared_at = datetime.fromtimestamp(since, tz=timezone.utc)
        confirmed_at = datetime.fromtimestamp(now, tz=timezone.utc)
        last_absent = self._last_absent_ended_at.get(stream_id)

        verdict = room_arrival_gate(
            stream_id=stream_id,
            from_state=from_state,
            to_state=state,
            appeared_at=appeared_at,
            confirmed_at=confirmed_at,
            last_absent_ended_at=last_absent,
            streams=self.streams,
            min_absent_sec=self.min_absent_sec,
            min_seen_sec=self.min_seen_sec,
            already_fired_event_ids=sorted(self._fired_event_ids),
        )
        if not verdict.fired or not verdict.event_id:
            return None, None, verdict

        transition_id = None
        if from_state == "absent":
            transition_id = transition_id_for(stream_id, appeared_at, "present")
        identity_label = _confirmed_label(snapshot, identity_hint)
        narrative = narrative_for_snapshot(snapshot, identity_hint)

        event = build_room_arrival_event(
            stream_id=stream_id,
            appeared_at=appeared_at,
            confirmed_at=confirmed_at,
            absent_before_sec=float(verdict.absent_before_sec or 0.0),
            event_id=verdict.event_id,
            correlation_id=correlation_id,
            transition_id=transition_id,
            identity_label=identity_label,
            preceded_by_street_event_id=preceded_by_street_event_id,
        )
        self._fired_event_ids.add(verdict.event_id)
        return event, narrative, verdict