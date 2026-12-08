"""Room arrival -> bus event + vision_events row (issue #4537)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, List, Optional

from orion.schemas.vision import RoomArrivalEventV1, VisionEventBundleItem

ROOM_ARRIVAL_EVENT_TYPE = "room_arrival"


def _confirmed_label(snapshot: dict[str, Any], identity_hint: Optional[dict[str, Any]]) -> Optional[str]:
    if not snapshot.get("identity_confirmed"):
        return None
    if not identity_hint or identity_hint.get("state") != "probable":
        return None
    subject = str(snapshot.get("subject") or "").strip()
    return subject if subject and subject not in ("unknown", "none") else None


def room_arrival_narrative(*, identity_label: Optional[str]) -> str:
    if identity_label:
        return f"{identity_label} came into the room"
    return "someone came into the room"


def build_room_arrival_bundle_item(
    event: RoomArrivalEventV1,
    *,
    narrative: str,
) -> VisionEventBundleItem:
    refs: List[str] = [
        f"stream:{event.stream_id}",
        f"arrival:{event.event_id}",
    ]
    if event.transition_id:
        refs.append(f"transition:{event.transition_id}")
    refs.extend(event.evidence_refs)
    return VisionEventBundleItem(
        event_id=event.event_id,
        event_type=ROOM_ARRIVAL_EVENT_TYPE,
        narrative=narrative,
        entities=[],
        tags=[ROOM_ARRIVAL_EVENT_TYPE, f"stream:{event.stream_id}"],
        confidence=0.85,
        salience=1.0,
        evidence_refs=refs,
        stream_id=event.stream_id,
    )


def build_room_arrival_event(
    *,
    stream_id: str,
    appeared_at: datetime,
    confirmed_at: datetime,
    absent_before_sec: float,
    event_id: str,
    correlation_id: str,
    transition_id: Optional[str],
    identity_label: Optional[str],
    preceded_by_street_event_id: Optional[str],
) -> RoomArrivalEventV1:
    if appeared_at.tzinfo is None:
        appeared_at = appeared_at.replace(tzinfo=timezone.utc)
    if confirmed_at.tzinfo is None:
        confirmed_at = confirmed_at.replace(tzinfo=timezone.utc)
    refs: List[str] = [f"stream:{stream_id}"]
    if transition_id:
        refs.append(f"transition:{transition_id}")
    return RoomArrivalEventV1(
        event_id=event_id,
        stream_id=stream_id,
        appeared_at=appeared_at,
        confirmed_at=confirmed_at,
        absent_before_sec=float(absent_before_sec),
        transition_id=transition_id,
        identity_label=identity_label,
        preceded_by_street_event_id=preceded_by_street_event_id,
        correlation_id=correlation_id,
        evidence_refs=refs,
    )


def narrative_for_snapshot(snapshot: dict[str, Any], identity_hint: Optional[dict[str, Any]]) -> str:
    return room_arrival_narrative(identity_label=_confirmed_label(snapshot, identity_hint))