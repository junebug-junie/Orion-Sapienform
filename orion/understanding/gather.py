"""What one Understanding run looks at: at most 24 readable events, chosen the way Orion's now chooses. Pure.

Excluded and unreadable events leave before the ranking, so they never take a seat. The ranking is
``orion.temporal_self.now.build_now``: events about a concern Prime holds first (at most 3), then every organ gets a seat
before any gets a second, at most 2 per organ. An event the caller names in ``pinned`` has a seat before all of these. Taking events in proportion to their number would show mostly forecasts
and camera percepts.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Collection, Mapping, Optional, Sequence

from orion.temporal_self.now import OrganRegistry, build_now, keep_latest_review_per_pr
from orion.understanding.evidence import ALLOWED_KINDS, event_payload, evidence_text, label_lost_by_kind
from orion.understanding.verify import EVIDENCE_MAX_AGE

READER_ORGAN = "understanding"
GATHER_MAX_EVENTS = 24


@dataclass(frozen=True)
class GatheredEvent:
    event_id: str
    source_kind: str
    organ: str
    occurred_at: datetime
    text: str  # evidence_text: the only words of the event the model sees
    held_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Gathered:
    events: tuple[GatheredEvent, ...]
    seen_by_kind: dict[str, int] = field(default_factory=dict)  # allowed rows in the window, before the per-kind cut
    read_by_kind: dict[str, int] = field(default_factory=dict)  # after it: what the counts below are parts of
    unreadable_by_kind: dict[str, int] = field(default_factory=dict)
    too_old_by_kind: dict[str, int] = field(default_factory=dict)  # past EVIDENCE_MAX_AGE; not counted as unreadable
    gathered_by_kind: dict[str, int] = field(default_factory=dict)  # what took a seat
    label_lost_by_kind: dict[str, int] = field(default_factory=dict)


def with_reader(registry: OrganRegistry) -> OrganRegistry:
    """build_now wants a registered reader. Until config/integration/organs.yaml names this organ (the workflow's pull
    request), it is added to a copy; it claims no source kind, so it hides none."""
    if READER_ORGAN in registry.organs:
        return registry
    return replace(registry, organs=(*registry.organs, READER_ORGAN))


def gather(
    rows: Sequence[Mapping[str, Any]],
    bodies: Mapping[str, Mapping[str, Any]],
    *,
    since: datetime,
    as_of: datetime,
    run_ref: str,
    registry: OrganRegistry,
    held: Sequence[str] = (),
    arc_subjects: Optional[Mapping[str, str]] = None,
    max_events: int = GATHER_MAX_EVENTS,
    pinned: Collection[str] = (),
    linked: Optional[Mapping[str, Sequence[str]]] = None,
    about_seats: Optional[dict[str, list[str]]] = None,
) -> Gathered:
    """``rows``: every event of the window (sql.WINDOW_EVENTS_SQL). ``held``: orion.prime.thought.held_now_refs(state).
    ``pinned``: event ids that keep a seat whatever else is in the window, the newest NOW_MAX_PINNED of them.
    ``linked`` and ``about_seats``: as in build_now (The way round, part 6b). The model sees the event's own words, as for every other."""
    allowed = [r for r in rows if str(r["source_kind"]) in ALLOWED_KINDS]
    texts: dict[str, str] = {}
    unreadable: Counter[str] = Counter()
    too_old: Counter[str] = Counter()
    candidates: list[dict[str, Any]] = []
    # A name a camera told Orion that Juniper then called wrong: her correction speaks, the wrong name does not.
    # By visit and name too: a correction stored while the telling turn still ran has no told_event_id.
    fixes = [p for r in allowed if str(r["source_kind"]) == "name_correction" and not (p := event_payload(r)).get("withdrawn_at")]
    wrong_ids = {str(p["told_event_id"]) for p in fixes if p.get("told_event_id")}
    wrong_visits = {(p["visit_id"], p.get("said_label")) for p in fixes if p.get("visit_id")}
    for row in allowed:
        event_id, kind = str(row["event_id"]), str(row["source_kind"])
        if as_of - row["occurred_at"] > EVIDENCE_MAX_AGE:
            too_old[kind] += 1  # a citation of it would be refused later, so it takes no seat now
            continue
        evidence = evidence_text(row, bodies.get(event_id))
        if not evidence.readable or event_id in wrong_ids or (
                kind == "name_told" and (event_payload(row).get("visit_id"), event_payload(row).get("said_label")) in wrong_visits):
            unreadable[kind] += 1
            continue
        texts[event_id] = evidence.text
        candidates.append({**row, "payload": event_payload(row)})
    pins = sorted((c for c in candidates if str(c["event_id"]) in pinned), key=lambda c: c["occurred_at"], reverse=True)
    now = build_now(
        candidates=keep_latest_review_per_pr(candidates), reader_organ=READER_ORGAN, since=since, as_of=as_of,
        shown_id=run_ref, registry=with_reader(registry), max_items=max_events, held=held, arc_subjects=arc_subjects,
        pinned=pins, linked=linked, about_seats=about_seats)
    events = tuple(GatheredEvent(i.event_id, i.source_kind, i.organ, i.occurred_at, texts[i.event_id], tuple(i.held_refs or ()))
                   for i in now.items)
    read = Counter(str(r["source_kind"]) for r in allowed)
    seen = Counter(read)
    for row in allowed:
        seen[str(row["source_kind"])] = max(seen[str(row["source_kind"])], int(row.get("kind_total") or 0))
    return Gathered(
        events=events,
        seen_by_kind=dict(seen),
        read_by_kind=dict(read),
        unreadable_by_kind=dict(unreadable),
        too_old_by_kind=dict(too_old),
        gathered_by_kind=dict(Counter(e.source_kind for e in events)),
        label_lost_by_kind=label_lost_by_kind(allowed),
    )
