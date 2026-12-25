"""Two short lines for Orion's turn: who a camera knew by their face, and which names they were told were wrong.

* Names come from ``vision_visit_belief`` rows with ``shadow = false``: the camera and the clue have passed Juniper's checks
  (``orion/vision/belief_gate.py``). Until then this says no name.
* Corrections come from ``vision_name_correction`` (issue #5788), only for a name that could reach Orion (a visit named by the
  body alone may have passed without a turn, so the line says what the cameras took it for, not what Orion was told). Nothing rewrites what they
  remember: they read the correction and decide.

Read only. A failed read is no line and a word in the diagnostics, never an error in the turn.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Mapping, NamedTuple, Optional, Sequence

from sqlalchemy import text

logger = logging.getLogger(__name__)

NAMES_FOR = timedelta(minutes=60)
CORRECTIONS_FOR = timedelta(hours=24)
MAX_NAMES = 4
MAX_CORRECTIONS = 3
KNEW = "People your cameras knew by their face: "      # how the first line starts
WRONG = "Names your cameras got wrong: "      # how the second line starts
# Every camera of config/vision_frame_router.yaml that sees people (tests/test_face_names.py). A raw word never reaches the turn.
PLACES = {"cam0": "in the office", "carbon": "at the laptop", "walkway": "on the walkway", "doorbell": "at the door"}
HOW = {"face": "from the face", "face_enlarged": "from a small face"}

NAMES_SQL = text(
    "SELECT DISTINCT ON (b.person_label, b.stream_id) b.belief_id, b.visit_id, b.visit_kind, b.person_label, b.stream_id, b.top_clue, b.ended_at "
    "FROM vision_visit_belief b "
    "WHERE NOT b.shadow AND b.answer_kind = 'known' AND b.revoked_at IS NULL AND b.ended_at > CAST(:since AS timestamptz) "
    "AND b.ended_at <= CAST(:now AS timestamptz) "
    # Juniper said this one is wrong. seen_at is the belief's started_at, and a checked belief never changes.
    "AND NOT EXISTS (SELECT 1 FROM vision_name_correction n WHERE n.withdrawn_at IS NULL AND n.stream_id = b.stream_id "
    "AND n.said_label = b.person_label AND n.seen_at = b.started_at) "
    "ORDER BY b.person_label, b.stream_id, b.ended_at DESC")
CORRECTIONS_SQL = text(
    "SELECT said_label, true_label, stream_id, seen_at FROM vision_name_correction "
    "WHERE was_told AND withdrawn_at IS NULL AND corrected_at > CAST(:since AS timestamptz) ORDER BY corrected_at DESC, seen_at DESC")


class FaceNames(NamedTuple):
    lines: tuple = ()
    status: str = "quiet"     # "quiet" | "unread" | "names=1 corrections=2", rows read; context.py adds " cut" when a full brief cut the line
    told: tuple = ()          # the rows whose names are in the line (at most MAX_NAMES), as orion.schemas.situation.FaceNameToldV1 fields


def _place(stream: str) -> str:
    return PLACES.get(stream, "at another camera")


def _clock(at: datetime, now: datetime, tz: Any) -> str:
    at, today = at.astimezone(tz), now.astimezone(tz).date()
    clock = at.strftime("%-I:%M %p").lower()
    return clock if at.date() == today else f"{clock} on {at.strftime('%B %-d')}"


def newest(rows: Sequence[Mapping[str, Any]]) -> list:
    return sorted(rows, key=lambda r: r["ended_at"], reverse=True)[:MAX_NAMES]


def names_line(rows: Sequence[Mapping[str, Any]], now: datetime, tz: Any) -> Optional[str]:
    rows = newest(rows)
    if not rows:
        return None
    return KNEW + "; ".join(
        f"{r['person_label']} {_place(r['stream_id'])}, last seen {_clock(r['ended_at'], now, tz)} ({HOW.get(r['top_clue'], 'from a picture')})"
        for r in rows) + "."


def arrived(line: str, labels: Sequence[str], text_: str) -> int:
    """How many names of ``line`` (names_line's order) are in ``text_`` with their whole entry. A full brief cuts the line at its end."""
    lo, hi = 0, len(line)
    while lo < hi:      # the longest start of the line that is in the text
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if line[:mid] in text_ else (lo, mid - 1)
    at = len(KNEW)
    for n, label in enumerate(labels):
        start = line.find(label, at)
        end = line.find(")", start + len(label)) if start >= 0 else -1      # an entry ends with "(from the face)"
        if end < 0 or end >= lo:
            return n
        at = end + 1
    return len(labels)


def corrections_line(rows: Sequence[Mapping[str, Any]], now: datetime, tz: Any) -> Optional[str]:
    if not rows:
        return None
    said = [f"at {_clock(r['seen_at'], now, tz)} {_place(r['stream_id'])} your cameras took somebody for {r['said_label']}. Juniper says it was "
            + (r["true_label"] if r["true_label"] else "somebody else") for r in rows[:MAX_CORRECTIONS]]
    more = len(rows) - len(said)
    return (WRONG + "; ".join(said) + (f"; and {more} more" if more > 0 else "")
            + ". What you remember from those moments may carry the wrong name.")


def fetch_face_names(engine: Any, *, now: datetime, tz: Any) -> FaceNames:
    if engine is None:
        return FaceNames(status="unread")
    try:
        with engine.connect() as conn:
            names = [dict(r._mapping) for r in conn.execute(NAMES_SQL, {"since": now - NAMES_FOR, "now": now})]
            wrong = [dict(r._mapping) for r in conn.execute(CORRECTIONS_SQL, {"since": now - CORRECTIONS_FOR})]
    except Exception as exc:  # noqa: BLE001 -- fail-open like every reader of the brief
        logger.warning("situation_face_names_read_failed err=%s", exc)
        return FaceNames(status="unread")
    lines = tuple(x for x in (names_line(names, now, tz), corrections_line(wrong, now, tz)) if x)
    told = tuple({"belief_id": r["belief_id"], "visit_id": r["visit_id"], "visit_kind": r["visit_kind"], "person_label": r["person_label"], "stream_id": r["stream_id"],
                  "top_clue": r["top_clue"], "last_seen_at": r["ended_at"]} for r in newest(names))
    return FaceNames(lines, f"names={len(names)} corrections={len(wrong)}" if lines else "quiet", told)
