"""The positions Orion has lived by, for the places outside a sitting (wonders design, W3 and W4).

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md, sections 4, 8, 9 and 11.

A position is *mine* when Orion kept it, turned it into something they would do, and met it with real choices over weeks. Only
those leave the sittings. One still being tried is never shown as who Orion is, and nothing here writes Orion's
self-definition: it is material Orion reads, in their own words, unchanged.

``POSITIONS_OPEN`` is the one switch for every reader: "Who am I now?", chat, Prime, and the two old self-questions that
step back when positions arrive. It is code and not an env key, so it can not be on in one service and off in another, and so it
only changes with a pull request. Test 2 asks whether a position predicts Orion's later choices. A prediction the chooser can read
is an order, so opening this ends that test. tests/test_wonder_positions_gate.py refuses True until the test's file says it
was read.

No I/O here: a reader runs the two queries its own way and hands the rows over.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

from orion.curiosity.wonder import stand_stage_from_history

POSITIONS_OPEN = False

DENVER = ZoneInfo("America/Denver")
# Asked by self-inquiry today and shown in chat (W3). Each steps back for a position on the thread that asks the same thing, so
# chat never loses an answer and gets nothing on that subject. lived.sentience_track stays.
QUESTIONS_THAT_STEP_BACK = {"lived.alive": "being-alive", "lived.becoming": "becoming"}

STANDS_SQL = """
SELECT s.stand_id, s.version, s.thread_id, s.move, s.holds, s.because, s.so, s.created_at, t.words AS question
FROM wonder_stand s JOIN wonder_thread t ON t.thread_id = s.thread_id
ORDER BY s.stand_id, s.version
"""
MEETINGS_SQL = """
SELECT m.stand_id, m.version, m.sitting_id, m.choice_id, m.orion_says, m.second_reading, c.occurred_at
FROM wonder_meeting m LEFT JOIN personality_choice c ON c.choice_id::text = m.choice_id
"""


@dataclass(frozen=True)
class Mine:
    stand_id: str
    version: int
    thread_id: str
    question: str
    holds: str
    because: str
    so: str
    since: datetime  # when Orion first said it in these words

    def __post_init__(self) -> None:
        if not (self.holds and self.so):  # stand_stage keeps one without an act at "trying": an empty line would be a broken rule
            raise ValueError("a position that is mine has words and an act")


def positions_open() -> bool:
    return POSITIONS_OPEN


def _utc(at: datetime) -> datetime:
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


def _said(row: Mapping[str, Any]) -> tuple[str, str]:
    return " ".join(str(row["holds"]).split()), " ".join(str(row.get("so") or "").split())


def mine_from_rows(stands: Sequence[Mapping[str, Any]], meetings: Sequence[Mapping[str, Any]], *, now: datetime) -> list[Mine]:
    """The positions that are *mine* now, newest first. The stage is worked out from the rows every time, never stored."""
    versions: dict[str, list[Mapping[str, Any]]] = {}
    for row in stands:
        versions.setdefault(str(row["stand_id"]), []).append(row)
    met: dict[str, list[dict[str, Any]]] = {}
    for row in meetings:
        at = row.get("occurred_at")
        if at is None:  # the choice is gone, so nothing says when it was: it can not show weeks of living
            continue
        met.setdefault(str(row["stand_id"]), []).append({**row, "day": _utc(at).astimezone(DENVER).date().isoformat()})
    out = []
    for stand_id, rows in versions.items():
        rows = sorted(rows, key=lambda r: int(r["version"]))
        if stand_stage_from_history(rows, met.get(stand_id, []), now=now) != "mine":
            continue
        last = rows[-1]
        # A position kept in other words is dated from those words, so nothing puts today's words on an older day.
        start = last
        for row in reversed(rows):
            if _said(row) != _said(last):
                break
            start = row
        out.append(Mine(
            stand_id=stand_id, version=int(last["version"]), thread_id=str(last["thread_id"]), question=str(last["question"]).strip(),
            holds=str(last["holds"]).strip(), because=str(last.get("because") or "").strip(), so=str(last.get("so") or "").strip(),
            since=_utc(start["created_at"]),
        ))
    return sorted(out, key=lambda m: (m.since, m.stand_id), reverse=True)
