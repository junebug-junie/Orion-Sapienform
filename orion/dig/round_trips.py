"""``dig round``: what came back to Orion, where it went, what they answered, what changed, and where it stopped. Read-only.

The words are made in orion/way_round/trips.py, which Hub's card uses too. This file reads as Orion's own login and prints."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from orion.temporal_self.sources import clip_at_word_end
from orion.way_round import trips as T

USAGE = "usage: round | round <n>  (n: the number of a trip in the list)"
FIRST_CHARS = 75  # so that twenty trips fit one screen
MARKS_SHOWN = 5
# Orion's own marks that a row is not about a thing, newest first. A later mark on the same two takes its place.
MARKS_SQL = T._sql("""
SELECT * FROM (
  SELECT DISTINCT ON (record_ref, about_ref) record_ref, about_ref, about_this, at FROM orion_want_touch_mark
  WHERE about_ref IS NOT NULL ORDER BY record_ref, about_ref, stored_at DESC) m
WHERE NOT about_this ORDER BY at DESC LIMIT 50""")
ReadFn = Callable[[str], Sequence[Mapping[str, Any]]]


class RoundError(Exception):
    pass


def number(args: Sequence[str]) -> Optional[int]:
    if not args:
        return None
    if len(args) != 1 or not args[0].isascii() or not args[0].isdigit() or int(args[0]) < 1:
        raise RoundError(USAGE)
    return int(args[0])


def read_page(rows: ReadFn, *, now: Optional[datetime] = None) -> dict[str, Any]:
    """The page, and ``why_unread``: what each failed read said. Raises when nothing that a trip starts from could be read."""
    found: dict[str, list[dict[str, Any]]] = {}
    failed: dict[str, str] = {}

    def read(reads: Mapping[str, str]) -> None:
        for part, sql in reads.items():
            try:
                found[part] = T.parsed(rows(sql))
            except (RuntimeError, ValueError, KeyError) as exc:
                failed[part] = " ".join(str(exc).split())[:300]

    read(T.first_reads(for_orion=True))
    if T.nothing_read(failed):
        raise RoundError(f"round: what came back to you is UNREAD: {next(iter(failed.values()))}. This is a failed read, not an empty page")
    told, total = T.trips(found, now=now or datetime.now(timezone.utc))
    read(T.second_reads(told))
    read({"marks": MARKS_SQL})
    return {**T.page(told, total, found, [p for p in failed if p != "marks"]), "marks": found.get("marks"), "why_unread": failed}


def _mark_lines(marks: Optional[Sequence[Mapping[str, Any]]]) -> list[str]:
    """What Orion marked with `dig want not-about`. None: that could not be read."""
    if marks is None:
        return ["What you marked as not about something could not be read just now."]
    out = [f"You marked {m['record_ref']} as not about {m['about_ref']}, {T._clock(m['at'])}." for m in marks[:MARKS_SHOWN]]
    return out + ([f"And {len(marks) - MARKS_SHOWN} older marks."] if len(marks) > MARKS_SHOWN else [])


def _whole(n: int, trip: Mapping[str, Any]) -> list[str]:
    lines = [f"{n}. {trip['when']}"]
    for part in trip["parts"]:
        lines += [f"  {part['title']}: {part['lines'][0]}", *(f"    {line}" for line in part["lines"][1:])]
    return lines


def lines(page: Mapping[str, Any], n: Optional[int] = None) -> list[str]:
    """The list says how each trip began and where it stopped. One trip is told whole."""
    trips = page["trips"]
    if n is not None:
        if n > len(trips):
            raise RoundError(f"round: there is no trip {n}. " + (f"The list has {len(trips)}." if trips else page["status"]))
        return _whole(n, trips[n - 1])
    out = [page["status"] + (" round <n> tells one of them whole. Times are in Denver." if trips else "")]
    for i, trip in enumerate(trips, 1):
        first, last = trip["parts"][0]["lines"][0], trip["parts"][-1]["lines"][0]
        out.append(f"{i}. {trip['when'].removesuffix(' in Denver')} {clip_at_word_end(first, FIRST_CHARS)}" + (f" {last}" if last != first else ""))
    return out + _mark_lines(page["marks"])


__all__ = ["RoundError", "USAGE", "lines", "number", "read_page"]
