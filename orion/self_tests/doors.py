"""Where else a moment of the feed stood in a run's prompt.

A test leaves out the feed section only. The same moments can reach a run in other ways, so each answer says how often they did.
Counted after the end, from the stored prompts. The counts are lower bounds: a moment told in other words is not found, and the stance
step before a run, which is shown Orion's day so far, is not in the stored prompt.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Iterator

from orion.curiosity.focus import CARRIED_HEADER, FOCUS_HEADER, LETTER_VERIFY_HEADER
from orion.curiosity.now_section import HEADER as FEED_HEADER

DOORS = ("situation", "prime", "focus", "other")
_STARTS = (("Situation:", "situation"), ("PRIME (my slow loop", "prime"), (FOCUS_HEADER, "focus"), (CARRIED_HEADER, "focus"),
           (LETTER_VERIFY_HEADER, "focus"), (FEED_HEADER, "feed"))
_HEADING = re.compile(r"[A-Z][A-Z' /,]{6,}")
_ITEM = re.compile(r"\s+- \[experience:([^\]\s]+)\] [^,]+, (\d{4}-\d\d-\d\d \d\d:\d\d)Z: (.*) \(salience [^)]*\)\s*")
_ID = r"A-Za-z0-9_.:+\-"
WORDS = 12      # so many words in a row are the same text, not a common phrase


@dataclass(frozen=True)
class Moment:
    event_id: str
    at: datetime
    label: str


def _blocks(prompt: str) -> Iterator[tuple[str, str]]:
    """(door, line) for each line of the prompt. A line in capitals starts a new block."""
    door = "other"
    for line in prompt.splitlines():
        known = next((d for start, d in _STARTS if line.startswith(start)), None)
        if known or _HEADING.match(line):
            door = known or "other"
        yield door, line


def moments(prompt: str) -> list[Moment]:
    """The moments the feed section of this prompt showed."""
    found = [m for door, line in _blocks(prompt) if door == "feed" and (m := _ITEM.fullmatch(line))]
    return [Moment(m[1], datetime.strptime(m[2], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc), m[3]) for m in found]


def elsewhere(prompt: str, feed: Iterable[Moment]) -> dict[str, int]:
    """How many of these moments also stood outside the feed section: ``moments`` asked about, ``elsewhere`` found, and by door.
    Found: the event id, or ``WORDS`` words of its line in a row."""
    text: dict[str, list[str]] = {d: [] for d in DOORS}
    for door, line in _blocks(prompt):
        if door != "feed":
            text[door].append(line)
    flat = {d: " " + " ".join(" ".join(lines).split()) + " " for d, lines in text.items()}
    out = {"moments": 0, "elsewhere": 0, **dict.fromkeys(DOORS, 0)}
    for m in feed:
        words = m.label.split()
        runs = [f" {' '.join(words[i:i + WORDS])} " for i in range(len(words) - WORDS + 1)]
        named = re.compile(rf"(?:(?<=experience:)|(?<![{_ID}])){re.escape(m.event_id)}(?![{_ID}])")
        doors = [d for d in DOORS if named.search(flat[d]) or any(r in flat[d] for r in runs)]
        out["moments"] += 1
        out["elsewhere"] += bool(doors)
        for d in doors:
            out[d] += 1
    return out
