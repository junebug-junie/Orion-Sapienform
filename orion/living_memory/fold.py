"""Marks and holds -> how near a memory is, and the paths between memories used together. Pure: same rows, same answer.

Nothing derived is stored. A mark or a hold is a fact; nearness and paths are worked out from them each time, so they can
never drift from the marks, and "rebuild it" is the only way it is ever built.

**Nearness** is recall's recency term with one change: the clock starts at the last use instead of at the day it happened.
It can only be higher than today's value, never lower, so a memory with no mark ranks exactly as it does now. A held
memory does not fade past the value it had when Orion held it.

**Paths** join two memories one reply used together. Each reply adds less than the one before (1, 1/2, 1/3, ...) and all of
it halves every ``PATH_HALF_LIFE_DAYS``. How many DIFFERENT parts used a path comes before how often one part did.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from typing import Iterable, Optional

RECENCY_HALF_LIFE_DAYS = 30.0  # services/orion-recall/app/lived_memory.py; a test keeps them equal
PATH_HALF_LIFE_DAYS = 30.0     # the same clock until 8 weeks of marks say otherwise


@dataclass(frozen=True)
class Mark:
    memory_ref: str
    output_ref: str
    organ: str
    at: datetime


@dataclass(frozen=True)
class Hold:
    memory_ref: str
    action: str  # hold | release
    at: datetime


@dataclass(frozen=True)
class Touched:
    """What recall needs to know about one memory. No row means: nothing touched it, use today's value."""

    last_used_at: Optional[datetime] = None
    held_at: Optional[datetime] = None
    used_before_hold_at: Optional[datetime] = None  # the last use at the time of the hold: what the hold keeps


@dataclass(frozen=True)
class Path:
    a: str
    b: str
    thickness: float
    uses: int
    parts: int
    first_at: datetime
    last_at: datetime


def decay(since: Optional[datetime], now: datetime, half_life_days: float = RECENCY_HALF_LIFE_DAYS) -> float:
    if since is None:
        return 0.0
    return 0.5 ** (max(0.0, (now - since).total_seconds() / 86400.0) / half_life_days)


def nearness(occurred_at: Optional[datetime], touched: Optional[Touched], now: datetime) -> float:
    today = decay(occurred_at, now)
    if touched is None:
        return today
    used = touched.last_used_at if touched.last_used_at is not None and touched.last_used_at <= now else None
    value = max(today, decay(used, now))
    if touched.held_at is not None and touched.held_at <= now:
        value = max(value, decay(occurred_at, touched.held_at), decay(touched.used_before_hold_at, touched.held_at))
    return value


def touched_by(marks: Iterable[Mark], holds: Iterable[Hold]) -> dict[str, Touched]:
    used: dict[str, list[datetime]] = defaultdict(list)
    for m in marks:
        used[m.memory_ref].append(m.at)
    held: dict[str, Optional[datetime]] = {}
    for h in sorted(holds, key=lambda h: h.at):
        # Holding again what is already held keeps the first hold: the second would freeze it at a lower value.
        held[h.memory_ref] = (held.get(h.memory_ref) or h.at) if h.action == "hold" else None
    out = {}
    for ref in set(used) | {r for r, at in held.items() if at is not None}:
        at = held.get(ref)
        before = [u for u in used.get(ref, ()) if at is not None and u <= at]
        out[ref] = Touched(last_used_at=max(used[ref]) if used.get(ref) else None, held_at=at,
                           used_before_hold_at=max(before, default=None))
    return out


def paths(marks: Iterable[Mark], now: datetime) -> list[Path]:
    """Thickest first; more different parts before thicker."""
    by_output: dict[str, list[Mark]] = defaultdict(list)
    for m in marks:
        if m.at <= now:
            by_output[m.output_ref].append(m)
    uses: dict[tuple[str, str], list[tuple[datetime, str]]] = defaultdict(list)
    for together in by_output.values():
        for a, b in combinations(sorted({m.memory_ref for m in together}), 2):
            uses[(a, b)].append((together[0].at, together[0].organ))
    out = []
    for (a, b), seen in uses.items():
        seen.sort()
        thick = sum(decay(at, now, PATH_HALF_LIFE_DAYS) / n for n, (at, _) in enumerate(seen, 1))
        out.append(Path(a, b, thick, len(seen), len({organ for _, organ in seen}), seen[0][0], seen[-1][0]))
    return sorted(out, key=lambda p: (-p.parts, -p.thickness, p.a, p.b))
