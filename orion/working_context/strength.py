"""The working context's formula (design 2026-12-15-prime-presence-mesh, "The working context"). Pure: no I/O.

From ACT-R's declarative memory (Anderson 1983; Anderson and Lebiere 1998). Two parts add up.

* **Own strength**: ``ln(sum of t^-0.5)`` over every use. ``t`` is the seconds since the use divided by the period of
  the source that made it, never below 0.01. Being stored is the first use. A source that used a thing twice through one
  record used it once. With no new use it only falls.
* **Context strength**: what Orion holds shares ONE fixed amount of attention (W = 1) and sends it along stored links. At
  each thing the share splits over its links, so a thing with many links passes little on (the fan effect, Anderson 1974).
  A share p of a holder's attention adds ``W/holders * max(0, S + ln p)``. For one step p is 1/fan, which is ACT-R's
  ``S - ln(fan)``; more steps multiply. No stored path: exactly 0.

Everything here is computed as of one moment from records stored by then, so any past moment can be rebuilt.
The constants are starting values, fixed before the newer reads are graded (issue #5155, A9). Nothing is steered by this."""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from statistics import median
from typing import Iterable, Mapping, Optional, Sequence

from orion.refs import ref_kind
from orion.schemas.working_context import ContextThingV1, FedByV1, HolderV1

T_FLOOR = 0.01            # of one period
DECAY = 0.5
ATTENTION = 1.0           # W, shared by everything held
MIN_SHARE = 1 / 1000      # a share smaller than this carries nothing: S = ln(1000)
REACH = -math.log(MIN_SHARE)
MAX_STEPS = 4             # chat turn -> memory -> named thing -> memory -> chat turn
TOP_THINGS = 50
PER_KIND_HELD = 5
MAX_CONCERNS = 3
MIN_GAP_ROWS = 20         # a source with fewer rows in 28 days has no average gap of its own

PERIOD_MEASURED, PERIOD_GAP, PERIOD_MEDIAN = "measured", "average_gap", "median_of_clocks"


@dataclass(frozen=True)
class Link:
    """One stored link, as the context reads it."""

    from_ref: str
    to_ref: str
    weight: float
    at: datetime


@dataclass(frozen=True)
class Periods:
    """Each source's own pace: its measured clock, else its average gap, else the middle of the measured clocks."""

    measured: Mapping[str, float] = field(default_factory=dict)  # source kind -> seconds
    gaps: Mapping[str, float] = field(default_factory=dict)      # source kind -> seconds, only with enough rows
    middle: Optional[float] = None                               # median of every measured clock

    def of(self, kind: str) -> tuple[Optional[float], str]:
        for book, basis in ((self.measured, PERIOD_MEASURED), (self.gaps, PERIOD_GAP)):
            if (book.get(kind) or 0) > 0:
                return float(book[kind]), basis
        return self.middle, PERIOD_MEDIAN


def make_periods(measured: Mapping[str, float], every_clock: Iterable[float],
                 spans: Mapping[str, tuple[int, float]]) -> Periods:
    """``spans``: source kind -> (rows, seconds from first to last) over the 28 days before."""
    clocks = [float(c) for c in every_clock if c and c > 0]
    return Periods(measured={k: float(v) for k, v in measured.items() if v and v > 0},
                   gaps={k: sec / (n - 1) for k, (n, sec) in spans.items() if n >= MIN_GAP_ROWS and sec > 0},
                   middle=median(clocks) if clocks else None)


def own_strength(uses: Iterable[tuple[datetime, str]], at: datetime,
                 periods: Periods) -> tuple[Optional[float], list[str]]:
    """``uses``: (when, the source kind that made it), only ones stored by ``at``. None: no use, or no clock at all."""
    total, bases = 0.0, set()
    for when, kind in uses:
        period, basis = periods.of(kind)
        if not period:
            continue
        total += max(T_FLOOR, (at - when).total_seconds() / period) ** -DECAY
        bases.add(basis)
    return (math.log(total), sorted(bases)) if total else (None, [])


class Graph:
    """The stored links as of one moment. Two records joining the same pair are one link, at the stronger weight."""

    def __init__(self, links: Iterable[Link]) -> None:
        self.near: dict[str, dict[str, float]] = defaultdict(dict)
        self.uses: dict[str, dict[str, datetime]] = defaultdict(dict)  # thing -> {the record that used it: when}
        self.made: dict[str, datetime] = {}  # a linking record -> its own time, for records the diary does not hold
        self.links = 0
        for ln in links:
            if ln.from_ref == ln.to_ref:
                continue
            self.links += 1
            self.made[ln.from_ref] = min(ln.at, self.made.get(ln.from_ref, ln.at))
            for a, b in ((ln.from_ref, ln.to_ref), (ln.to_ref, ln.from_ref)):
                self.near[a][b] = max(self.near[a].get(b, 0.0), ln.weight)
            seen = self.uses[ln.to_ref].get(ln.from_ref)
            self.uses[ln.to_ref][ln.from_ref] = ln.at if seen is None else min(seen, ln.at)

    def reach(self, holder: str) -> dict[str, tuple[float, str]]:
        """thing -> (the share of this holder's attention its best path delivers, the thing just before it)."""
        best: dict[str, tuple[float, str]] = {holder: (1.0, "")}
        queue = [(-1.0, 0, holder)]
        while queue:
            neg, steps, here = heapq.heappop(queue)
            share, came = best[here]
            if -neg < share or steps >= MAX_STEPS:
                continue
            onward = {n: w for n, w in self.near.get(here, {}).items() if n != came}
            out = sum(onward.values())
            for there, w in onward.items():
                p = share * w / out
                if p > MIN_SHARE and p > best.get(there, (0.0, ""))[0]:
                    best[there] = (p, here)
                    heapq.heappush(queue, (-p, steps + 1, there))
        return best


def context_strengths(graph: Graph, held: Sequence[HolderV1]) -> dict[str, tuple[float, list[FedByV1]]]:
    """thing -> (context strength, what fed it, strongest first). A thing no path reaches is not in it: its value is 0."""
    out: dict[str, tuple[float, list[FedByV1]]] = {}
    if not held:
        return out
    each = ATTENTION / len(held)
    for h in held:
        for ref, (share, via) in graph.reach(h.ref).items():
            value, fed = out.get(ref, (0.0, []))
            out[ref] = (value + each * (REACH + math.log(share)), [*fed, FedByV1(holder=h.ref, via=via, share=share)])
    return {ref: (v, sorted(fed, key=lambda f: -f.share)) for ref, (v, fed) in out.items()}


def uses_of(ref: str, graph: Graph, stored: Mapping[str, datetime]) -> list[tuple[datetime, str]]:
    uses = [(when, ref_kind(by)) for by, when in graph.uses.get(ref, {}).items()]
    made = stored.get(ref) or graph.made.get(ref)  # being stored is the first use; a want has no diary row
    if made is not None:
        uses.append((made, ref_kind(ref)))
    return uses


def rank_things(refs: Iterable[str], graph: Graph, held: Sequence[HolderV1], stored: Mapping[str, datetime],
                at: datetime, periods: Periods) -> list[ContextThingV1]:
    """Every ref with at least one stored use, strongest first. ``stored``: when each experience was stored."""
    warm = context_strengths(graph, held)
    out = []
    for ref in dict.fromkeys(refs):
        own, bases = own_strength(uses_of(ref, graph, stored), at, periods)
        if own is None:
            continue
        context, fed = warm.get(ref, (0.0, []))
        out.append(ContextThingV1(ref=ref, own=own, context=context, total=own + context, periods=bases,
                                  fed_by=fed[:3]))
    return sorted(out, key=lambda t: (-t.total, t.ref))


__all__ = ["ATTENTION", "Graph", "Link", "MAX_CONCERNS", "MAX_STEPS", "MIN_SHARE", "PERIOD_GAP", "PERIOD_MEASURED",
           "PERIOD_MEDIAN", "PER_KIND_HELD", "Periods", "REACH", "TOP_THINGS", "T_FLOOR", "context_strengths",
           "make_periods", "own_strength", "rank_things", "uses_of"]
