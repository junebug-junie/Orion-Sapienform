"""Where an explorer goes next: along stored links, with no model and no strength (issue #5157, task C8).

The next step takes the option joined to the start by the most separate stored links, with hubs left out. Ties go to the least
visited. Two routes are separate when they share no link. The design is docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md,
section 4.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

from orion.schemas.exploration import ExplorationOptionV1

HUB_OVER = 30       # a thing joined to more than this many others is a hub: the rule the context design uses for "Juniper"
OPTIONS_KEPT = 20
ROUTES_MAX = 8      # more separate routes than this change no choice


@dataclass(frozen=True)
class StoredLink:
    a: str
    b: str
    evidence: str   # the record that holds the link


@dataclass
class Opened:
    """What reading one record gave. ``status`` is ``unavailable`` when the read failed: never "nothing there"."""

    ref: str
    status: str = "opened"
    reason: Optional[str] = None
    links: list[StoredLink] = field(default_factory=list)
    same_time: list[str] = field(default_factory=list)      # happened at the same time; no stored link
    degree: dict[str, int] = field(default_factory=dict)    # how many things each end is joined to, over the whole store
    facts: dict = field(default_factory=dict)               # what the finding tests read
    more: bool = False
    db_seconds: float = 0.0


class Trail:
    """The links one piece of work has read, and what it has opened."""

    def __init__(self, start: str) -> None:
        self.start = start
        self.opened: dict[str, Opened] = {}
        self.links: set[StoredLink] = set()
        self.degree: dict[str, int] = {}
        self.same_time: list[str] = []

    def add(self, got: Opened) -> None:
        if got.status != "opened":
            return
        self.opened[got.ref] = got
        self.links |= {x for x in got.links if x.a != x.b}
        self.degree.update(got.degree)
        self.same_time += [r for r in got.same_time if r not in self.same_time]

    def is_hub(self, ref: str) -> bool:
        return ref != self.start and self.degree.get(ref, 0) > HUB_OVER

    def _ends(self) -> dict[str, dict[str, int]]:
        """Two things joined directly are one link, however many rows hold it: the same join is read from both its ends."""
        ends: dict[str, dict[str, int]] = defaultdict(dict)
        for x in self.links:
            if not self.is_hub(x.a) and not self.is_hub(x.b):
                ends[x.a][x.b] = ends[x.b][x.a] = 1
        return ends

    def routes(self, ref: str, start: Optional[str] = None) -> int:
        """Separate stored links between the start and ``ref``: the largest number of routes that share no link."""
        start = start or self.start
        if self.is_hub(ref) or self.is_hub(start) or ref == start:
            return 0
        room, found = {a: dict(bs) for a, bs in self._ends().items()}, 0
        while found < ROUTES_MAX:
            back: dict[str, str] = {start: ""}
            queue = deque([start])
            while queue and ref not in back:
                at = queue.popleft()
                for nxt, n in room.get(at, {}).items():
                    if n > 0 and nxt not in back:
                        back[nxt] = at
                        queue.append(nxt)
            if ref not in back:
                break
            at = ref
            while back[at]:
                room[back[at]][at] -= 1
                room[at][back[at]] = room[at].get(back[at], 0) + 1
                at = back[at]
            found += 1
        return found

    def hops(self, ref: str) -> Optional[int]:
        """How many stored links the shortest way from the start has."""
        return len(self.path(self.start, ref)) or None

    def path(self, a: str, b: str) -> list[StoredLink]:
        """The shortest stored path between two things with no hub on it, or []."""
        near: dict[str, dict[str, StoredLink]] = defaultdict(dict)
        for x in sorted(self.links, key=lambda x: x.evidence):
            if all(r in (a, b) or self.degree.get(r, 0) <= HUB_OVER for r in (x.a, x.b)):
                near[x.a].setdefault(x.b, x)
                near[x.b].setdefault(x.a, x)
        back: dict[str, tuple[str, StoredLink]] = {}
        queue, seen = deque([a]), {a}
        while queue:
            at = queue.popleft()
            if at == b:
                break
            for nxt in sorted(near[at]):
                if nxt not in seen:
                    seen.add(nxt)
                    back[nxt] = (at, near[at][nxt])
                    queue.append(nxt)
        out, at = [], b
        while at in back:
            at, link = back[at]
            out.append(link)
        return out[::-1] if at == a else []

    def options(self, ref: str, visits: Mapping[str, int]) -> tuple[list[ExplorationOptionV1], int]:
        """What the record just opened points at, best first, and how many hubs were left out."""
        got = self.opened[ref]
        near = {x.b if x.a == ref else x.a for x in got.links if ref in (x.a, x.b)} - {ref}
        hubs = {r for r in near if self.is_hub(r)}
        out = [ExplorationOptionV1(ref=r, links=self.routes(r), visits=visits.get(r, 0), opened=r in self.opened)
               for r in near - hubs]
        out += [ExplorationOptionV1(ref=r, links=0, visits=visits.get(r, 0), via="time", opened=r in self.opened)
                for r in got.same_time if r not in near and r != ref]
        return sorted(out, key=_best_first)[:OPTIONS_KEPT], len(hubs)

    def next_step(self, visits: Mapping[str, int], *, skip: Iterable[str] = ()) -> Optional[str]:
        """The best option of everything seen so far that this work has not opened."""
        best = self.tied(visits, skip=skip)
        return best[0] if best else None

    def tied(self, visits: Mapping[str, int], *, skip: Iterable[str] = ()) -> list[str]:
        """Every option as good as the best one. More than one: only the alphabet separates them, and the first is what code takes."""
        gone = set(self.opened) | set(skip) | {self.start}
        refs = {r for x in self.links for r in (x.a, x.b)} - gone
        seen = [ExplorationOptionV1(ref=r, links=self.routes(r), visits=visits.get(r, 0)) for r in refs if not self.is_hub(r)]
        seen = [o for o in seen if o.links > 0]
        seen += [ExplorationOptionV1(ref=r, links=0, visits=visits.get(r, 0), via="time")
                 for r in self.same_time if r not in gone and r not in refs]
        if not seen:
            return []
        top = min(_best_first(o)[:2] for o in seen)
        return sorted(o.ref for o in seen if _best_first(o)[:2] == top)


def _best_first(o: ExplorationOptionV1) -> tuple:
    return (-o.links, o.visits, o.ref)


__all__ = ["HUB_OVER", "OPTIONS_KEPT", "Opened", "StoredLink", "Trail"]
