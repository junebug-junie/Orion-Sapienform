"""What counts as a finding: six kinds, each with its own test (issue #5157, task C10).

They are never turned into one unit, and a finding is compared only with earlier findings of its own kind. Evidence is only ever
a record that was opened: by the work that made the finding or, for ``bridge`` and ``convergence``, by the work behind an earlier
finding. ``check_evidence`` refuses anything else. Design: docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md, section 5.
"""

from __future__ import annotations

import hashlib
import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.exploration.trail import HUB_OVER, Opened, Trail
from orion.refs import ref_kind
from orion.schemas.exploration import ExplorationFindingV1

# What a record can be about. Everything else is a record of something that happened.
SUBJECT_KINDS = frozenset({"referent", "want", "project", "prior", "reading_concept", "organ"})
JOINS_EARLIER = frozenset({"bridge", "convergence"})

CONVERGE_WINDOW = timedelta(hours=72)       # the life of an agenda item
CONVERGE_HISTORY = timedelta(days=28)
CONVERGE_SHUFFLES = 400
CONVERGE_P = 0.05
OWN_GAPS_MIN = 5
KIND_GAPS_MIN = 20


class EvidenceNotOpened(ValueError):
    """A finding named a record that the work behind it never opened."""


@dataclass
class Draft:
    kind: str
    things: list[str]
    evidence: list[str]
    measure: float
    detail: dict[str, Any] = field(default_factory=dict)
    upstream: str = ""


def check_evidence(draft: Draft, opened: Iterable[str], earlier_opened: Iterable[str] = ()) -> None:
    allowed = set(opened) | (set(earlier_opened) if draft.kind in JOINS_EARLIER else set())
    missing = [r for r in draft.evidence if r not in allowed]
    if missing or not draft.evidence:
        raise EvidenceNotOpened(f"{draft.kind}: {', '.join(missing) or 'no evidence'}")


def is_subject(ref: str) -> bool:
    return ref_kind(ref) in SUBJECT_KINDS


# --- the kinds one piece of work can find by itself ---------------------------------------------------------------------


def _one_place(a: str, middle: str, b: str) -> bool:
    """Both records are parts of the one thing between them: two memories of one talk, two steps of one project, two sightings in
    one visit. A sighting and a memory that names its visit are not: that joins seeing to something else."""
    kind = ref_kind(middle)
    parts = {"project": {"project_step"}, "want": {"orion_want"}, "office_session": {"vision_percept", "presence_transition"}}
    return kind == "chat_turn" or (kind in parts and {ref_kind(a), ref_kind(b)} <= parts[kind])


def connection(trail: Trail) -> Optional[Draft]:
    """Two opened records joined by a stored path through something else, with no hub on it and no direct link. Two parts of
    one thing (a talk, a project, a want, an organ's list) are no finding. At most one: the pair with the most separate links, then
    the pair furthest apart in time. The measure is that number of links."""
    records = sorted(r for r in trail.opened if not is_subject(r))
    best: Optional[tuple[tuple, Draft]] = None
    for i, a in enumerate(records):
        for b in records[i + 1:]:
            path = trail.path(a, b)
            nodes = [a]
            for x in path:
                nodes.append(x.b if x.a == nodes[-1] else x.a)
            # Every link is held by one of its two ends, and that end was opened.
            if len(path) < 2 or not all(x.a in trail.opened or x.b in trail.opened for x in path):
                continue
            if any(ref_kind(n) == "organ" for n in nodes) or (len(path) == 2 and _one_place(a, nodes[1], b)):
                continue
            apart = _days_apart(trail.opened[a], trail.opened[b])
            routes = trail.routes(b, a)
            found = Draft("connection", nodes, [r for r in nodes if r in trail.opened], float(routes),
                          {"path": nodes, "separate_links": routes, "days_apart": apart})
            rank = (-routes, -(apart or 0.0), nodes)
            if routes and (best is None or rank < best[0]):
                best = (rank, found)
    return best[1] if best else None


def contradiction(trail: Trail) -> Optional[Draft]:
    """A later record that says an earlier one was wrong or is replaced, with both opened. The measure is how many days the
    earlier one stood."""
    for later in sorted(trail.opened):
        for earlier in trail.opened[later].facts.get("corrects", ()):
            if earlier in trail.opened:
                days = _days_apart(trail.opened[later], trail.opened[earlier])
                return Draft("contradiction", [later, earlier], [later, earlier], float(days or 0.0),
                             {"later": later, "earlier": earlier, "stood_days": days,
                              "why": trail.opened[later].facts.get("corrects_why")})
    return None


def usual_gap(own: Sequence[float], kind: Sequence[float]) -> Optional[tuple[float, str]]:
    """The longest silence that is still usual, in seconds, and where it comes from. The item's own longest gap when it has
    enough; else the 95th percentile of its kind. Too little of both: no answer, and no finding."""
    if len(own) >= OWN_GAPS_MIN:
        return max(own), "own"
    if len(kind) >= KIND_GAPS_MIN:
        return statistics.quantiles(kind, n=20, method="inclusive")[-1], "kind"
    return None


def gap(trail: Trail, now: datetime) -> Optional[Draft]:
    """An open item silent for longer than is usual for it. The measure is the silence over that usual limit."""
    best: Optional[Draft] = None
    for ref, got in sorted(trail.opened.items()):
        item = got.facts.get("open_item")
        usual = usual_gap(item["own_gaps"], item["kind_gaps"]) if item else None
        if not usual or usual[0] <= 0:
            continue
        silent = (now - item["last_touch"]).total_seconds()
        ratio = silent / usual[0]
        if ratio > 1 and (best is None or ratio > best.measure):
            best = Draft("gap", [ref], [ref], round(ratio, 3),
                         {"silent_days": round(silent / 86400, 2), "usual_days": round(usual[0] / 86400, 2),
                          "usual_from": usual[1]})
    return best


def deviation(look: Mapping[str, Any], *, shadow: bool) -> Optional[Draft]:
    """A sentinel's changed look (a ``scout_look`` row), in nats against the forecast it stored first. While the sentinels are in
    shadow there is none."""
    if shadow or look["status"] != "changed" or look["surprise_nats"] is None:
        return None
    return Draft("deviation", [look["region_id"]], [f"scout_look:{look['look_id']}"], look["surprise_nats"],
                 {k: look[k] for k in ("surprise_nats", "independent", "region_id")}, look["upstream"])


# --- the two checks that join earlier findings ----------------------------------------------------------------------------


def bridges(things: Iterable[str], mine: Mapping[str, Iterable[str]], earlier: Mapping[str, Iterable[str]],
            degree: Mapping[str, int]) -> list[Draft]:
    """A is joined to B, B to C, and nothing joins A to C (Swanson 1986). A and B are named together in a record this work
    opened, B and C in one an earlier finding's work opened. ``mine``/``earlier``: record -> what it is about. Best first,
    at most 10. Only these records were checked for a direct join of A and C: the caller asks the whole store. The measure is the sum over the middles of 1/ln(links of the middle), so a thin bridge counts for more
    than one through something joined to everything (Adamic and Adar 2003). A hub is never a middle."""
    both = {r: {s for s in refs if is_subject(s)} for r, refs in [*earlier.items(), *mine.items()]}
    known = {frozenset((a, b)) for subs in both.values() for a in subs for b in subs if a != b}
    middles: dict[tuple[str, str], dict[str, tuple[str, str]]] = defaultdict(dict)
    for a in {t for t in things if is_subject(t)}:
        for r1 in sorted(mine):
            if a not in both[r1]:
                continue
            for b in both[r1] - {a}:
                if degree.get(b, 0) > HUB_OVER:
                    continue
                for r2 in sorted(earlier):
                    if r2 != r1 and b in both[r2]:
                        for c in both[r2] - {a, b}:
                            if frozenset((a, c)) not in known:
                                middles[(a, c)].setdefault(b, (r1, r2))
    scored = sorted(((sum(1 / math.log(max(2, degree.get(b, 2))) for b in by), a, c, by) for (a, c), by in middles.items()),
                    key=lambda x: (-x[0], x[1], x[2]))
    return [Draft("bridge", [a, *sorted(by), c], sorted({r for pair in by.values() for r in pair}), round(score, 4),
                  {"ends": [a, c], "through": sorted(by), "links_of_each": {b: degree.get(b, 0) for b in by}})
            for score, a, c, by in scored[:10]]


@dataclass(frozen=True)
class Touch:
    """An organ's record about a thing. Two touches with the same ``source`` were fed by one record and count once."""

    record: str
    organ: str
    at: datetime
    source: str


def one_source(records: Iterable[str], fed_by: Iterable[tuple[str, str]]) -> dict[str, str]:
    """record -> the name of its source. Records fed by the same record, directly or through one another, get one name.
    ``fed_by``: (a record, the record it was made from)."""
    root: dict[str, str] = {}

    def top(x: str) -> str:
        while root.setdefault(x, x) != x:
            x = root[x]
        return x
    for made, source in fed_by:
        a, b = sorted((top(made), top(source)))
        root[b] = a
    return {r: top(r) for r in records}


def source_keys(evidence: Iterable[str], fed_by: Iterable[tuple[str, str]], upstream: str, *, cap: int) -> list[str]:
    """Every record behind a finding's evidence, by what ``one_source`` says fed what, and its ``upstream``. Two findings that share one
    of these rest on one source. All of them, and not only the one name ``one_source`` gives: that name depends on which records were
    read, so it can not be compared between two findings. Over ``cap``, the evidence and the names go first."""
    evidence, fed_by = list(dict.fromkeys(evidence)), list(fed_by)
    names = one_source({*evidence, *(r for pair in fed_by for r in pair)}, fed_by)
    mine = {names[r] for r in evidence}
    rest = sorted(r for r, name in names.items() if name in mine)
    return list(dict.fromkeys([upstream, *evidence, *sorted(mine), *rest]))[:cap]


def independent_organs(touches: Iterable[Touch]) -> dict[str, list[Touch]]:
    """source -> its touches, one source per organ at most: the number of keys is the count."""
    by_source: dict[str, list[Touch]] = defaultdict(list)
    for t in sorted(touches, key=lambda t: (t.at, t.record)):
        by_source[t.source].append(t)
    taken, out = set(), {}
    for source, got in by_source.items():
        if got[0].organ not in taken:
            taken.add(got[0].organ)
            out[source] = got
    return out


def _most(touches: Sequence[Touch], window: timedelta) -> list[Touch]:
    """The window ending at some touch that holds the most independent organs."""
    ts = sorted(touches, key=lambda t: t.at)
    return max(([t for t in ts if e.at - window < t.at <= e.at] for e in ts), key=lambda w: len(independent_organs(w)), default=[])


def shuffled_share(touches: Sequence[Touch], lo: datetime, hi: datetime, rng: random.Random, *,
                   window: timedelta = CONVERGE_WINDOW, shuffles: int = CONVERGE_SHUFFLES) -> tuple[int, float]:
    """(the most independent organs in one window, how often time-shuffled data gives as many). Each organ is moved round the
    period by its own random amount, so its own rhythm stays and only the meeting in time is broken."""
    seen = len(independent_organs(_most(touches, window)))
    span = (hi - lo).total_seconds()
    hits = 0
    for _ in range(shuffles):
        by = {o: rng.uniform(0, span) for o in sorted({t.organ for t in touches})}
        moved = [Touch(t.record, t.organ, lo + timedelta(seconds=((t.at - lo).total_seconds() + by[t.organ]) % span), t.source)
                 for t in touches]
        hits += len(independent_organs(_most(moved, window))) >= seen
    return seen, (hits + 1) / (shuffles + 1)


def convergence(thing: str, touches: Sequence[Touch], opened: Iterable[str], now: datetime, *,
                window: timedelta = CONVERGE_WINDOW, history: timedelta = CONVERGE_HISTORY) -> Optional[Draft]:
    """Independent organs on the same thing within a window, more than time-shuffled data gives. Its evidence needs an opened
    record from at least two of them. The measure is the number of organs."""
    lo = now - history
    touches = [t for t in touches if lo < t.at <= now]
    best = _most(touches, window)
    if len(independent_organs(best)) < 2:
        return None
    was_opened = set(opened)
    shown = {s: [t.record for t in got if t.record in was_opened] for s, got in independent_organs(best).items()}
    shown = {s: got for s, got in shown.items() if got}
    if len(shown) < 2:
        return None
    seed = int(hashlib.sha256(f"{thing}|{best[-1].record}".encode()).hexdigest()[:12], 16)
    organs, p = shuffled_share(touches, lo, now, random.Random(seed), window=window)
    if p > CONVERGE_P:
        return None
    return Draft("convergence", [thing], sorted({r for got in shown.values() for r in got})[:40], float(organs),
                 {"organs": sorted({t.organ for s in independent_organs(best).values() for t in s[:1]}),
                  "shuffled_share": round(p, 4), "window_hours": window.total_seconds() / 3600, "touches": len(touches)})


# --- storing one ----------------------------------------------------------------------------------------------------------


def as_finding(draft: Draft, *, finding_id: str, chain_id: str, found_at: datetime, opened: Iterable[str],
               earlier: Sequence[ExplorationFindingV1], earlier_opened: Iterable[str] = (), work_id: Optional[str] = None,
               look_id: Optional[str] = None) -> Optional[ExplorationFindingV1]:
    """The row to store, or None when the same finding is stored already and this one brings no new evidence. Raises
    ``EvidenceNotOpened``."""
    check_evidence(draft, opened, earlier_opened)
    things = list(dict.fromkeys(draft.things))[:20]
    same = [f for f in earlier if f.kind == draft.kind and set(f.things) == set(things)]
    newest = max(same, key=lambda f: f.found_at, default=None)
    if newest is not None and set(draft.evidence) <= {r for f in same for r in f.evidence_refs}:
        return None
    return ExplorationFindingV1(
        finding_id=finding_id, kind=draft.kind, things=things, evidence_refs=draft.evidence[:40], measure=draft.measure,
        measure_json=draft.detail, work_id=work_id, look_id=look_id, chain_id=chain_id,
        upstream=draft.upstream or min(draft.evidence), found_at=found_at, replaces=newest.finding_id if newest else None,
        shares_with=[f.finding_id for f in earlier if set(f.things) & set(things) and f not in same][:20])


def _days_apart(a: Opened, b: Opened) -> Optional[float]:
    x, y = a.facts.get("at"), b.facts.get("at")
    return round(abs((x - y).total_seconds()) / 86400, 2) if x and y else None


__all__ = [
    "CONVERGE_HISTORY", "CONVERGE_WINDOW", "Draft", "EvidenceNotOpened", "JOINS_EARLIER", "SUBJECT_KINDS", "Touch", "as_finding",
    "bridges", "check_evidence", "connection", "contradiction", "convergence", "deviation", "gap", "independent_organs",
    "is_subject", "one_source", "shuffled_share", "source_keys", "usual_gap",
]
