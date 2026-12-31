"""The house map: where the car thinks it is, the routes between places, and what it expects next.

Spec: docs/superpowers/specs/2026-12-29-body-house-map-design.md (parts 2 to 4, patch 1).

Three pieces, all plain counts:

* Routes: from this place, driving this way, the car got to that place. One step runs from the moment one
  picture was taken to the moment the next was taken. Its way comes from what the motors were TOLD (the Pi's
  own reflex included), read from the stored trace. A wheel that slipped does not show.
* Belief: a chance for every place. Driving spreads it along known routes, a look pulls it toward places that
  look alike. Two places that look the same stay apart when the car got to them differently.
* Guess: for each way the planner offers, the likely next places and the chance of no trouble. Made before the
  steer, scored after.

Routes are worked out from stored rows (rebuild), so a restart, a better label or a forgotten place can redo them.
Nothing here does I/O, steers, or reaches Kev as a prediction. Kev reads plain history only (history_line).
"""
from __future__ import annotations

import math
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.embodiment.roam.options import BLURRED_WORDS
from orion.embodiment.roam.places import Place, PlaceMemory, PlaceObservation, clip01, cosine_distance
from orion.embodiment.roam.trace import segment_samples

LEFT, STRAIGHT, RIGHT, BACK, NONE = "left", "straight", "right", "back", "none"
WAYS = (LEFT, STRAIGHT, RIGHT, BACK)
# The way an option means. turn_around is a hard right on the Pi (kev.BIAS). hold drives nowhere.
WAY_OF_OPTION = {"left": LEFT, "ahead": STRAIGHT, "right": RIGHT, "turn_around": RIGHT}
FROM_MOTORS = "motors"
# Mean left minus right motor value that counts as a turn, and mean forward value under which it is backing.
# The same turn cut as services/orion-body-roam/evals/house_map_replay.py.
TURN_POWER = 15.0
BACK_POWER = -15.0
# A step whose trace covers less than this share of its time is not learned from.
MIN_COVERAGE = 0.8
TROUBLE_EVENTS = frozenset({"stuck", "blind"})

# How slowly a route's own counts outweigh plain counting. GUESS_K is the replay's fixed setting: it is for claims.
# WHERE_K is for finding the car, where a slow answer is the worse mistake. WHERE_K is UNVERIFIED on real drives.
GUESS_K = 64.0
WHERE_K = 1.0
STAY = tuple(i * 0.05 for i in range(20))
NEW = "NEW"
# A look's weight falls with its distance from the place's mean look; at the place cut-off it is e^-2.
SURE = 0.6               # the top place's chance from which the car counts as knowing where it is
UNSURE_LOOKS_TOLD = 3    # looks in a row before Orion is told (about 10 s). Their answer, 2026-12-29
TWIN_ARRIVALS = 3        # see _twin_of
BELIEF_KEPT, GUESS_KEPT = 5, 3


# ------------------------------------------------------------------ steps
@dataclass(frozen=True)
class LookAt:
    """One look, as far as the map needs it. at is the picture's own time (the Pi's clock), in seconds."""
    decision_id: str
    roam_id: str
    at: Optional[float]
    place_id: Optional[str]
    sure: bool
    blurred: bool = False    # one surface at the nose: no place, but how the car got there is known


@dataclass(frozen=True)
class Step:
    decision_id: str
    roam_id: str
    from_place: str
    to_place: str
    did: Optional[str]      # one of WAYS, "none" (the motors were off), or None (not measured)
    trouble: bool
    seconds: float
    learn: bool             # both ends sure, measured, and the car moved itself


@dataclass
class Drive:
    """What the motors were told over a stretch, on the Pi's clock. Same clock as the pictures."""
    samples: list[tuple[float, float, int, int]] = field(default_factory=list)  # at, seconds, left, right
    trouble: list[float] = field(default_factory=list)
    until: float = -math.inf
    _longest: float = 0.0
    _sorted: bool = True

    def add(self, segment: Mapping[str, Any]) -> None:
        start, end = _seconds(segment.get("started_at")), _seconds(segment.get("ended_at"))
        if start is None or end is None:
            return
        new = [(start + s.t_ms / 1000.0, s.dt_s, s.left, s.right) for s in segment_samples(segment)]
        self.samples += new
        self._longest, self._sorted = max([self._longest, *(s[1] for s in new)]), False
        self.trouble += [start + e[0] / 1000.0 for e in segment.get("events") or []
                         if isinstance(e, (list, tuple)) and len(e) == 3 and e[1] in TROUBLE_EVENTS
                         and isinstance(e[0], (int, float))]
        self.until = max(self.until, end)

    def way(self, start: float, end: float) -> Optional[str]:
        """way_driven over this stretch. It searches: an hour's roam has 14,000 samples and 1,200 steps."""
        if not self._sorted:
            self.samples.sort(key=lambda s: s[0])
            self._sorted = True
        first = bisect_left(self.samples, start - self._longest, key=lambda s: s[0])
        last = bisect_left(self.samples, end, lo=first, key=lambda s: s[0])
        return way_driven(self.samples[first:last], start, end)


def _seconds(v: Any) -> Optional[float]:
    if isinstance(v, datetime):
        return v.timestamp()
    if isinstance(v, str) and v:
        try:
            return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def way_driven(samples: Iterable[tuple[float, float, int, int]], start: float, end: float) -> Optional[str]:
    """The way the motors were told to go between two moments. None when the trace covers too little of it."""
    covered = driven = turn = forward = 0.0
    for at, dt, left, right in samples:
        part = min(at + dt, end) - max(at, start)
        if part <= 0:
            continue
        covered += part
        if left or right:
            driven += part
            turn += part * (left - right)
            forward += part * (left + right) / 2.0
    if end <= start or covered < MIN_COVERAGE * (end - start):
        return None
    if driven <= 0:
        return NONE
    if forward / driven < BACK_POWER:
        return BACK
    # More power on the right wheels turns the car left.
    return LEFT if turn / driven < -TURN_POWER else RIGHT if turn / driven > TURN_POWER else STRAIGHT


def met_trouble(a: LookAt, b: LookAt, drive: Drive) -> bool:
    return a.at is not None and b.at is not None and any(a.at < t <= b.at for t in drive.trouble)


def step_between(a: LookAt, b: LookAt, drive: Drive) -> Optional[Step]:
    """The step from look a to look b, or None when it cannot be placed in time or space."""
    if a.at is None or b.at is None or b.at <= a.at or not a.place_id or not b.place_id:
        return None
    did = drive.way(a.at, b.at)
    return Step(decision_id=a.decision_id, roam_id=a.roam_id, from_place=a.place_id, to_place=b.place_id, did=did,
                trouble=met_trouble(a, b, drive), seconds=b.at - a.at,
                learn=a.sure and b.sure and did in WAYS)


def way_into_blur(a: LookAt, b: LookAt, drive: Drive) -> Optional[str]:
    """The way driven from a known place until a blurred surface was at the nose. None: not such a step, or not measured."""
    if not b.blurred or not a.place_id or a.at is None or b.at is None or b.at <= a.at:
        return None
    return drive.way(a.at, b.at)


# ------------------------------------------------------------------ routes
@dataclass
class Route:
    tries: int = 0
    troubles: int = 0
    seconds: list[float] = field(default_factory=list)
    last_at: Optional[datetime] = None

    @property
    def seconds_p50(self) -> Optional[float]:
        s = sorted(self.seconds)
        return round(s[len(s) // 2], 2) if s else None


class Routes:
    """Counts of (from place, way) -> next place. counting() is the rival the map has to beat: "nothing changed,
    or any place in proportion to how often it is seen". Same rules as house_map_replay.score."""

    SECONDS_KEPT = 50

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str, str], Route] = {}
        self._place: dict[str, Counter] = defaultdict(Counter)
        self._way: dict[tuple[str, str], Counter] = defaultdict(Counter)
        self._seen: set[str] = set()
        self._arrivals: Counter = Counter()
        self._trust = [1.0 / len(STAY)] * len(STAY)
        self.steps = self.troubles = 0
        # (from place, way) -> [tries, troubles] of steps that ended at a blurred surface. They lead to no place, so they
        # are no route and are not in body_place_route. They count in what is said about the way: tried, no_trouble.
        self.into_blur: dict[tuple[str, str], list[int]] = {}

    def add(self, step: Step, *, at: Optional[datetime] = None) -> Optional[tuple[str, str, str]]:
        """Learn one step. Returns the key of the route it changed, or None when it teaches nothing."""
        if not step.learn or step.did is None:
            return None
        cur, nxt = step.from_place, step.to_place
        self._seen.add(cur)
        y = nxt if nxt in self._seen else NEW
        m = self._share(y)
        trust = [w * (s * (y == cur) + (1 - s) * m) for w, s in zip(self._trust, STAY)]
        total = sum(trust)
        self._trust = [t / total for t in trust] if total > 0 else self._trust
        self._arrivals[y] += 1
        self._place[cur][nxt] += 1
        self._way[(cur, step.did)][nxt] += 1
        self._seen.add(nxt)
        self.steps += 1
        self.troubles += int(step.trouble)
        r = self.rows.setdefault((cur, step.did, nxt), Route())
        r.tries += 1
        r.troubles += int(step.trouble)
        r.seconds = (r.seconds + [step.seconds])[-self.SECONDS_KEPT:]
        r.last_at = at if r.last_at is None or (at is not None and at > r.last_at) else r.last_at
        return cur, step.did, nxt

    def add_into_blur(self, a: LookAt, b: LookAt, drive: Drive) -> None:
        did = way_into_blur(a, b, drive)
        if not a.sure or did not in WAYS:
            return
        bad = int(met_trouble(a, b, drive))
        n = self.into_blur.setdefault((a.place_id, did), [0, 0])
        n[0] += 1
        n[1] += bad
        self.steps += 1
        self.troubles += bad

    def _share(self, place: str) -> float:
        n = len(self._seen) + 1
        return (self._arrivals[place] + 1.0 / n) / (sum(self._arrivals.values()) + 1.0)

    def counting(self, cur: str, nxt: str) -> float:
        s = sum(w * v for w, v in zip(self._trust, STAY))
        return s * (cur == nxt) + (1 - s) * self._share(nxt)

    def chance(self, cur: str, did: Optional[str], nxt: str, *, k: float) -> float:
        """The chance that the next look is at nxt, from cur, driving did (None: the way is not known)."""
        if did == NONE:  # the motors were off: the car is where it was, short of being carried
            return 0.98 if cur == nxt else 0.02 * self._share(nxt)
        row = self._place.get(cur) or Counter()
        p = (row[nxt] + k * self.counting(cur, nxt)) / (sum(row.values()) + k)
        if did is None:
            return p
        way = self._way.get((cur, did)) or Counter()
        return (way[nxt] + k * p) / (sum(way.values()) + k)

    def arrivals(self, cur: str, did: str, nxt: str) -> int:
        return (self._way.get((cur, did)) or Counter())[nxt]

    def tried(self, cur: str, did: str) -> tuple[int, int]:
        """(tries, troubles) of one way out of a place."""
        rows = [r for (a, w, _), r in self.rows.items() if a == cur and w == did]
        blur = self.into_blur.get((cur, did), (0, 0))
        return sum(r.tries for r in rows) + blur[0], sum(r.troubles for r in rows) + blur[1]

    def no_trouble(self, cur: str, did: str, *, k: float = GUESS_K) -> float:
        """The chance that a step this way meets no trouble, held close to the rate over every step."""
        rate = (self.troubles + 1.0) / (self.steps + 2.0)
        tries, bad = self.tried(cur, did)
        return 1.0 - (bad + k * rate) / (tries + k)


def looks_of(decisions: Iterable[Mapping[str, Any]]) -> list[LookAt]:
    """Stored decision rows -> looks, oldest first. A row with no belief (older than the map, or forgotten) is a look
    that nobody knows the place of: it teaches nothing, and it stands between its neighbours."""
    out = [LookAt(decision_id=str(d["decision_id"]), roam_id=str(d["roam_id"]), at=_seconds(d.get("look_taken_at")),
                  place_id=d.get("place_id") or None, sure=bool(d.get("place_sure")) and bool(d.get("place_id")),
                  blurred=not d.get("place_id") and _blurred(d))
           for d in decisions]
    return sorted(out, key=lambda x: (x.roam_id, x.at if x.at is not None else math.inf))


def _blurred(d: Mapping[str, Any]) -> bool:
    if d.get("map_state") == "ended":  # the map no longer counts
        return False
    if "blurred" in d:  # the planner's own read (map_store.LOOKS_SQL)
        return bool(d["blurred"])
    return any(BLURRED_WORDS in str(o.get("summary") or "") for o in d.get("options") or [] if isinstance(o, Mapping))


def rebuild(decisions: Iterable[Mapping[str, Any]], segments: Iterable[Mapping[str, Any]]) -> Routes:
    """Every route, worked out again from the stored looks and motor traces."""
    drives: dict[str, Drive] = defaultdict(Drive)
    for s in segments:
        drives[str(s["roam_id"])].add(s)
    routes, looks = Routes(), looks_of(decisions)
    pairs = [(a, b) for a, b in zip(looks, looks[1:]) if a.roam_id == b.roam_id]
    steps = [(a, step_between(a, b, drives[a.roam_id])) for a, b in pairs]
    for a, step in sorted((x for x in steps if x[1] is not None), key=lambda x: x[0].at):
        routes.add(step, at=_when(a.at))
    for a, b in pairs:
        routes.add_into_blur(a, b, drives[a.roam_id])
    return routes


def _when(at: Optional[float]) -> Optional[datetime]:
    from datetime import timezone

    return None if at is None else datetime.fromtimestamp(at, tz=timezone.utc)


# ------------------------------------------------------------------ where am I
@dataclass(frozen=True)
class Whereabouts:
    """What one look did to the belief."""
    seen: PlaceObservation
    belief: dict[str, float]     # the likeliest places and their chances, at most BELIEF_KEPT
    sure: bool
    twin_of: Optional[str] = None
    carried: bool = False        # the motors were off and the view is of another place: the car was moved by hand


class Finder:
    """The running belief of one roam. A new roam starts with no belief: the car may have been carried."""

    def __init__(self, places: PlaceMemory, routes: Routes) -> None:
        self.places, self.routes = places, routes
        self.belief: dict[str, float] = {}
        self.here: Optional[str] = None
        self.sure = False
        self.unsure_run = 0

    def start(self) -> None:
        self.belief, self.here, self.sure, self.unsure_run = {}, None, False, 0

    def _prior(self, ids: Sequence[str], did: Optional[str]) -> dict[str, float]:
        if not self.belief:
            total = sum(p.visits for p in self.places.places()) or 1
            return {i: (self.places.get(i).visits if self.places.get(i) else 0) / total for i in ids}
        return {i: sum(b * self.routes.chance(p, did, i, k=WHERE_K) for p, b in self.belief.items()) for i in ids}

    def _twin_of(self, near: Sequence[str], did: Optional[str]) -> Optional[str]:
        """The place this look copies, when the car must be somewhere else. "That view lies to the right of the hall:
        the car went there 3 times or more. Now it went left out of the hall, and never came there that way."
        Only opposite turns count, and only when the car knew where it started."""
        other = {LEFT: RIGHT, RIGHT: LEFT}.get(did or "")
        if other is None or not self.sure or self.here is None or not near or self.here in near:
            return None
        if any(self.routes.arrivals(self.here, did, p) for p in near):
            return None
        if all(self.routes.arrivals(self.here, other, p) >= TWIN_ARRIVALS for p in near):
            return near[0]
        return None

    def look(self, vector: Sequence[float], *, model: str, at: datetime, did: Optional[str],
             caption: Optional[str] = None, look_sha256: Optional[str] = None) -> Whereabouts:
        """Take one look. did: the way driven since the last look, as far as it is known now (None: not known)."""
        away = {p.place_id: cosine_distance(vector, p.embedding) for p in self.places.places()
                if p.embedding_model == model and len(p.embedding) == len(vector)}
        near = sorted((i for i, d in away.items() if d <= self.places.threshold), key=lambda i: away[i])
        novelty = clip01(min(away.values())) if away else 1.0
        twin = self._twin_of(near, did)
        width = self.places.threshold / 2.0
        prior = self._prior(list(away), did)
        weight = {i: max(prior[i], 1e-9) * math.exp(-0.5 * (away[i] / width) ** 2) for i in away}
        if twin is not None:
            # The look says "one of those", the way says "none of those". Both are kept: the belief is split.
            weight = {i: (0.0 if i in near else w) for i, w in weight.items()}
        if not near or twin is not None:
            seen = self.places.observe(vector, model=model, at=at, caption=caption, look_sha256=look_sha256, new=True)
            # A new place explains the look as well as a place at the cut-off would.
            weight[seen.place.place_id] = math.exp(-2.0) * max(self.routes._share(NEW), 1e-9)
            here = seen.place.place_id
        else:
            here = max(near, key=lambda i: weight[i])
        total = sum(weight.values())
        belief = {i: w / total for i, w in weight.items()}
        carried = did == NONE and self.here is not None and here != self.here
        sure = belief[here] >= SURE and not carried
        if near and twin is None:
            # An unsure look is counted and does not move what the place looks like.
            seen = self.places.observe(vector, model=model, at=at, caption=caption, look_sha256=look_sha256,
                                       into=here, fold=sure)
        seen = PlaceObservation(place=seen.place, is_new=seen.is_new, novelty=novelty, distance=min(away.values()) if away else None)
        self.belief, self.here, self.sure = belief, here, sure
        self.unsure_run = 0 if sure else self.unsure_run + 1
        top = sorted(belief.items(), key=lambda x: -x[1])[:BELIEF_KEPT]
        return Whereabouts(seen=seen, belief={i: round(p, 4) for i, p in top}, sure=sure, twin_of=twin, carried=carried)

    def guess(self, option_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        """For each way on offer: the likely next places and the chance of no trouble. Empty when the car is not
        sure where it is: a guess from nowhere would teach nothing."""
        if not self.sure or self.here is None:
            return {}
        out: dict[str, dict[str, Any]] = {}
        known = [p.place_id for p in self.places.places()]
        for oid in option_ids:
            way = WAY_OF_OPTION.get(oid)
            if way is None:
                continue
            chances = {i: self.routes.chance(self.here, way, i, k=GUESS_K) for i in [*known, NEW]}
            top = sorted(chances.items(), key=lambda x: -x[1])[:GUESS_KEPT]
            tries, bad = self.routes.tried(self.here, way)
            out[oid] = {"way": way, "next": [[i, round(p, 4)] for i, p in top],
                        "no_trouble": round(self.routes.no_trouble(self.here, way), 4), "tries": tries,
                        "troubles": bad}
        return out

    def history(self, option_id: str) -> Optional[str]:
        """What Kev reads about one way: plain counts, never a prediction."""
        way = WAY_OF_OPTION.get(option_id)
        if way is None or not self.sure or self.here is None:
            return None
        tries, bad = self.routes.tried(self.here, way)
        if not tries:
            return "never driven this way from here"
        return f"driven this way from here {tries} time{'s' if tries != 1 else ''}, trouble {bad}"


__all__ = ["Drive", "FROM_MOTORS", "Finder", "GUESS_K", "LookAt", "Place", "Route", "Routes", "Step", "Whereabouts",
           "looks_of", "met_trouble", "rebuild", "step_between", "way_driven", "way_into_blur"]
