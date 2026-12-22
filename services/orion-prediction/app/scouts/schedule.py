"""Which region to look at next, when, and what the looks add up to (issue #5157, task C5).

Design: docs/superpowers/specs/2026-12-15-mesh-sentinels-design.md ("How a scout picks its next scan"). One quantity:

    score = expected_surprise * reach / read_seconds

expected_surprise is the entropy of the chance that the region is no longer as the last look left it. It is near zero just after a
look and climbs with time, at the region's own rates of change. Every region is looked at within 24 h whatever its score, and one
scored pick in five ignores reach. There is no state besides the ledger, so a restart forgets nothing.
"""

from __future__ import annotations

import logging
import math
import statistics
import threading
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Iterable, Optional

import numpy as np

from app.scouts import sentinel as sn
from orion.schemas.scout import NOT_CALIBRATED, QUIET_TOO_EARLY, ScoutLookV1, ScoutRegionBaselineV1

logger = logging.getLogger("orion-prediction.scouts")

DAY_H = 24.0
LOOKS_A_DAY = 60
INTERVAL = timedelta(hours=DAY_H / LOOKS_A_DAY)
EXPLORE = 0.2
REACH = 1.0                       # every region's, until the working context has passed its replay
KINDS_EVERY = timedelta(hours=1)
LEDGER = timedelta(days=180)      # how long the chronicle keeps what a look counted
CANNOT_JUDGE = 0.1                # under this share of looks graded independent. A label for a reader, nothing else.


@dataclass(frozen=True)
class Region:
    kind: str
    age_h: Optional[float]        # since the last look, also a failed one; None: never looked at
    changed: bool = False         # as the last look left it
    leave: float = 1 / 48         # per hour, stable to changed. A new region: one imagined change in two imagined looks a day apart
    back: float = 1 / 48          # per hour, changed to stable
    seconds: float = 1.0          # median read
    not_calibrated: bool = False
    reach: float = REACH


@dataclass(frozen=True)
class Pick:
    kind: str
    picked_by: str                # reach | explore
    coverage: bool                # it was due, so no score chose it


def expected_surprise(r: Region) -> float:
    if r.age_h is None:
        return math.log(2)
    both = r.leave + r.back
    flipped = (r.back if r.changed else r.leave) / both * -math.expm1(-both * r.age_h)
    return -sum(p * math.log(p) for p in (flipped, 1 - flipped) if p > 0)


def pick(regions: Iterable[Region], rng: np.random.Generator) -> Optional[Pick]:
    """The oldest region, if leaving it any longer would let some region go 24 h without a look. Otherwise the best score."""
    queue = sorted(regions, key=lambda r: (-(math.inf if r.age_h is None else r.age_h), r.kind))
    step = INTERVAL / timedelta(hours=1)
    if any(r.age_h is None or r.age_h + step * (place + 2) > DAY_H for place, r in enumerate(queue)):
        return Pick(queue[0].kind, "reach", True)
    scored = [r for r in queue if not r.not_calibrated]          # one that failed its check keeps only its daily look
    if not scored:
        return None
    explore = rng.random() < EXPLORE
    best = max(scored, key=lambda r: expected_surprise(r) * (1.0 if explore else r.reach) / max(r.seconds, 0.01))
    return Pick(best.kind, "explore" if explore else "reach", False)


def region_of(kind: str, looks: list[dict[str, Any]], baseline: Optional[ScoutRegionBaselineV1], now: datetime) -> Region:
    """One region as its own looks tell it, oldest first."""
    if not looks:
        return Region(kind, None)
    age = (now - looks[-1]["forecast_at"]) / timedelta(hours=1)
    own = sn.since_accepted(looks, baseline)
    past = sn.episodes(own)
    graded = [x["forecast_at"] for x in own if x["status"] in ("stable", "changed")]
    watched = (now - graded[0]) / timedelta(hours=1) if graded else 0.0
    out = min(watched, sum(((e.until or now) - e.since) / timedelta(hours=1) for e in past))
    closed = sum(e.until is not None for e in past)
    checked = sn.calibration(own)
    seconds = [x["seconds"] for x in looks if x["seconds"] is not None]
    return Region(kind, age, changed=len(past) > closed, leave=(len(past) + 1) / (watched - out + 48), back=(closed + 1) / (out + 48),
                  seconds=statistics.median(seconds) if seconds else 1.0,
                  not_calibrated=bool(checked) and not checked["passed"])


def verdict(look: dict[str, Any]) -> str:
    """One word a reader can count. Quiet too early to tell is not steady, and not calibrated is not a look that failed."""
    if look["status"] == "stable":
        return QUIET_TOO_EARLY if look["reason"] == QUIET_TOO_EARLY else "steady"
    return NOT_CALIBRATED if look["reason"] == NOT_CALIBRATED else look["status"]


def traced(graded: list[dict[str, Any]]) -> dict[str, int]:
    """What the half mark of the hunger road counts (mesh sentinels design, "A dark hunger road is not a pass"): only looks with an act
    to check, and how many of those were traced. Apart from them: where no act overlapped, ``independent`` only says that there was
    nothing to check; and where the acts could not be read, nobody knows how many there were."""
    checked = [x for x in graded if (x.get("acts_checked") or 0) > 0]
    return {"with_an_act_to_check": len(checked), "of_those_traced": sum(x["independent"] is not None for x in checked),
            "no_act_to_check": sum(x.get("acts_checked") == 0 for x in graded),
            "acts_not_read": sum(x.get("acts_checked") is None for x in graded)}


def failed_checks(looks: list[dict[str, Any]]) -> dict[str, Any]:
    """Weekly checks this region has failed in a row up to now, and since when: a region that stays dark says for how long."""
    run: list[str] = []
    for x in looks:
        if done := x.get("calibration"):
            run = [] if done["passed"] else run if done["at"] in run else [*run, done["at"]]
    return {"in_a_row": len(run), "since": run[0] if run else None}


class Scouts:
    """The organ sentinels of one process. ``step`` makes at most one look."""

    def __init__(self, store: Any, reader: Any, sentinel: sn.OrganSentinel, *, now: Callable[[], datetime] = sn.utc_now,
                 rng: Optional[np.random.Generator] = None):
        self.store, self.reader, self.sentinel, self.now = store, reader, sentinel, now
        self.rng = rng or np.random.default_rng()
        self._kinds: set[str] = set()
        self._oldest: Optional[datetime] = None
        self._kinds_at: Optional[datetime] = None
        self._looked_at: Optional[datetime] = None
        self.kinds_error: Optional[str] = None                   # why the list of regions is not fresh, for health and the census
        self._lock = threading.Lock()                            # two looks at once would both pass the cap

    def _all(self, now: datetime) -> dict[str, tuple[list[dict[str, Any]], Optional[ScoutRegionBaselineV1]]]:
        """Every kind on the list that is not retired, with its looks and what was accepted. A kind once looked at stays. When the list cannot be read
        the known regions go on: their looks say ``unavailable``, and a chronicle nobody can read never looks like calm."""
        if self._kinds_at is None or now - self._kinds_at >= KINDS_EVERY:
            try:
                self._kinds, self._oldest = self.reader.kinds()
                self._kinds_at, self.kinds_error = now, None
            except Exception as exc:  # noqa: BLE001 -- tried again at the next step
                self.kinds_error = f"{type(exc).__name__}: {exc}"[:300]
                logger.warning("scout_kinds_unread %s", self.kinds_error)
        looks: dict[str, list[dict[str, Any]]] = {sn.region_id(k): [] for k in self._kinds}
        for x in self.store.region_looks(now - LEDGER):
            looks.setdefault(x["region_id"], []).append(x)
        accepted = self.store.baselines()
        gone = {sn.region_id(k) for k in self.sentinel.who.retired}
        return {r: (xs, accepted.get(r)) for r, xs in sorted(looks.items()) if r not in gone}

    def _regions(self, now: datetime) -> dict[str, tuple[list[dict[str, Any]], Optional[ScoutRegionBaselineV1]]]:
        """Those that nobody accepted as ended."""
        return {r: (xs, b) for r, (xs, b) in self._all(now).items() if b is None or b.ended_at is None}

    def step(self, present: bool) -> Optional[ScoutLookV1]:
        """Called about once a minute. Presence off: no look is started."""
        if not present:
            return None
        with self._lock:
            now = self.now()
            if self._looked_at is not None and now - self._looked_at < INTERVAL:
                return None
            known = self._all(now)
            times = sorted(x["forecast_at"] for xs, _ in known.values() for x in xs)   # an ended region's looks were made too
            today = sum(t > now - timedelta(hours=DAY_H) for t in times)
            if today >= LOOKS_A_DAY or (times and now - times[-1] < INTERVAL):
                return None
            kinds = {r.removeprefix(sn.REGION_PREFIX): (xs, b) for r, (xs, b) in known.items() if b is None or b.ended_at is None}
            chosen = pick([region_of(k, xs, b, now) for k, (xs, b) in kinds.items()], self.rng) if kinds else None
            if chosen is None:
                return None
            xs, baseline = kinds[chosen.kind]
            look = self.sentinel.look(chosen.kind, xs, baseline, looks_a_day=LOOKS_A_DAY, reach=REACH, picked_by=chosen.picked_by,
                                      coverage=chosen.coverage)
            self._looked_at = look.forecast_at
            logger.info("scout_look region=%s status=%s reason=%s surprise=%s independent=%s", look.region_id, look.status,
                        look.reason, look.surprise_nats, look.independent)
            return look

    def accept(self, region: str, by: str, ended: bool) -> Optional[ScoutRegionBaselineV1]:
        """What the region does now is its new normal: its history starts again on the day the change began. Or it has ended. An
        ended one can be accepted again, and is looked at from then on. None: no such region."""
        now = self.now()
        with self._lock:
            found = self._all(now).get(region)
            if found is None:
                return None
            past = sn.episodes(sn.since_accepted(*found))
            since = past[-1].since if past and past[-1].until is None else now
            b = ScoutRegionBaselineV1(region_id=region, accepted_by=by, accepted_at=now,
                                      **{"ended_at" if ended else "history_from": since})
            self.store.accept(b)
            return b

    # --- what a reader may see: never reach, picked_by, a score, or which look was due --------------------------------------------
    def census(self, hours: float) -> dict[str, Any]:
        """Each region's newest look of the last ``hours``, counted by what it found."""
        now = self.now()
        regions = self._regions(now)
        newest = {r: x for r, (xs, _) in regions.items() for x in xs if x["forecast_at"] >= now - timedelta(hours=hours)}
        found: dict[str, list[str]] = {}
        for r, x in newest.items():
            found.setdefault(verdict(x), []).append(r)
        return {"hours": hours, "as_of": now, "regions_unread": self.kinds_error, "organ": {
            "regions": len(regions), "looked_at": len(newest), "counts": dict(Counter(verdict(x) for x in newest.values())),
            "changed": [{"region_id": r, "changed_since": newest[r]["changed_since"], "independent": newest[r]["independent"]}
                        for r in found.get("changed", ())],
            "unavailable": found.get("unavailable", []), "not_calibrated": found.get(NOT_CALIBRATED, [])}}

    def regions(self) -> dict[str, Any]:
        now, out, every = self.now(), [], []
        for r, (xs, b) in self._regions(now).items():
            own = sn.since_accepted(xs, b)
            graded = [x for x in own if x["status"] in ("stable", "changed")]
            every += graded
            independent = sum(x["independent"] is True for x in graded)
            last = xs[-1] if xs else None
            out.append({
                "region_id": r, "organ": self.sentinel.who.by_kind.get(r.removeprefix(sn.REGION_PREFIX)),
                "last_look": {k: last[k] for k in ("look_id", "forecast_at", "status", "reason", "changed_since", "surprise_nats",
                                                   "silence_visible_h", "independent")} if last else None,
                "calibration": sn.calibration(own), "failed_checks": failed_checks(own), "looks": len(own),
                "unavailable": sum(x["status"] == "unavailable" for x in own),
                "graded": {"independent": independent, "not_independent": sum(x["independent"] is False for x in graded),
                           "unknown": sum(x["independent"] is None for x in graded), **traced(graded)},
                "cannot_be_judged": bool(graded) and independent < CANNOT_JUDGE * len(graded),
                "accepted": b.model_dump() if b else None})
        # Read again every hour: the dates hold only while nothing deletes the oldest row.
        dates = {"oldest_row": self._oldest, "first_calibration_check": self._oldest + timedelta(days=42),
                 "first_hunger_replay": self._oldest + timedelta(days=56)} if self._oldest else {}
        return {"as_of": now, "regions_unread": self.kinds_error, "regions": out, "traced": traced(every), "retired": sorted(self.sentinel.who.retired), **dates}


__all__ = ["EXPLORE", "INTERVAL", "LOOKS_A_DAY", "Pick", "Region", "Scouts", "expected_surprise", "pick", "region_of", "verdict"]
