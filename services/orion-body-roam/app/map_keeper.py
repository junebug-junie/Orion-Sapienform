"""The house map while the car drives: which place a look is, the routes, and what stops the writing.

Spec: docs/superpowers/specs/2026-12-29-body-house-map-design.md (parts 2 to 4, 8 and 9). The counting itself is in
orion/embodiment/roam/house_map.py. This holds its live state and does no I/O: the calls it needs are passed in.

Three rules decide what a look may leave behind:

* Orion's refusals come first. A look of a refused place names nothing. While the refusals could not be read, no look
  is remembered either: "we could not check" is not a yes.
* The map writes only when the roam's start said so (begin): there is driving time left. Unknown is no.
* With no map, a look is folded into the plain list of places, as before the map.

A route is learned when the stored motor trace covers the whole step, from the same rows a restart reads. So the live
routes and the rebuilt ones are the same counts.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence

from orion.embodiment.roam.house_map import (
    FROM_MOTORS,
    Drive,
    Finder,
    LookAt,
    Routes,
    Whereabouts,
    rebuild,
    step_between,
    way_driven,
)
from orion.embodiment.roam.places import Place, PlaceMemory, PlaceObservation, as_vector, cosine_distance
from orion.schemas.physical_body_roam import BodyRoamDecisionV1

logger = logging.getLogger("orion-body-roam.map")

# The setting can never go past this (Orion's condition, 2026-12-29).
MAP_MINUTES_CAP = 180
MAP_DAYS = 60
BEGIN_WAIT_S = 1.0
BEGIN_AGAIN_S = 10.0
# A status says what the motors were last told. It is believed for this long, then there is a hole.
STATUS_HOLDS_S = 2.0
STATUSES_KEPT = 900
TRIPS_KEPT = 3
LIVE = "live"


@dataclass(frozen=True)
class Refusal:
    refusal_id: str
    embedding: tuple[float, ...]
    embedding_model: str


@dataclass(frozen=True)
class MapUse:
    """What the stored rows say about how much the map has written."""
    minutes: float                     # driving time of the roams that have a look with an embedding
    first_look_at: Optional[datetime]  # None: it never wrote
    last_state: Optional[str]          # the newest map_state of any row, and the roam of that row
    last_state_roam: Optional[str]


@dataclass
class Stored:
    """Everything the map reads from the database at a start."""
    places: list[Place] = field(default_factory=list)
    refusals: list[Refusal] = field(default_factory=list)
    looks: list[Mapping[str, Any]] = field(default_factory=list)
    segments: list[Mapping[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class Settled:
    """What one stored stretch settled: routes to save, and bets as (decision id, result, outcome, detail)."""
    routes: list[dict[str, Any]]
    bets: list[tuple[str, str, str, dict[str, Any]]]


@dataclass
class Trip:
    """One roam, as far as the map follows it."""
    roam_id: str
    state: Optional[str] = None        # writing, ended_now, ended. None: not known, or the map is switched off
    decided: bool = False
    tried_mono: Optional[float] = None
    looks: list[LookAt] = field(default_factory=list)
    settled: int = 0                   # looks[settled] is where the next step begins
    drive: Drive = field(default_factory=Drive)
    placed_at: Optional[float] = None  # when the last look was taken, if it was placed
    bets: dict[str, str] = field(default_factory=dict)  # decision id -> the way that was bet on
    over: bool = False


def _seconds(at: Optional[datetime]) -> Optional[float]:
    return None if at is None else at.timestamp()


def route_rows(routes: Routes, keys: Optional[Iterable[tuple[str, str, str]]] = None) -> list[dict[str, Any]]:
    """Rows of body_place_route."""
    out = []
    for key in (routes.rows if keys is None else dict.fromkeys(keys)):
        r = routes.rows[key]
        out.append({"map_version": LIVE, "from_place": key[0], "did": key[1], "did_from": FROM_MOTORS, "to_place": key[2],
                    "tries": r.tries, "troubles": r.troubles, "seconds_p50": r.seconds_p50, "last_at": r.last_at})
    return out


class MapKeeper:
    def __init__(self, *, places: PlaceMemory, read_use: Optional[Callable[[], Awaitable[MapUse]]] = None,
                 minutes: float = 30.0, now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 mono: Callable[[], float] = time.monotonic, known: bool = True) -> None:
        self.places = places
        self.routes = Routes()
        self.finder = Finder(places, self.routes)
        self.refusals: dict[str, Refusal] = {}
        # False until the refusals were read, and while a place is being forgotten.
        self.known = known
        self.minutes = max(0.0, min(float(minutes), float(MAP_MINUTES_CAP)))
        self._read_use, self._now, self._mono = read_use, now, mono
        self.trip: Optional[Trip] = None
        self._trips: dict[str, Trip] = {}
        self._statuses: deque[tuple[str, float, int, int]] = deque(maxlen=STATUSES_KEPT)
        self.use: Optional[MapUse] = None
        self.why_unknown: Optional[str] = "not read yet"

    # ------------------------------------------------------------ stored state
    def load(self, stored: Stored) -> None:
        """Take what the database holds. A place already in memory is the newer copy."""
        self.places.remember(stored.places)
        self.refusals = {r.refusal_id: r for r in stored.refusals}
        self.take_routes(rebuild(stored.looks, stored.segments))
        self.known = True

    def take_routes(self, routes: Routes) -> None:
        self.routes = self.finder.routes = routes

    def forgot(self, place_id: str, stored: Stored) -> None:
        """A place is gone from the database: drop it here too, with every step that has not been learned yet."""
        self.places.forget(place_id)
        self.refusals = {r.refusal_id: r for r in stored.refusals}
        self._trips, self.trip = {}, None
        self.finder.start()
        self.take_routes(rebuild(stored.looks, stored.segments))

    # ------------------------------------------------------------ may the map write
    def state_for(self, use: MapUse, roam_id: str) -> Optional[str]:
        """writing, ended_now, ended, or None when the map was never on."""
        if use.first_look_at is None:
            return "writing" if self.minutes > 0 else None
        if use.minutes < self.minutes and self._now() < use.first_look_at + timedelta(days=MAP_DAYS):
            return "writing"
        # Told once: in the first roam after the end.
        told = use.last_state == "ended" or (use.last_state == "ended_now" and use.last_state_roam != roam_id)
        return "ended" if told else "ended_now"

    async def begin(self, roam_id: str) -> None:
        """Called on every step. The first one of a roam asks how much the map has written. No answer: this step
        writes nothing, and a later step asks again."""
        if self.trip is None or self.trip.roam_id != roam_id:
            self.trip = self._trips.setdefault(roam_id, Trip(roam_id))
            self.finder.start()  # the car may have been carried
            while len(self._trips) > TRIPS_KEPT:
                self._trips.pop(next(iter(self._trips)))
        trip = self.trip
        if trip.decided or not self.known or self._read_use is None:
            return
        if trip.tried_mono is not None and self._mono() - trip.tried_mono < BEGIN_AGAIN_S:
            return
        trip.tried_mono = self._mono()
        if not await self.refresh_use():
            return
        trip.state, trip.decided = self.state_for(self.use, roam_id), True
        logger.info("house_map_roam roam_id=%s state=%s minutes_used=%.1f of=%g", roam_id, trip.state, self.use.minutes,
                    self.minutes)

    async def refresh_use(self) -> bool:
        try:
            self.use = await asyncio.wait_for(self._read_use(), BEGIN_WAIT_S)
            self.why_unknown = None
            return True
        except Exception as exc:  # noqa: BLE001 - unknown is "do not write", and /health says why
            self.use, self.why_unknown = None, f"{type(exc).__name__}: {exc}"[:200]
            logger.warning("house_map_use_unknown err=%s", self.why_unknown)
            return False

    @property
    def state(self) -> Optional[str]:
        return self.trip.state if self.trip is not None else None

    @property
    def writing(self) -> bool:
        return self.known and self.state == "writing"

    def health(self) -> dict[str, Any]:
        use = self.use
        ends_at = use.first_look_at + timedelta(days=MAP_DAYS) if use is not None and use.first_look_at else None
        ended = use is not None and (use.minutes >= self.minutes or (ends_at is not None and self._now() >= ends_at))
        return {"state": "unknown" if use is None else "ended" if ended else "writing",
                "minutes_used": None if use is None else round(use.minutes, 1), "minutes_allowed": round(self.minutes),
                "minutes_left": None if use is None else round(max(0.0, self.minutes - use.minutes), 1),
                "ends_at": ends_at.isoformat() if ends_at else None, "why_unknown": self.why_unknown,
                "routes": len(self.routes.rows), "refusals": len(self.refusals) if self.known else None}

    # ------------------------------------------------------------ one look
    def refused(self, vector: Sequence[float], model: str) -> Optional[bool]:
        """Is this a place Orion refused? None: the refusals are not known, so nobody can say."""
        vec = as_vector(vector)
        if not self.known:
            return None
        return any(r.embedding_model == model and len(r.embedding) == len(vec)
                   and cosine_distance(vec, r.embedding) <= self.places.threshold for r in self.refusals.values())

    @property
    def unchecked_look_may_be_named(self) -> bool:
        """A look whose embedding failed cannot be compared. It keeps its picture address only when nothing is refused."""
        return self.known and not self.refusals

    def look(self, vector: Sequence[float], *, decision_id: str, model: str, taken_at: Optional[datetime],
             caption: Optional[str], look_sha256: Optional[str]) -> tuple[PlaceObservation, Optional[Whereabouts]]:
        """Fold one look in. The second value is None when the map is not writing."""
        if not self.writing:
            return self.places.observe(vector, model=model, at=self._now(), caption=caption, look_sha256=look_sha256), None
        trip, at = self.trip, _seconds(taken_at)
        did = None
        if trip.placed_at is not None and at is not None and at > trip.placed_at:
            did = way_driven(self._told(trip.roam_id, at), trip.placed_at, at)
        where = self.finder.look(as_vector(vector), model=model, at=self._now(), did=did, caption=caption,
                                 look_sha256=look_sha256)
        trip.placed_at = at
        if at is not None:
            trip.looks.append(LookAt(decision_id=decision_id, roam_id=trip.roam_id, at=at,
                                     place_id=where.seen.place.place_id, sure=where.sure))
        return where.seen, where

    def no_place(self, decision_id: str, taken_at: Optional[datetime]) -> None:
        """A look that names no place: vision failed, or Orion refused it. It stands between its neighbours."""
        trip, at = self.trip, _seconds(taken_at)
        if trip is None or not self.writing:
            return
        trip.placed_at = None
        if at is not None:
            trip.looks.append(LookAt(decision_id=decision_id, roam_id=trip.roam_id, at=at, place_id=None, sure=False))

    # ------------------------------------------------------------ the motors
    def status(self, roam_id: str, at: datetime, left: int, right: int) -> None:
        """What the motors were told, from the live status. Only for finding the car: routes read the stored trace."""
        self._statuses.append((roam_id, at.timestamp(), left, right))

    def _told(self, roam_id: str, until: float) -> list[tuple[float, float, int, int]]:
        rows = sorted((s[1:] for s in self._statuses if s[0] == roam_id), key=lambda r: r[0])
        ends = [r[0] for r in rows[1:]] + [until]
        return [(at, min(max(0.0, end - at), STATUS_HOLDS_S), left, right) for (at, left, right), end in zip(rows, ends)]

    # ------------------------------------------------------------ guesses and bets
    def history(self, option_id: str) -> Optional[str]:
        return self.finder.history(option_id) if self.writing else None

    def guess(self, option_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        return self.finder.guess(option_ids) if self.writing else {}

    def bet(self, d: BodyRoamDecisionV1) -> Optional[dict[str, Any]]:
        """The bet on the way Kev chose, for orion-prediction. None when there was no guess for it. The place is the
        place plus the way: the service keeps one count a place."""
        guess = (d.route_guess or {}).get(d.chosen or "")
        trip = self._trips.get(d.roam_id)
        if guess is None or trip is None or trip.over or d.map_state != "writing" or not d.place_sure or not d.place_id:
            return None
        way = guess["way"]
        trip.bets[d.decision_id] = way
        return {"bet_id": f"car-{d.decision_id}", "domain": "car:home", "body": "car", "skill": "roam_step",
                "context": {"way": way}, "place": f"{d.place_id}|{way}", "action": {"decision_id": d.decision_id},
                "session_id": d.roam_id}

    def segment(self, seg: Mapping[str, Any]) -> Settled:
        """One stored stretch of driving. Settles every step it completes."""
        trip = self._trips.get(str(seg.get("roam_id")))
        if trip is None:
            return Settled([], [])
        trip.drive.add(seg)
        keys: list[tuple[str, str, str]] = []
        bets: list[tuple[str, str, str, dict[str, Any]]] = []
        while trip.settled + 1 < len(trip.looks) and trip.drive.until >= trip.looks[trip.settled + 1].at:
            a, b = trip.looks[trip.settled], trip.looks[trip.settled + 1]
            trip.settled += 1
            step = step_between(a, b, trip.drive)
            if step is not None:
                key = self.routes.add(step, at=datetime.fromtimestamp(a.at, tz=timezone.utc))
                if key is not None:
                    keys.append(key)
            way = trip.bets.pop(a.decision_id, None)
            if way is None:
                continue
            did = step.did if step is not None else None
            result, outcome = ("void", "not_measured") if did is None else ("void", "other_way") if did != way else (
                ("failure", "trouble") if step.trouble else ("success", "no_trouble"))
            bets.append((a.decision_id, result, outcome, {"did": did}))
        if seg.get("roam_ended_reason") is not None:
            trip.over = True
            bets += [(i, "void", "roam_ended", {"did": None}) for i in trip.bets]
            trip.bets.clear()
        return Settled(route_rows(self.routes, keys), bets)


__all__ = ["LIVE", "MAP_MINUTES_CAP", "MapKeeper", "MapUse", "Refusal", "Settled", "Stored", "Trip", "route_rows"]
