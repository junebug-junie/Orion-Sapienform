"""Place memory: remember places by how they look.

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md (planner step 3).

The car has no wheel sensors and no map. A place is a mean image embedding
(SigLIP) of the views that looked alike. A new view is compared with every
remembered place by cosine distance:

* nearer than the threshold to some place: a visit. That place's last_seen and
  visits move, and its embedding moves toward the view (a running mean).
* farther than the threshold from all: a new place.

Novelty is the distance to the nearest place before the view is folded in,
clipped to 0..1. With no place remembered yet it is 1. This is count-based
exploration in the sense of Bellemare et al. (2016): how unlike everything
seen so far a view is.

Embeddings from different models are never compared. A view from another
model starts its own places.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Callable, Iterable, Optional, Sequence

# Cosine distance under which a view is the same place. A setting
# (BODY_ROAM_PLACE_DISTANCE_THRESHOLD). UNVERIFIED: no real car frame had been
# embedded when this default was picked (2026-12-25). Check it on the first
# real roam: too low and every frame is a new place, too high and the whole
# house is one place.
PLACE_DISTANCE_THRESHOLD_DEFAULT = 0.25
# Orion is told this before they refuse a place. True only once the cut-off was measured on mapped roams. It changes what
# is said, never what may be refused: that goes by the looks' own numbers (orion-body-roam, forgetting.py).
PLACE_DISTANCE_THRESHOLD_MEASURED = False


@dataclass(frozen=True)
class Place:
    place_id: str
    first_seen_at: datetime
    last_seen_at: datetime
    visits: int
    caption: Optional[str]
    sample_look_sha256: Optional[str]
    embedding: tuple[float, ...]
    embedding_model: str


@dataclass(frozen=True)
class PlaceObservation:
    place: Place           # the place as it is after this view
    is_new: bool
    novelty: float         # 0 (seen often) to 1 (new), measured before the view was folded in
    distance: Optional[float]  # cosine distance to the nearest place before; None when there was none


def as_vector(v: Sequence[float]) -> tuple[float, ...]:
    """The embedding as numbers. ValueError when it has no direction."""
    out = tuple(float(x) for x in v)
    if not out or any(not math.isfinite(x) for x in out):
        raise ValueError("an embedding is a non-empty list of finite numbers")
    if not any(out):
        raise ValueError("an embedding of all zeros has no direction")
    return out


def cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """1 - cosine similarity. 0: same direction. 1: unrelated. 2: opposite."""
    if len(a) != len(b):
        raise ValueError(f"embedding sizes differ: {len(a)} and {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        raise ValueError("an embedding of all zeros has no direction")
    return 1.0 - max(-1.0, min(1.0, dot / (na * nb)))


def clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


class PlaceMemory:
    """The remembered places. Holds them in memory; the caller stores what observe() returns."""

    def __init__(self, places: Iterable[Place] = (), *, threshold: float = PLACE_DISTANCE_THRESHOLD_DEFAULT,
                 new_id: Callable[[], str] = lambda: f"place-{uuid.uuid4().hex[:12]}") -> None:
        if not 0.0 < threshold < 2.0:
            raise ValueError("the place threshold is a cosine distance between 0 and 2")
        self.threshold = float(threshold)
        self._new_id = new_id
        self._places: dict[str, Place] = {p.place_id: p for p in places}

    def __len__(self) -> int:
        return len(self._places)

    def places(self) -> list[Place]:
        return list(self._places.values())

    def remember(self, places: Iterable[Place]) -> list[Place]:
        """Add stored places read late. Returns the places that were here and are not among them. A view
        seen both before and now keeps both places: decision rows already name the newer id."""
        stored = {p.place_id: p for p in places}
        only_here = [p for pid, p in self._places.items() if pid not in stored]
        self._places = {**stored, **self._places}
        return only_here

    def get(self, place_id: str) -> Optional[Place]:
        return self._places.get(place_id)

    def nearest(self, embedding: Sequence[float], model: str) -> tuple[Optional[Place], Optional[float]]:
        """The nearest remembered place of the same model and size, and its distance."""
        vec = as_vector(embedding)
        best: Optional[Place] = None
        best_d: Optional[float] = None
        for p in self._places.values():
            if p.embedding_model != model or len(p.embedding) != len(vec):
                continue
            d = cosine_distance(vec, p.embedding)
            if best_d is None or d < best_d:
                best, best_d = p, d
        return best, best_d

    def novelty(self, embedding: Sequence[float], model: str) -> float:
        _, d = self.nearest(embedding, model)
        return 1.0 if d is None else clip01(d)

    def forget(self, place_id: str) -> bool:
        """Drop one place. The caller deletes what is stored."""
        return self._places.pop(place_id, None) is not None

    def observe(self, embedding: Sequence[float], *, model: str, at: datetime, caption: Optional[str] = None,
                look_sha256: Optional[str] = None, new: bool = False, into: Optional[str] = None,
                fold: bool = True) -> PlaceObservation:
        """Fold one view in. Returns the place it belongs to now, and whether that place is new.

        The house map (house_map.py) says which place: new=True makes one, into names one. Without either, the
        nearest place decides. fold=False counts the visit and leaves what the place looks like alone."""
        vec = as_vector(embedding)
        near, d = self.nearest(vec, model)
        novelty = 1.0 if d is None else clip01(d)
        if into is not None:
            near = self._places[into]
            d = cosine_distance(vec, near.embedding)
        if new or near is None or d is None or (into is None and d > self.threshold):
            place = Place(place_id=self._new_id(), first_seen_at=at, last_seen_at=at, visits=1, caption=caption,
                          sample_look_sha256=look_sha256, embedding=vec, embedding_model=model)
            self._places[place.place_id] = place
            return PlaceObservation(place=place, is_new=True, novelty=novelty, distance=d)
        visits = near.visits + 1
        mean = tuple(c + (x - c) / visits for c, x in zip(near.embedding, vec)) if fold else near.embedding
        place = replace(near, last_seen_at=max(near.last_seen_at, at), visits=visits, embedding=mean,
                        # The first caption and sample frame stay: they are what the place was first known by.
                        caption=near.caption or caption,
                        sample_look_sha256=near.sample_look_sha256 or look_sha256)
        self._places[place.place_id] = place
        return PlaceObservation(place=place, is_new=False, novelty=novelty, distance=d)
