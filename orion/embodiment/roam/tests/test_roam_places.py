"""places.py: visits, new places, novelty and the running mean, on vectors small enough to check by hand."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from orion.embodiment.roam.places import Place, PlaceMemory, cosine_distance

T0 = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
MODEL = "siglip-test"


def ids():
    n = iter(range(1, 100))
    return lambda: f"place-{next(n)}"


def test_cosine_distance_by_hand():
    assert cosine_distance([1, 0], [1, 0]) == 0.0
    assert cosine_distance([1, 0], [0, 1]) == 1.0
    assert cosine_distance([1, 0], [-1, 0]) == 2.0
    assert math.isclose(cosine_distance([1, 0], [1, 1]), 1 - 1 / math.sqrt(2))
    with pytest.raises(ValueError):
        cosine_distance([1, 0], [1, 0, 0])
    with pytest.raises(ValueError):
        cosine_distance([0, 0], [1, 0])


def test_first_view_is_a_new_place_with_novelty_one():
    mem = PlaceMemory(threshold=0.25, new_id=ids())
    obs = mem.observe([1.0, 0.0], model=MODEL, at=T0, caption="a hallway", look_sha256="aa")
    assert obs.is_new and obs.novelty == 1.0 and obs.distance is None
    assert (obs.place.place_id, obs.place.visits, obs.place.caption, obs.place.sample_look_sha256) == (
        "place-1", 1, "a hallway", "aa")
    assert len(mem) == 1


def test_a_near_view_is_a_visit_and_moves_the_mean():
    mem = PlaceMemory(threshold=0.25, new_id=ids())
    mem.observe([1.0, 0.0], model=MODEL, at=T0, caption="a hallway", look_sha256="aa")
    # [0.9, 0.1]: cosine 0.9 / sqrt(0.82) = 0.99388, distance 0.00612: under 0.25.
    obs = mem.observe([0.9, 0.1], model=MODEL, at=T0 + timedelta(seconds=3), caption="the same hallway",
                      look_sha256="bb")
    assert not obs.is_new and math.isclose(obs.distance, 1 - 0.9 / math.sqrt(0.82))
    assert math.isclose(obs.novelty, obs.distance)
    p = obs.place
    assert p.place_id == "place-1" and p.visits == 2 and p.last_seen_at == T0 + timedelta(seconds=3)
    assert p.first_seen_at == T0
    # Running mean of two views: ([1, 0] + [0.9, 0.1]) / 2.
    assert p.embedding == pytest.approx((0.95, 0.05))
    # The first caption and sample frame are kept.
    assert p.caption == "a hallway" and p.sample_look_sha256 == "aa"
    third = mem.observe([1.0, 0.2], model=MODEL, at=T0 + timedelta(seconds=6))
    assert third.place.visits == 3
    assert third.place.embedding == pytest.approx(((1 + 0.9 + 1) / 3, (0 + 0.1 + 0.2) / 3))


def test_a_far_view_is_a_new_place_and_its_novelty_is_the_distance_clipped():
    mem = PlaceMemory(threshold=0.25, new_id=ids())
    mem.observe([1.0, 0.0], model=MODEL, at=T0)
    obs = mem.observe([0.0, 1.0], model=MODEL, at=T0)
    assert obs.is_new and obs.place.place_id == "place-2" and obs.novelty == 1.0 and obs.distance == 1.0
    assert len(mem) == 2
    # Opposite of the only place: distance 2, novelty clipped to 1.
    alone = PlaceMemory(threshold=0.25, new_id=ids())
    alone.observe([1.0, 0.0], model=MODEL, at=T0)
    opposite = alone.observe([-1.0, 0.0], model=MODEL, at=T0)
    assert opposite.is_new and opposite.distance == 2.0 and opposite.novelty == 1.0


def test_threshold_decides_visit_or_new():
    view = [1.0, 1.0]  # distance to [1, 0] is 0.2929
    loose = PlaceMemory(threshold=0.30, new_id=ids())
    loose.observe([1.0, 0.0], model=MODEL, at=T0)
    assert not loose.observe(view, model=MODEL, at=T0).is_new
    tight = PlaceMemory(threshold=0.29, new_id=ids())
    tight.observe([1.0, 0.0], model=MODEL, at=T0)
    assert tight.observe(view, model=MODEL, at=T0).is_new


def test_novelty_reads_without_changing_anything():
    mem = PlaceMemory(threshold=0.25, new_id=ids())
    assert mem.novelty([1.0, 0.0], MODEL) == 1.0
    mem.observe([1.0, 0.0], model=MODEL, at=T0)
    assert mem.novelty([1.0, 0.0], MODEL) == 0.0 and len(mem) == 1 and mem.get("place-1").visits == 1


def test_embeddings_of_another_model_or_size_are_never_compared():
    stored = Place(place_id="old", first_seen_at=T0, last_seen_at=T0, visits=5, caption=None,
                   sample_look_sha256=None, embedding=(1.0, 0.0), embedding_model="other-model")
    mem = PlaceMemory([stored], threshold=0.25, new_id=ids())
    obs = mem.observe([1.0, 0.0], model=MODEL, at=T0)
    assert obs.is_new and obs.distance is None and obs.novelty == 1.0
    wide = mem.observe([1.0, 0.0, 0.0], model=MODEL, at=T0)
    assert wide.is_new and wide.distance is None


def test_bad_embeddings_are_refused():
    mem = PlaceMemory(new_id=ids())
    for bad in ([], [0.0, 0.0], [float("nan"), 1.0]):
        with pytest.raises(ValueError):
            mem.observe(bad, model=MODEL, at=T0)
    with pytest.raises(ValueError):
        PlaceMemory(threshold=0.0)
