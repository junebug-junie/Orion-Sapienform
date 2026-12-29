"""The house map on a made-up house: two rooms that look the same, joined by a hall.

        room A  <- right -  hall  - left ->  room B      (A and B look the same to the camera)
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.embodiment.roam import house_map as hm
from orion.embodiment.roam.places import PlaceMemory

T0 = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
HALL, ROOM, ATTIC = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]
MOTORS = {hm.LEFT: (60, 120), hm.RIGHT: (120, 60), hm.STRAIGHT: (100, 100), hm.BACK: (-100, -100), hm.NONE: (0, 0)}


def segment(did, *, start=T0, seconds=3.0, events=(), roam="r1"):
    l, r = MOTORS[did]
    return {"roam_id": roam, "started_at": start, "ended_at": start + timedelta(seconds=seconds),
            "trace": [[int(i * 250), l, r, 80, 10, 0] for i in range(int(seconds * 4) + 1)], "events": list(events)}


class House:
    """Drives the car through looks and learns each step at once."""

    def __init__(self):
        ids = iter(f"p{i}" for i in range(1000))
        self.places, self.routes = PlaceMemory(new_id=lambda: next(ids)), hm.Routes()
        self.finder, self.n = hm.Finder(self.places, self.routes), 0

    def go(self, did, view, *, trouble=False):
        before, sure = self.finder.here, self.finder.sure
        w = self.finder.look(view, model="m", at=T0 + timedelta(seconds=3 * self.n), did=did)
        self.n += 1
        if before is not None:
            self.routes.add(hm.Step("d", "r1", before, w.seen.place.place_id, did, trouble, 3.0,
                                    learn=sure and w.sure and did in hm.WAYS))
        return w

    def learn_room_a(self, times=4):
        self.go(None, HALL)
        for _ in range(times):
            self.go(hm.RIGHT, ROOM)
            self.go(hm.BACK, HALL)
        return self.finder.here


def test_two_rooms_that_look_the_same_stay_apart():
    h = House()
    hall = h.learn_room_a()
    room_a = h.go(hm.RIGHT, ROOM).seen.place.place_id
    h.go(hm.BACK, HALL)
    first = h.go(hm.LEFT, ROOM)
    assert first.twin_of == room_a and first.seen.is_new and first.seen.place.place_id != room_a
    room_b = first.seen.place.place_id
    for _ in range(3):
        assert h.go(hm.BACK, HALL).seen.place.place_id == hall
        assert h.go(hm.LEFT, ROOM).seen.place.place_id == room_b
    h.go(hm.BACK, HALL)
    back_in_a = h.go(hm.RIGHT, ROOM)
    assert back_in_a.seen.place.place_id == room_a and back_in_a.sure
    assert len(h.places) == 3


def test_the_old_place_memory_does_not_keep_them_apart():
    places = PlaceMemory()
    a = places.observe(ROOM, model="m", at=T0).place.place_id
    places.observe(HALL, model="m", at=T0)
    assert places.observe(ROOM, model="m", at=T0).place.place_id == a


def test_a_known_room_is_not_doubled_without_reason():
    h = House()
    h.learn_room_a(times=2)  # two arrivals are not enough to say that the room lies only to the right
    assert h.go(hm.LEFT, ROOM).twin_of is None and len(h.places) == 2


def test_a_car_that_was_carried_makes_no_route_and_is_not_sure():
    h = House()
    h.learn_room_a()
    steps = h.routes.steps
    w = h.go(hm.NONE, ROOM)
    assert w.carried and not w.sure and h.finder.unsure_run == 1
    assert h.routes.steps == steps


def test_a_new_roam_starts_with_no_belief():
    h = House()
    h.learn_room_a()
    h.finder.start()
    assert h.finder.guess(["left", "ahead"]) == {} and h.finder.history("left") is None


def test_an_unsure_look_does_not_move_what_the_place_looks_like():
    h = House()
    h.learn_room_a()
    room = h.go(hm.RIGHT, ROOM).seen.place
    h.go(hm.BACK, HALL)
    h.go(hm.NONE, [0.1, 1.0, 0.0])  # carried into the room
    after = h.places.get(room.place_id)
    assert after.embedding == room.embedding and after.visits == room.visits + 1


# ---------------------------------------------------------------- steps from the trace
@pytest.mark.parametrize("did", [hm.LEFT, hm.RIGHT, hm.STRAIGHT, hm.BACK, hm.NONE])
def test_the_way_comes_from_the_motors(did):
    d = hm.Drive()
    d.add(segment(did))
    t = T0.timestamp()
    assert hm.way_driven(d.samples, t, t + 3.0) == did


def test_a_hole_in_the_trace_is_not_a_way():
    d = hm.Drive()
    d.add(segment(hm.LEFT, seconds=1.0))
    t = T0.timestamp()
    assert hm.way_driven(d.samples, t, t + 3.0) is None


def test_trouble_belongs_to_the_step_it_happened_in():
    d, t = hm.Drive(), T0.timestamp()
    d.add(segment(hm.STRAIGHT, seconds=6.0, events=[[4000, "stuck", ""], [100, "steer", ""]]))
    a, b, c = (hm.LookAt(x, "r1", t + s, p, True) for x, s, p in (("a", 0, "p"), ("b", 3, "q"), ("c", 6, "q")))
    assert not hm.step_between(a, b, d).trouble and hm.step_between(b, c, d).trouble


def rows(*places, sure=True):
    return [{"decision_id": f"d{i}", "roam_id": "r1", "look_taken_at": T0 + timedelta(seconds=3 * i), "place_id": p,
             "place_sure": sure} for i, p in enumerate(places)]


def test_routes_are_rebuilt_from_stored_rows():
    routes = hm.rebuild(rows("hall", "room", "room"), [segment(hm.RIGHT, seconds=6.0)])
    assert set(routes.rows) == {("hall", hm.RIGHT, "room"), ("room", hm.RIGHT, "room")}
    assert routes.rows[("hall", hm.RIGHT, "room")].seconds_p50 == 3.0


def test_looks_from_before_the_map_and_forgotten_looks_teach_nothing():
    old = [{**r, "place_sure": None} for r in rows("hall", "room")]
    assert hm.rebuild(old, [segment(hm.RIGHT)]).steps == 0
    forgotten = rows("hall", None, "room")
    assert hm.rebuild(forgotten, [segment(hm.RIGHT, seconds=6.0)]).steps == 0


# ---------------------------------------------------------------- the guess
def test_a_guess_is_made_for_each_way_and_moves_with_what_happened():
    h = House()
    h.learn_room_a(times=30)
    g = h.finder.guess(["left", "ahead", "right", "hold"])
    assert set(g) == {"left", "ahead", "right"}
    room = next(p.place_id for p in h.places.places() if p.embedding == tuple(ROOM))
    chance = lambda o: dict(map(tuple, g[o]["next"])).get(room, 0.0)
    assert chance("right") > chance("left") and g["right"]["tries"] == 30 and g["left"]["tries"] == 0


def test_the_chances_of_the_next_place_add_up_to_one():
    h = House()
    h.learn_room_a()
    h.go(hm.STRAIGHT, ATTIC)
    ids = [p.place_id for p in h.places.places()] + [hm.NEW]
    for did in (*hm.WAYS, None):
        assert sum(h.routes.chance(h.finder.here, did, i, k=4.0) for i in ids) == pytest.approx(1.0)


def test_trouble_lowers_the_chance_of_no_trouble():
    h = House()
    h.go(None, HALL)
    for _ in range(40):
        h.go(hm.LEFT, HALL, trouble=True)
        h.go(hm.RIGHT, HALL)
    assert h.routes.no_trouble(h.finder.here, hm.LEFT) < h.routes.no_trouble(h.finder.here, hm.RIGHT) - 0.1


def test_kev_reads_counts_and_never_a_chance():
    h = House()
    h.learn_room_a()
    assert h.finder.history("right") == "driven this way from here 4 times, trouble 0"
    assert h.finder.history("left") == "never driven this way from here"
    assert h.finder.history("hold") is None


def test_the_search_finds_what_a_full_scan_finds_also_when_stretches_come_out_of_order():
    import random

    rng, d, t = random.Random(3), hm.Drive(), T0.timestamp()
    segs = [dict(started_at=T0 + timedelta(seconds=30 * n), ended_at=T0 + timedelta(seconds=30 * n + 30), events=[],
                 trace=[[j * 250, rng.choice([0, 60, 160]), rng.choice([0, 60, 160]), 80, 10, 0] for j in range(121)])
            for n in range(8)]
    rng.shuffle(segs)
    for s in segs:
        d.add(s)
    for _ in range(300):
        start = t + rng.uniform(-5, 240)
        end = start + rng.uniform(0.1, 8)
        assert d.way(start, end) == hm.way_driven(d.samples, start, end)
