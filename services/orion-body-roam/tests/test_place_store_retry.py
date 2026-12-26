"""A database that is down when the service starts: tried again until it answers, and no place is lost."""
from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timezone

import pytest

from app import place_store as ps
from orion.embodiment.roam.places import PlaceMemory

T0 = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


class LateStore(ps.PlaceStore):
    """Down for the first tries, then holds one place."""

    def __init__(self, down_for: int, stored):
        super().__init__("postgresql://x@nowhere/none")
        self.down_for, self.stored, self.tries, self.saved = down_for, stored, 0, []

    def connect(self):
        self.tries += 1
        up = self.tries > self.down_for
        self.engine, self.why_down = (object(), None) if up else (None, "OperationalError: refused")

    def load_places(self):
        return list(self.stored)

    def save_place(self, place):
        self.saved.append(place.place_id)


def _place(vector):
    return PlaceMemory().observe(vector, model="m", at=T0).place


def test_a_plain_postgres_url_finds_an_installed_driver():
    """Live 2026-12-25: SQLAlchemy 2.1 opened postgresql:// with psycopg, which this image does not have."""
    store = ps.PlaceStore("postgresql://orion_body_roam:x@127.0.0.1:1/none")
    store.connect()
    assert store.why_down.startswith("OperationalError"), store.why_down


def test_the_store_comes_up_later_and_both_sets_of_places_are_kept():
    stored = _place([1.0, 0.0])
    store, memory, waits = LateStore(3, [stored]), PlaceMemory(), []

    async def sleep(s):
        waits.append(s)

    async def go():
        assert store.open() is None  # the start: down
        made = memory.observe([0.0, 1.0], model="m", at=T0).place  # a roam goes on without it
        await ps.keep_opening(store, memory, sleep=sleep)
        return made

    made = asyncio.run(go())
    assert store.available and waits == [5.0, 10.0, 20.0]
    assert {p.place_id for p in memory.places()} == {stored.place_id, made.place_id}
    assert store.saved == [made.place_id]
    # The stored place is known again.
    assert memory.observe([1.0, 0.0], model="m", at=T0).place.place_id == stored.place_id


def test_the_wait_grows_to_a_limit_and_no_url_is_not_retried():
    waits = []

    async def sleep(s):
        waits.append(s)

    asyncio.run(ps.keep_opening(LateStore(12, []), PlaceMemory(), sleep=sleep))
    assert waits[-1] == ps.RETRY_MAX_S and max(waits) == ps.RETRY_MAX_S
    waits.clear()
    asyncio.run(ps.keep_opening(ps.PlaceStore(""), PlaceMemory(), sleep=sleep))
    assert waits == []


def test_a_table_that_cannot_be_read_is_down_and_not_a_crash():
    class Unreadable(LateStore):
        def connect(self):
            super().connect()
            self.engine = type("E", (), {"dispose": lambda self: None})()

        def load_places(self):
            raise PermissionError("denied")

    store = Unreadable(0, [])
    assert store.open() is None and not store.available and "PermissionError" in store.why_down


def test_a_save_that_hangs_does_not_collect_threads(monkeypatch):
    monkeypatch.setattr(ps, "SAVE_TURN_WAIT_S", 0.01)
    inside, let_go = threading.Event(), threading.Event()

    class Engine:
        def begin(self):
            inside.set()
            let_go.wait(5)
            raise OSError("gone")

    store = ps.PlaceStore("postgresql://x@nowhere/none")
    store.engine, store.why_down = Engine(), None

    def first():
        with pytest.raises(OSError):
            store.save_place(_place([1.0, 0.0]))

    t = threading.Thread(target=first)
    t.start()
    assert inside.wait(5)
    with pytest.raises(RuntimeError, match="has not finished"):
        store.save_place(_place([0.0, 1.0]))
    let_go.set()
    t.join(5)
    with pytest.raises(OSError):  # the turn was given back
        store.save_place(_place([0.0, 1.0]))


def test_a_visit_while_the_unsaved_places_are_written_is_not_written_back_older():
    memory = PlaceMemory()
    first = memory.observe([1.0, 0.0], model="m", at=T0).place
    second = memory.observe([0.0, 1.0], model="m", at=T0).place

    class Visited(LateStore):
        def save_place(self, place):
            if not self.saved:  # during the first save, the planner sees the other place again
                memory.observe([0.0, 1.0], model="m", at=T0)
            self.saved.append((place.place_id, place.visits))

    async def sleep(_s):
        return None

    store = Visited(0, [])
    asyncio.run(ps.keep_opening(store, memory, sleep=sleep))
    assert store.saved == [(first.place_id, 1), (second.place_id, 2)] and store.late_saves_ok == 2


def test_the_place_in_memory_wins_over_an_older_stored_copy():
    memory = PlaceMemory()
    old = memory.observe([1.0, 0.0], model="m", at=T0).place
    new = memory.observe([1.0, 0.0], model="m", at=T0).place
    assert (old.visits, new.visits) == (1, 2) and memory.remember([old]) == []
    assert memory.get(old.place_id).visits == 2


def test_a_save_that_fails_when_the_database_comes_back_is_counted():
    memory = PlaceMemory()
    memory.observe([1.0, 0.0], model="m", at=T0)

    class Failing(LateStore):
        def save_place(self, place):
            raise RuntimeError("the database went away again")

    async def sleep(_s):
        return None

    store = Failing(0, [])
    asyncio.run(ps.keep_opening(store, memory, sleep=sleep))
    assert (store.late_saves_ok, store.late_saves_failed) == (0, 1)  # /health adds them to place_saves
