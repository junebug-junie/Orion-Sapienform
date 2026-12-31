"""A database that is down when the service starts: tried again until it answers."""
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


def test_the_place_in_memory_wins_over_an_older_stored_copy():
    memory = PlaceMemory()
    old = memory.observe([1.0, 0.0], model="m", at=T0).place
    new = memory.observe([1.0, 0.0], model="m", at=T0).place
    assert (old.visits, new.visits) == (1, 2) and memory.remember([old]) == []
    assert memory.get(old.place_id).visits == 2


def test_a_store_that_comes_up_later_hands_over_what_it_holds():
    stored = _place([1.0, 0.0])
    store, waits, taken = LateStore(3, [stored]), [], []

    async def sleep(s):
        waits.append(s)

    assert store.open() is None  # the start: down
    asyncio.run(ps.keep_opening(store, store.open, taken.append, sleep=sleep))
    assert store.available and waits == [5.0, 10.0, 20.0] and taken == [[stored]]


def test_the_wait_grows_to_a_limit_and_no_url_is_not_retried():
    waits = []

    async def sleep(s):
        waits.append(s)

    late, none = LateStore(12, []), ps.PlaceStore("")
    asyncio.run(ps.keep_opening(late, late.open, lambda _: None, sleep=sleep))
    assert waits[-1] == ps.RETRY_MAX_S and max(waits) == ps.RETRY_MAX_S
    waits.clear()
    asyncio.run(ps.keep_opening(none, none.open, lambda _: None, sleep=sleep))
    assert waits == []
