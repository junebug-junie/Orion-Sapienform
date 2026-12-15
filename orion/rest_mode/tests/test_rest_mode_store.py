from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from redis.exceptions import WatchError

from orion.rest_mode import state as R
from orion.rest_mode import store as S
from orion.schemas.rest_mode import RestModeStateV1

T = datetime(2026, 12, 15, 4, 0, tzinfo=timezone.utc)


def rest(state, host="circe"):
    return R.set_status(state, host, "resting", now=T, by="juniper")


class FakeRedis:
    """Enough of redis.asyncio for one WATCH/MULTI/EXEC. ``race`` runs once, between the read and the write."""

    def __init__(self, raw=None, race=None):
        self.raw, self.race, self.sets, self.fail = raw, race, 0, False

    async def get(self, key):
        if self.fail:
            raise ConnectionError("redis is gone")
        return self.raw

    def pipeline(self, transaction=True):
        return Pipe(self)


class Pipe:
    def __init__(self, r):
        self.r, self.queued = r, None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def watch(self, key):
        self.seen = self.r.raw

    async def get(self, key):
        return self.r.raw

    def multi(self):
        pass

    def set(self, key, value):
        self.queued = value

    async def execute(self):
        if self.r.race:
            self.r.raw, self.r.race = self.r.race, None
        if self.r.raw != self.seen:
            raise WatchError()
        self.r.raw, self.r.sets = self.queued, self.r.sets + 1


def test_update_round_trips_and_writes_nothing_for_no_change():
    r = FakeRedis()
    out = asyncio.run(S.update(r, rest))
    assert S.parse(r.raw) == out and R.status_of(out, "circe") == "resting"
    asyncio.run(S.update(r, rest))
    assert r.sets == 1


def test_a_racing_write_is_kept():
    other = rest(RestModeStateV1(), "hecate").model_dump_json()
    out = asyncio.run(S.update(FakeRedis(race=other), rest))
    assert {h for h in ("circe", "hecate") if R.status_of(out, h) == "resting"} == {"circe", "hecate"}


def test_reader_is_awake_until_it_has_read_and_again_after_redis_is_gone():
    clock = [0.0]
    redis = FakeRedis(rest(RestModeStateV1()).model_dump_json())
    reader = S.RestReader(clock=lambda: clock[0])
    assert reader.resting() == frozenset()
    assert asyncio.run(reader.refresh(lambda: redis)) == {"circe"}
    redis.fail = True
    clock[0] = 30.0
    assert asyncio.run(reader.refresh(lambda: redis)) == {"circe"}, "a blip keeps the last good answer"
    clock[0] = 90.0
    assert asyncio.run(reader.refresh(lambda: redis)) == frozenset()


def test_reader_never_raises():
    def not_connected():
        raise RuntimeError("bus not connected")

    assert asyncio.run(S.RestReader().refresh(not_connected)) == frozenset()
    assert asyncio.run(S.RestReader().refresh(lambda: FakeRedis("{not json"))) == frozenset()
    assert S.RestReader().refresh_sync() == frozenset(), "no url: nothing to read"


def test_a_second_thread_waits_for_the_read_in_flight():
    """orion-sql-writer closes acts on several threads: none may read an empty cache as awake."""
    import threading
    import time
    from types import SimpleNamespace

    raw = rest(RestModeStateV1()).model_dump_json()
    reader = S.RestReader("redis://unused")
    reader._client = SimpleNamespace(get=lambda key: time.sleep(0.2) or raw)
    got = []
    threads = [threading.Thread(target=lambda: got.append(reader.llm_rested(T, T))) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got == [True] * 4
