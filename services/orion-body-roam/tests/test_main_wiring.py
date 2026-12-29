"""main.py joins the parts: what a start reads, what is saved after a roam, and forgetting. The database, the bus and
the outside calls are fakes; everything between them is the real code."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app import main
from app.map_keeper import MapUse, Refusal, Stored
from orion.schemas.physical_body_roam import BodyPlaceReplyV1, BodyPlaceRequestV1, PhysicalBodyRoamSegmentV1
from test_planner_loop import env

T0 = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
MODEL = "siglip-test"


def segment(n: int, ended=None) -> PhysicalBodyRoamSegmentV1:
    at = T0 + timedelta(seconds=3 * n)
    return PhysicalBodyRoamSegmentV1(
        segment_id=f"s{n}", roam_id="roam-1", lease_id="w", seq_no=n, started_by="orion", intent="x", correlation_id="c",
        started_at=at, ended_at=at + timedelta(seconds=3), speed_ceiling=180, driven_share=1.0, shift_px_total=1.0,
        trace=[[t * 250, 60, 160, 80, 10, 0] for t in range(13)], events=[], roam_ended_reason=ended)


def looks(*places: str) -> list[dict]:
    return [dict(decision_id=f"d{n}", roam_id="roam-1", look_taken_at=T0 + timedelta(seconds=3 * n), place_id=p, place_sure=True)
            for n, p in enumerate(places)]


class World:
    """One fake for the store, the map's SQL, the bus and the clients."""

    def __init__(self, monkeypatch, *, up=True):
        self.dsn, self.available, self.why_down, self.closed = "postgres://fake", up, None if up else "down", False
        self.stored = Stored(looks=looks("a", "b"), segments=[segment(0).model_dump()],
                             refusals=[Refusal("refusal-1", (0.0, 1.0), MODEL)])
        self.saved, self.sent, self.handler, self.patterns, self.reads = [], [], None, None, 0
        w = self

        class Hunter:
            def __init__(self, _cfg, *, handler, patterns):
                w.handler, w.patterns = handler, patterns

            async def start_background(self):
                pass

            async def stop(self):
                pass

        class Bus:
            async def connect(self):
                pass

            async def close(self):
                pass

            async def publish(self, channel, msg):
                w.sent.append((channel, msg))

        class Clients:
            def __init__(self, _settings):
                pass

            def __getattr__(self, name):
                async def call(*_a, **_k):
                    return None
                return call

        for name, fake in (("PlaceStore", lambda _dsn: w), ("MapStore", lambda _store: w), ("Clients", Clients),
                           ("OrionBusAsync", lambda **_k: Bus()), ("Hunter", Hunter)):
            monkeypatch.setattr(main, name, fake)
        monkeypatch.setattr(main._settings, "learn_delay_s", 0.0)
        self.store = self

    def open(self):
        return self.stored if self.available else None

    def read(self):
        self.reads += 1
        return self.stored

    def use(self):
        return MapUse(3.0, T0)

    def save_routes(self, rows, *, replace=False):
        self.saved.append(({(r["from_place"], r["did"], r["to_place"]): r["tries"] for r in rows}, replace))

    def holds(self, _place):
        return None

    def learn(self):
        return "no fit"

    def close(self):
        self.closed = True


async def until(what):
    for _ in range(400):
        if what():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("it did not happen in 2 s")


def test_a_start_reads_the_map_and_a_roams_end_reads_it_again(monkeypatch):
    async def go():
        w = World(monkeypatch)
        async with main.lifespan(main.app):
            keeper = main.service.planner.keeper
            await until(lambda: w.saved and keeper.use is not None)
            assert keeper.known and list(keeper.refusals) == ["refusal-1"]
            assert w.saved == [({("a", "left", "b"): 1}, True)]  # the read copy is made whole at a start
            assert set(w.patterns) == {main.STATUS_CHANNEL, main.SEGMENT_CHANNEL, main.PLACE_REQUEST_CHANNEL}
            # The rows say more than memory does: a stretch came late.
            w.stored.looks, w.stored.segments = looks("a", "b", "a"), [segment(0).model_dump(), segment(1).model_dump()]
            await w.handler(env(segment(1, ended="time_up")))
            await until(lambda: len(w.saved) == 2)
            assert w.reads == 1 and w.saved[1] == ({("a", "left", "b"): 1, ("b", "left", "a"): 1}, True)
            await main.service.settle_tasks()
            said = await main.health()
            assert said["map"]["routes"] == 2 and said["map"]["minutes_used"] == 3.0 and said["map"]["refusals"] == 1
        return w

    assert asyncio.run(go()).closed


def test_orions_request_is_answered_from_the_store(monkeypatch):
    async def go():
        w = World(monkeypatch)
        async with main.lifespan(main.app):
            main.service._roam_seen_mono -= 60  # no roam for a while
            await w.handler(env(BodyPlaceRequestV1(request_id="q", correlation_id="c", op="forget", target_id="place-x")))
            await main.service.settle_tasks()
        return [BodyPlaceReplyV1.model_validate(m.payload) for _, m in w.sent]

    (said,) = asyncio.run(go())
    assert (said.ok, said.reason) == (False, "unknown_place")


@pytest.mark.parametrize("dsn", ["postgres://fake", ""])
def test_with_the_database_down_or_not_named_nothing_is_remembered(monkeypatch, dsn):
    async def go():
        w = World(monkeypatch, up=False)
        w.dsn = dsn
        async with main.lifespan(main.app):
            return main.service.planner.keeper.known, w.saved

    assert asyncio.run(go()) == (False, [])


def test_the_log_never_holds_a_picture_address(caplog):
    """httpx logs every address it calls at INFO. A picture's address names what the car saw, and a log line stays."""
    import logging
    from types import SimpleNamespace

    import httpx

    from app.clients import Clients

    async def go():
        s = SimpleNamespace(percept_store_url="http://p/percepts", percept_store_token="", percept_keep_token="k", vision_timeout_s=1)
        await Clients(s, http=httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200)))).drop_percept("ab" * 32)

    with caplog.at_level(logging.INFO):
        asyncio.run(go())
    assert "ab" * 32 not in caplog.text
