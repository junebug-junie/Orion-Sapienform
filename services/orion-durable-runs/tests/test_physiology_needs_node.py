"""needs-not-cost Patch 1: the physiology node puts the need vector on the state; the reader's reads fail one by one."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from app.needs_reader import NeedsReader  # noqa: E402
from orion.prime import intention as it  # noqa: E402
from orion.prime.block import PRIME_STATE_KEY  # noqa: E402
from orion.prime.state import PrimeConcernV1, PrimeStateV1  # noqa: E402
from orion.schemas.physiology import PhysiologyConstraintReadingV1, PhysiologyNeedsV1, PhysiologyStateV1  # noqa: E402
from test_physiology_node import World, tick  # noqa: E402

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)


class FakeRedis:
    def __init__(self, data):
        self.data = data

    async def get(self, key):
        if isinstance(self.data, Exception):
            raise self.data
        return self.data.get(key)


def state_with(*constraints):
    return PhysiologyStateV1(tick_id="t", generated_at=NOW, constraints=list(constraints))


def heat(level):
    return PhysiologyConstraintReadingV1(constraint="heat", unit="c", level=level, budget=31.0, source_at=NOW)


def prime_json(*concerns):
    return PrimeStateV1(concerns=list(concerns)).model_dump_json()


def promise(cid, who=None, hours_ago=1.0):
    t = NOW - timedelta(hours=hours_ago)
    return PrimeConcernV1(concern_id=cid, text="a promise", opened_at=t, last_evidence_at=t, event_ref=f"turn:{cid}",
                          turn_who=who)


def reader(redis, *, hunger=None, events=None, learning=None, url="http://prediction"):
    async def hunger_fn():
        if isinstance(hunger, Exception):
            raise hunger
        return hunger

    async def events_fn():
        return events or {"wants": []}

    def get_json(u, timeout):
        if isinstance(learning, Exception):
            raise learning
        return learning
    return NeedsReader(redis_getter=lambda: redis, hunger_inputs=hunger_fn, event_wants=events_fn,
                       prediction_url=url, get_json=get_json)


def test_reader_reads_every_source_and_counts_origins():
    times = [(NOW - timedelta(hours=1 + 10 * i)).isoformat() for i in range(31)]
    r = reader(FakeRedis({PRIME_STATE_KEY: prime_json(promise("a", "chat_juniper"), promise("b", "curiosity"))}),
               hunger={"as_of": NOW.isoformat(), "surprises": [], "juniper": {"message_times": times}},
               learning={"as_of": "2026-12-09", "series": [{"series_id": "office.temp_c", "direction": "flat"}]})
    out = asyncio.run(r(NOW, state_with(heat(29.0))))
    assert isinstance(out, PhysiologyNeedsV1)
    by = {n.need: n for n in out.needs}
    assert by["horizon"].deficit == 0.0 and by["surprise"].deficit == 0.0 and by["learning"].deficit == 0.0
    assert by["connection"].deficit == 0.0 and by["heat"].deficit == 0.0
    assert by["energy"].no_reading == "no_reading"                  # no energy reading on this state
    assert out.unread == 1 and out.drive == 0.0
    assert out.concern_origins == {"promise:chat_juniper": 1, "promise:curiosity": 1}


def test_each_failed_read_is_one_unread_need_never_zero():
    r = reader(FakeRedis(ConnectionError("redis down")), hunger=RuntimeError("pg down"),
               learning=OSError("prediction down"))
    out = asyncio.run(r(NOW, state_with(heat(32.5))))
    by = {n.need: n for n in out.needs}
    for name in ("horizon", "surprise", "connection", "learning"):
        assert by[name].deficit is None and by[name].no_reading == "unread", name
    assert out.concern_origins is None
    assert by["heat"].deficit == pytest.approx(0.5) and out.drive == pytest.approx(0.5)
    assert r.counts["prime_unread"] == 1 and r.counts["hunger_unread"] == 1 and r.counts["learning_unread"] == 1


def test_horizon_reads_prime_state_with_or_without_an_intentions_key():
    old = promise("a", "chat_juniper", hours_ago=60.0)               # 60 h of a 72 h promise: drive 0.67
    raw = {PRIME_STATE_KEY: prime_json(old)}
    assert asyncio.run(reader(FakeRedis(raw))(NOW, state_with())).needs[0].deficit > 0.6
    intentions = it.PrimeIntentionsStateV1.model_validate({"open": []})
    raw[it.INTENTIONS_KEY] = intentions.model_dump_json()
    # (no open intention: unchanged)
    assert asyncio.run(reader(FakeRedis(raw))(NOW, state_with())).needs[0].deficit > 0.6


def test_reads_are_cached_between_ticks():
    calls = {"n": 0}

    async def hunger_fn():
        calls["n"] += 1
        return {"surprises": [], "juniper": {"message_times": []}}

    r = NeedsReader(redis_getter=lambda: None, hunger_inputs=hunger_fn, event_wants=None, prediction_url="")
    asyncio.run(r(NOW, state_with()))
    asyncio.run(r(NOW + timedelta(seconds=120), state_with()))
    assert calls["n"] == 1
    asyncio.run(r(NOW + timedelta(seconds=400), state_with()))
    assert calls["n"] == 2


def test_node_puts_needs_on_the_published_state_and_a_failure_costs_only_the_needs():
    w = World()

    async def read_needs(now, model):
        return PhysiologyNeedsV1(needs=[], drive=0.25, unread=6)

    d = w.driver(read_needs=read_needs)
    tick(d)
    assert w.states[-1].needs is not None and w.states[-1].needs.drive == 0.25
    json.loads(w.states[-1].model_dump_json())

    w2 = World()

    async def broken(now, model):
        raise ValueError("bug")

    d2 = w2.driver(read_needs=broken)
    tick(d2)
    assert w2.states[-1].needs is None and "needs_failed" in w2.states[-1].warnings
    assert w2.states[-1].constraints                                   # the body readings still landed
