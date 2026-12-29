"""The body lens cache ticker: atlas in, ids out, UNREAD when the atlas is missing, and the loop around it."""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.body_atlas.model import (
    AtlasSourcesV1, AtlasStatsV1, BodyAtlasV1, OrganV1, PartV1,
)
from app import body_voyage as bv


def _atlas() -> BodyAtlasV1:
    return BodyAtlasV1(
        as_of="2026-12-26T07:14:05+00:00",
        sources=AtlasSourcesV1(catalog_path="x", catalog_channels=1, live=True),
        parts=[
            PartV1(part_id="part:host:athena", name="host:athena", kind="host", status="live", declared=True),
            PartV1(part_id="part:live-pool", name="live-pool", kind="service", status="live", declared=True),
            PartV1(part_id="part:orion-bus", name="orion-bus", kind="service", status="live", declared=True),
        ],
        flows=[],
        organs=[OrganV1(organ_id="organ:dddddddddd", members=["part:live-pool", "part:orion-bus"],
                        hub="part:live-pool", internal_weight=1.0, external_weight=1.0,
                        name="must-not-leak")],
        organ_flows=[],
        stats=AtlasStatsV1(parts_total=3, parts_in_organs=2, hosts=1, transient_parts=0, flows=0,
                           organs=1, singleton_organs=0, modularity=0.4, largest_organ_share=1.0),
    )


def test_refresh_body_lens_cache_writes_clean_cache_and_unread_receipt(monkeypatch, tmp_path):
    monkeypatch.setattr(bv, "_cached_live_atlas", lambda: _atlas())
    ok = bv.refresh_body_lens_cache(tmp_path / "body_lens", self_dir=tmp_path / "self")
    assert ok.status == "ok"
    cache_file = tmp_path / "body_lens" / "atlas_latest.json"
    assert cache_file.is_file()
    assert "must-not-leak" not in cache_file.read_text(encoding="utf-8")

    monkeypatch.setattr(bv, "_cached_live_atlas", lambda: None)
    err = bv.refresh_body_lens_cache(tmp_path / "body_lens", self_dir=tmp_path / "self")
    assert err.status == "unread"
    assert err.atlas is not None  # preserves prior valid atlas with unread status


def _ticker(tmp_path, **over):
    fields = {"body_lens_cache_dir": str(tmp_path / "body_lens"), "body_lens_cache_refresh_sec": 21600.0,
              "reminiscence_ledger_dir": str(tmp_path / "self"), "falkordb_uri": "redis://x", "falkordb_bus_graph": "g"}
    return bv.BodyLensCacheTicker(settings=SimpleNamespace(**{**fields, **over}))


@pytest.fixture
def world(monkeypatch):
    """The live read is faked; the thread pool, the env publish and the file are the real ones."""
    state = {"atlas": _atlas().model_copy(update={"as_of": datetime.now(timezone.utc).isoformat()}), "reads": 0}

    def read():
        state["reads"] += 1
        if isinstance(state["atlas"], Exception):
            raise state["atlas"]
        return state["atlas"]

    monkeypatch.setattr(bv, "_cached_live_atlas", read)
    for key in ("FALKORDB_URI", "FALKORDB_BUS_GRAPH"):
        monkeypatch.setenv(key, "before")  # so whatever the tick publishes is undone after the test
    return state


def test_tick_once_writes_the_file_and_the_line_that_proves_it_ran(world, tmp_path, caplog):
    ticker = _ticker(tmp_path)
    assert ticker._needs_refresh() is True
    with caplog.at_level(logging.INFO, logger="orion.durable_runs.body_voyage"):
        receipt = asyncio.run(ticker.tick_once())
    assert receipt.status == "ok" and ticker.last_status == "ok"
    assert any(m.startswith("body_lens_cache_tick status=ok as_of=") for m in caplog.messages)
    line = json.loads((tmp_path / "body_lens" / "publishes.jsonl").read_text())
    assert line["writer"] == bv.WRITER and line["status"] == "ok"
    assert ticker._needs_refresh() is False  # fresh now
    world["atlas"] = _atlas().model_copy(update={"as_of": (datetime.now(timezone.utc) - timedelta(hours=7)).isoformat()})
    asyncio.run(ticker.tick_once())
    assert ticker._needs_refresh() is True  # older than the six-hour clock


@pytest.mark.parametrize("failure", [None, TypeError("'<' not supported between instances of 'str' and 'NoneType'")])
def test_a_killed_atlas_keeps_the_last_good_body_and_backs_off(world, tmp_path, failure):
    """Orion, PR #5991 review 1 Q6: one bad entry can kill the whole body map (issue #4596's shape)."""
    ticker = _ticker(tmp_path)
    good = asyncio.run(ticker.tick_once())
    world["atlas"] = failure
    bad = asyncio.run(ticker.tick_once())
    assert bad.status == "unread" and "live atlas" in bad.detail
    assert bad.atlas is not None and bad.atlas_as_of == good.atlas_as_of  # not current, and it says from when
    assert ticker._needs_refresh() is False  # no new 200 s rebuild right away
    path = tmp_path / "body_lens" / "atlas_latest.json"
    raw = json.loads(path.read_text())
    raw["written_at"] = (datetime.now(timezone.utc) - timedelta(minutes=31)).isoformat()
    path.write_text(json.dumps(raw))
    assert ticker._needs_refresh() is True


def test_the_loop_ticks_when_needed_survives_an_error_and_stops(world, tmp_path, monkeypatch):
    ticker = _ticker(tmp_path)
    waits = []

    async def go():
        stop = asyncio.Event()
        real = asyncio.wait_for

        async def no_wait(aw, timeout):
            waits.append(timeout)
            if len(waits) == 1:
                monkeypatch.setattr(ticker, "tick_once", real_tick)  # the second pass runs the real tick
                aw.close()
                raise asyncio.TimeoutError
            stop.set()
            return await real(aw, 1)

        real_tick = ticker.tick_once

        async def boom():
            raise RuntimeError("first pass fails")

        monkeypatch.setattr(ticker, "tick_once", boom)
        monkeypatch.setattr(bv.asyncio, "wait_for", no_wait)
        await ticker.run_forever(stop)

    asyncio.run(go())
    assert len(waits) == 2 and waits[0] == 600.0
    assert world["reads"] == 1 and ticker.last_status == "ok"


def test_killed_atlas_over_skewed_cache_leaves_file_untouched_and_backs_off(world, tmp_path):
    """Orion PR #5991 review 2 Q1: skew + killed atlas must not blank the file on disk and must still back off."""
    ticker = _ticker(tmp_path)
    asyncio.run(ticker.tick_once())
    path = tmp_path / "body_lens" / "atlas_latest.json"
    raw = json.loads(path.read_text())
    raw["atlas"]["field_from_another_build"] = 1
    raw["writer_models"] = "olderbuild00/v1"
    skewed = json.dumps(raw)
    path.write_text(skewed)

    world["atlas"] = None
    bad = asyncio.run(ticker.tick_once())
    assert bad.status == "unread"
    assert path.read_text() == skewed  # prior file stays intact on disk
    assert ticker._needs_refresh() is False  # honors unread backoff via publishes.jsonl


def test_tick_once_publishes_pg_dsn_env(world, tmp_path, monkeypatch):
    import os

    monkeypatch.delenv("ORION_MESH_EDGE_PG_DSN", raising=False)
    ticker = _ticker(tmp_path, orion_mesh_edge_pg_dsn="postgresql://orion_readonly@db:5432/conjourney")
    asyncio.run(ticker.tick_once())
    assert os.environ.get("ORION_MESH_EDGE_PG_DSN") == "postgresql://orion_readonly@db:5432/conjourney"


def test_flipping_the_words_switch_does_not_wait_six_hours(world, tmp_path):
    """Orion, PR #6059 review 1 Q10: the kill switch works at the next poll, even while rebuilds fail."""
    (tmp_path / "self").mkdir()
    on = _ticker(tmp_path, body_lens_include_words=True)
    assert asyncio.run(on.tick_once()).words is not None and on._needs_refresh() is False
    off = _ticker(tmp_path, body_lens_include_words=False)
    assert off._needs_refresh() is True
    world["atlas"] = None  # the live atlas cannot be built
    assert asyncio.run(off.tick_once()).words is None
    assert off._needs_refresh() is False  # words are gone, so the ordinary back-off holds again
    world["atlas"] = _atlas().model_copy(update={"as_of": datetime.now(timezone.utc).isoformat()})
    assert asyncio.run(off.tick_once()).words is None and off._needs_refresh() is False
    assert on._needs_refresh() is True  # and turning it back on does not wait either


def test_the_switch_turned_off_over_an_unreadable_file_does_not_wait_for_the_back_off(world, tmp_path):
    """Code review of ffcfcd3157: a writer that follows the log could put the words back in that half hour."""
    (tmp_path / "self").mkdir()
    on, off = _ticker(tmp_path, body_lens_include_words=True), _ticker(tmp_path, body_lens_include_words=False)
    asyncio.run(on.tick_once())
    on._cache_path().write_text("{")
    world["atlas"] = None
    asyncio.run(on.tick_once())  # a failed refresh leaves the file and starts the back-off
    assert on._needs_refresh() is False and off._needs_refresh() is True
    asyncio.run(off.tick_once())
    assert off._needs_refresh() is False  # logged as off: the ordinary back-off holds again
