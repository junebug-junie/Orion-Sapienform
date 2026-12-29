"""Free roam (spec 2026-12-25) on real Postgres: the embodied_roam read runs its SQL against the real tables (the
migration file) and gives one event per roam whose last segment was stored inside the window, built from every stored
segment and planner decision of that roam.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")

TZ = "America/Denver"
MIGRATION = REPO_ROOT / "services/orion-sql-db/manual_migration_body_roam_v1.sql"
HOUSE_MAP = REPO_ROOT / "services/orion-sql-db/manual_migration_body_house_map_v1.sql"
LO = datetime(2026, 12, 25, 0, 0, tzinfo=timezone.utc)
HI = LO + timedelta(hours=12)
T = LO + timedelta(hours=1)


def with_db(fn, *, migrate: bool = True, house_map: bool = True):
    from uuid import uuid4

    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    async def go():
        schema = "ts_roam_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
                    "options": f"-c search_path={schema}"}) as pool:
                if migrate:
                    async with pool.connection() as conn:
                        for stmt in re.sub(
                                r"--[^\n]*", "", MIGRATION.read_text() + (HOUSE_MAP.read_text() if house_map else "")).split(";"):
                            if stmt.strip():
                                await conn.execute(stmt, prepare=False)
                await fn(pool)
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
    asyncio.run(go())


async def segment(conn, roam, seq, *, last=None, stored=T, by="orion", stuck=0):
    start = T - timedelta(minutes=5) + timedelta(seconds=20 * seq)
    await conn.execute(
        "INSERT INTO embodied_roam_segment (segment_id, roam_id, lease_id, seq_no, started_by, intent, why,"
        " correlation_id, started_at, ended_at, speed_ceiling, trace, events, driven_share, shift_px_total,"
        " stuck_count, escapes, roam_ended_reason, node, stored_at)"
        " VALUES (%s, %s, 'window:juniper:1', %s, %s, 'find the door', 'I want to see the hall', %s, %s, %s, 180,"
        " %s::jsonb, '[]'::jsonb, 0.75, 30.0, %s, %s, %s, 'hermes', %s)",
        (f"{roam}-s{seq}", roam, seq, by, f"corr-{roam}", start, start + timedelta(seconds=20),
         json.dumps([[0, 150, 150, 80, 30, 1], [1000, 150, 150, 40, 30, 1]]), stuck, stuck, last, stored))


async def decision(conn, roam, n, *, by="kev", chosen="left", outcome="chose", place="p1", new=False):
    await conn.execute(
        "INSERT INTO body_roam_decision (decision_id, roam_id, correlation_id, decided_at, intent, options, chosen_by,"
        " chosen, outcome, place_id, place_is_new)"
        " VALUES (%s, %s, %s, %s, 'find the door', %s::jsonb, %s, %s, %s, %s, %s)",
        (f"brd-{roam}-{n}", roam, f"corr-{roam}", T - timedelta(minutes=5) + timedelta(seconds=3 * n),
         json.dumps([{"option_id": "left", "label": "turn left", "things": ["door"]},
                     {"option_id": "hold", "label": "stop and wait", "things": []}]),
         by, chosen if by == "kev" else None, outcome, place if by == "kev" else None, new if by == "kev" else None))


def test_one_event_per_ended_roam_with_every_segment_and_decision():
    from app.temporal_self_sources import SourceReader

    async def scenario(pool):
        async with pool.connection() as conn:
            # ended inside the window: two segments, three looks
            await segment(conn, "r-done", 0)
            await segment(conn, "r-done", 1, last="time_up", stuck=1)
            await decision(conn, "r-done", 1, new=True)
            await decision(conn, "r-done", 2)
            await decision(conn, "r-done", 3, by="reflex_only", outcome="kev_down")
            # still running: no last segment yet
            await segment(conn, "r-open", 0)
            await decision(conn, "r-open", 1)
            # its last segment was stored after the window
            await segment(conn, "r-late", 0, last="stuck", stored=HI + timedelta(minutes=1))
            # Juniper's roam, no planner rows at all
            await segment(conn, "r-juniper", 0, last="stopped_by_juniper", by="juniper")
        _, events = await SourceReader(pool, TZ).read(LO, HI, ticks=False, kinds=("embodied_roam",))
        by_id = {e.event_id: e for e in events}
        assert set(by_id) == {"embodied_roam:r-done", "embodied_roam:r-juniper"}
        done = by_id["embodied_roam:r-done"]
        assert done.payload["segment_ids"] == ["r-done-s0", "r-done-s1"]
        assert done.payload["decision_ids"] == ["brd-r-done-1", "brd-r-done-2", "brd-r-done-3"]
        assert done.payload["kev_choices"] == {"left": 2} and done.payload["reflex_only"] == {"kev_down": 1}
        assert done.payload["places_new"] == ["p1"] and done.payload["things_seen"] == ["door"]
        assert (done.payload["stuck_count"], done.payload["ended_reason"], done.verdict) == (1, "time_up", "time_up")
        assert done.payload["free_ahead_mean"] == 0.8  # the trace came back as a list, not as text
        assert done.correlation_id == "corr-r-done" and done.source_table == "embodied_roam_segment"
        assert done.label.startswith("I chose to roam for 40 s (find the door); ended: time up; motors on 75% of the time")
        assert "the car steered itself: 3 looks, Kev picked the way 2 times" in done.label
        hers = by_id["embodied_roam:r-juniper"]
        assert hers.label.startswith("Juniper started a roam of my car") and "the planner stored no looks" in hers.label
        # The same window read again gives the same ids: the store's upsert makes it one row.
        _, again = await SourceReader(pool, TZ).read(LO, HI, ticks=False, kinds=("embodied_roam",))
        assert {e.event_id for e in again} == set(by_id)

    with_db(scenario)


def test_the_house_maps_fields_reach_the_line_and_the_embedding_never_does():
    from app.temporal_self_sources import SourceReader

    async def scenario(pool):
        async with pool.connection() as conn:
            await segment(conn, "r-lost", 0, last="time_up")
            for n in range(4):
                await decision(conn, "r-lost", n)
            await conn.execute("UPDATE body_roam_decision SET place_sure = (decision_id = 'brd-r-lost-3'),"
                               " map_state = 'ended_now', look_embedding = '[0.123456]'::jsonb")
        _, (ev,) = await SourceReader(pool, TZ).read(LO, HI, ticks=False, kinds=("embodied_roam",))
        assert ev.payload["lost"] == [{"looks": 3, "from_decision_id": "brd-r-lost-0",
                                       "found_decision_id": "brd-r-lost-3"}]
        assert "did not know where it was for 3 looks, then knew again" in ev.label and "map stopped" in ev.label
        assert "0.123456" not in ev.model_dump_json()

    with_db(scenario)


def test_without_the_house_map_migration_the_roam_reads_as_before():
    from app.temporal_self_sources import SourceReader

    async def scenario(pool):
        async with pool.connection() as conn:
            await segment(conn, "r-old", 0, last="time_up")
            await decision(conn, "r-old", 1)
        _, (ev,) = await SourceReader(pool, TZ).read(LO, HI, ticks=False, kinds=("embodied_roam",))
        assert ev.payload["lost"] is None and ev.payload["map_ended_no_verdict"] is False and "1 look" in ev.label

    with_db(scenario, house_map=False)


def test_no_tables_yet_reads_nothing_and_does_not_fail():
    from app.temporal_self_sources import SourceReader

    async def scenario(pool):
        _, events = await SourceReader(pool, TZ).read(LO, HI, ticks=False, kinds=("embodied_roam",))
        assert events == []

    with_db(scenario, migrate=False)
