"""A finding on Prime's agenda becomes one experience, through the chronicle's own read and write, on real Postgres (issue #5158, task D4).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import REPO_ROOT, pytestmark, with_db  # noqa: E402, F401
from test_prime_agenda_recorder_postgres import NOW, migrate, recorder, rows, saved  # noqa: E402
from test_prime_agenda_recorder_postgres import item as agenda_item  # noqa: E402

from app.relief_store import SURPRISE_SQL  # noqa: E402
from app.temporal_self_chronicle import ChronicleConfig, Chronicler  # noqa: E402
from app.temporal_self_sources import SourceReader  # noqa: E402
from app.temporal_self_store import INSERT_EVENT_SQL, ChronicleStore, ExperienceStore, event_row  # noqa: E402
from orion.prime.hunger import OUTCOME_SURPRISAL_KINDS, SURPRISE_BAR_FLOOR, SURPRISE_BAR_NATS, sentinel_counts  # noqa: E402
from orion.temporal_self import sources as S  # noqa: E402
from orion.temporal_self.arcs import ReducerConfig  # noqa: E402
from orion.temporal_self.sentinel_guard import refusal  # noqa: E402

TZ = "America/Denver"
GRADED = {"forecast": {}, "graded": {"test": "silence", "from": "a", "to": "b"}, "inputs": [{"writer": "x"}], "acts": [], "untraced_acts": [],
          "acts_checked": 3, "acts_found": 0, "acts_untraced": 0, "reason": "3 particular acts checked"}


HALF_GRADED = {"independent": True, "grading_json": {"forecast": {}, "acts_checked": 3, "reason": "3 acts, and not which"}}


async def tables(pool):
    import temporal_self_fixture_db as fdb

    async with pool.connection() as conn:
        for name in ("exploration_v1", "scout_look_v1"):
            for s in fdb.statements((REPO_ROOT / f"services/orion-sql-db/manual_migration_{name}.sql").read_text()):
                await conn.execute(s)
        await conn.execute("INSERT INTO work_chain (chain_id, root_ref, root_kind, started_by_prime, limits_json, state, opened_at)"
                           " VALUES ('c', 'x:1', 'thing', false, '{}', 'open', %s)", (NOW,))
    await migrate(pool)


async def find(pool, finding_id, *, kind="deviation", independent=True, grading=GRADED, nats=4.0, ago=20):
    async with pool.connection() as conn:
        if kind == "deviation":
            await conn.execute(
                "INSERT INTO scout_look (look_id, scout, region_id, upstream, forecast_json, forecast_at, status, surprise_nats, reach, picked_by,"
                " opened_json, grading_json, independent) VALUES (%s, 'organ', 'organ:x', 'u', '{}', %s, 'changed', %s, 1, 'reach', '{}', %s, %s)",
                ("l" + finding_id, NOW, nats, json.dumps(grading) if grading else None, independent))
        await conn.execute(
            "INSERT INTO exploration_finding (finding_id, kind, things, evidence_refs, measure, measure_json, work_id, look_id, chain_id, upstream,"
            " shares_with, found_at) VALUES (%s, %s, '{organ:x}', '{scout_look:l}', %s, %s, 'w', %s, 'c', 'u', '{}', %s)",
            (finding_id, kind, nats, json.dumps({"surprise_nats": nats} if kind == "deviation" else {}),
             "l" + finding_id if kind == "deviation" else None, NOW - timedelta(minutes=ago)))


async def read(pool, lo=NOW - timedelta(hours=1), hi=NOW + timedelta(hours=1)):
    return (await SourceReader(pool, "America/Denver").read(lo, hi, ticks=False, kinds={"exploration_finding"}))[1]


async def store(pool, events):
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.executemany(INSERT_EVENT_SQL, [event_row(e) for e in events])


def test_each_finding_on_the_agenda_is_one_experience_when_its_item_was_stored():
    async def scenario(pool):
        assert await read(pool) == []                                              # no tables yet: the window does not fail
        await tables(pool)
        redis, rec = recorder(pool)
        for f, kw in (("f1", {}), ("f2", {"kind": "gap"}), ("f3", {"independent": None, "grading": None}), ("never_on_it", {})):
            await find(pool, f, **kw)
        redis.raw = saved(agenda_item(1), agenda_item(2, label="the gap"), agenda_item(3),
                          agenda_item(4, kind="request", finding_id=None, request_id="r1"))
        await rec.look()
        got = {e.payload["finding_id"]: e for e in await read(pool)}
        assert sorted(got) == ["f1", "f2", "f3"] and got["f2"].label == "the gap"
        assert (got["f1"].payload["independent"], got["f1"].payload["surprise_nats"]) == (True, 4.0)
        assert got["f3"].payload["independent"] is None and "surprise_kind" not in got["f2"].payload
        assert got["f1"].occurred_at == NOW - timedelta(minutes=20)                # lived then, read when it came on the agenda
        stored = (await rows(pool))[0]["stored_at"]
        assert await read(pool, hi=stored) == [] and len(await read(pool, lo=stored)) == 3

        # A later answer, and the same finding on a new agenda, make no second experience.
        redis.raw = saved(agenda_item(1, rev=2, state="closed", closed_at=NOW, outcome="kept"))
        await rec.look()
        redis.raw = saved(agenda_item(1, epoch="e2"), epoch="e2")
        await rec.look()
        async with pool.connection() as conn:
            await conn.execute("UPDATE prime_agenda_item SET stored_at = stored_at + interval '30 minutes' WHERE epoch = 'e2'")
        assert [e.payload["finding_id"] for e in await read(pool)].count("f1") == 1
        assert await read(pool, lo=stored + timedelta(minutes=1)) == []
    with_db(scenario)


def test_without_the_grant_the_kind_waits_and_the_window_goes_on(caplog):
    async def scenario(pool):
        await tables(pool)
        await find(pool, "f1")
        redis, rec = recorder(pool)
        redis.raw = saved(agenda_item(1))
        await rec.look()
        async with pool.connection() as conn:
            schema = (await (await conn.execute("SELECT current_schema() AS s")).fetchone())["s"]
            role = schema + "_reader"
            await conn.execute(f'CREATE ROLE "{role}"')
            await conn.execute(f'GRANT USAGE ON SCHEMA "{schema}" TO "{role}"')
            await conn.execute(f'GRANT SELECT ON exploration_finding, prime_agenda_item TO "{role}"')

        class AsRole:
            def connection(self):
                return _as(pool, role)

        try:
            with caplog.at_level(logging.WARNING):
                assert await read(AsRole()) == []
            assert "temporal_self_source_waits_for_grant table=scout_look" in caplog.text
            async with pool.connection() as conn:
                await conn.execute(f'GRANT SELECT ON scout_look TO "{role}"')
            assert len(await read(AsRole())) == 1
        finally:
            async with pool.connection() as conn:
                await conn.execute(f'DROP OWNED BY "{role}"')
                await conn.execute(f'DROP ROLE "{role}"')
    with_db(scenario)


class _as:
    def __init__(self, pool, role):
        self.cm, self.role = pool.connection(), role

    async def __aenter__(self):
        self.conn = await self.cm.__aenter__()
        await self.conn.execute(f'SET ROLE "{self.role}"')
        return self.conn

    async def __aexit__(self, *exc):
        await self.conn.execute("RESET ROLE")
        return await self.cm.__aexit__(*exc)


def test_the_store_refuses_a_row_whose_look_does_not_show_it_and_stores_the_rest(caplog):
    async def scenario(pool):
        await tables(pool)
        await find(pool, "good")
        await find(pool, "bad", grading=HALF_GRADED["grading_json"])

        def event(f, **payload):
            e = S.exploration_finding({"finding_id": f, "label": f, "available_at": NOW, "kind": "deviation", "found_at": NOW,
                                       "surprise_nats": 4.0, "independent": True, "acts_checked": 3})
            return e.model_copy(update={"payload": e.payload | payload})

        st = ChronicleStore(pool)
        events = [event("good"), event("bad"), event("gone"), event("unit", surprise_kind="bits", independent=False)]
        await commit(st, events)
        assert [r["event_id"] for r in await rows(pool, "SELECT event_id FROM temporal_self_event")] == ["exploration_finding:good"]
        assert {k.split(":")[1]: why for k, why in st.refused.items()} == {
            "bad": refusal("exploration_finding", {"independent": True}, HALF_GRADED), "gone": "it names no stored look",
            "unit": "surprise_kind is 'bits', not one of surprisal, kl"}
        assert "not complete" in st.refused["exploration_finding:bad"] and caplog.text.count("temporal_self_event_refused") == 3
    with_db(scenario)


def test_a_refused_finding_is_never_folded_and_is_stored_once_when_its_look_shows_it():
    """Through the chronicle itself, step after step: a refused row is never stored, so the late probe finds it again each time."""
    async def scenario(pool):
        await tables(pool)
        await find(pool, "good")
        await find(pool, "bad", grading=HALF_GRADED["grading_json"])
        redis, rec = recorder(pool)
        redis.raw = saved(agenda_item(1, finding_id="good"), agenda_item(2, finding_id="bad"))
        assert await rec.look() == 2
        clock, told = {"now": datetime.now(timezone.utc) + timedelta(minutes=10)}, []
        st = ChronicleStore(pool)
        ch = Chronicler(store=st, reader=SourceReader(pool, TZ), now=lambda: clock["now"],
                        cfg=ChronicleConfig(reducer=ReducerConfig(tz_name=TZ), read_lag_sec=300.0, backfill_days=1),
                        committed=lambda events, now: told.extend(e.event_id for e in events))

        async def steps(n):
            for _ in range(n):
                clock["now"] += timedelta(minutes=2)
                assert (await ch.step())["error"] is None

        while ch.watermark is None or ch.watermark < clock["now"] - timedelta(minutes=5):
            assert (await ch.step())["error"] is None
        await steps(4)
        assert told == ["exploration_finding:good"] and (ch.late_total, ch.health()["events_refused_total"]) == (0, 1)
        async with pool.connection() as conn:
            await conn.execute("UPDATE scout_look SET grading_json = %s WHERE look_id = 'lbad'", (json.dumps(GRADED),))
        await steps(4)
        assert told == ["exploration_finding:good", "exploration_finding:bad"] and (ch.late_total, ch.health()["events_refused"]) == (1, {})
        assert len(await rows(pool, "SELECT event_id FROM temporal_self_event")) == 2
    with_db(scenario)


async def commit(st, events):
    from orion.temporal_self import initial_state
    from orion.temporal_self.arcs import ReducerConfig
    from orion.temporal_self.frame import build_frame

    from app.temporal_self_store import WindowWrite

    cfg = ReducerConfig()
    state = initial_state()
    await st.commit_window(WindowWrite(state=state, watermark=NOW, frame=build_frame(state, NOW, cfg), events=events, now=NOW))


def test_the_hunger_read_the_relief_read_and_the_rule_hold_the_same_road():
    """Design, mesh sentinels, "Hunger": one test for all three. While the road is closed, a new kind of row changes nothing at all."""
    payloads = {"yes": {"independent": True}, "no": {"independent": False}, "unknown": {"independent": None}, "missing": {}, "word": {"independent": "true"}}

    async def scenario(pool):
        async def both(road):
            lo, hi = NOW - timedelta(hours=24), NOW + timedelta(minutes=1)
            got, skipped, _, _ = await ExperienceStore(pool).hunger_inputs(
                lo=lo, as_of=hi, own_kinds=["prime_thought"], bar=SURPRISE_BAR_FLOOR, outcome_kinds=OUTCOME_SURPRISAL_KINDS,
                juniper_lo=lo, sentinel_road=road)
            async with pool.connection() as conn:
                relief = await (await conn.execute(SURPRISE_SQL, {
                    "lo": lo, "hi": hi, "bar": SURPRISE_BAR_NATS, "own": ["prime_thought"], "sentinel_road": road,
                    "registered": ["prediction_surprise", "exploration_finding"], "outcome_kinds": sorted(OUTCOME_SURPRISAL_KINDS)})).fetchall()
            return [r["event_id"] for r in got], sorted(r["surprise_nats"] for r in relief), skipped

        async def put(event_id, kind, payload, nats):
            async with pool.connection() as conn:
                await conn.execute(
                    "INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_table, source_ref, related_refs, label,"
                    " payload_json, surprise_nats) VALUES (%s, 'd', %s, %s, 't', 'r', '{}', 'x', %s, %s)",
                    (event_id, NOW, kind, json.dumps(payload), nats))

        await put("p:1", "prediction_surprise", {}, 3.0)
        before = await both(False)
        assert before == (["p:1"], [3.0], {"not_surprisal": 0, "own_thought": 0, "own_pursuit": 0, "output_used": 0, "sentinel": 0})
        for i, (name, extra) in enumerate(payloads.items()):
            await put(name, "exploration_finding", {"surprise_kind": "surprisal"} | extra, 9.0 + i)
        closed = await both(False)
        assert closed[:2] == before[:2] and closed[2] == before[2] | {"sentinel": len(payloads)}
        opened = await both(True)
        assert opened == (["yes", "p:1"], [3.0, 9.0], before[2] | {"sentinel": len(payloads) - 1})
        for road in (False, True):
            ids = (await both(road))[0]
            assert {n for n, extra in payloads.items() if sentinel_counts("exploration_finding", extra, road)} == set(ids) - {"p:1"}
        assert sentinel_counts("prediction_surprise", {}, False)
    with_db(scenario)


@pytest.mark.parametrize("road", [False, True])
def test_the_hunger_body_says_the_road_is_open_and_is_silent_while_it_is_closed(monkeypatch, road):
    """An orion-mind from before the field refuses a body that carries it, so a closed road sends the body of today."""
    import asyncio

    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    import app.main as main

    class Store:
        async def hunger_inputs(self, **kw):
            assert kw["sentinel_road"] is road
            return [], {"not_surprisal": 0, "own_thought": 0}, [], None

    monkeypatch.setattr(main, "_now_store", lambda: Store())
    monkeypatch.setattr(main, "_settings", SimpleNamespace(sentinel_hunger_road=road))
    body = asyncio.run(main.hunger_inputs_body("prime"))
    assert body.get("sentinel_hunger_road") == (True if road else None) and ("sentinel_hunger_road" in body) is road


def test_the_live_check_judges_the_rows_the_store_would_refuse():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import check_sentinel_guard_live as check

    async def scenario(pool):
        async def run():
            got = {}
            for name in ("TABLE_SQL", "UNITS_SQL", "CLAIMS_SQL"):
                async with pool.connection() as conn:
                    schema = (await (await conn.execute("SELECT current_schema() AS s")).fetchone())["s"]
                    sql = getattr(check, name)
                    got[sql] = [r["json_build_object"] for r in await (await conn.execute(sql.replace("public.", f'"{schema}".'))).fetchall()]
            return check.main(lambda sql: got[sql])

        await tables(pool)
        assert await run() == 1                                                    # no row seen is not a pass
        await find(pool, "good")
        await find(pool, "bad", independent=None)
        ok = S.exploration_finding({"finding_id": "good", "label": "g", "available_at": NOW, "kind": "deviation", "found_at": NOW,
                                    "surprise_nats": 4.0, "independent": True, "acts_checked": 3})
        await store(pool, [ok])
        assert await run() == 0
        wrong = ok.model_copy(update={"event_id": "exploration_finding:bad", "payload": ok.payload | {"finding_id": "bad"}})
        await store(pool, [wrong])
        assert await run() == 1
        async with pool.connection() as conn:
            await conn.execute("UPDATE temporal_self_event SET payload_json = payload_json || '{\"independent\": false}' WHERE event_id LIKE '%bad'")
        assert await run() == 0
        async with pool.connection() as conn:
            await conn.execute("UPDATE temporal_self_event SET payload_json = payload_json || '{\"surprise_kind\": \"bits\"}' WHERE event_id LIKE '%bad'")
        assert await run() == 1

        def view(sql):
            return [{"relkind": "v", "rows": 5}]

        assert check.main(view) == 1
    with_db(scenario)
