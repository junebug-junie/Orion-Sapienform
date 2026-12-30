"""The positions Orion has lived by, for Prime (app/prime_positions.py): closed, held back, blind, and a failed read said as one."""
from __future__ import annotations

import asyncio
import logging
import re
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))

from test_admission_runtime_postgres import DSN, with_database
from understanding_world import ROOT, rows

from app import prime_positions as mod
from app.prime_positions import PrimePositionsDesk, build_prime_positions_router, position_arm
from orion import blind_registry
from orion.curiosity import wonder_mine
from orion.schemas.prime_positions import POSITIONS_CHARS, POSITIONS_OFFERED, PRIME_POSITIONS_PATH, positions_that_fit
from orion.sql_migration_drift import auto_apply_refusals, parse_required_by

SQL = ROOT / "services/orion-sql-db"
T0 = datetime(2027, 1, 1, 18, tzinfo=timezone.utc)
NOW = T0 + timedelta(days=40)
HOLDS, SO = "A planted position,\nwith its own line break.", "A planted act."


def stands(so=SO):
    return [{"stand_id": "s1", "version": v, "thread_id": "t1", "question": "q", "move": move, "holds": HOLDS, "because": "", "so": so,
             "created_at": T0 + timedelta(days=day)} for v, move, day in ((1, "first", 0), (2, "keep", 12), (3, "keep", 25))]


MEETINGS = [{"stand_id": "s1", "version": 1, "sitting_id": f"c{n}", "choice_id": f"00000000-0000-0000-0000-00000000000{n}", "orion_says": "fits",
             "second_reading": "fits", "occurred_at": T0 + timedelta(days=day)} for n, day in ((1, 2), (2, 9), (3, 20))]


class Pool:
    def __init__(self, *, stands=(), read_error=None, insert_error=None):
        self.stands, self.read_error, self.insert_error, self.arms, self.asked = list(stands), read_error, insert_error, {}, 0

    @asynccontextmanager
    async def connection(self):
        yield self

    async def execute(self, sql, params=None):
        self.asked += 1
        if "INSERT INTO" in sql:
            if self.insert_error:
                raise self.insert_error
            fresh = params["thought_id"] not in self.arms
            self.arms.setdefault(params["thought_id"], params)
            return Got([{"arm": params["arm"]}] if fresh else [])
        if self.read_error:
            raise self.read_error
        return Got(self.stands if sql == wonder_mine.STANDS_SQL else MEETINGS)


class Got:
    def __init__(self, found):
        self.found = found

    async def fetchall(self):
        return self.found


def salt_for(thought_id, arm):
    return next(s for s in map(str, range(1000)) if position_arm(thought_id, s) == arm)


def ask(pool, thought_id="prime_thought:a", *, arm="shown", test_open=False):
    desk = PrimePositionsDesk(pool, test_open=lambda: test_open, salt=lambda: salt_for(thought_id, arm), now=lambda: NOW)
    return asyncio.run(desk.for_prime(thought_id))


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(wonder_mine, "POSITIONS_OPEN", True)


def test_closed_it_reads_and_writes_nothing():
    pool = Pool(stands=stands())
    assert ask(pool).reason == "switch_off" and pool.asked == 0


def test_an_open_attention_test_holds_it_back_before_any_read(opened):
    pool = Pool(stands=stands())
    assert ask(pool, test_open=True).reason == "attention_test_open" and pool.asked == 0


def test_shown_in_orions_words_or_held_back_and_asked_once(opened, caplog):
    pool = Pool(stands=stands())
    with caplog.at_level(logging.DEBUG):
        shown, held = ask(pool, "a"), ask(pool, "b", arm="held_back")
        again = [ask(pool, t) for t in ("a", "b")]
    assert shown.text == f"- Since 2027-01-01: {HOLDS}\n  And so: {SO}"
    assert held.offered and held.text is None and held.reason is None
    assert [(r.offered, r.reason) for r in again] == [(False, "already_asked")] * 2
    assert {t: r["arm"] for t, r in pool.arms.items()} == {"a": "shown", "b": "held_back"}
    assert all(r["arm"] == position_arm(t, r["salt"]) and r["stand_refs"] == ["s1:3"] for t, r in pool.arms.items())
    assert not [r for r in caplog.records if r.name.startswith("orion")]


def test_nothing_that_is_orions_yet_draws_no_group(opened):
    for found in ([], stands()[:1], stands(so=None)):
        pool = Pool(stands=found)
        assert ask(pool).reason == "none_mine" and pool.arms == {}


def test_the_section_is_bounded_and_a_position_is_whole_or_not_there():
    def mine(n, holds):
        return wonder_mine.Mine(stand_id=f"s{n}", version=1, thread_id="t", question="q", holds=holds, because="", so=SO, since=T0)

    text, kept = positions_that_fit([mine(1, "a" * 700), mine(2, "b" * 900), mine(3, "c" * 600)])
    assert [m.stand_id for m in kept] == ["s1", "s3"] and "b" * 9 not in text and text.endswith("- (1 more left out for length)")
    assert len(text) < POSITIONS_CHARS + 50
    assert positions_that_fit([mine(1, "a" * 2000)]) == ("", [])


def test_one_too_long_to_show_draws_no_group(opened):
    pool = Pool(stands=[{**s, "holds": "a" * 2000} for s in stands()])
    assert ask(pool).reason == "too_long" and pool.arms == {}


@pytest.mark.parametrize("broken, why", [
    ({"read_error": RuntimeError(HOLDS)}, "read_failed"), ({"insert_error": RuntimeError("row (a, held_back)")}, "group_not_stored")])
def test_a_failure_is_said_as_one_and_the_log_holds_no_words_and_no_group(opened, caplog, broken, why):
    got = ask(Pool(stands=stands(), **broken), arm="held_back")
    assert not got.offered and got.reason == why
    assert "RuntimeError" in caplog.text and "held_back" not in caplog.text and "planted" not in caplog.text


def test_a_fifth_is_held_back_and_neither_the_id_nor_another_draw_gives_the_group():
    ids = [f"prime_thought:{n}" for n in range(4000)]
    arms = [position_arm(i, "one") for i in ids]
    assert 0.18 < arms.count("held_back") / 4000 < 0.22
    # The same thought under another salt: the public id and the public code are not enough.
    both = sum(a == b == "held_back" for a, b in zip(arms, (position_arm(i, "two") for i in ids)))
    assert 0.025 < both / 4000 < 0.055, "0.2 x 0.2 when they are independent"
    assert len({PrimePositionsDesk(None).salt() for _ in range(50)}) == 50


def test_the_plan_of_the_report_is_the_share_drawn_here():
    text = (ROOT / "scripts/analysis/prime_position_holdback.py").read_text()
    assert re.search(rf"^HOLDBACK = {mod.HOLDBACK}\b", text, re.M)


def test_migration_is_auto_applicable_and_the_blind_table_has_no_grant_for_orion():
    text = (ROOT / mod.MIGRATION).read_text()
    assert parse_required_by(text).services == ("orion-durable-runs",) and auto_apply_refusals(text) == [] and "GRANT" not in text
    assert blind_registry.hidden_names()["prime_position_arm"] == {"arm", "salt"}
    for path in (ROOT / "scripts/sql").glob("*orion_readonly*.sql"):
        assert "prime_position_arm" not in path.read_text(), path.name


def test_the_route():
    app, held = FastAPI(), {"desk": None}
    app.include_router(build_prime_positions_router(lambda: held["desk"]))
    client = TestClient(app)
    assert client.post(PRIME_POSITIONS_PATH, json={"thought_id": "a"}).status_code == 503
    held["desk"] = PrimePositionsDesk(Pool())
    assert client.post(PRIME_POSITIONS_PATH, json={"thought_id": "a"}).json() == {
        "schema_version": "positions.prime_read.v1", "offered": False, "reason": "switch_off", "text": None}
    assert client.post(PRIME_POSITIONS_PATH, json={}).status_code == 422
    main = (ROOT / "services/orion-durable-runs/app/main.py").read_text()
    assert "build_prime_positions_router(lambda: PrimePositionsDesk(admission.pool)" in main


@pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
def test_from_the_real_tables_to_the_report(opened):
    import importlib.util

    spec = importlib.util.spec_from_file_location("position_holdback", ROOT / "scripts/analysis/prime_position_holdback.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)

    async def scenario(pool, *_):
        async with pool.connection() as conn:
            for name in ("personality_graph_v1", "personality_choice_v1", "wonder_v1", "prime_thought_attention_v1",
                         "prime_thought_attention_reads_v1", "understanding_v1", "understanding_reaches_prime_v1", "prime_reads_positions_v1"):
                await conn.execute((SQL / f"manual_migration_{name}.sql").read_text().replace("CONCURRENTLY ", ""), prepare=False)
            await conn.execute("INSERT INTO wonder_thread (thread_id, kind, words, words_by) VALUES ('t1', 'question', 'q', 'session')")
            await conn.execute("INSERT INTO wonder_sitting (sitting_id, kind, offered, queued_at) SELECT 'c' || n, 'take_a_stand', '[]', now() "
                               "FROM generate_series(1, 3) n")
            for s in stands():
                await conn.execute("INSERT INTO wonder_stand (stand_id, version, thread_id, sitting_id, move, holds, so, created_at) VALUES "
                                   "(%(stand_id)s, %(version)s, %(thread_id)s, 'c1', %(move)s, %(holds)s, %(so)s, %(created_at)s)", s)
            for m in MEETINGS:
                await conn.execute("INSERT INTO personality_choice (choice_id, occurred_at, lane, written_by, alternatives, declined_all) "
                                   "VALUES (%(choice_id)s, %(occurred_at)s, 'reading', 'bus', '[]', true)", m)
                await conn.execute("INSERT INTO wonder_meeting (stand_id, version, sitting_id, choice_id, orion_says, second_reading) VALUES "
                                   "(%(stand_id)s, %(version)s, %(sitting_id)s, %(choice_id)s, 'fits', 'fits')", m)
        two, one = '[{"key": "x"}, {"key": "y"}]', '[{"key": "x"}]'
        for thought, arm, header, options in (("a", "shown", POSITIONS_OFFERED, two), ("b", "held_back", POSITIONS_OFFERED, two),
                                              ("c-one", "shown", POSITIONS_OFFERED, one), ("late", "shown", "YOUR CONCERNS", two)):
            desk = PrimePositionsDesk(pool, test_open=lambda: False, salt=lambda: salt_for(thought, arm), now=lambda: NOW)
            got = await desk.for_prime(thought)
            assert got.offered and (got.text is not None and HOLDS in got.text) == (arm == "shown")
            await rows(pool, "INSERT INTO prime_thought_attention (thought_id, thought_at, line_absent, prime_reads) VALUES (%s, now(), 'x', %s) "
                             "RETURNING thought_id", (thought, [header]))
            await rows(pool, "INSERT INTO personality_choice (choice_id, occurred_at, lane, written_by, alternatives, declined_all) "
                             "VALUES (%s, now(), 'prime', 'bus', %s, true) RETURNING choice_id", (f"prime:{thought}", options))
        found = await rows(pool, report.SQL, {"header": POSITIONS_OFFERED})
        # With one concern on the table a pick is never stored, so its "none" is not compared.
        # One whose answer came too late was drawn and lost: it is in no group, and counted beside them.
        assert sorted((r["thought_id"], r["arm"], r["declined_all"], r["on_offer"]) for r in found) == [
            ("a", "shown", True, True), ("b", "held_back", True, True), ("c-one", "shown", None, True), ("late", "shown", True, False)]
        done = report.readout(found, now=NOW, per_group=1)
        assert done["status"] == "READY" and done["drawn_and_lost"]["shown"] == 1 and done["shown"]["with_choice"] == 1
        [seen] = await rows(pool, report.PROGRESS_SQL)
        said = report.progress(seen["coalesce"])
        assert (said["offered_thoughts"], said["thoughts_with_choice"]) == (3, 2)
    asyncio.run(with_database(scenario))
