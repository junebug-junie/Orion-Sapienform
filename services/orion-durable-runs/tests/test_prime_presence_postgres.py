"""Presence rows, the surprise message and how long a surprise waited, on real Postgres (issue #5156, B4 and B5).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema."""

from __future__ import annotations

import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import REPO_ROOT, pytestmark, with_db  # noqa: E402, F401

from app.prime_presence import PUT_SWITCH_BACK_LUA, PresenceRecorder, record_reads  # noqa: E402
from orion.prime import presence as pres  # noqa: E402
from orion.schemas.presence import PRIME_PRESENCE_KEY, PRIME_PRESENCE_SWITCH_KEY, PrimePresenceSwitchV1  # noqa: E402

NOW = datetime.now(timezone.utc).replace(microsecond=0)
MIGRATION = REPO_ROOT / "services/orion-sql-db/manual_migration_prime_presence_v1.sql"


async def migrate(pool):
    sql = re.sub(r"^--.*$", "", MIGRATION.read_text(), flags=re.M)
    async with pool.connection() as conn:
        for _ in range(2):                               # idempotent
            for s in filter(str.strip, sql.split(";")):
                await conn.execute(s)


async def rows(pool, sql):
    async with pool.connection() as conn:
        return await (await conn.execute(sql)).fetchall()


class Redis:
    raw = switch = None
    between = None  # what Hub writes between the read and the write

    async def get(self, key):
        return {PRIME_PRESENCE_KEY: self.raw, PRIME_PRESENCE_SWITCH_KEY: self.switch}[key]

    async def eval(self, script, n, key, was, new):
        assert (script, n, key) == (PUT_SWITCH_BACK_LUA, 1, PRIME_PRESENCE_SWITCH_KEY)
        self.switch = self.between or self.switch
        if (self.switch or "") != was:
            return 0
        self.switch = new
        return 1


def test_each_change_is_one_row_even_when_every_message_is_lost():
    async def scenario(pool):
        redis = Redis()
        rec = PresenceRecorder(pool, lambda: redis, now=lambda: NOW)
        assert await rec.look() == 0 and "UndefinedTable" in rec.last_error      # before the migration: said, no crash
        await migrate(pool)
        s = pres.first(NOW - timedelta(minutes=3), 15)
        redis.raw = s.model_dump_json()
        assert await rec.look() == 1 and rec.last_error is None
        s = pres.step(s, NOW - timedelta(minutes=2), off=False, thought="prime_thought:a", body="idle")
        s = pres.step(s, NOW - timedelta(minutes=1), off=False, thought=None, body="idle")
        redis.raw = s.model_dump_json()
        assert await rec.look() == 2 and await rec.look() == 0
        assert await PresenceRecorder(pool, lambda: redis, now=lambda: NOW).look() == 0   # a restart stores nothing twice
        got = await rows(pool, "SELECT seq, presence, activation, reason, cause_ref FROM prime_presence_event ORDER BY seq")
        assert [(r["seq"], r["activation"], r["reason"]) for r in got] == [
            (1, "low_activity", "first_start"), (2, "wake", "thought_started"), (3, "low_activity", "thought_ended")]
        assert got[1]["cause_ref"] == "prime_thought:a"
    with_db(scenario)


def test_changes_prime_no_longer_holds_are_counted_as_missed():
    async def scenario(pool):
        await migrate(pool)
        redis = Redis()
        rec = PresenceRecorder(pool, lambda: redis, now=lambda: NOW)
        s = pres.first(NOW, 15)
        redis.raw = s.model_dump_json()
        assert await rec.look() == 1 and rec.missed_total == 0
        for i in range(120):                                                      # 240 changes while this service was down
            s = pres.step(s, NOW, off=False, thought="prime_thought:a", body="idle")
            s = pres.step(s, NOW, off=False, thought=None, body="idle")
        redis.raw = s.model_dump_json()
        back = PresenceRecorder(pool, lambda: redis, now=lambda: NOW)
        assert await back.look() == 200 and back.health()["missed_total"] == 40
        s2 = pres.first(NOW, 15)                                                   # Redis lost it: seq starts at 1 again
        redis.raw = s2.model_dump_json()
        assert await back.look() == 1 and back.missed_total == 40
        for i in range(101):
            s2 = pres.step(s2, NOW, off=False, thought="prime_thought:a", body="idle")
            s2 = pres.step(s2, NOW, off=False, thought=None, body="idle")
        redis.raw = s2.model_dump_json()                                           # 203 in all, 1 stored, 200 held: 2 more lost
        again = PresenceRecorder(pool, lambda: redis, now=lambda: NOW)             # a restart forgets no loss
        assert await again.look() == 200 and again.missed_total == 42
        (row,) = await rows(pool, "SELECT count(*) n, count(*) FILTER (WHERE body = 'idle') b FROM prime_presence_event")
        assert (row["n"], row["b"]) == (402, 400)
    with_db(scenario)


def test_an_older_or_lost_switch_is_put_back_also_when_prime_never_obeyed_it():
    async def scenario(pool):
        await migrate(pool)
        redis, rec = Redis(), None
        rec = PresenceRecorder(pool, lambda: redis, now=lambda: NOW)
        on = PrimePresenceSwitchV1(off=False, at=NOW - timedelta(hours=9), by="hub_page 100.64.0.9")
        off = on.model_copy(update={"off": True, "at": NOW - timedelta(hours=1), "why": "a quiet evening"})
        redis.switch = off.model_dump_json()                                       # pressed while orion-mind was not running
        await rec.look()
        await rec.look()
        assert redis.switch == off.model_dump_json()
        for lost in (on.model_dump_json().encode(), None):                         # an older snapshot, then everything gone
            redis.raw, redis.switch = pres.first(NOW, 15).model_dump_json(), lost
            await rec.look()
            assert PrimePresenceSwitchV1.model_validate_json(redis.switch) == off
            rec.now = lambda: NOW + timedelta(minutes=1)
        click = on.model_copy(update={"at": NOW}).model_dump_json()                # a newer click stays, also one in between
        redis.switch = click
        await rec.look()
        assert redis.switch == click
        redis.switch, redis.between = None, click
        await rec.look()
        assert redis.switch == click and rec.last_error is None
        got = await rows(pool, "SELECT * FROM prime_presence_switch ORDER BY at, kind")
        assert [(r["kind"], r["off"], r["switched_at"]) for r in got] == [
            ("click", True, off.at), ("click", False, NOW), ("put_back", True, off.at), ("put_back", True, off.at)]
        assert (got[0]["switched_by"], got[0]["switched_why"]) == ("hub_page 100.64.0.9", "a quiet evening")
    with_db(scenario)


def test_old_rows_go():
    async def scenario(pool):
        await migrate(pool)
        redis = Redis()
        redis.raw = pres.first(NOW - timedelta(days=200), 15).model_dump_json()
        assert await PresenceRecorder(pool, lambda: redis, retention_days=180, now=lambda: NOW).look() == 1
        assert await rows(pool, "SELECT 1 FROM prime_presence_event") == []
    with_db(scenario)


def test_the_first_read_of_a_surprise_is_stored_beside_the_read_that_was_planned():
    async def scenario(pool):
        await record_reads(pool, ["p:1"], read_at=NOW, due_at=NOW)                # no table yet: the read must not fail
        await migrate(pool)
        async with pool.connection() as conn:
            for i, ago in (("old", 600), ("p:1", 20), ("p:2", 20)):
                await conn.execute(
                    "INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_table, source_ref,"
                    " related_refs, label, payload_json, ingested_at) VALUES (%s, 'd', %s, 'prediction_surprise', 't', %s,"
                    " '{}', 'x', '{}'::jsonb, %s)", (i, NOW, i, NOW - timedelta(seconds=ago)))
        at = NOW - timedelta(seconds=60)
        await record_reads(pool, ["p:1"], read_at=at, due_at=None)                # an older orion-mind: says nothing
        await record_reads(pool, ["old"], read_at=at, due_at=at)
        await record_reads(pool, ["p:1"], read_at=NOW, due_at=NOW + timedelta(seconds=200))   # told early
        await record_reads(pool, ["p:1", "p:2"], read_at=NOW + timedelta(seconds=5), due_at=NOW)  # the usual read
        got = {r["event_id"]: r for r in await rows(pool, "SELECT * FROM prime_surprise_read")}
        assert got["p:1"]["read_at"] == NOW and got["p:1"]["due_at"] == NOW + timedelta(seconds=200)
        assert got["p:2"]["due_at"] == NOW                                         # 5 s later than planned, and stored so
        (out,) = await rows(pool, (REPO_ROOT / "scripts/analysis/prime_surprise_wait.sql").read_text().replace("%", "%%"))
        assert (out["surprises"], out["read_early"], out["late_over_a_minute"]) == (2, 1, 0) and float(out["median_saved_s"]) == 97.5
    with_db(scenario)
