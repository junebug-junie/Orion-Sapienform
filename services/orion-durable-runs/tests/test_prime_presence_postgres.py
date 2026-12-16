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

from app.prime_presence import PresenceRecorder, record_reads  # noqa: E402
from orion.prime import presence as pres  # noqa: E402
from orion.schemas.presence import PRIME_PRESENCE_KEY  # noqa: E402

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
    raw = None

    async def get(self, key):
        assert key == PRIME_PRESENCE_KEY
        return self.raw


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
        assert await back.look() == 0 and back.missed_total == 40
        redis.raw = pres.first(NOW, 15).model_dump_json()                          # Redis lost it: the count starts at 1 again
        assert await back.look() == 1 and back.missed_total == 40
        (row,) = await rows(pool, "SELECT count(*) n, count(*) FILTER (WHERE body = 'idle') b FROM prime_presence_event")
        assert (row["n"], row["b"]) == (202, 200)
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
        assert got["p:2"]["due_at"] == got["p:2"]["read_at"]                        # never planned before it ran
        (out,) = await rows(pool, (REPO_ROOT / "scripts/analysis/prime_surprise_wait.sql").read_text().replace("%", "%%"))
        assert (out["surprises"], out["read_early"]) == (2, 1) and out["median_wait_s"] < out["median_planned_wait_s"]
    with_db(scenario)
