"""Prime's agenda items as rows, on real Postgres (issue #5158).

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema."""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import REPO_ROOT, pytestmark, with_db  # noqa: E402, F401

from app.prime_agenda import COLUMNS, AgendaRecorder  # noqa: E402
from orion.schemas.agenda import PRIME_AGENDA_KEY, PRIME_AGENDA_KIND, AgendaDirectionV1, AgendaItemV1, PrimeAgendaV1  # noqa: E402

NOW = datetime.now(timezone.utc).replace(microsecond=0)
MIGRATION = REPO_ROOT / "services/orion-sql-db/manual_migration_prime_agenda_v1.sql"


async def migrate(pool):
    import temporal_self_fixture_db as fdb

    async with pool.connection() as conn:
        for _ in range(2):                               # idempotent
            for s in fdb.statements(MIGRATION.read_text()):
                await conn.execute(s)


async def rows(pool, sql="SELECT * FROM prime_agenda_item ORDER BY epoch, n"):
    async with pool.connection() as conn:
        return await (await conn.execute(sql)).fetchall()


class Redis:
    raw = None

    async def get(self, key):
        assert key == PRIME_AGENDA_KEY
        return self.raw


def item(n, rev=1, epoch="e1", **kw):
    return AgendaItemV1(**{"item_id": f"{epoch}-{n}", "epoch": epoch, "n": n, "rev": rev, "kind": "finding", "finding_id": f"f{n}",
                           "owner": "prime", "refs": ["want:a"], "linked_refs": ["want:b"], "opened_at": NOW,
                           "due_at": NOW + timedelta(hours=72), "label": f"finding {n}"} | kw)


def saved(*items, epoch="e1", opened=None):
    return PrimeAgendaV1(epoch=epoch, as_of=NOW, items=list(items),
                         items_opened=opened if opened is not None else max((i.n for i in items), default=0)).model_dump_json()


def recorder(pool):
    redis = Redis()
    return redis, AgendaRecorder(pool, lambda: redis)


def test_an_item_the_table_does_not_take_holds_back_no_other_and_is_said():
    async def scenario(pool):
        await migrate(pool)
        redis, rec = recorder(pool)
        redis.raw = saved(item(1, label="a\x00b"), item(2))                        # Postgres text cannot hold a NUL
        assert await rec.look() == 1 and [r["n"] for r in await rows(pool)] == [2]
        assert "DataError" in rec.health()["items_refused"]["e1-1"] and rec.last_error is None
        redis.raw = saved(item(1, rev=2), item(2))
        assert await rec.look() == 1 and rec.health()["items_refused"] == {}
    with_db(scenario)


def test_each_changed_item_is_one_row_that_holds_its_last_state():
    async def scenario(pool):
        redis, rec = recorder(pool)
        redis.raw = saved(item(1), item(2))
        assert await rec.look() == 0 and "UndefinedTable" in rec.last_error      # before the migration: said, no crash
        await migrate(pool)
        assert await rec.look() == 2 and rec.last_error is None and await rec.look() == 0
        first = (await rows(pool))[0]
        assert {c: first[c] for c in COLUMNS} == item(1).model_dump(include=set(COLUMNS))
        answered = AgendaDirectionV1.model_validate({"direction_id": "d1", "action": "keep", "by": "prime", "at": NOW, "applies_to": ["want:a"],
                                                     "reason": "worth keeping"})
        redis.raw = saved(item(1, rev=3, state="answered", closed_at=NOW, outcome="kept", direction=answered), item(2))
        assert await rec.look() == 1
        got = (await rows(pool))[0]
        assert (got["rev"], got["state"], got["outcome"], got["direction"]["direction_id"]) == (3, "answered", "kept", "d1")
        assert got["stored_at"] == first["stored_at"]                              # the chronicle reads by the first time
        assert rec.health() == {"look_sec": 60.0, "agenda_held": True, "stored_total": 3, "missed_total": 0, "end_unknown_total": 0,
                                "items_refused": {}, "last_error": None}
    with_db(scenario)


def test_an_older_rev_never_writes_over_a_newer_one_also_after_a_restart():
    async def scenario(pool):
        await migrate(pool)
        redis, rec = recorder(pool)
        redis.raw = saved(item(1, rev=5, label="new"))
        assert await rec.look() == 1
        for same_process in (rec, AgendaRecorder(pool, lambda: redis)):
            for rev in (4, 5):
                redis.raw = saved(item(1, rev=rev, label="old"))
                assert await same_process.look() == 0
        assert [(r["rev"], r["label"]) for r in await rows(pool)] == [(5, "new")]
        redis.raw = saved(item(1, rev=6, label="newest"))
        assert await rec.look() == 1 and (await rows(pool))[0]["label"] == "newest"
    with_db(scenario)


def test_items_never_stored_and_ends_never_stored_are_counted_from_the_rows():
    async def scenario(pool):
        await migrate(pool)
        redis, rec = recorder(pool)
        assert rec.health()["missed_total"] is None                                # not counted is not zero
        redis.raw = saved(item(1), item(3), item(4, state="closed", closed_at=NOW, outcome="kept"))
        await rec.look()
        assert (rec.missed_total, rec.end_unknown_total) == (1, 0)                 # item 2
        redis.raw = saved(item(3), opened=7)                                       # 5 to 7 came and went; 1 ended unseen, 4 did not
        again = AgendaRecorder(pool, lambda: redis)                                # a restart forgets no loss
        await again.look()
        assert (again.missed_total, again.end_unknown_total) == (4, 1)
        redis.raw = saved(epoch="e2", opened=2)                                    # Redis lost it; the new one lost two before any row
        await again.look()
        assert (again.missed_total, again.end_unknown_total) == (4 - 3 + 2, 2)     # e1's own count is gone, its gap in n is not
    with_db(scenario)


def test_an_agenda_that_is_gone_or_cannot_be_read_is_said_and_stores_nothing():
    async def scenario(pool):
        await migrate(pool)
        redis, rec = recorder(pool)
        assert await rec.look() == 0 and (rec.agenda_held, rec.last_error, rec.missed_total) == (False, None, None)
        redis.raw = b'{"items": "no"}'
        assert await rec.look() == 0 and "ValidationError" in rec.last_error
        gone = AgendaRecorder(pool, lambda: None)
        assert await gone.look() == 0 and gone.last_error == "RuntimeError: no redis"
        assert await rows(pool) == []
    with_db(scenario)


def test_a_message_makes_it_look_at_once(monkeypatch):
    async def scenario(pool):
        monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
        import app.main as main

        await migrate(pool)
        redis, rec = recorder(pool)
        rec.look_sec = 3600.0
        monkeypatch.setattr(main, "agenda_recorder", rec)
        stop = asyncio.Event()
        task = asyncio.create_task(rec.run_forever(stop))

        async def until(done):
            for _ in range(200):
                if done():
                    return
                await asyncio.sleep(0.02)
            raise AssertionError("never happened")

        await until(lambda: rec.agenda_held is False)
        redis.raw = saved(item(1))
        await main._handle_request(SimpleNamespace(kind=PRIME_AGENDA_KIND, payload={}))
        await until(lambda: rec.stored_total == 1)
        stop.set()
        await asyncio.wait_for(task, 5)
    with_db(scenario)
