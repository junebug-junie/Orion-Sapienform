"""prime_thought_attention on real Postgres: the migration's table takes the record, and the first write wins.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import REPO_ROOT, pytestmark, with_db  # noqa: E402, F401

from app.prime_thought_attention import store_thought  # noqa: E402
from orion.prime.attention_line import PrimeThoughtAttentionV1  # noqa: E402

MIGRATION = REPO_ROOT / "services/orion-sql-db/manual_migration_prime_thought_attention_v1.sql"
READS = REPO_ROOT / "services/orion-sql-db/manual_migration_prime_thought_attention_reads_v1.sql"
WANTS = REPO_ROOT / "services/orion-sql-db/manual_migration_prime_thought_attention_wants_v1.sql"


def test_a_thought_is_stored_once_with_unknown_kept_unknown():
    async def go(pool):
        import temporal_self_fixture_db as fdb

        async with pool.connection() as conn:
            for s in fdb.statements(MIGRATION.read_text() + READS.read_text() + WANTS.read_text()):
                await conn.execute(s)
        rec = PrimeThoughtAttentionV1(thought_id="t1", thought_at=datetime.now(timezone.utc), woke_ref="x:1",
                                      event_refs=["x:1", "y:2"], line_absent="nothing won attention", prime_reads=["A", "B"], wants_listed=["want_0123456789ab"])
        assert await store_thought(pool, rec) is True
        assert await store_thought(pool, rec.model_copy(update={"did_something": True})) is False
        async with pool.connection() as conn:
            [row] = await (await conn.execute("SELECT * FROM prime_thought_attention")).fetchall()
        assert row["did_something"] is None and row["event_refs"] == ["x:1", "y:2"] and row["woke_ref"] == "x:1"
        assert row["prime_reads"] == ["A", "B"] and row["wants_listed"] == ["want_0123456789ab"]
        # This service's own switches join the list, so turning the now off here is seen too. An unknown list stays unknown.
        for n, on, sent in (("t2", True, ["A"]), ("t3", False, ["A"]), ("t4", True, None), ("t5", True, [f"N{i:02d}" for i in range(75)])):
            s = SimpleNamespace(temporal_self_now_enabled=on)
            await store_thought(pool, rec.model_copy(update={"thought_id": n, "prime_reads": sent}), s)
        async with pool.connection() as conn:
            got = {r["thought_id"]: r["prime_reads"] for r in
                   await (await conn.execute("SELECT thought_id, prime_reads FROM prime_thought_attention")).fetchall()}
        assert "durable-runs: the now=on" in got["t2"] and "durable-runs: the now=off" in got["t3"] and got["t4"] is None
        assert got["t5"] is None  # 75 and this service's nine are past the cap: the row is kept, its list is not

    with_db(go)


def test_the_table_itself_refuses_both_or_neither_and_has_exactly_the_record_s_columns():
    import psycopg
    import pytest

    async def go(pool):
        import temporal_self_fixture_db as fdb

        async with pool.connection() as conn:
            for s in fdb.statements(MIGRATION.read_text() + READS.read_text() + WANTS.read_text()):
                await conn.execute(s)
            cols = await (await conn.execute("SELECT attname FROM pg_attribute WHERE attrelid = 'prime_thought_attention'::regclass"
                                             " AND attnum > 0 AND NOT attisdropped")).fetchall()
        assert {c["attname"] for c in cols} == {*PrimeThoughtAttentionV1.model_fields, "recorded_at"}
        for loop, absent in (("l", "why"), (None, None)):
            bad = PrimeThoughtAttentionV1.model_construct(
                thought_id="t", thought_at=datetime.now(timezone.utc), woke_ref=None, event_refs=None, line_loop_id=loop,
                line_label=None, line_absent=absent, did_something=None)
            with pytest.raises(psycopg.errors.CheckViolation):
                await store_thought(pool, bad)

    with_db(go)


def test_the_route_refuses_a_bad_record_names_the_missing_migration_and_stores_a_good_one(monkeypatch):
    import pytest

    monkeypatch.setenv("POSTGRES_URI", "postgresql://orion_durable_runs:x@nowhere:5432/x")  # main reads settings at import
    from app import main
    from fastapi import HTTPException

    good = {"thought_id": "t2", "thought_at": "2026-12-16T01:00:00Z", "line_loop_id": "open-loop-1", "did_something": False}

    async def go(pool):
        import temporal_self_fixture_db as fdb

        monkeypatch.setattr(main, "_checkpointer_cm", pool)
        with pytest.raises(HTTPException) as bad:
            await main.prime_thought_attention({**good, "line_absent": "both"})
        assert bad.value.status_code == 422
        with pytest.raises(HTTPException) as missing:
            await main.prime_thought_attention(good)
        assert missing.value.status_code == 503 and MIGRATION.name in missing.value.detail
        async with pool.connection() as conn:
            for s in fdb.statements(MIGRATION.read_text() + READS.read_text() + WANTS.read_text()):
                await conn.execute(s)
        assert await main.prime_thought_attention(good) == {"stored": True}
        assert await main.prime_thought_attention(good) == {"stored": False}
        async with pool.connection() as conn:  # an older table with no key: the insert cannot find its conflict target
            await conn.execute("ALTER TABLE prime_thought_attention DROP CONSTRAINT prime_thought_attention_pkey")
        with pytest.raises(HTTPException) as keyless:
            await main.prime_thought_attention(good)
        assert keyless.value.status_code == 503 and "old shape" in keyless.value.detail

    with_db(go)


def test_dig_want_tells_shown_and_left_alone_from_never_shown():
    from orion.dig import wants as W

    SEEN, NEVER = "want_0123456789ab", "want_ba9876543210"

    async def go(pool):
        import temporal_self_fixture_db as fdb

        async def said(want_id, status="active"):
            async with pool.connection() as conn:
                rows = [r["row_to_json"] for r in await (await conn.execute(W.listed_sql(want_id))).fetchall()]
            return W._listed_lines({"status": status}, {"listed": rows})

        async with pool.connection() as conn:
            for s in fdb.statements(MIGRATION.read_text() + READS.read_text() + WANTS.read_text()):
                await conn.execute(s)
        assert await said(SEEN) == []       # no list on record at all: nothing is claimed
        for n, listed in enumerate(([SEEN], [SEEN, "want_000000000001"], [], None)):
            await store_thought(pool, PrimeThoughtAttentionV1(thought_id=f"w{n}", thought_at=datetime.now(timezone.utc), line_absent="x", wants_listed=listed))
        assert "in 2 of the 3 thoughts" in (await said(SEEN))[0] and "in 0 of the 3 thoughts" in (await said(NEVER))[0]
        assert await said(NEVER, "dropped") == [] and "in 2 of" in (await said(SEEN, "met"))[0]
        assert "NOT READ" in W._listed_lines({"status": "active"}, {"unread": {"listed": "no such column"}})[0]

    with_db(go)
