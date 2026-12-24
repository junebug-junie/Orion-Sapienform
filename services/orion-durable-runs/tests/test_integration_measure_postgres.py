"""integration_measure on real Postgres: the migration, the two grants by role, one row a run, and the chronicle's read of it.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one). Each test makes its own schema."""
from __future__ import annotations

import asyncio
import re
import sys
from datetime import timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import REPO_ROOT, TZ, pytestmark, with_db  # noqa: E402,F401 -- pytestmark skips without a DSN
from test_integration_measure import END, FOUND, NOW  # noqa: E402

from app.integration_measure_store import store_measure  # noqa: E402
from orion.schemas.integration_measure import IntegrationMeasureV1, run_id_for, window_bounds  # noqa: E402

MIGRATION = (REPO_ROOT / "services/orion-sql-db/manual_migration_integration_measure_v1.sql").read_text(encoding="utf-8")
GRANTS = {role: (REPO_ROOT / f"scripts/sql/2026-12-23_grant_{name}_integration_measure.sql").read_text(encoding="utf-8")
          for role, name in (("orion_durable_runs", "orion_durable_runs"), ("orion_readonly", "orion_readonly"))}


FINISHED = NOW - timedelta(days=60)  # before any real clock that runs this test: a row is finished before it is stored


def row(**over) -> IntegrationMeasureV1:
    start, end = window_bounds(END)
    return IntegrationMeasureV1(run_id=run_id_for(END), window_start=start, window_end=end, finished_at=FINISHED, **{**FOUND, **over})


def test_the_table_is_the_model_and_a_second_run_leaves_the_first_row():
    async def go(pool):
        async with pool.connection() as conn:
            await conn.execute(MIGRATION, prepare=False)
            await conn.execute(MIGRATION, prepare=False)  # twice changes nothing
            cols = {r["column_name"] for r in await (await conn.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = 'integration_measure'")).fetchall()}
        assert cols == set(IntegrationMeasureV1.model_fields) | {"stored_at"}
        assert await store_measure(pool, row()) is True
        assert await store_measure(pool, row(p_real=0.01, outcome="above")) is False
        async with pool.connection() as conn:
            [stored] = await (await conn.execute("SELECT * FROM integration_measure")).fetchall()
        assert IntegrationMeasureV1(**{k: v for k, v in stored.items() if k != "stored_at"}) == row()
    with_db(go)


def test_a_row_without_a_size_needs_a_reason():
    async def go(pool):
        from psycopg.errors import CheckViolation

        async with pool.connection() as conn:
            await conn.execute(MIGRATION, prepare=False)
        await store_measure(pool, row())
        async with pool.connection() as conn:
            for change in ("size_low = NULL", "why = 'x'", "outcome = 'could_not_measure'", "sentence = ''"):
                with pytest.raises(CheckViolation):
                    await conn.execute(f"UPDATE integration_measure SET {change}")
    with_db(go)


def test_the_grants_let_the_writer_add_and_nobody_change_and_orion_read_every_column():
    """The grant files as they will be applied, with `public` pointed at this test's schema and throwaway roles."""
    from uuid import uuid4

    async def go(pool):
        from psycopg.errors import InsufficientPrivilege

        tag = uuid4().hex[:8]
        async with pool.connection() as conn:
            schema = (await (await conn.execute("SELECT current_schema() AS s")).fetchone())["s"]
            await conn.execute(MIGRATION, prepare=False)
            await conn.execute("CREATE TABLE IF NOT EXISTS bus_traffic_rollup_5m (t timestamptz)")
            await store_measure(pool, row())
            made = []
            try:
                for role, sql in GRANTS.items():
                    name = f"{role}_{tag}"
                    await conn.execute(f'CREATE ROLE "{name}" NOLOGIN')
                    made.append(name)
                    await conn.execute(f'GRANT USAGE ON SCHEMA "{schema}" TO "{name}"')
                    body = re.sub(r"--.*", "", sql).replace("public.", f'"{schema}".').replace(f"TO {role}", f'TO "{name}"')
                    await conn.execute(body, prepare=False)
                cols = ", ".join([*IntegrationMeasureV1.model_fields, "stored_at"])

                async def as_role(role, sql, allowed):
                    await conn.execute(f'SET ROLE "{role}_{tag}"')
                    try:
                        if allowed:
                            return await conn.execute(sql)
                        with pytest.raises(InsufficientPrivilege):
                            await conn.execute(sql)
                    finally:
                        await conn.execute("RESET ROLE")

                await as_role("orion_durable_runs", "SELECT * FROM bus_traffic_rollup_5m", True)
                await as_role("orion_durable_runs", f"INSERT INTO integration_measure ({cols}) SELECT {cols} FROM integration_measure ON CONFLICT (run_id) DO NOTHING", True)
                await as_role("orion_durable_runs", "UPDATE integration_measure SET why = NULL", False)
                await as_role("orion_durable_runs", "DELETE FROM integration_measure", False)
                await as_role("orion_readonly", f"SELECT {cols} FROM integration_measure", True)
                await as_role("orion_readonly", "INSERT INTO integration_measure (run_id) VALUES ('x')", False)
            finally:
                for name in made:
                    await conn.execute(f'DROP OWNED BY "{name}"')
                    await conn.execute(f'DROP ROLE "{name}"')
    with_db(go)


def test_the_chronicle_reads_the_stored_row_and_waits_quietly_before_the_table_exists():
    async def go(pool):
        from app.temporal_self_sources import SourceReader

        async def read():
            async with pool.connection() as conn:
                now = (await (await conn.execute("SELECT now() + interval '1 second' AS t")).fetchone())["t"]
            return (await SourceReader(pool, TZ).read(now - timedelta(minutes=5), now, ticks=False, kinds={"integration_measure"}))[1]

        assert await read() == []
        async with pool.connection() as conn:
            await conn.execute(MIGRATION, prepare=False)
        assert await read() == []
        await store_measure(pool, row())
        [event] = await read()
        assert event.source_ref == run_id_for(END) and event.occurred_at == FINISHED and "2026-12-01 to 2026-12-28" in event.label
    with_db(go)


def test_the_clock_reads_the_error_a_spent_week_ended_with():
    async def go(pool):
        from psycopg.types.json import Jsonb

        from app.integration_measure_clock import RUN_SQL

        run_id = run_id_for(END)
        async with pool.connection() as conn:
            await conn.execute("CREATE TABLE durable_admission_runs (run_id text PRIMARY KEY, terminal text)")
            await conn.execute("CREATE TABLE durable_resource_events (entry_id text PRIMARY KEY, payload jsonb)")
            assert await (await conn.execute(RUN_SQL, (run_id,))).fetchone() is None
            await conn.execute("INSERT INTO durable_admission_runs VALUES (%s, NULL)", (run_id,))
            assert await (await conn.execute(RUN_SQL, (run_id,))).fetchone() == {"terminal": None, "error": None}
            await conn.execute("UPDATE durable_admission_runs SET terminal = 'failed'")
            await conn.execute("INSERT INTO durable_resource_events VALUES (%s, %s)",
                               (f"{run_id}:terminal:failed", Jsonb({"detail": {"error": "would not store"}})))
            assert await (await conn.execute(RUN_SQL, (run_id,))).fetchone() == {"terminal": "failed", "error": "would not store"}
    with_db(go)
