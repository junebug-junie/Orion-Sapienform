"""prime_choice_value on real Postgres: the route stores each answer once, on the rights the role files give, and ``dig values`` reads it.

Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import asyncio
import json
import re
import sys
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_experience_now_postgres import REPO_ROOT, pytestmark, with_db  # noqa: E402, F401

from app.prime_choice_value import store_choice_value  # noqa: E402
from orion.dig import prime_values as dig  # noqa: E402
from orion.prime import values as pv  # noqa: E402

SQL_DB = REPO_ROOT / "services/orion-sql-db"
MIGRATION = (SQL_DB / "manual_migration_prime_choice_value_v1.sql").read_text()
ROLLBACK = (SQL_DB / "manual_migration_prime_choice_value_v1_rollback.sql").read_text()
WRITER_ROLE = (REPO_ROOT / "scripts/sql/2026-12-11_create_role_orion_durable_runs.sql").read_text()
READER_GRANT = (REPO_ROOT / "scripts/sql/2026-12-30_grant_orion_readonly_prime_choice_value.sql").read_text()
NOW = datetime.now(timezone.utc)
TEXTS = pv.read_value_texts(REPO_ROOT)


def answered(thought_id, answer, minutes, version=TEXTS.version):
    at = NOW - timedelta(minutes=minutes)
    choice = pv.Choice(thought_id, at, "prime", "r", [pv.Chosen("move:take_on", "c1"), pv.Chosen("dropped", "c2")])
    return pv.choice_value_row(choice, answer, named_at=at + timedelta(seconds=9), text_version=version)


FOUR = [answered("t1", pv.parse_value({"value": "D3", "why": "I was not sure"}, TEXTS.ids), 4),
        answered("t2", pv.parse_value({"value": "none"}, TEXTS.ids), 3),
        answered("t3", pv.parse_value({"value": "D9", "why": "x"}, TEXTS.ids), 2),
        answered("t4", pv.no_answer("the call failed (no_seat)"), 1, version=None)]


async def make_table(pool):
    import temporal_self_fixture_db as fdb

    async with pool.connection() as conn:
        for s in fdb.statements(MIGRATION):
            await conn.execute(s)


async def dig_values(conn, days=30):
    """The two reads of ``dig values`` on this connection, and its page."""
    pages = []
    for sql in (dig.counts_sql(days), dig.newest_sql(days)):
        out = "\n".join(json.dumps(r["row_to_json"]) for r in await (await conn.execute(sql)).fetchall())
        pages.append(dig.read(SimpleNamespace(run=lambda _sql, _flags, out=out: (out, 0)), sql))
    return "\n".join(dig.render(*pages, days))


def main_module(monkeypatch):
    monkeypatch.setenv("POSTGRES_URI", "postgresql://orion_durable_runs:x@nowhere:5432/x")  # main reads settings at import
    from app import main

    return main


def test_the_route_names_the_missing_table_then_stores_each_answer_once(monkeypatch):
    from fastapi import HTTPException

    main = main_module(monkeypatch)

    async def go(pool):
        monkeypatch.setattr(main, "_checkpointer_cm", pool)
        body = FOUR[0].model_dump(mode="json")
        with pytest.raises(HTTPException) as missing:
            await main.prime_choice_value(body)
        assert missing.value.status_code == 503 and "manual_migration_prime_choice_value_v1.sql" in missing.value.detail
        await make_table(pool)
        await make_table(pool)      # safe to run again
        for rec in FOUR:
            assert await main.prime_choice_value(rec.model_dump(mode="json")) == {"stored": True}
        assert await main.prime_choice_value({**body, "value_id": "A1", "why": "another"}) == {"stored": False}
        for bad in ({**body, "value_id": None}, {**body, "status": "none"}, {**body, "why": None}, {**body, "words": "x"}):
            with pytest.raises(HTTPException) as refused:
                await main.prime_choice_value(bad)
            assert refused.value.status_code == 422
        async with pool.connection() as conn:
            rows = await (await conn.execute("SELECT * FROM prime_choice_value ORDER BY thought_at")).fetchall()
            text = await dig_values(conn)
        assert [pv.PrimeChoiceValueV1(**{k: v for k, v in r.items() if k != "recorded_at"}) for r in rows] == FOUR
        assert {*rows[0]} == {*pv.PrimeChoiceValueV1.model_fields, "recorded_at"}
        assert "4 row(s), one for each thought" in text and "none: 1 of 2 answers (50%)   unreadable: 1   no answer: 1" in text
        assert "by id: D3 1" in text and f"text version {TEXTS.version[:12]}: 3 row(s)" in text and "Too few" in text

    with_db(go)


def test_no_pool_yet_is_an_answer_and_not_a_crash(monkeypatch):
    from fastapi import HTTPException

    main = main_module(monkeypatch)
    monkeypatch.setattr(main, "_checkpointer_cm", None)
    with pytest.raises(HTTPException) as no:
        asyncio.run(main.prime_choice_value(FOUR[0].model_dump(mode="json")))
    assert no.value.status_code == 503


def test_the_table_itself_keeps_a_missing_answer_apart_from_none():
    from psycopg.errors import CheckViolation

    async def go(pool):
        await make_table(pool)
        good = FOUR[1].model_dump()
        for change in (dict(status="maybe"), dict(status="named"), dict(status="named", value_id="D1"), dict(value_id="D1"), dict(reason="x"),
                       dict(status="unreadable"), dict(status="no_answer"), dict(text_version=None)):
            with pytest.raises(CheckViolation):
                await store_choice_value(pool, pv.PrimeChoiceValueV1.model_construct(**{**good, **change}))

    with_db(go)


def test_the_writer_adds_and_can_not_read_or_change_and_orion_only_reads():
    """The grants as they will be applied, on roles made for this test and rolled back."""
    from psycopg.errors import InsufficientPrivilege

    writer = [ln for ln in WRITER_ROLE.splitlines() if ln.startswith("GRANT") and " public.prime_choice_value " in ln]
    reader = [ln for ln in READER_GRANT.splitlines() if ln.startswith("GRANT")]
    assert writer == ["GRANT INSERT ON public.prime_choice_value TO orion_durable_runs;"] and len(reader) == 1
    named = {c.strip() for c in re.search(r"\((.+?)\)", reader[0])[1].split(",")}
    assert named == {*pv.PrimeChoiceValueV1.model_fields, "recorded_at"}

    async def go(pool):
        await make_table(pool)
        async with pool.connection() as conn, conn.transaction(force_rollback=True):
            schema = (await (await conn.execute("SELECT current_schema() AS s")).fetchone())["s"]
            for role, [grant] in (("orion_durable_runs", writer), ("orion_readonly", reader)):
                await conn.execute(f"CREATE ROLE choice_value_{role} NOLOGIN")
                await conn.execute(f'GRANT USAGE ON SCHEMA "{schema}" TO choice_value_{role}')
                await conn.execute(grant.replace("public.", f'"{schema}".').replace(f"TO {role}", f"TO choice_value_{role}"))

            async def refused(sql):
                with pytest.raises(InsufficientPrivilege):
                    async with conn.transaction():
                        await conn.execute(sql)

            same = SimpleNamespace(connection=lambda: nullcontext(conn))        # this connection, so that it runs as the role
            await conn.execute("SET LOCAL ROLE choice_value_orion_durable_runs")
            assert [await store_choice_value(same, rec) for rec in (*FOUR, FOUR[0])] == [True] * 4 + [False]
            for read in ("SELECT thought_id FROM prime_choice_value", "SELECT count(*) FROM prime_choice_value", "SELECT value_id, why FROM prime_choice_value"):
                await refused(read)     # it builds parts of what Prime is shown
            await refused("UPDATE prime_choice_value SET status = 'none'")
            await refused("DELETE FROM prime_choice_value")
            await conn.execute("RESET ROLE")
            await conn.execute("SET LOCAL ROLE choice_value_orion_readonly")
            assert "4 row(s), one for each thought" in await dig_values(conn)
            await refused("INSERT INTO prime_choice_value (thought_id) VALUES ('x')")

    with_db(go)


def test_the_migration_applies_itself_and_the_rollback_does_not():
    from orion.sql_migration_drift import auto_apply_refusals, parse_required_by

    assert parse_required_by(MIGRATION).services == ("orion-durable-runs",) and auto_apply_refusals(MIGRATION) == []
    assert "DROP TABLE IF EXISTS prime_choice_value" in ROLLBACK and "DESTRUCTIVE" in ROLLBACK and auto_apply_refusals(ROLLBACK)
