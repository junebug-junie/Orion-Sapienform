"""GET /expecting/findings on real Postgres. Set ORION_ADMISSION_TEST_DSN to a disposable database (CI provides one)."""
from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parents[1])]
os.environ.setdefault("POSTGRES_URI", "postgresql://unused/unused")

DSN = os.getenv("ORION_ADMISSION_TEST_DSN")
T = datetime(2026, 12, 25, tzinfo=timezone.utc)
H = timedelta(hours=1)
# The columns that are read. The tables themselves belong to orion-prediction.
TABLES = """
CREATE TABLE mind_expectation (expectation_id text PRIMARY KEY, family text, item_text text, word text, usual_n int, opened_at timestamptz,
  deadline timestamptz, act_id text, orion_can_cause boolean, claim_ids text[], with_picture boolean);
CREATE TABLE mind_expectation_result (expectation_id text PRIMARY KEY, result text, weight double precision, settled_at timestamptz);
CREATE TABLE prediction_effect_estimate (claim_kind text, action text, series_id text, ci_lo double precision, ci_hi double precision,
  created_at timestamptz DEFAULT now());
"""
LEADS = "CREATE TABLE causal_geometry_snapshots (edges jsonb, generated_at timestamptz)"


def client(pool, on=True):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.expecting_threads import build_expecting_router

    app = FastAPI()
    app.include_router(build_expecting_router(lambda: pool, lambda: on))
    return TestClient(app)


def with_db(fn):
    from psycopg import AsyncConnection
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    async def go():
        schema = "expecting_test_" + uuid4().hex[:10]
        async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
            await conn.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with AsyncConnectionPool(DSN, min_size=1, max_size=2, open=False, kwargs={
                    "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row, "options": f"-c search_path={schema}"}) as pool:
                async with pool.connection() as conn:
                    for stmt in TABLES.split(";"):
                        if stmt.strip():
                            await conn.execute(stmt)
                    for n in range(3):
                        await add(conn, f"e{n}", n)
                    await add(conn, "blind", 4, with_picture=False)
                    await add(conn, "open", 5, settled=False)
                    await add(conn, "good", 6, weight=0.5)
                await fn(pool)
        finally:
            async with await AsyncConnection.connect(DSN, autocommit=True) as conn:
                await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
    asyncio.run(go())


async def add(conn, eid, n, *, with_picture=True, settled=True, weight=-0.5):
    await conn.execute("INSERT INTO mind_expectation VALUES (%s,'juniper_message','Juniper writes to me','more',28,%s,%s,NULL,false,'{c1}',%s)",
                       (eid, T + 4 * n * H, T + (4 * n + 3) * H, with_picture))
    if settled:
        await conn.execute("INSERT INTO mind_expectation_result VALUES (%s,'did_not_happen',%s,%s)", (eid, weight, T + (4 * n + 4) * H))


@pytest.mark.skipif(not DSN, reason="isolated ORION_ADMISSION_TEST_DSN required")
def test_three_misses_come_back_as_findings_and_a_measured_cause_ends_them():
    from app.expecting_threads import read_findings
    from orion.schemas.agenda import AgendaFindingV1

    async def run(pool):
        got = [AgendaFindingV1.model_validate(f) for f in (await read_findings(pool, T))["findings"]]
        assert [f.finding_id for f in got] == ["miss-e0", "miss-e1", "miss-e2"]
        assert got[0].label.endswith("could not be read.")  # no leads table (or no right to it): the thread still comes
        async with pool.connection() as conn:
            await conn.execute(LEADS)
            await conn.execute("""INSERT INTO causal_geometry_snapshots VALUES ('[{"source_id": "bus:made:up", "target_id": "world:juniper_messages",
                "strength": 0.4, "bh_q": 0.01, "link": "none"}]', now())""")
        assert (await read_findings(pool, T))["findings"][0]["label"].endswith("Cause not known; moves together with bus:made:up.")
        assert (await read_findings(pool, T + 48 * H))["findings"] == []
        async with pool.connection() as conn:
            await conn.execute("INSERT INTO prediction_effect_estimate VALUES ('experimental_effect','lamp:on','world:juniper_messages',0.1,0.3)")
        assert (await read_findings(pool, T))["findings"] == []

    with_db(run)


class Broken:
    def connection(self):
        raise RuntimeError("no")


def test_off_is_empty_and_a_failed_read_is_an_error_and_never_an_empty_list():
    ask = {"since": T.isoformat()}
    assert client(Broken(), on=False).get("/expecting/findings", params=ask).json() == {"findings": []}
    assert client(Broken()).get("/expecting/findings", params=ask).status_code == 503
    assert client(None).get("/expecting/findings", params=ask).status_code == 503
    assert client(Broken()).get("/expecting/findings", params={"since": "2026-12-25T00:00:00"}).status_code == 422
