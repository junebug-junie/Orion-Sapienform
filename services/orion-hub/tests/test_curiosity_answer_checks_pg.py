"""Answer checks in a real Postgres: the migration (twice), Hub storing and retiring, orion-prediction's own SQL, and
Orion's read grant. Skipped without ORION_TEST_PG_URI (a throwaway database: the run makes and drops its own schema).
CI runs it in .github/workflows/self-question-door-tests.yml."""
from __future__ import annotations

import os
import re
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")
REPO = Path(__file__).resolve().parents[3]
MIGRATION = REPO / "services/orion-sql-db/manual_migration_self_answer_check_v1.sql"
GRANT = REPO / "scripts/sql/2026-12-24_grant_orion_readonly_self_answer_check.sql"
T0 = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
Q = "lived.work"


class _Reader:
    def __init__(self, **props):
        self.props = props

    def query(self, _cypher):
        return [self.props]


def _due_sql() -> str:
    """orion-prediction's query, from its source, so the SQL tested is the SQL that runs."""
    src = (REPO / "services/orion-prediction/app/store.py").read_text()
    body = src[src.index("def due_answer_checks"):src.index("def insert_answer_check_reading")]
    sql = "".join(re.findall(r'"([^"]*)"', body[body.index("return self._all("):]))
    return sql.replace("%s", "$1", 1).replace("%s", "$2", 1)


@pytest.mark.asyncio
async def test_checks_round_trip_in_real_sql() -> None:
    asyncpg = pytest.importorskip("asyncpg")
    from scripts.curiosity_answer_checks import read_answer_checks, store_answer_checks

    schema = "answer_check_test_" + uuid4().hex[:10]
    conn = await asyncpg.connect(DSN)
    await conn.execute(f'CREATE SCHEMA "{schema}"')
    made_role, made = False, []
    try:
        await conn.execute(f'SET search_path TO "{schema}"')
        for _ in range(2):
            await conn.execute(MIGRATION.read_text())

        class Pool:
            @asynccontextmanager
            async def acquire(self):
                yield conn

        pool, due = Pool(), _due_sql()

        async def store(run, at, **props):
            return await store_answer_checks(pool, _Reader(**props), run_id=run, question_id=Q,
                                             written_at_ms=int(at.timestamp() * 1000), now=at)

        async def reading(cid, at, value, holds, reason=None):
            await conn.execute("INSERT INTO self_answer_check_reading VALUES ($1, $2, $3, $4, $5)", cid, at, value, holds, reason)

        one = {"check1_claim": "c1", "check1_query": "SELECT 1", "check1_holds": "> 0"}
        bad = {"check2_claim": "c2", "check2_query": "DROP TABLE x", "check2_holds": "> 0"}
        assert await store("aa11cd34", T0, **one, **bad) == 2
        assert await store("aa11cd34", T0, **{**one, "check1_claim": "changed"}) == 1   # delivered again: the first stands
        # Only the check that can run is due, and only once a day.
        assert [r["check_id"] for r in await conn.fetch(due, T0, 5)] == ["aa11cd34:lived.work:1"]
        await reading("aa11cd34:lived.work:1", T0, 1.0, True)
        assert await conn.fetch(due, T0 - timedelta(seconds=1), 5) == []
        assert len(await conn.fetch(due, T0, 5)) == 1
        await reading("aa11cd34:lived.work:1", T0 + timedelta(days=1), None, None, "too slow")
        first, second = await read_answer_checks(pool, Q)
        assert (first.claim, first.holds_text, [r.holds for r in first.readings]) == ("c1", "> 0", [True, None])
        assert second.refused.startswith("read only") and second.readings == ()

        # A reading is a number or a reason, never both and never neither.
        for value, holds, reason in ((1.0, True, "x"), (None, None, None), (1.0, None, None)):
            with pytest.raises(asyncpg.CheckViolationError):
                await reading("aa11cd34:lived.work:1", T0 + timedelta(days=2), value, holds, reason)

        # A newer answer retires them, also when it leaves none; an unread graph retires nothing.
        class Down:
            def query(self, _):
                raise RuntimeError("down")

        assert await store_answer_checks(pool, Down(), run_id="bb22cd34", question_id=Q, written_at_ms=None, now=T0) is None
        assert len(await read_answer_checks(pool, Q)) == 2
        assert await store("bb22cd34", T0 + timedelta(days=3)) == 0
        assert await read_answer_checks(pool, Q) == () and await conn.fetch(due, T0 + timedelta(days=9), 5) == []
        assert await conn.fetchval("SELECT count(*) FROM self_answer_check") == 2

        # Two answers with one write time: the later run id stands, whichever is stored first, and one always does.
        for order in (("ca11cd34", "cb22cd34"), ("cd44cd34", "cc33cd34")):
            at = T0 + timedelta(days=5 if order[0] == "ca11cd34" else 6)
            for run in order:
                await store(run, at, **one)
            await store(max(order), at, **one)   # delivered again
            assert {c.run_id for c in await read_answer_checks(pool, Q)} == {max(order)}
        # An answer Hub can not find in the graph retires nothing.
        class Missing:
            def query(self, _):
                return []

        assert await store_answer_checks(pool, Missing(), run_id="dd22cd34", question_id=Q, written_at_ms=None,
                                         now=T0 + timedelta(days=7)) is None
        assert len(await read_answer_checks(pool, Q)) == 1

        # Hub and orion-prediction do their work with exactly the grants their role files give, no table-wide UPDATE.
        for service, role in (("hub", "answer_check_hub"), ("prediction", "answer_check_prediction")):
            await conn.execute(f"CREATE ROLE {role}")
            made.append(role)
            await conn.execute(f'GRANT USAGE ON SCHEMA "{schema}" TO {role}')
            lines = [line for line in (REPO / f"scripts/sql/2026-12-11_create_role_orion_{service}.sql").read_text().splitlines()
                     if "public.self_answer_check" in line and not line.startswith("--")]
            assert lines
            await conn.execute("\n".join(lines).replace("public.", f'"{schema}".').replace(f"orion_{service};", f"{role};"))
        await conn.execute("SET ROLE answer_check_hub")
        assert await store("ee11cd34", T0 + timedelta(days=8), **one) == 1
        assert [c.run_id for c in await read_answer_checks(pool, Q)] == ["ee11cd34"]   # so it could retire the older
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await conn.execute("UPDATE self_answer_check SET claim = 'x'")
        await conn.execute("RESET ROLE")
        await conn.execute("SET ROLE answer_check_prediction")
        assert [r["check_id"] for r in await conn.fetch(due, T0, 5)] == ["ee11cd34:lived.work:1"]
        await reading("ee11cd34:lived.work:1", T0 + timedelta(days=8), 1.0, True)
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await conn.execute("UPDATE self_answer_check SET retired_at = now()")
        await conn.execute("RESET ROLE")

        # Orion's login reads both tables and writes neither.
        if not await conn.fetchval("SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'"):
            await conn.execute("CREATE ROLE orion_readonly")
            made_role = True
        await conn.execute(f'GRANT USAGE ON SCHEMA "{schema}" TO orion_readonly')
        await conn.execute(GRANT.read_text().replace("public.", f'"{schema}".'))
        await conn.execute("SET ROLE orion_readonly")
        assert await conn.fetchval("SELECT count(*) FROM self_answer_check c JOIN self_answer_check_reading r USING (check_id)") == 3
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await conn.execute("DELETE FROM self_answer_check")
    finally:
        await conn.execute("RESET ROLE")
        await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
        for role in made + (["orion_readonly"] if made_role else []):
            await conn.execute(f"DROP ROLE {role}")
        await conn.close()


def test_the_migration_is_one_the_pull_may_apply():
    from orion.sql_migration_drift import auto_apply_refusals, parse_required_by

    text = MIGRATION.read_text()
    assert not auto_apply_refusals(text)
    assert {"orion-hub", "orion-prediction"} <= set(re.findall(r"orion-\w+", str(parse_required_by(text))))
