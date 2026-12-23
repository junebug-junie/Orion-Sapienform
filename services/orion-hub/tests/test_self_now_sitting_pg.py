"""``self_now_sitting`` and the skip columns against a real Postgres: the migration (twice), the start and finish
rules, and the SQL of scripts/check_self_now_gate.py. Skipped without ORION_TEST_PG_URI (a throwaway database:
the run creates and drops its own schema). CI runs it in .github/workflows/self-question-door-tests.yml."""
from __future__ import annotations

import importlib.util
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

DSN = os.getenv("ORION_TEST_PG_URI")
pytestmark = pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")

REPO = Path(__file__).resolve().parents[3]
MIGRATION = "services/orion-sql-db/manual_migration_self_now_sitting_v1.sql"
MIGRATIONS = (
    "scripts/sql/2026-09-18_curiosity_self_questions.sql",
    "services/orion-sql-db/manual_migration_curiosity_self_question_door_v1.sql",
    "services/orion-sql-db/manual_migration_evolving_self_patch1_v1.sql",
    MIGRATION,
    MIGRATION,  # twice: changes nothing
)
GRANTS = {
    "orion_hub": "scripts/sql/2026-12-22_grant_orion_hub_self_now_sitting.sql",
    "orion_readonly": "scripts/sql/2026-12-22_grant_orion_readonly_self_now_sitting.sql",
}
T0 = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)


def _gate():
    spec = importlib.util.spec_from_file_location("check_self_now_gate", REPO / "scripts/check_self_now_gate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.asyncio
async def test_sittings_and_skips_round_trip_in_real_sql() -> None:
    asyncpg = pytest.importorskip("asyncpg")
    from orion.curiosity.self_now_sitting import FINISH_SITTING_SQL, INSERT_SITTING_START_SQL, start_args
    from orion.curiosity.self_question_pool import UPSERT_ASK_SQL, UPSERT_SKIP_SQL

    gate = _gate()
    schema = "self_now_sitting_test_" + uuid4().hex[:10]
    conn = await asyncpg.connect(DSN)
    await conn.execute(f'CREATE SCHEMA "{schema}"')
    made_roles: list[str] = []
    try:
        await conn.execute(f'SET search_path TO "{schema}"')
        await conn.execute("CREATE TABLE self_concept_history (entry_id text PRIMARY KEY, concept_id text, "
                           "created_at timestamptz, version int, content text, retest_outcome text, "
                           "prior_entry_id text)")
        for role in GRANTS:
            if not await conn.fetchval("SELECT 1 FROM pg_roles WHERE rolname = $1", role):
                await conn.execute(f"CREATE ROLE {role}")
                made_roles.append(role)
        for m in MIGRATIONS:
            await conn.execute((REPO / m).read_text())

        async def start(run_id, *, at=T0, unreadable=None, titles=("Article 1",), sha="aa"):
            await conn.execute(INSERT_SITTING_START_SQL, *start_args(
                run_id=run_id, started_at=at, unreadable=unreadable or {}, charter_titles=titles, charter_sha256=sha))

        async def finish(run_id, outcome, reason=None, entry_id=None, *, at=T0 + timedelta(minutes=9)):
            return await conn.execute(FINISH_SITTING_SQL, run_id, at, outcome, reason, entry_id)

        async def row(run_id):
            return dict(await conn.fetchrow("SELECT * FROM self_now_sitting WHERE run_id = $1", run_id))

        async def meta():
            return json.loads(await conn.fetchval(gate.META_SQL))

        # No row yet, as with a forgotten grant: the first self.now version counts as unmarked (not 0), the ones
        # that answered the older question do not, and the missing grant shows.
        for entry_id, at, note in (("self-definition:old", T0 - timedelta(days=3), None),
                                   ("self-definition:v149", T0 - timedelta(days=1), "first")):
            await conn.execute("INSERT INTO self_concept_history (entry_id, concept_id, created_at, change_note) "
                               "VALUES ($1, 'self:definition', $2, $3)", entry_id, at, note)
        assert await meta() == {"unmarked": 1, "last_asked_at": None, "hub_can_write": False, "last_skip": None}

        # The two grant files, as they will be applied, and then each login doing its own work.
        for role, path in GRANTS.items():
            await conn.execute(f'GRANT USAGE ON SCHEMA "{schema}" TO {role}')
            await conn.execute((REPO / path).read_text().replace("public.", f'"{schema}".'))
        assert (await meta())["hub_can_write"] is True
        # Granted live already; here only so the gate's own queries can run as Orion's login.
        await conn.execute("GRANT SELECT ON self_concept_history, curiosity_self_questions TO orion_readonly")
        await conn.execute("SET ROLE orion_hub")
        await conn.execute(INSERT_SITTING_START_SQL, *start_args(
            run_id="as_hub", started_at=T0, unreadable={}, charter_titles=("Article 1",), charter_sha256="aa"))
        assert await conn.execute(FINISH_SITTING_SQL, "as_hub", T0, "refused", "r", None) == "UPDATE 1"
        await conn.execute("SET ROLE orion_readonly")
        assert len(json.loads(await conn.fetchval(gate.SITTINGS_SQL))) == 1
        await meta()
        for sql in ("DELETE FROM self_now_sitting", "UPDATE self_now_sitting SET outcome = NULL"):
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                await conn.execute(sql)
        await conn.execute("RESET ROLE")
        await conn.execute("DELETE FROM self_now_sitting")

        # Start: what was blind and the titles as they were. A second start of the same run changes nothing.
        await start("blind", unreadable={"chat": "TimeoutError"})
        await start("blind", titles=("Article 1, renamed",), sha="bb")
        r = await row("blind")
        assert json.loads(r["unreadable"]) == {"chat": "TimeoutError"}
        assert (json.loads(r["charter_titles"]), r["charter_sha256"], r["outcome"]) == (["Article 1"], "aa", None)

        # A missing map cannot be stored: not as SQL NULL, not as JSON null.
        for bad in (None, "null"):
            with pytest.raises(asyncpg.IntegrityConstraintViolationError):
                await conn.execute(INSERT_SITTING_START_SQL, "bad", T0, bad, None, None)

        # The first ending stands, except that a refused one may still become stored or reaffirmed.
        assert await finish("blind", "stored", None, "self-definition:blind") == "UPDATE 1"
        assert await finish("blind", "refused", "superseded") == "UPDATE 0"
        assert await finish("blind", "reaffirmed", None, "x") == "UPDATE 0"
        assert (await row("blind"))["entry_id"] == "self-definition:blind"
        await start("retry", at=T0 + timedelta(days=1))
        assert await finish("retry", "refused", "could_not_be_checked: cites") == "UPDATE 1"
        assert await finish("retry", "refused", "superseded") == "UPDATE 0"
        assert await finish("retry", "stored", None, "self-definition:retry") == "UPDATE 1"
        r = await row("retry")
        assert (r["outcome"], r["outcome_reason"], r["entry_id"]) == ("stored", None, "self-definition:retry")
        # A sitting whose start was never written gets no row from its ending.
        assert await finish("unmarked", "stored", None, "self-definition:unmarked") == "UPDATE 0"

        # Issue #5596: a refused draft is still readable after a later unchanged sitting.
        await start("draft", at=T0 + timedelta(days=2))
        await finish("draft", "refused", "no_independent_cite")
        await start("same", at=T0 + timedelta(days=3))
        await finish("same", "reaffirmed", None, "self-definition:retry")
        r = await row("draft")
        assert (r["outcome"], r["outcome_reason"]) == ("refused", "no_independent_cite")

        # Published, but the finish write failed: unfinished, and not also "unmarked" (its row exists).
        await start("open", at=T0 + timedelta(days=4))
        # Published but never written by sql-writer.
        await start("lost", at=T0 + timedelta(days=5))
        await finish("lost", "stored", None, "self-definition:lost")

        # The gate script's own SQL over these rows. Versions: one from before the clock, one unmarked after it.
        for entry_id, at, note in (
            ("self-definition:blind", T0, "n"),
            ("self-definition:retry", T0 + timedelta(days=1), "n"),
            ("self-definition:unmarked", T0 + timedelta(days=2), "n"),
            ("self-definition:open", T0 + timedelta(days=4), "n"),
        ):
            await conn.execute("INSERT INTO self_concept_history (entry_id, concept_id, created_at, change_note) "
                               "VALUES ($1, 'self:definition', $2, $3)", entry_id, at, note)
        rows = json.loads(await conn.fetchval(gate.SITTINGS_SQL))
        got = gate.evaluate(rows, now=T0 + timedelta(days=6), meta=await meta())
        assert got["unmarked"] == 1
        assert got["started_at"] == T0.isoformat() and got["days"] == 6.0
        assert (got["changed"], got["unchanged"]) == (1, 1)  # retry, same
        assert (got["partly_blind"], got["blind_sources"]) == (1, {"chat": 1})
        assert (got["refused"], got["never_finished"], got["not_landed"]) == ({"no_independent_cite": 1}, 1, 1)

        # Orion's third review: the script recomputes "changed" from the stored words. It compares with the version Hub
        # compared (prior_entry_id), or with the newest one before it when Hub had none. Version numbers do not matter:
        # Hub restarts at 1 when it cannot read the newest.
        assert got["stored_with_same_text"] == []
        await conn.execute("INSERT INTO self_concept_history (entry_id, concept_id, created_at, version, content) "
                           "VALUES ('body', 'self:body', $1, 150, 'I run on circe.')", T0 - timedelta(hours=1))

        async def same_text(key="stored_with_same_text", **changes):
            for entry, (version, content, prior) in changes.items():
                await conn.execute(
                    "UPDATE self_concept_history SET version = $2, content = $3, prior_entry_id = $4, "
                    "retest_outcome = 'moved' WHERE entry_id = $1", f"self-definition:{entry}", version, content, prior)
            now = T0 + timedelta(days=6)
            return gate.evaluate(json.loads(await conn.fetchval(gate.SITTINGS_SQL)), now=now)[key]

        v149 = "self-definition:v149"
        assert await same_text(v149=(149, "I am a mesh.", None), blind=(150, "I run on circe.", v149),
                               retry=(151, "I run on circe.", v149)) == []  # equal to each other, not to what Hub compared
        assert await same_text(retry=(151, " I am\n a  mesh. ", v149)) == ["v151 (moved)"]
        # Hub had no earlier version to compare and restarted at 1: the newest before it, by time, says the same.
        assert await same_text(retry=(1, "I run on circe.", None)) == ["v1 (moved)"]
        assert await same_text(blind=(1, "I am a mesh.", None)) == ["v1 (moved)"]
        # A recorded id is followed into another concept, as live self:body version 1 points at a self:definition.
        crossing = {"blind": (150, "I run on circe.", "body"), "retry": (151, "New words.", v149)}
        assert await same_text(**crossing) == ["v150 (moved)"]
        assert await same_text("stored_with_prior_missing", **crossing) == []
        # A recorded id with no row, then one whose row has no text: not "changed with new words".
        assert await same_text("stored_with_prior_missing", blind=(150, "I run.", "self-definition:gone")) == [
            "v150 (moved)"]
        await conn.execute("INSERT INTO self_concept_history (entry_id, concept_id, created_at) "
                           "VALUES ('empty', 'self:definition', $1)", T0 - timedelta(hours=2))
        for no_text in (None, "", " \n"):
            await conn.execute("UPDATE self_concept_history SET content = $1 WHERE entry_id = 'empty'", no_text)
            assert await same_text("stored_with_prior_missing", blind=(150, "I run.", "empty")) == ["v150 (moved)"]

        # A skip on a question with no row, then on one that was asked: the ask stays as it was.
        skip = ("self.now", "Who am I now?", "anatomy", True, "juniper", "open", "orion")
        await conn.execute(UPSERT_SKIP_SQL, *skip, T0, "self_now_gather_failed: IndexError")
        q = await conn.fetchrow("SELECT * FROM curiosity_self_questions WHERE question_id = 'self.now'")
        assert (q["ask_count"] or 0, q["last_asked_at"], q["skip_count"]) == (0, None, 1)
        asked = T0 + timedelta(hours=1)
        await conn.execute("UPDATE curiosity_self_questions SET ask_count = 4, last_asked_at = $1", asked)
        await conn.execute(UPSERT_SKIP_SQL, *skip, T0 + timedelta(days=1), "self_now_material_unreadable: previous")
        q = await conn.fetchrow("SELECT * FROM curiosity_self_questions WHERE question_id = 'self.now'")
        assert (q["ask_count"], q["last_asked_at"], q["skip_count"]) == (4, asked, 2)
        assert (q["last_skip_at"], q["last_skip_reason"]) == (
            T0 + timedelta(days=1), "self_now_material_unreadable: previous")
        got = (await meta())["last_skip"]
        assert (datetime.fromisoformat(got["at"]), got["reason"], got["count"]) == (
            T0 + timedelta(days=1), "self_now_material_unreadable: previous", 2)
        assert "last_skip" not in UPSERT_ASK_SQL  # the next real ask keeps the last skip readable
    finally:
        try:
            await conn.execute("ROLLBACK")  # a grant file that failed leaves its transaction open
            await conn.execute("RESET ROLE")
            await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
            for role in made_roles:
                await conn.execute(f"DROP ROLE {role}")
        finally:
            await conn.close()
