"""scripts/verify_evolving_self_patch1.py: what turns it red, and its SQL against a real Postgres.

The SQL test needs ORION_TEST_PG_URI (a throwaway database: it creates and drops its own schema). CI runs it in
.github/workflows/self-question-door-tests.yml."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

REPO = Path(__file__).resolve().parents[1]
DSN = os.getenv("ORION_TEST_PG_URI")
SPLIT = datetime(2026, 12, 22, 17, 0, tzinfo=timezone.utc)
FIRST_BODY = SPLIT + timedelta(hours=5)


def _load():
    spec = importlib.util.spec_from_file_location("verify_patch1", REPO / "scripts/verify_evolving_self_patch1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V = _load()


def _status(checks, cid):
    return [c["status"] for c in checks if c["check"] == cid]


def _reader(**errors):
    """Every check answers like a healthy ledger, except the ones given an error."""
    good = {
        "C1": {"columns": [f"{table}.{col}" for table, cols in V.COLUMNS.items() for col in cols],
               "found": [[table, "public", "r"] for table in V.COLUMNS]},
        "C2": {"n": 1, "misnamed": 0, "first_at": "b", "split_at": "a", "leaks": [], "misrouted": []},
        "C3": {"version": 149, "created_at": "a", "retest_outcome": "no_prior", "cites": 3, "registered": True,
               "change_note": "first answer to a new question; ...", "has_sitting": False},
        "C4": {"retested": [[150, "moved"]], "outcomes": {"stored": 1}, "linked": 1, "ungrounded": []},
        "C5": 19,
        "C6": {"version": 150, "created_at": "c", "marked": True},
    }
    by_sql = {sql(): cid for cid, sql, _ in V.CHECKS}

    def read(sql):
        cid = by_sql[sql]
        if cid in errors:
            raise RuntimeError(errors[cid])
        return json.dumps(good[cid])

    return read


def test_a_healthy_ledger_exits_0_and_the_unproven_refusal_is_a_note() -> None:
    checks = V.run_checks(_reader())
    assert V.exit_code(checks) == 0
    assert _status(checks, "C4") == ["PASS", "NOTE"]


def test_the_host_reader_accepts_every_query() -> None:
    spec = importlib.util.spec_from_file_location("orion_sql_read", REPO / "scripts/orion_sql_read.py")
    door = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(door)
    for _, sql, _ in V.CHECKS:
        door.check(sql())


def test_c6_runs_the_query_chat_runs() -> None:
    from orion.self_state.reader import SELF_DEFINITION_SQL

    assert SELF_DEFINITION_SQL in V.c6_sql()


def test_a_reader_c6_cannot_parse_exits_2_and_hides_no_other_check(monkeypatch) -> None:
    read = _reader()

    def changed():
        raise RuntimeError("the reader changed shape")

    monkeypatch.setattr(V, "_chat_sql", changed)
    checks = V.run_checks(read)
    assert (_status(checks, "C6"), _status(checks, "C5"), V.exit_code(checks)) == (["CANNOT"], ["PASS"], 2)


def test_hub_still_refuses_an_ungrounded_answer_with_a_reason_c4_looks_for() -> None:
    hub = "".join(p.read_text(encoding="utf-8") for p in (REPO / "services/orion-hub/scripts").glob("*.py"))
    assert any(f'"{reason}"' in hub for reason in V.UNGROUNDED_REASONS), "Hub renamed it: add the new reason to the script"


def test_a_failed_read_exits_2_not_1() -> None:
    checks = V.run_checks(_reader(C2="permission denied for table self_concept_history"))
    assert (_status(checks, "C2"), V.exit_code(checks)) == (["CANNOT"], 2)


@pytest.mark.parametrize("error, status", [
    ("ERROR:  permission denied for view orion_day_correction", "FAIL"),
    ("ERROR:  permission denied for schema orion_scope", "FAIL"),
    ('ERROR:  relation "orion_scope.orion_day_correction" does not exist', "FAIL"),
    ("connection refused", "CANNOT"),
    ("permission denied while trying to connect to the Docker daemon socket", "CANNOT"),
])
def test_only_postgres_saying_no_fails_the_day_correction_grant(error, status) -> None:
    assert _status(V.run_checks(_reader(C5=error)), "C5") == [status]


def test_a_failure_is_not_hidden_by_an_unreadable_check() -> None:
    assert V.exit_code([{"status": "CANNOT"}, {"status": "FAIL"}]) == 1


@pytest.mark.skipif(not DSN, reason="ORION_TEST_PG_URI (throwaway database) required")
def test_the_sql_against_real_postgres(monkeypatch) -> None:
    asyncio.run(_sql_round_trip(monkeypatch))


async def _sql_round_trip(monkeypatch) -> None:
    asyncpg = pytest.importorskip("asyncpg")
    schema = "verify_patch1_" + uuid4().hex[:10]
    scope = schema + "_scope"
    monkeypatch.setattr(V, "HOME_SCHEMA", schema)  # the throwaway schema stands in for public
    conn = await asyncpg.connect(DSN)
    await conn.execute(f'CREATE SCHEMA "{schema}"')
    try:
        await conn.execute(f'SET search_path TO "{schema}"')

        async def judged(cid):
            sql, judge = next((s, j) for c, s, j in V.CHECKS if c == cid)
            return judge(json.loads(await conn.fetchval(sql())))

        async def status(cid):
            return (await judged(cid))[0][0]

        await conn.execute("CREATE TABLE self_concept_history (entry_id text PRIMARY KEY, concept_id text, "
                           "created_at timestamptz, version int, content text, evidence_refs json, "
                           "prior_entry_id text, retest_outcome text, produced_by text DEFAULT "
                           "'curiosity_self_inquiry', withdrawn_at timestamptz)")
        await conn.execute("CREATE TABLE curiosity_finding_register (run_id text, question_ref text)")
        for path in ("scripts/sql/2026-09-18_curiosity_self_questions.sql",
                     "services/orion-sql-db/manual_migration_curiosity_self_question_door_v1.sql",
                     "services/orion-sql-db/manual_migration_self_now_sitting_v1.sql"):
            await conn.execute((REPO / path).read_text())
        # Without Patch 1's own migration, exactly its three columns are missing.
        (state, detail), = await judged("C1")
        assert (state, detail.partition(": ")[2]) == (
            "FAIL", "curiosity_self_questions.words_by, self_concept_history.change_note, "
                    "self_concept_history.change_note_by")
        await conn.execute((REPO / "services/orion-sql-db/manual_migration_evolving_self_patch1_v1.sql").read_text())
        assert await status("C1") == "PASS"
        # A view found before the table, as orion_scope is for orion_readonly.
        await conn.execute(f'CREATE SCHEMA "{scope}"')
        await conn.execute(f'CREATE VIEW "{scope}".self_concept_history AS SELECT * FROM self_concept_history')
        await conn.execute(f'SET search_path TO "{scope}", "{schema}"')
        (state, detail), = await judged("C1")
        assert state == "CANNOT" and f"{scope}.self_concept_history (relkind v)" in detail
        await conn.execute(f'SET search_path TO "{schema}"')

        async def row(entry_id, concept, at, version=1, note=None, retest=None, prior=None):
            await conn.execute(
                "INSERT INTO self_concept_history (entry_id, concept_id, created_at, version, evidence_refs, "
                "change_note, retest_outcome, prior_entry_id) VALUES ($1, $2, $3, $4, '[\"a:1\"]', $5, $6, $7)",
                entry_id, concept, at, version, note, retest, prior)

        # Before the split: one old answer. Nothing is proven yet.
        await row("self-definition:old", "self:definition", SPLIT - timedelta(days=3), 148)
        assert [await status(c) for c in ("C2", "C3", "C4", "C6")] == ["FAIL"] * 4

        await row("self-definition:first", "self:definition", SPLIT, 149,
                  "First answer to a new question; versions up to 148", "no_prior")
        await row("self-body:b1", "self:body", FIRST_BODY)
        assert [await status(c) for c in ("C2", "C6")] == ["PASS", "PASS"]

        # The register entry must be this run's, not any self.now entry.
        await conn.execute("INSERT INTO curiosity_finding_register VALUES ('other', 'self_question:self.now')")
        assert await status("C3") == "FAIL"
        await conn.execute("INSERT INTO curiosity_finding_register VALUES ('first', 'self_question:self.now')")
        assert await status("C3") == "PASS"

        # A retested version is not enough: a finished sitting must link to a version that exists.
        await row("self-definition:second", "self:definition", SPLIT + timedelta(days=2), 150, "moved", "moved",
                  "self-definition:first")

        async def sitting(run_id, outcome, reason=None, entry_id=None):
            await conn.execute("INSERT INTO self_now_sitting (run_id, started_at, unreadable, finished_at, outcome, "
                               "outcome_reason, entry_id) VALUES ($1, $2, '{}', $2, $3, $4, $5)",
                               run_id, SPLIT + timedelta(days=2), outcome, reason, entry_id)

        assert await status("C4") == "FAIL"
        await sitting("lost", "stored", None, "self-definition:never-landed")
        assert await status("C4") == "FAIL"
        await sitting("second", "stored", None, "self-definition:second")
        # A crash is a refusal too, and says nothing about the cite guard.
        await sitting("crash", "refused", "crashed: TypeError")
        (main, _), (kind, note) = await judged("C4")
        assert (main, kind) == ("PASS", "NOTE") and note.startswith("no answer has been refused")
        for reason in V.UNGROUNDED_REASONS:
            await sitting("bare-" + reason, "refused", reason)
            assert f"bare-{reason} ({reason})" in (await judged("C4"))[1][1]

        assert "v150" in (await judged("C6"))[0][1]
        # An answer Orion took back (PR #5941) was still written, so C2 to C4 keep counting it.
        await conn.execute("UPDATE self_concept_history SET withdrawn_at = now() WHERE entry_id = 'self-definition:second'")
        # C6 follows chat's query: it skips such an answer once PR #5941 has changed that query.
        assert ("v149" if "withdrawn_at IS NULL" in V.c6_sql() else "v150") in (await judged("C6"))[0][1]
        assert [await status(c) for c in ("C2", "C3", "C4")] == ["PASS"] * 3

        # A leak: an unmarked self:definition row at the first split instant, between it and the first body row, at
        # the first body row's instant, or later. A row from before the split is not one.
        for at in (SPLIT, SPLIT + timedelta(hours=1), FIRST_BODY, FIRST_BODY + timedelta(days=1)):
            await row("self-definition:leak", "self:definition", at)
            state, detail = (await judged("C2"))[0]
            assert state == "FAIL" and "self-definition:leak" in detail and "self-definition:old" not in detail, at
            await conn.execute("DELETE FROM self_concept_history WHERE entry_id = 'self-definition:leak'")
        assert await status("C2") == "PASS"
        # A self.now answer that landed on the anatomy concept.
        await row("self-body:second", "self:body", FIRST_BODY + timedelta(days=1))
        assert "self-body:second" in (await judged("C2"))[0][1] and await status("C2") == "FAIL"
        await conn.execute("DELETE FROM self_concept_history WHERE entry_id = 'self-body:second'")
        await row("self-definition:wrong-name", "self:body", FIRST_BODY)
        assert await status("C2") == "FAIL"
    finally:
        await conn.execute(f'DROP SCHEMA IF EXISTS "{scope}" CASCADE')
        await conn.execute(f'DROP SCHEMA "{schema}" CASCADE')
        await conn.close()
