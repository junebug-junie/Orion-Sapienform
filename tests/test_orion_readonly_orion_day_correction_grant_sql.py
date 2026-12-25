"""Shape pins and live-gate wiring for scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql (issue #5519)."""
from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SQL_PATH = REPO / "scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql"
MIGRATION_PATH = REPO / "services/orion-sql-db/manual_migration_orion_day_correction_v1.sql"
SQL = SQL_PATH.read_text()
BODY = "\n".join(line.split("--", 1)[0] for line in SQL.splitlines())

EXPECTED_COLUMNS = (
    "correction_id",
    "letter_date",
    "ref",
    "claim",
    "correction",
    "evidence",
    "prior_ids",
    "chat_correlation_id",
    "created_at",
)
HIDDEN_COLUMNS = (
    "offered_at",
    "offered_run_id",
    "priors_retested",
    "priors_moved",
    "outcome_stamped_at",
)


def _statements(sql: str) -> list[str]:
    kept = []
    for line in sql.splitlines():
        if line.lstrip().startswith("--"):
            continue
        kept.append(line.split("--", 1)[0])
    return [part.strip() for part in "\n".join(kept).split(";") if part.strip()]


def _view_columns(body: str) -> list[str]:
    match = re.search(
        r"CREATE OR REPLACE VIEW orion_scope\.orion_day_correction AS\s+SELECT(.*?)FROM",
        body,
        re.S | re.I,
    )
    assert match is not None
    select = match.group(1)
    assert "*" not in select, "view must list explicit columns, never SELECT *"
    return [col.strip().split(".")[-1] for col in select.split(",")]


def _gate():
    spec = importlib.util.spec_from_file_location(
        "blind_gate_day_correction",
        REPO / "scripts/check_orion_readonly_blind_live.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_wrapped_in_single_transaction() -> None:
    assert BODY.strip().startswith("BEGIN;")
    assert BODY.strip().endswith("COMMIT;")


def test_creates_named_column_view_in_orion_scope_and_grants_select_only() -> None:
    assert "CREATE OR REPLACE VIEW orion_scope.orion_day_correction AS" in BODY
    cols = _view_columns(BODY)
    assert cols == list(EXPECTED_COLUMNS)
    for hidden in HIDDEN_COLUMNS:
        assert hidden not in cols
    assert "REVOKE ALL ON public.orion_day_correction FROM orion_readonly;" in BODY
    assert "GRANT SELECT ON orion_scope.orion_day_correction TO orion_readonly;" in BODY
    assert not re.search(r"GRANT\s+(ALL|INSERT|UPDATE|DELETE|TRUNCATE)", BODY, re.I)


def test_the_live_gate_checks_the_day_correction_file_forward() -> None:
    gate = _gate()
    assert SQL_PATH in gate.GRANT_FILES
    assert gate.granted_relations(SQL) == ["orion_scope.orion_day_correction"]
    all_granted = {r for f in gate.GRANT_FILES for r in gate.granted_relations(f.read_text())}
    assert "orion_scope.orion_day_correction" in all_granted
    assert "public.orion_day_correction" not in all_granted

    def make_fake_read(readable: list[str]):
        def fake_read(query: str) -> list[str]:
            if "arm_propensities" in query:
                return []
            if "atttypid IN ('json'" in query and "quote_ident" in query:
                return []
            if "pg_default_acl" in query:
                return ["0"]
            if "strip_arm_keys" in query:
                return []
            if "#scope_ungranted" in query or "#open_whole" in query or "#row_marks" in query or "#owner_rights" in query:
                return []
            if "#statement_timeout" in query:
                return ["statement_timeout=5min"]
            if "#hidden" in query or "#uncovered" in query or "#targetlist" in query:
                return []
            if "bus_fallback_log_meta" in query:
                return ["ok"] if "pg_get_viewdef" in query else ["0"]
            if "personality_choice" in query:
                return ["ok"]
            if "vision_naming_answer" in query and "pg_get_viewdef" in query:
                return ["ok"]
            if query in (gate.READING_VIEW_SQL, gate.READING_VALUES_SQL):
                return ["ok"]
            if "experience_blind_window" in query:
                return ["closed|0|0"] if "'closed'" in query else ["open|0|0"]
            return readable

        return fake_read

    sweep = lambda _s, full=False: (True, ["#rows|0"])
    assert gate.problems(make_fake_read(sorted(all_granted)), sweep, named=all_granted) == []
    missing = sorted(all_granted - {"orion_scope.orion_day_correction"})
    found = gate.problems(make_fake_read(missing), sweep, named=all_granted)
    assert found == [("grant_missing", f"orion_readonly cannot read orion_scope.orion_day_correction ({SQL_PATH.name})")]


def test_the_day_correction_file_opens_the_view_and_leaves_the_table_and_internal_columns_closed() -> None:
    """Applies the real SQL file twice against the real migration table, then checks access as orion_readonly."""
    uri = os.environ.get("BLIND_ARM_GUARD_TEST_POSTGRES_URI")
    if not uri:
        if os.environ.get("GITHUB_WORKFLOW") == "orion_readonly blind-arm guard":
            pytest.fail("the workflow lost BLIND_ARM_GUARD_TEST_POSTGRES_URI")
        pytest.skip("no throwaway Postgres")
    if "55432" in uri or "/conjourney" in uri:
        pytest.fail("BLIND_ARM_GUARD_TEST_POSTGRES_URI points at the live database")
    import psycopg2

    conn = psycopg2.connect(uri)
    try:
        with conn.cursor() as cur:
            cur.execute("DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object THEN NULL; END $$")
            cur.execute("DROP VIEW IF EXISTS orion_scope.orion_day_correction")
            cur.execute("DROP TABLE IF EXISTS public.orion_day_correction CASCADE")
            cur.execute(MIGRATION_PATH.read_text())
            cur.execute(
                """
                INSERT INTO public.orion_day_correction (
                    correction_id, letter_date, ref, claim, correction,
                    evidence, prior_ids, chat_correlation_id,
                    offered_at, offered_run_id, priors_retested, priors_moved, outcome_stamped_at
                ) VALUES (
                    '11111111-1111-4111-8111-111111111111', '2026-12-19', 'claim:1',
                    'old claim', 'corrected claim',
                    '[{"kind": "note"}]'::jsonb, ARRAY['prior:1'], 'corr-1',
                    now(), 'run-1', ARRAY['prior:1'], ARRAY['prior:1'], now()
                )
                """
            )
            # As if a stale base-table grant existed: the file's REVOKE must close it again.
            cur.execute("GRANT SELECT ON public.orion_day_correction TO orion_readonly")
        conn.commit()
        conn.autocommit = True
        statements = _statements(SQL)
        assert statements[0] == "BEGIN" and statements[-1] == "COMMIT"
        assert any(statement.startswith("SET LOCAL lock_timeout") for statement in statements)
        with conn.cursor() as cur:
            for _ in range(2):
                for statement in statements:
                    cur.execute(statement)
        conn.autocommit = False
        with conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE orion_readonly")
            cur.execute(
                "SELECT correction_id::text, letter_date::text, ref, claim, correction, "
                "evidence::text, prior_ids, chat_correlation_id, created_at IS NOT NULL "
                "FROM orion_scope.orion_day_correction"
            )
            rows = cur.fetchall()
            assert rows == [(
                "11111111-1111-4111-8111-111111111111",
                "2026-12-19",
                "claim:1",
                "old claim",
                "corrected claim",
                '[{"kind": "note"}]',
                ["prior:1"],
                "corr-1",
                True,
            )]
            for col in HIDDEN_COLUMNS:
                cur.execute("SAVEPOINT d")
                with pytest.raises(psycopg2.errors.UndefinedColumn):
                    cur.execute(f"SELECT {col} FROM orion_scope.orion_day_correction")
                cur.execute("ROLLBACK TO SAVEPOINT d")
            cur.execute("SAVEPOINT d")
            with pytest.raises(psycopg2.errors.InsufficientPrivilege):
                cur.execute("SELECT 1 FROM public.orion_day_correction")
            cur.execute("ROLLBACK TO SAVEPOINT d")
    finally:
        if not conn.autocommit:
            conn.rollback()
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("ROLLBACK")
            cur.execute("DROP VIEW IF EXISTS orion_scope.orion_day_correction")
            cur.execute("DROP TABLE IF EXISTS public.orion_day_correction CASCADE")
        conn.close()
