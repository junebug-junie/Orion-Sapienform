"""Shape pins and throwaway-Postgres checks for
scripts/sql/2026-12-20_grant_orion_readonly_fingerprints_and_pe_history.sql
(issue #5524, issue #4354).
"""
from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path

import pytest

from orion.sky_trail.blind import BLIND_COLUMNS
from orion.sql_migration_drift import auto_apply_refusals

REPO = Path(__file__).resolve().parents[1]
SQL_PATH = REPO / "scripts/sql/2026-12-20_grant_orion_readonly_fingerprints_and_pe_history.sql"
PE_MIGRATION_PATH = REPO / "services/orion-sql-db/manual_migration_node_prediction_error_history_v1.sql"
EXPECTED_RELATIONS = [
    "public.orion_schema_fingerprints",
    "public.substrate_node_prediction_error_history",
]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _sql_body(sql: str) -> str:
    stripped = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    lines = []
    for line in stripped.splitlines():
        if line.lstrip().startswith("--"):
            continue
        lines.append(line.split("--", 1)[0])
    return "\n".join(lines)


def _statements(sql: str) -> list[str]:
    return [part.strip() for part in _sql_body(sql).split(";") if part.strip()]


def test_single_transaction_with_lock_timeout_and_exact_select_grants() -> None:
    sql = SQL_PATH.read_text(encoding="utf-8")
    stmts = _statements(sql)
    assert stmts[0] == "BEGIN"
    assert stmts[-1] == "COMMIT"
    assert "SET LOCAL lock_timeout = '10s'" in stmts
    assert stmts == [
        "BEGIN",
        "SET LOCAL lock_timeout = '10s'",
        "GRANT SELECT ON public.orion_schema_fingerprints TO orion_readonly",
        "GRANT SELECT ON public.substrate_node_prediction_error_history TO orion_readonly",
        "COMMIT",
    ]


def test_no_write_ddl_or_revoke_statements_in_sql_body() -> None:
    body = _sql_body(SQL_PATH.read_text(encoding="utf-8"))
    for forbidden in (
        r"\bINSERT\b",
        r"\bUPDATE\b",
        r"\bDELETE\b",
        r"\bTRUNCATE\b",
        r"\bREFERENCES\b",
        r"\bTRIGGER\b",
        r"\bCREATE\b",
        r"\bALTER\b",
        r"\bDROP\b",
        r"\bREVOKE\b",
        r"\bGRANT\s+ALL\b",
    ):
        assert not re.search(forbidden, body, re.I), f"unexpected SQL token: {forbidden}"


def test_apply_wrapper_accepts_grant_and_sees_no_revokes() -> None:
    wrapper = _load("apply_orion_readonly_grant_fp_pe", REPO / "scripts/apply_orion_readonly_grant.py")
    sql = SQL_PATH.read_text(encoding="utf-8")
    assert wrapper._grants_to_readonly(sql) is True
    assert wrapper._revoke_targets(sql) == []


def test_blind_gate_reverse_parser_finds_both_tables_and_neither_is_blind() -> None:
    gate = _load("blind_gate_fp_pe", REPO / "scripts/check_orion_readonly_blind_live.py")
    sql = SQL_PATH.read_text(encoding="utf-8")
    assert gate.granted_relations(sql) == EXPECTED_RELATIONS
    named = gate.named_anywhere()
    for rel in EXPECTED_RELATIONS:
        assert rel in named
        bare = rel.split(".", 1)[1]
        assert bare not in BLIND_COLUMNS


def test_auto_apply_refuses_grant_file() -> None:
    sql = SQL_PATH.read_text(encoding="utf-8")
    refusals = auto_apply_refusals(sql)
    assert refusals, "GRANT files must never pass the post-pull auto-apply allowlist"


def test_grant_file_on_throwaway_postgres_is_idempotent_select_only_and_arm_free() -> None:
    uri = os.environ.get("BLIND_ARM_GUARD_TEST_POSTGRES_URI", "").strip()
    if not uri:
        if os.environ.get("GITHUB_WORKFLOW") == "orion_readonly blind-arm guard":
            pytest.fail("the workflow lost BLIND_ARM_GUARD_TEST_POSTGRES_URI")
        pytest.skip("no throwaway Postgres (BLIND_ARM_GUARD_TEST_POSTGRES_URI unset)")
    if "55432" in uri or "conjourney" in uri.lower():
        pytest.fail("BLIND_ARM_GUARD_TEST_POSTGRES_URI points at the live database")
    import psycopg2

    gate = _load("blind_gate_fp_pe_pg", REPO / "scripts/check_orion_readonly_blind_live.py")
    fp_mod = _load("schema_fingerprint_fp_pe", REPO / "orion/core/storage/schema_fingerprint.py")
    grant_stmts = _statements(SQL_PATH.read_text(encoding="utf-8"))
    pe_migration_sql = PE_MIGRATION_PATH.read_text(encoding="utf-8")

    conn = psycopg2.connect(uri)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "DO $$ BEGIN CREATE ROLE orion_readonly; EXCEPTION WHEN duplicate_object THEN NULL; END $$"
            )
            cur.execute("DROP TABLE IF EXISTS public.orion_schema_fingerprints CASCADE")
            cur.execute("DROP TABLE IF EXISTS public.substrate_node_prediction_error_history CASCADE")
            cur.execute(fp_mod._CREATE_FINGERPRINT_TABLE)
            cur.execute(pe_migration_sql)
            cur.execute(
                "REVOKE ALL ON public.orion_schema_fingerprints, "
                "public.substrate_node_prediction_error_history FROM orion_readonly"
            )
            cur.execute(
                "INSERT INTO public.orion_schema_fingerprints (name, sha256) VALUES (%s, %s)",
                ("memory_cards.sql", "deadbeef" * 8),
            )
            cur.execute(
                "INSERT INTO public.substrate_node_prediction_error_history (node_id, observed_at, value) "
                "VALUES (%s, '2026-12-20T00:00:00Z'::timestamptz, %s)",
                ("node:prediction.room", 0.42),
            )
            cur.execute("SET LOCAL ROLE orion_readonly")
            for rel in EXPECTED_RELATIONS:
                cur.execute("SAVEPOINT pre")
                with pytest.raises(psycopg2.Error) as pre_exc:
                    cur.execute(f"SELECT 1 FROM {rel}")
                assert pre_exc.value.pgcode == "42501", f"expected 42501 before grant on {rel}"
                cur.execute("ROLLBACK TO SAVEPOINT pre")
        conn.commit()

        # Apply the grant file twice to prove idempotency, including BEGIN / SET LOCAL / COMMIT.
        conn.autocommit = True
        with conn.cursor() as cur:
            for _ in range(2):
                for stmt in grant_stmts:
                    cur.execute(stmt)

        # Verify SELECT works on every column and INSERT/UPDATE/DELETE fail with 42501 as orion_readonly.
        conn.autocommit = False
        with conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE orion_readonly")
            cur.execute(
                "SELECT name, sha256, applied_at FROM public.orion_schema_fingerprints ORDER BY name"
            )
            fp_rows = cur.fetchall()
            assert len(fp_rows) == 1
            assert fp_rows[0][0] == "memory_cards.sql"
            assert fp_rows[0][1] == "deadbeef" * 8
            assert fp_rows[0][2] is not None

            cur.execute(
                "SELECT node_id, observed_at, value, recorded_at "
                "FROM public.substrate_node_prediction_error_history ORDER BY node_id, observed_at"
            )
            pe_rows = cur.fetchall()
            assert len(pe_rows) == 1
            assert pe_rows[0][0] == "node:prediction.room"
            assert pe_rows[0][2] == pytest.approx(0.42)
            assert pe_rows[0][3] is not None

            write_attempts = (
                "INSERT INTO public.orion_schema_fingerprints (name, sha256) VALUES ('x.sql', '00')",
                "UPDATE public.orion_schema_fingerprints SET sha256 = '11' WHERE name = 'memory_cards.sql'",
                "DELETE FROM public.orion_schema_fingerprints WHERE name = 'memory_cards.sql'",
                "INSERT INTO public.substrate_node_prediction_error_history (node_id, observed_at, value) "
                "VALUES ('node:prediction.body', '2026-12-20T01:00:00Z'::timestamptz, 0.5)",
                "UPDATE public.substrate_node_prediction_error_history SET value = 1.0 "
                "WHERE node_id = 'node:prediction.room'",
                "DELETE FROM public.substrate_node_prediction_error_history "
                "WHERE node_id = 'node:prediction.room'",
            )
            for sql in write_attempts:
                cur.execute("SAVEPOINT w")
                with pytest.raises(psycopg2.Error) as exc_info:
                    cur.execute(sql)
                assert exc_info.value.pgcode == "42501", f"expected 42501 for {sql}, got {exc_info.value.pgcode}"
                cur.execute("ROLLBACK TO SAVEPOINT w")
        conn.rollback()

        # Verify ARM_COLUMNS_SQL finds zero arm columns readable by orion_readonly.
        with conn.cursor() as cur:
            cur.execute(gate.ARM_COLUMNS_SQL)
            assert cur.fetchall() == []
    finally:
        try:
            if not conn.autocommit:
                conn.rollback()
            else:
                with conn.cursor() as cur:
                    cur.execute("ROLLBACK")
        except Exception:
            pass
        try:
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("DROP TABLE IF EXISTS public.orion_schema_fingerprints CASCADE")
                cur.execute("DROP TABLE IF EXISTS public.substrate_node_prediction_error_history CASCADE")
        finally:
            conn.close()
