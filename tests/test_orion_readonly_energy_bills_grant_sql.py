"""Orion's read of their power bills and graded guesses (issue #5738), against a REAL Postgres.

``ORION_TEST_PG_URI`` must be a throwaway database: this DROPs the four tables. The three energy tables have no
migration (sql-writer's models make them), so their columns are read from the model file.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GRANT = REPO / "scripts/sql/2026-12-23_grant_orion_readonly_energy_bills.sql"
MODELS = REPO / "services/orion-sql-writer/app/models/energy.py"
MIGRATIONS = [REPO / f"services/orion-sql-db/manual_migration_prediction_bill_forecast_{n}.sql" for n in ("v1", "regrades_v1")]
MODEL_TABLES = ("energy_bill_actual", "energy_reconcile", "energy_stakes_snapshot")
CLOSED = {"energy_bill_actual": {"source_file", "statement_artifact_id"}}
PG = os.getenv("ORION_TEST_PG_URI", "")


def _model_columns(table: str) -> set[str]:
    [body] = [c for c in re.split(r"^class ", MODELS.read_text(), flags=re.M) if f'__tablename__ = "{table}"' in c]
    return set(re.findall(r"^    (\w+) = Column\(", body, re.M))


@pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
def test_orion_reads_every_column_but_the_two_that_could_name_juniper():
    psycopg2 = pytest.importorskip("psycopg2")
    conn = psycopg2.connect(PG)
    conn.autocommit = True
    cur = conn.cursor()
    tables = (*MODEL_TABLES, "prediction_bill_forecast")
    cur.execute(f"DROP TABLE IF EXISTS {', '.join(tables)}")
    cur.execute("SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'")
    if cur.fetchone() is None:
        cur.execute("CREATE ROLE orion_readonly")
    for table in MODEL_TABLES:
        cur.execute(f"CREATE TABLE {table} ({', '.join(f'{c} text' for c in sorted(_model_columns(table)))})")
    for path in MIGRATIONS:
        cur.execute(path.read_text())

    def columns(table: str, readable: bool) -> set[str]:
        cur.execute("SELECT attname FROM pg_attribute WHERE attrelid = %s::regclass AND attnum > 0 "
                    "AND has_column_privilege('orion_readonly', attrelid, attnum, 'SELECT') = %s", (table, readable))
        return {row[0] for row in cur.fetchall()}

    assert all(columns(t, True) == set() for t in tables)
    for _ in range(2):
        cur.execute(GRANT.read_text())
    for table in tables:
        assert columns(table, False) == CLOSED.get(table, set()), table
        assert columns(table, True)
        cur.execute("SELECT has_any_column_privilege('orion_readonly', %s, 'INSERT, UPDATE')", (table,))
        assert cur.fetchone()[0] is False
        cur.execute(f"ALTER TABLE {table} ADD COLUMN added_later text")
        assert "added_later" in columns(table, False)
    conn.close()
