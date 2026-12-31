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
METER_ID = {"usage_point_id"}
CLOSED = {"energy_bill_actual": METER_ID | {"source_file", "statement_artifact_id"}, "prediction_bill_forecast": set()}
OPEN_COUNTS = {"energy_bill_actual": 15, "energy_reconcile": 22, "energy_stakes_snapshot": 16, "prediction_bill_forecast": 32}
PG = os.getenv("ORION_TEST_PG_URI", "")


def _model_columns(table: str) -> set[str]:
    [body] = [c for c in re.split(r"^class ", MODELS.read_text(), flags=re.M) if f'__tablename__ = "{table}"' in c]
    return set(re.findall(r"^    (\w+) = Column\(", body, re.M))


@pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
def test_orion_reads_every_column_but_those_that_could_identify_juniper():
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
    # The live check written in the grant file's header, run as Orion's own role.
    header = "\n".join(line.removeprefix("--") for line in GRANT.read_text().splitlines() if line.startswith("--"))
    cur.execute("SET ROLE orion_readonly")
    cur.execute(re.search(r"SELECT c\.relname.*?ORDER BY 1", header, re.S).group(0))
    assert {name: opened for name, opened, _ in cur.fetchall()} == OPEN_COUNTS
    # A real read, not only a privilege: the granted columns come back by name, and SELECT * is refused.
    for table in tables:
        names = ", ".join(sorted(columns(table, True)))
        cur.execute(f"SELECT {names} FROM {table} LIMIT 5")
        if CLOSED.get(table, METER_ID):
            with pytest.raises(psycopg2.errors.InsufficientPrivilege):
                cur.execute(f"SELECT * FROM {table} LIMIT 5")
    # Orion's self-monitor report reads the graded guesses with this SQL (orion/self_monitor/collect.py).
    from orion.self_monitor.collect import SOURCES
    for name, sql, _ in SOURCES:
        if name.startswith("prediction_bill_forecast_"):
            cur.execute(sql.replace(":since", "now()"))
    cur.execute("RESET ROLE")
    for table in tables:
        assert columns(table, False) == CLOSED.get(table, METER_ID), table
        assert len(columns(table, True)) == OPEN_COUNTS[table]
        cur.execute("SELECT has_any_column_privilege('orion_readonly', %s, 'INSERT, UPDATE')", (table,))
        assert cur.fetchone()[0] is False
        cur.execute(f"ALTER TABLE {table} ADD COLUMN added_later text")
        assert "added_later" in columns(table, False)
    conn.close()
