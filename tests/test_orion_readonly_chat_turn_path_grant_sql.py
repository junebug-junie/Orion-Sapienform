"""Orion's read of chat_turn_path, against a REAL Postgres (PR #5691): the real migration, then the real grant.

``ORION_TEST_PG_URI`` must be a throwaway database: this DROPs chat_turn_path and both chat tables.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MIGRATION = REPO / "services/orion-sql-db/manual_migration_chat_turn_path_v1.sql"
GRANT = REPO / "scripts/sql/2026-12-22_grant_orion_readonly_chat_turn_path.sql"
READABLE = {"chat_correlation_id", "path", "session_id", "claimed_at", "first_turn_at", "taken_live_at"}
PG = os.getenv("ORION_TEST_PG_URI", "")


@pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
def test_orion_reads_the_named_columns_and_nothing_added_later():
    psycopg2 = pytest.importorskip("psycopg2")
    conn = psycopg2.connect(PG)
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS chat_turn_path, chat_history_log, aitown_chat_history_log")
    cur.execute("CREATE TABLE chat_history_log (id varchar primary key, response text)")
    cur.execute("SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'")
    if cur.fetchone() is None:
        cur.execute("CREATE ROLE orion_readonly")
    cur.execute(MIGRATION.read_text())
    cur.execute("ALTER TABLE chat_turn_path ADD COLUMN added_later text")
    readable = """SELECT attname FROM pg_attribute WHERE attrelid = 'chat_turn_path'::regclass AND attnum > 0
                  AND has_column_privilege('orion_readonly', attrelid, attnum, 'SELECT')"""
    cur.execute(readable)
    assert cur.fetchall() == []    # the migration alone opens nothing to Orion
    for _ in range(2):
        cur.execute(GRANT.read_text())
    cur.execute(readable)
    assert {row[0] for row in cur.fetchall()} == READABLE
    cur.execute("SELECT has_any_column_privilege('orion_readonly', 'chat_turn_path', 'INSERT, UPDATE')")
    assert cur.fetchone()[0] is False
    conn.close()
