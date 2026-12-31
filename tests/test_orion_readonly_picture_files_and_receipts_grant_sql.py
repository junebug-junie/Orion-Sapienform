"""Orion's read of picture file records and message dismissals (issue #5813), against a REAL Postgres.

``ORION_TEST_PG_URI`` must be a throwaway database: this DROPs the four tables. The notify tables have no
migration (sql-writer's models make them), so their columns are read from the model file.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GRANT = REPO / "scripts/sql/2026-12-24_grant_orion_readonly_picture_files_and_receipts.sql"
MODELS = REPO / "services/orion-sql-writer/app/models/notify_models.py"
PICTURES = REPO / "services/orion-sql-db/manual_migration_reverie_visual_chain.sql"
OPEN = {
    "reverie_visual_artifact": {"sha256", "chain_id", "step_index", "mime", "bytes", "width", "height", "created_at"},
    "notify_receipts": {"message_id", "receipt_type", "received_at"},
}
CLOSED = {
    "reverie_visual_artifact": {"path", "description"},
    "notify_receipts": {"receipt_id", "session_id", "created_at"},
}
PG = os.getenv("ORION_TEST_PG_URI", "")


def _model_columns(table: str) -> set[str]:
    [body] = [c for c in re.split(r"^class ", MODELS.read_text(), flags=re.M) if f'__tablename__ = "{table}"' in c]
    return set(re.findall(r"^    (\w+) = Column\(", body, re.M))


@pytest.mark.skipif(not PG, reason="ORION_TEST_PG_URI not set (throwaway Postgres only)")
def test_orion_counts_file_records_and_dismissals_and_reads_nothing_else():
    psycopg2 = pytest.importorskip("psycopg2")
    conn = psycopg2.connect(PG)
    conn.autocommit = True
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS reverie_visual_artifact, reverie_visual_chain, notify_receipts, notify_requests CASCADE")
    cur.execute("SELECT 1 FROM pg_roles WHERE rolname = 'orion_readonly'")
    if cur.fetchone() is None:
        cur.execute("CREATE ROLE orion_readonly")
    cur.execute(PICTURES.read_text())
    for table in ("notify_receipts", "notify_requests"):
        cur.execute(f"CREATE TABLE {table} ({', '.join(f'{c} ' + ('jsonb' if c == 'tags' else 'text') for c in sorted(_model_columns(table)))})")
    # Orion could already read these two on the live database.
    cur.execute("GRANT SELECT ON reverie_visual_chain, notify_requests TO orion_readonly")

    def columns(table: str, readable: bool) -> set[str]:
        cur.execute("SELECT attname FROM pg_attribute WHERE attrelid = %s::regclass AND attnum > 0 "
                    "AND has_column_privilege('orion_readonly', attrelid, attnum, 'SELECT') = %s", (table, readable))
        return {row[0] for row in cur.fetchall()}

    assert all(columns(t, True) == set() for t in OPEN)
    for _ in range(2):
        cur.execute(GRANT.read_text())
    for table in OPEN:
        assert columns(table, True) == OPEN[table]
        assert columns(table, False) == CLOSED[table]
        cur.execute("SELECT has_any_column_privilege('orion_readonly', %s, 'INSERT, UPDATE')", (table,))
        assert cur.fetchone()[0] is False

    cur.execute("INSERT INTO reverie_visual_chain (chain_id, created_at, theme_key, terminal_reason, chain_json) "
                "VALUES ('a', now(), 't', 'x', '{}'), ('b', now(), 't', 'x', '{}')")
    cur.execute("INSERT INTO reverie_visual_artifact (sha256, chain_id, step_index, mime, bytes, path) "
                "VALUES ('s1', 'a', 0, 'image/png', 9, '/x'), ('s2', 'a', 1, 'image/png', 9, '/y')")
    cur.execute("INSERT INTO notify_requests (message_id, event_kind, tags, message_dismissed_at) VALUES "
                "('m1', 'orion.chat.message', '[\"endogenous_outreach\"]', NULL), "
                "('m2', 'orion.chat.message', '[\"endogenous_outreach\", \"other\"]', NULL), "
                "('m3', 'orion.chat.message', '[\"endogenous_outreach\"]', NULL), "
                "('m4', 'security.alert', NULL, NULL), ('m5', 'orion.chat.message', '[\"daily\"]', NULL)")
    cur.execute("INSERT INTO notify_receipts (message_id, receipt_type) VALUES ('m1', 'seen'), ('m1', 'dismissed'), "
                "('m2', 'seen'), ('m4', 'dismissed'), ('m5', 'dismissed')")
    # The two counts written in the grant file's header, run as Orion's own role.
    header = "\n".join(line.removeprefix("--") for line in GRANT.read_text().splitlines() if line.startswith("--"))
    [pictures, dismissed] = re.findall(r"^   SELECT count.*?;", header, re.S | re.M)
    cur.execute("SET ROLE orion_readonly")
    cur.execute(pictures)
    assert cur.fetchone() == (2, 1)
    cur.execute(dismissed)
    assert cur.fetchone() == (3, 1)
    for table in OPEN:
        with pytest.raises(psycopg2.errors.InsufficientPrivilege):
            cur.execute(f"SELECT * FROM {table}")
    cur.execute("RESET ROLE")
    for table in OPEN:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN added_later text")
        assert "added_later" in columns(table, False)
    conn.close()
