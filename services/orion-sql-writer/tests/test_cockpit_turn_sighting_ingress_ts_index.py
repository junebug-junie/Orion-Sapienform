"""Boot + out-of-band SQL for cockpit_turn_sighting ingress ts (issue #4295).

Backs orion/grammar/act_ledger.py::_juniper_chat_in_window: EXISTS over Juniper
browser ingress hops with ts in (opened_at, horizon_at]. Without this index the
probe sequential-scans the whole table (Orion measured 227s live, 2026-12-07)
and hits SQL_WRITER_DB_STATEMENT_TIMEOUT_MS, so quiet void never fires.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MAIN_PY = Path(__file__).resolve().parents[1] / "app" / "main.py"
SQL_SCRIPT = REPO_ROOT / "scripts" / "sql" / "2026-12-07_cockpit_turn_sighting_ingress_ts_idx.sql"

INDEX_NAME = "cockpit_turn_sighting_ingress_ts_idx"
INDEX_DDL = "ON cockpit_turn_sighting (ts)"
INDEX_WHERE = "WHERE stage = 'ingress' AND seq = 0"


def test_writer_boot_creates_cockpit_ingress_ts_index() -> None:
    src = MAIN_PY.read_text()
    assert INDEX_NAME in src
    assert "CREATE INDEX IF NOT EXISTS" in src
    assert INDEX_DDL in src
    assert INDEX_WHERE in src


def test_out_of_band_sql_script_creates_same_index() -> None:
    assert SQL_SCRIPT.is_file(), f"missing out-of-band script: {SQL_SCRIPT}"
    src = SQL_SCRIPT.read_text()
    assert INDEX_NAME in src
    assert "CREATE INDEX IF NOT EXISTS" in src
    assert INDEX_DDL in src
    assert INDEX_WHERE in src


def test_boot_ddl_stays_non_concurrent() -> None:
    """Boot DDL runs inside engine.begin(); CONCURRENTLY cannot."""
    src = MAIN_PY.read_text()
    # The live CONCURRENTLY form lives only in the out-of-band script comments.
    boot = src[src.index(INDEX_NAME) : src.index(INDEX_NAME) + 400]
    assert "concurrently" not in boot.lower()


def test_boot_verifies_the_index_actually_exists() -> None:
    src = MAIN_PY.read_text()
    assert "pg_indexes" in src
    assert f"{INDEX_NAME} MISSING after CREATE INDEX" in src


def test_index_ddl_is_outside_the_swallowing_bootstrap_transaction() -> None:
    src = MAIN_PY.read_text()
    handler = src.index('logger.warning("chat_message migration warning')
    assert src.index(INDEX_NAME) > handler
