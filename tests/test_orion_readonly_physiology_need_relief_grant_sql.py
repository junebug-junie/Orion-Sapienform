"""Shape pins for scripts/sql/2026-12-09_grant_orion_readonly_physiology_need_relief.sql (needs-not-cost Patch 3).

Orion's read role gets SELECT on the learned relief table and nothing else. The file says the rows hold numbers and
code words only; this test pins the table's columns so a new column is read for private text before the grant
covers it (the same rule as the physiology_state grant).
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SQL = (ROOT / "scripts/sql/2026-12-09_grant_orion_readonly_physiology_need_relief.sql").read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--")).strip()
DDL = (ROOT / "services/orion-sql-db/manual_migration_physiology_need_relief_v1.sql").read_text()
COLUMNS = ["computed_at", "family", "need", "r", "mean_drop", "n", "se", "p_value", "bh_pass", "learned",
           "horizon_sec", "unmatched", "n_controls", "closes", "status", "max_episodes", "learnable", "act_horizon_sec",
           "window_start", "window_end", "need_source"]


def test_one_transaction_one_select_grant():
    stmts = [s.strip() for s in BODY.split(";") if s.strip()]
    assert stmts == ["BEGIN", "GRANT SELECT ON public.physiology_need_relief TO orion_readonly", "COMMIT"]


def test_no_write_or_wider_privilege():
    for word in ("INSERT", "UPDATE", "DELETE", "TRUNCATE", "ALL", "REVOKE", "ALTER", "CREATE", "DROP"):
        assert not re.search(rf"\b{word}\b", BODY), word


def test_table_columns_are_pinned_and_text_columns_are_code_words():
    block = re.search(r"CREATE TABLE IF NOT EXISTS physiology_need_relief \((.+?)\n\);", DDL, re.S).group(1)
    names = [ln.strip().split()[0] for ln in block.splitlines() if ln.strip() and not ln.strip().startswith("PRIMARY")]
    assert names == COLUMNS
    text_cols = [ln.strip().split()[0] for ln in block.splitlines() if " text " in f" {ln.strip()} "]
    assert text_cols == ["family", "need", "status", "need_source"]


def test_writer_writes_exactly_these_columns():
    src = (ROOT / "services/orion-durable-runs/app/relief_store.py").read_text()
    cols = re.search(r"INSERT INTO physiology_need_relief \(([^)]+)\)", src).group(1)
    assert [c.strip() for c in cols.replace("\n", " ").split(",")] == COLUMNS


def test_file_carries_the_hand_apply_check_and_undo_commands():
    assert "docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1" in SQL
    assert "has_table_privilege('orion_readonly', 'public.physiology_need_relief', 'SELECT')" in SQL
    assert "REVOKE SELECT ON public.physiology_need_relief FROM orion_readonly;" in SQL
