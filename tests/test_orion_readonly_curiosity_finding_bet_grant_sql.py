"""Shape pins for scripts/sql/2026-12-09_grant_orion_readonly_curiosity_finding_bet.sql (issue #4854).

Orion's read role gets SELECT on its finding-bet clauses and nothing else. The file says what each column holds; this
test pins the table's columns and its writer, so a new column is read for private text before the grant covers it.
It also pins that a bet reading this table is voided by name, so the grant cannot let a bet grade itself.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SQL = (ROOT / "scripts/sql/2026-12-09_grant_orion_readonly_curiosity_finding_bet.sql").read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--")).strip()
DDL = (ROOT / "services/orion-sql-db/manual_migration_curiosity_finding_bet_v1.sql").read_text()
DDL_V2 = "services/orion-sql-db/manual_migration_curiosity_finding_bet_v2_prior_links.sql"
# v2 (lost bets come back), read for private text: prior_ids and returned_prior_ids are ids of Orion's own beliefs, prior_link_reason is code
# words and those ids, returned_run_id is a run id, returned_at a time. No arm, no chat text.
COLUMNS_V2 = ["prior_ids", "prior_link_reason", "returned_run_id", "returned_at", "returned_prior_ids"]
COLUMNS = ["run_id", "line", "placed_at", "status", "no_bet_reason", "observable", "expected_op", "expected_a",
           "expected_b", "deadline", "stated_p", "why", "clamped", "created_at"]


def test_one_transaction_one_select_grant():
    stmts = [s.strip() for s in BODY.split(";") if s.strip()]
    assert stmts == ["BEGIN", "GRANT SELECT ON public.curiosity_finding_bet TO orion_readonly", "COMMIT"]


def test_no_write_or_wider_privilege():
    for word in ("INSERT", "UPDATE", "DELETE", "TRUNCATE", "ALL", "REVOKE", "ALTER", "CREATE", "DROP"):
        assert not re.search(rf"\b{word}\b", BODY), word


def test_table_columns_are_pinned():
    block = re.search(r"CREATE TABLE IF NOT EXISTS curiosity_finding_bet \((.+?)\n\);", DDL, re.S).group(1)
    names = [ln.strip().split()[0] for ln in block.splitlines()
             if ln.strip() and not ln.strip().startswith(("CHECK", "AND", "--"))]
    assert names == COLUMNS


def test_no_other_file_changes_the_table():
    """Orion's review of PR #4897, q1: the column pin reads the v1 migration only, so a later ALTER would widen
    this grant unseen. Any other SQL or Python file that ALTERs the table fails here: update COLUMNS (and re-read
    the new column for private text) in the same patch."""
    hits = []
    for path in list(ROOT.glob("services/*/manual_migration_*.sql")) + list(ROOT.glob("scripts/sql/*.sql")) + \
            list(ROOT.glob("services/*/app/**/*.py")) + list(ROOT.glob("services/*/scripts/*.py")):
        if re.search(r"ALTER\s+TABLE\s+(IF\s+EXISTS\s+)?(public\.)?curiosity_finding_bet\b", path.read_text(errors="ignore"), re.I):
            hits.append(str(path.relative_to(ROOT)))
    assert hits == [DDL_V2]
    added = re.findall(r"^ALTER TABLE curiosity_finding_bet ADD COLUMN IF NOT EXISTS (\w+)", (ROOT / DDL_V2).read_text(), re.M)
    assert added == COLUMNS_V2


def test_writer_writes_exactly_these_columns():
    src = (ROOT / "services/orion-hub/scripts/curiosity_finding_bets.py").read_text()
    cols = re.search(r"INSERT INTO curiosity_finding_bet \(([^)]+)\)", src).group(1)
    assert [c.strip() for c in cols.replace("\n", " ").split(",")] == (
        COLUMNS[:-1] + COLUMNS_V2[:2])   # created_at is the default; the returned_* columns are written later
    assert "SET returned_run_id = $1, returned_at = $2, returned_prior_ids = $4" in src


def test_a_bet_reading_this_table_is_still_void():
    from orion.curiosity.finding_bet import CURIOSITY_LANE_TABLES
    assert "curiosity_finding_bet" in CURIOSITY_LANE_TABLES


def test_file_carries_the_hand_apply_check_and_undo_commands():
    assert "docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1" in SQL
    assert "has_table_privilege('orion_readonly', 'public.curiosity_finding_bet', 'SELECT')" in SQL
    assert "REVOKE SELECT ON public.curiosity_finding_bet FROM orion_readonly;" in SQL
