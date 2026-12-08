"""Shape pins for scripts/sql/2026-12-08_grant_orion_readonly_physiology_state.sql.

Orion's read role gets SELECT on its own body ticks and nothing else.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SQL = (ROOT / "scripts/sql/2026-12-08_grant_orion_readonly_physiology_state.sql").read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--")).strip()
TABLE_DDL = (ROOT / "services/orion-sql-db/manual_migration_physiology_state_v1.sql").read_text()
WRITER_MODEL = (ROOT / "services/orion-sql-writer/app/models/physiology_state.py").read_text()
KNOWN_COLUMNS = ["tick_id", "generated_at", "constraints", "warnings", "created_at"]


def test_only_one_select_grant_on_physiology_state():
    assert BODY == "GRANT SELECT ON public.physiology_state TO orion_readonly;"


def test_no_write_or_wider_privilege():
    for word in ("INSERT", "UPDATE", "DELETE", "TRUNCATE", "ALL", "REVOKE", "ALTER", "CREATE"):
        assert not re.search(rf"\b{word}\b", BODY), word


def test_granted_table_has_no_text_columns_beyond_the_known_five():
    # If a column is added to physiology_state, re-check it for private text before this grant covers it.
    cols = re.search(r"CREATE TABLE IF NOT EXISTS physiology_state \((.+?)\n\);", TABLE_DDL, re.S)
    assert cols
    names = [line.strip().split()[0] for line in cols.group(1).splitlines() if line.strip()]
    assert names == KNOWN_COLUMNS


def test_writer_model_has_the_same_five_columns():
    # sql-writer's create_all builds the table from this model at boot, so pin it too.
    cls = WRITER_MODEL.split("class PhysiologyStateSQL(Base):", 1)[1].split("__table_args__", 1)[0]
    names = re.findall(r"^\s+(\w+)\s*=\s*Column\(", cls, re.M)
    assert names == KNOWN_COLUMNS


def test_file_carries_the_hand_apply_command():
    assert "docker exec -i orion-athena-sql-db psql -U postgres -d conjourney" in SQL
    assert "has_table_privilege('orion_readonly', 'public.physiology_state', 'SELECT')" in SQL
