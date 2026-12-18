"""The shelf grant names every column dig reads, and no column the blind list forbids."""
from __future__ import annotations

import re
from pathlib import Path

from orion.dream.introspect_sql import BLIND_FORBIDDEN_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SQL = (ROOT / "scripts/sql/2026-12-18_grant_orion_readonly_project_shelf.sql").read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--"))
DDL = (ROOT / "services/orion-sql-db/manual_migration_orion_project_v6.sql").read_text()


def _table_columns(table: str) -> list[str]:
    block = re.search(rf"CREATE TABLE IF NOT EXISTS {table} \((.*?)\n\);", DDL, re.S).group(1)
    names = []
    for line in block.splitlines():
        stripped = line.strip().rstrip(",")
        if not stripped or stripped.startswith(("CONSTRAINT", "PRIMARY", "UNIQUE", "CHECK")):
            continue
        names.append(stripped.split()[0])
    return names


def _granted(table: str) -> list[str]:
    match = re.search(
        rf"GRANT SELECT \(([^)]*)\)\s+ON public\.{table} TO orion_readonly", BODY, re.S)
    assert match, table
    return [part.strip() for part in match.group(1).replace("\n", " ").split(",") if part.strip()]


def test_each_grant_is_exactly_the_columns_the_migration_creates():
    assert _granted("orion_project_idea") == _table_columns("orion_project_idea")
    assert _granted("orion_project_choice") == _table_columns("orion_project_choice")


def test_no_forbidden_column_and_no_table_wide_grant():
    granted = set(_granted("orion_project_idea")) | set(_granted("orion_project_choice"))
    assert not granted & set(BLIND_FORBIDDEN_COLUMNS)
    assert "GRANT SELECT ON " not in BODY
    assert "REVOKE SELECT ON public.orion_project_idea, public.orion_project_choice FROM orion_readonly" in BODY
    for word in ("INSERT", "UPDATE", "DELETE", "TRUNCATE", "ALL"):
        assert not re.search(rf"\b{word}\b", BODY), word


def test_dig_reads_only_columns_this_file_grants():
    from orion.dig.project_shelf import CHOICES_READ_SQL, IDEAS_READ_SQL
    from orion.prime.project_choice import IDEAS_SQL

    idea, choice = set(_granted("orion_project_idea")), set(_granted("orion_project_choice"))
    assert "FROM orion_project_idea" in IDEAS_READ_SQL
    assert "FROM orion_project_choice" in CHOICES_READ_SQL
    for column in idea:
        assert column in IDEAS_READ_SQL
    for column in choice:
        assert column in CHOICES_READ_SQL
    for column in ("idea_id", "title", "why", "from_want_id", "created_at", "first_step",
                   "done_when", "stop_when", "needs_hecate"):
        assert column in IDEAS_SQL
        assert column in idea
