"""What Orion may read of Understanding: every column of its tables, by name, and nothing that would end a blind test."""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GRANT = REPO / "scripts/sql/2026-12-23_grant_orion_readonly_understanding.sql"
TABLES = REPO / "services/orion-sql-db/manual_migration_understanding_v1.sql"
LATER_GRANT = REPO / "scripts/sql/2026-12-25_grant_orion_readonly_understanding_expecting.sql"
LATER_TABLES = REPO / "services/orion-sql-db/manual_migration_understanding_v2_expecting.sql"


def _sql(path: Path) -> str:
    return "\n".join(line for line in path.read_text().splitlines() if not line.lstrip().startswith("--"))


def _granted(path: Path = GRANT) -> dict[str, set[str]]:
    found = re.findall(r"GRANT SELECT \(([^)]*)\) ON public\.(\w+) TO orion_readonly;", _sql(path))
    return {table: {c.strip() for c in columns.split(",")} for columns, table in found}


def test_orion_can_read_every_column_of_the_five_tables():
    made = dict(re.findall(r"CREATE TABLE IF NOT EXISTS (understanding_\w+) \((.*?)\n\);", _sql(TABLES), re.S))
    assert len(made) == 5
    columns = {table: set(re.findall(r"^    ([a-z]\w*) ", body, re.M)) for table, body in made.items()}
    assert {t: c for t, c in _granted().items() if t in made} == columns


def test_orion_can_read_what_expecting_added_and_nothing_else():
    sql = _sql(LATER_TABLES)
    [body] = re.findall(r"CREATE TABLE IF NOT EXISTS understanding_miss_answer \((.*?)\n\);", sql, re.S)
    assert _granted(LATER_GRANT) == {
        "understanding_claim": set(re.findall(r"ALTER TABLE understanding_claim ADD COLUMN IF NOT EXISTS (\w+)", sql)),
        "understanding_miss_answer": set(re.findall(r"^    ([a-z]\w*) ", body, re.M))}
    assert set(re.findall(r"\bTO (\w+);", _sql(LATER_GRANT))) == {"orion_readonly"} and len(re.findall(r"^GRANT", _sql(LATER_GRANT), re.M)) == 2


def test_no_other_table_and_no_other_role():
    sql = _sql(GRANT)
    assert _granted()["world_pulse_read_seed"] == {"seed_id", "request_id", "trace_id"}, "pull_arm there is an experiment arm"
    assert len(_granted()) == 6 == len(re.findall(r"^GRANT", sql, re.M)), "a whole-table grant, or a table nobody listed"
    assert set(re.findall(r"\bTO (\w+);", sql)) == {"orion_readonly"}
