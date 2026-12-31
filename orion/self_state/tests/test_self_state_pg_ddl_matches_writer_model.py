"""The throwaway-Postgres test's DDL must match the writer's table model and the migrations (Orion's
review of PR #5577, round 3, Q8, and of PR #5603, round 3, Q1).

test_self_state_reader_pg.py builds self_concept_history from a hand-copied DDL. This test fails when
that copy names other columns than services/orion-sql-writer/app/models/self_concept_history.py (the
model the writer creates the table from) plus the columns the migrations add. The model leaves out
reaffirmed_run_ids on purpose; its comment says why. Live is a separate check:
python3 scripts/orion_sql_read.py "SELECT column_name FROM information_schema.columns WHERE
table_name='self_concept_history' ORDER BY ordinal_position".
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MODEL = REPO / "services" / "orion-sql-writer" / "app" / "models" / "self_concept_history.py"


def _model_columns() -> list[str]:
    tree = ast.parse(MODEL.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SelfConceptHistorySQL")
    cols: list[str] = []
    for node in cls.body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", None) == "Column"
        ):
            cols.extend(t.id for t in node.targets if isinstance(t, ast.Name))
    return cols


def _migration_columns() -> list[str]:
    add = re.compile(r"^\s*ALTER TABLE (?:public\.)?self_concept_history\s+ADD COLUMN (?:IF NOT EXISTS )?(\w+)", re.M | re.I)
    files = sorted((REPO / "services" / "orion-sql-db").glob("manual_migration_*.sql"))
    return [col for f in files if not f.stem.endswith("_rollback") for col in add.findall(f.read_text())]


def _ddl_columns() -> list[str]:
    from orion.self_state.tests.test_self_state_reader_pg import DDL

    body = DDL.split("(", 1)[1].rsplit(")", 1)[0]
    return [re.match(r"\s*(\w+)", line).group(1) for line in body.split(",\n") if line.strip()]


def test_the_pg_test_ddl_names_the_writer_model_and_migration_columns() -> None:
    model, added = _model_columns(), _migration_columns()
    assert len(model) >= 11
    assert "reaffirmed_run_ids" in added
    assert _ddl_columns() == model + list(dict.fromkeys(c for c in added if c not in model))
