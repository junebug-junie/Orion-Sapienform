"""The throwaway-Postgres test's DDL must match the writer's table model (Orion's review of PR #5577,
round 3, Q8).

test_self_state_reader_pg.py builds self_concept_history from a hand-copied DDL. This test fails when
that copy and services/orion-sql-writer/app/models/self_concept_history.py (the model the writer
creates the table from) name different columns. Live against the model is a separate check:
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


def _ddl_columns() -> list[str]:
    from orion.self_state.tests.test_self_state_reader_pg import DDL

    body = DDL.split("(", 1)[1].rsplit(")", 1)[0]
    return [re.match(r"\s*(\w+)", line).group(1) for line in body.split(",\n") if line.strip()]


def test_the_pg_test_ddl_names_the_same_columns_as_the_writer_model() -> None:
    model = _model_columns()
    assert len(model) >= 11
    assert _ddl_columns() == model
