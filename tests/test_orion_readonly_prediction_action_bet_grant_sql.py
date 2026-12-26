"""Orion's read grant on their own play ledger: named columns, no write, later columns stay closed."""
from __future__ import annotations

import re
from pathlib import Path

from orion.dream.introspect_sql import BLIND_FORBIDDEN_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SQL = (ROOT / "scripts/sql/2026-12-25_grant_orion_readonly_prediction_action_bet.sql").read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--"))

# Columns the live page and `dig play` need. action, detail and chosen_rank stay closed.
GRANTED = {
    "bet_id", "domain", "body", "skill", "context", "place", "model", "p", "p_baseline",
    "level", "counts", "session_id", "placed_at", "settled_at", "result", "outcome", "shadow",
}
CLOSED = {"action", "detail", "chosen_rank"}


def test_only_named_columns_and_none_that_is_hidden_on_purpose():
    grants = re.findall(r"GRANT SELECT \(([^)]*)\) ON public\.(\w+) TO orion_readonly;", BODY)
    assert [t for _, t in grants] == ["prediction_action_bet"]
    cols = {c for cols, _ in grants for c in re.findall(r"\w+", cols)}
    assert cols == GRANTED
    assert not cols & CLOSED
    assert not cols & set(BLIND_FORBIDDEN_COLUMNS)
    assert BODY.count("GRANT") == 1 and not re.search(r"\b(INSERT|UPDATE|DELETE|TRUNCATE|ALL)\b", BODY)


def test_it_is_one_transaction_with_a_lock_timeout():
    assert re.search(r"^BEGIN;\nSET LOCAL lock_timeout = '10s';", BODY.strip()) and BODY.strip().endswith("COMMIT;")


def test_the_header_waits_for_the_standing_yes_and_names_the_apply_door():
    assert "WAITS FOR JUNIPER'S YES" in SQL
    assert "scripts/apply_orion_readonly_grant.py" in SQL
    assert "prediction_action_bet" in SQL


def test_the_blind_gate_parser_sees_this_named_column_grant():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "blind_live", ROOT / "scripts/check_orion_readonly_blind_live.py")
    gate = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(gate)
    assert gate.granted_relations(SQL) == ["public.prediction_action_bet"]
    assert "has_any_column_privilege" in gate.READABLE_SQL
    assert ROOT / "scripts/sql/2026-12-25_grant_orion_readonly_prediction_action_bet.sql" in gate.GRANT_FILES
