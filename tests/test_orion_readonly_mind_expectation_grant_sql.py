"""Orion's read grant on their own guesses: named columns, nothing the blind list hides, and it does not wait on a long lock.
services/orion-prediction/tests/test_mind_expectations.py checks that the names are the tables' columns."""
from __future__ import annotations

import re
from pathlib import Path

from orion.dream.introspect_sql import BLIND_FORBIDDEN_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SQL = (ROOT / "scripts/sql/2026-12-25_grant_orion_readonly_mind_expectation.sql").read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--"))


def test_only_named_columns_and_none_that_is_hidden_on_purpose():
    grants = re.findall(r"GRANT SELECT \(([^)]*)\) ON public\.(\w+) TO orion_readonly;", BODY)
    assert [t for _, t in grants] == ["mind_expectation", "mind_expectation_result"]
    assert not {c for cols, _ in grants for c in re.findall(r"\w+", cols)} & set(BLIND_FORBIDDEN_COLUMNS)
    assert BODY.count("GRANT") == 2 and not re.search(r"\b(INSERT|UPDATE|DELETE|TRUNCATE|ALL)\b", BODY)


def test_it_is_one_transaction_with_a_lock_timeout():
    assert re.search(r"^BEGIN;\nSET LOCAL lock_timeout = '10s';", BODY.strip()) and BODY.strip().endswith("COMMIT;")
