"""Orion's read grant on their own pursuits: named columns, nothing the blind list hides, one transaction. And the migration it follows
fits the post-pull auto-apply list. services/orion-durable-runs/tests/test_pursuit_seen_postgres.py checks the names against the tables."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orion.dream.introspect_sql import BLIND_FORBIDDEN_COLUMNS  # noqa: E402
from orion.sql_migration_drift import auto_apply_refusals, parse_required_by  # noqa: E402
from scripts.apply_orion_readonly_grant import plain_read  # noqa: E402

NAME = "scripts/sql/2026-12-26_grant_orion_readonly_orion_pursuit.sql"
SQL = (ROOT / NAME).read_text()
BODY = "\n".join(line for line in SQL.splitlines() if not line.lstrip().startswith("--"))
TABLES = ["orion_pursuit", "orion_pursuit_moment", "orion_pursuit_step", "orion_pursuit_trail_read"]


def test_only_named_columns_and_none_that_is_hidden_on_purpose():
    grants = re.findall(r"GRANT SELECT \(([^)]*)\) ON public\.(\w+) TO orion_readonly;", BODY)
    assert [t for _, t in grants] == TABLES
    assert not {c for cols, _ in grants for c in re.findall(r"\w+", cols)} & set(BLIND_FORBIDDEN_COLUMNS)
    assert BODY.count("GRANT") == 4 and not re.search(r"\b(INSERT|UPDATE|DELETE|TRUNCATE|ALL)\b", BODY)


def test_the_apply_script_reads_it_as_a_plain_read():
    _, why, views, granted = plain_read(SQL)
    assert why == [] and not views and granted == {f"public.{t}": False for t in TABLES}


def test_it_is_one_transaction_with_a_lock_timeout():
    assert re.search(r"^BEGIN;\nSET LOCAL lock_timeout = '10s';", BODY.strip()) and BODY.strip().endswith("COMMIT;")


def test_the_migration_is_applied_by_the_pull_and_needs_no_hand():
    text = (ROOT / "services/orion-sql-db/manual_migration_orion_pursuit_v1.sql").read_text()
    assert auto_apply_refusals(text, existing_tables=set()) == [] and "orion-durable-runs" in str(parse_required_by(text))
