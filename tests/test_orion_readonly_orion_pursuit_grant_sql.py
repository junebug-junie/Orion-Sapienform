"""Orion's read grants on their own pursuits: named columns, nothing the blind list hides, one transaction. And the migration it follows
fits the post-pull auto-apply list. services/orion-durable-runs/tests/test_pursuit_seen_postgres.py checks the names against the tables."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orion.dream.introspect_sql import BLIND_FORBIDDEN_COLUMNS  # noqa: E402
from orion.sql_migration_drift import auto_apply_refusals, parse_required_by  # noqa: E402
from scripts.apply_orion_readonly_grant import plain_read  # noqa: E402

FILES = {
    "2026-12-26_grant_orion_readonly_orion_pursuit.sql": ["orion_pursuit", "orion_pursuit_moment", "orion_pursuit_step", "orion_pursuit_trail_read"],
    "2026-12-26_grant_orion_readonly_orion_pursuit_turn.sql": ["orion_pursuit_turn"],
}
each_grant = pytest.mark.parametrize("name, tables", FILES.items())


def read(name):
    text = (ROOT / "scripts/sql" / name).read_text()
    return text, "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("--"))


@each_grant
def test_only_named_columns_and_none_that_is_hidden_on_purpose(name, tables):
    _, body = read(name)
    grants = re.findall(r"GRANT SELECT \(([^)]*)\) ON public\.(\w+) TO orion_readonly;", body)
    assert [t for _, t in grants] == tables
    assert not {c for cols, _ in grants for c in re.findall(r"\w+", cols)} & set(BLIND_FORBIDDEN_COLUMNS)
    assert body.count("GRANT") == len(tables) and not re.search(r"\b(INSERT|UPDATE|DELETE|TRUNCATE|ALL)\b", body)


@each_grant
def test_the_apply_script_reads_it_as_a_plain_read(name, tables):
    text, _ = read(name)
    _, why, views, granted = plain_read(text)
    assert why == [] and not views and granted == {f"public.{t}": False for t in tables}


@each_grant
def test_it_is_one_transaction_with_a_lock_timeout(name, tables):
    _, body = read(name)
    assert re.search(r"^BEGIN;\nSET LOCAL lock_timeout = '10s';", body.strip()) and body.strip().endswith("COMMIT;")


@pytest.mark.parametrize("name", ["orion_pursuit_v1", "orion_pursuit_turn_v1"])
def test_the_migration_is_applied_by_the_pull_and_needs_no_hand(name):
    text = (ROOT / f"services/orion-sql-db/manual_migration_{name}.sql").read_text()
    assert auto_apply_refusals(text, existing_tables=set()) == [] and "orion-durable-runs" in str(parse_required_by(text))
