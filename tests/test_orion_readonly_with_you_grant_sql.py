"""Orion's read grant on with-you asks: named columns, nothing blind, one transaction, every column dig reads."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orion.dream.introspect_sql import BLIND_FORBIDDEN_COLUMNS  # noqa: E402
from orion.sql_migration_drift import auto_apply_refusals, parse_required_by  # noqa: E402
from scripts.apply_orion_readonly_grant import plain_read  # noqa: E402

GRANT = (ROOT / "scripts/sql/2026-12-31_grant_orion_readonly_with_you.sql").read_text()
MIGRATION = (ROOT / "services/orion-sql-db/manual_migration_orion_with_you_v1.sql").read_text()
TABLES = ["orion_with_you", "orion_with_you_event"]


def grants():
    body = "\n".join(line for line in GRANT.splitlines() if not line.lstrip().startswith("--"))
    assert re.match(r"BEGIN;\nSET LOCAL lock_timeout = '10s';", body.strip()) and body.strip().endswith("COMMIT;")
    return {t: set(re.findall(r"\w+", cols)) for cols, t in re.findall(r"GRANT SELECT \(([^)]*)\)\s+ON public\.(\w+) TO orion_readonly;", body)}


def test_named_columns_only_and_none_that_is_hidden_on_purpose():
    got = grants()
    assert list(got) == TABLES and not set().union(*got.values()) & set(BLIND_FORBIDDEN_COLUMNS)
    _, why, views, granted = plain_read(GRANT)
    assert why == [] and not views and granted == {f"public.{t}": False for t in TABLES}


def test_every_column_of_the_two_new_tables_is_in_it():
    for table in TABLES:
        body = re.search(rf"CREATE TABLE IF NOT EXISTS {table} \((.*?)\n\);", MIGRATION, re.S).group(1)
        cols = {line.split()[0].rstrip(",") for line in body.strip().splitlines()
                if line.strip() and not line.strip().startswith("CONSTRAINT")}
        assert cols == grants()[table]


def test_the_pull_applies_the_migration_by_itself():
    assert auto_apply_refusals(MIGRATION, existing_tables=set()) == []
    assert {"orion-hub", "orion-durable-runs"} <= set(re.findall(r"orion-[a-z-]+", str(parse_required_by(MIGRATION))))
