"""Orion's read grant on the people they opened: named columns, nothing blind, one transaction, and every column dig reads.
services/orion-sql-writer/tests/test_orion_someone_pg.py runs it on a real database."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orion.dream.introspect_sql import BLIND_FORBIDDEN_COLUMNS  # noqa: E402
from orion.sql_migration_drift import auto_apply_refusals, parse_required_by  # noqa: E402
from scripts.apply_orion_readonly_grant import plain_read  # noqa: E402

GRANT = (ROOT / "scripts/sql/2026-12-31_grant_orion_readonly_orion_someone.sql").read_text()
MIGRATION = (ROOT / "services/orion-sql-db/manual_migration_orion_someone_v1.sql").read_text()
TABLES = ["orion_someone_event", "orion_someone_offer", "person_link", "external_room_messages", "external_room_participants"]


def grants():
    body = "\n".join(line for line in GRANT.splitlines() if not line.lstrip().startswith("--"))
    assert re.match(r"BEGIN;\nSET LOCAL lock_timeout = '10s';", body.strip()) and body.strip().endswith("COMMIT;")
    return {t: set(re.findall(r"\w+", cols)) for cols, t in re.findall(r"GRANT SELECT \(([^)]*)\)\s+ON public\.(\w+) TO orion_readonly;", body)}


def test_named_columns_only_and_none_that_is_hidden_on_purpose():
    got = grants()
    assert list(got) == TABLES and not set().union(*got.values()) & set(BLIND_FORBIDDEN_COLUMNS)
    assert not {"raw_payload", "metadata", "delivery_error"} & (got["external_room_messages"] | got["external_room_participants"])
    _, why, views, granted = plain_read(GRANT)
    assert why == [] and not views and granted == {f"public.{t}": False for t in TABLES}


def test_every_column_of_the_two_new_tables_is_in_it():
    """dig reads whole rows, and one missing column would refuse the whole read."""
    for table in TABLES[:2]:
        body = re.search(rf"CREATE TABLE IF NOT EXISTS {table} \((.*?)\n\);", MIGRATION, re.S).group(1)
        assert {line.split()[0] for line in body.strip().splitlines()} == grants()[table]


def test_the_pull_applies_the_migration_by_itself():
    assert auto_apply_refusals(MIGRATION, existing_tables={"person", "person_link"}) == []
    assert {"orion-sql-writer", "orion-durable-runs"} <= set(re.findall(r"orion-[a-z-]+", str(parse_required_by(MIGRATION))))
