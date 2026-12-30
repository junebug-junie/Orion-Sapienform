"""Orion's read of the stories Juniper hid on /emergence: named columns of that one table, and its migration needs no hand."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orion.sql_migration_drift import auto_apply_refusals  # noqa: E402
from scripts.apply_orion_readonly_grant import plain_read  # noqa: E402


def test_the_grant_is_a_plain_read_of_the_columns_the_table_has() -> None:
    text = (ROOT / "scripts/sql/2026-12-30_grant_orion_readonly_emergence_moment_hidden.sql").read_text()
    _, why, views, granted = plain_read(text)
    assert why == [] and not views and granted == {"public.emergence_moment_hidden": False}
    migration = (ROOT / "services/orion-sql-db/manual_migration_emergence_moment_hidden_v1.sql").read_text()
    made = re.findall(r"^    ([a-z_]+)\s+(?:text|timestamptz)", migration, re.M)
    assert re.search(r"GRANT SELECT \(([^)]*)\)", text).group(1).split(", ") == made
    assert auto_apply_refusals(migration, existing_tables=set()) == []
