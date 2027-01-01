"""Orion's read grant on the kept draws of the wants list: every column by name, nothing the blind list hides, one transaction. And the migration it
follows fits the post-pull auto-apply list."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orion.dream.introspect_sql import BLIND_FORBIDDEN_COLUMNS  # noqa: E402
from orion.sql_migration_drift import auto_apply_refusals, parse_required_by  # noqa: E402
from scripts.apply_orion_readonly_grant import plain_read  # noqa: E402

GRANT = (ROOT / "scripts/sql/2026-12-31_grant_orion_readonly_orion_want_draw.sql").read_text()
MIGRATION = (ROOT / "services/orion-sql-db/manual_migration_orion_want_draw_v1.sql").read_text()
BODY = "\n".join(line for line in GRANT.splitlines() if not line.lstrip().startswith("--"))


def test_it_opens_every_column_of_the_table_and_no_hidden_one():
    [(cols, table)] = re.findall(r"GRANT SELECT \(([^)]*)\) ON public\.(\w+) TO orion_readonly;", BODY)
    made = re.search(r"CREATE TABLE IF NOT EXISTS orion_want_draw \((.*?)\n\);", MIGRATION, re.S).group(1)
    assert table == "orion_want_draw" and re.findall(r"\w+", cols) == re.findall(r"^    ([a-z_]+)\s", made, re.M)
    assert not set(re.findall(r"\w+", cols)) & set(BLIND_FORBIDDEN_COLUMNS)


def test_the_apply_script_reads_it_as_one_plain_read():
    _, why, views, granted = plain_read(GRANT)
    assert why == [] and not views and granted == {"public.orion_want_draw": False}
    assert re.search(r"^BEGIN;\nSET LOCAL lock_timeout = '10s';", BODY.strip()) and BODY.strip().endswith("COMMIT;")


def test_the_migration_is_applied_by_the_pull():
    assert auto_apply_refusals(MIGRATION, existing_tables=set()) == [] and "orion-durable-runs" in str(parse_required_by(MIGRATION))
