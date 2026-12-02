#!/usr/bin/env python3
"""Live gate: Orion's read-only role can read no experiment arm, new tables are not readable by default, and every
grant in scripts/sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql is in force (issues #4190, #4085, #4123).

Why: on 2026-12-02 a default privilege (pg_default_acl, postgres in schema public -> orion_readonly) had silently
reopened the 2026-11-18 blind, and nothing noticed for days. Grant files are not migrations, so only a live read
can tell. Read-only.

Exit 0: all clear. Exit 1: prints each problem and the apply command. Exit 2: could not read the database.
Run: python3 scripts/check_orion_readonly_blind_live.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

GRANT_FILE = Path(__file__).resolve().parent / "sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql"
APPLY = ("docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 "
         "< scripts/sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql")

# Columns that hold or name an experiment arm. Any relation orion_readonly can SELECT them from is a leak.
ARM_COLUMNS_SQL = r"""
SELECT c.table_schema || '.' || c.table_name || '.' || c.column_name
  FROM information_schema.columns c
 WHERE c.table_schema IN ('public', 'orion_scope')
   AND (c.column_name IN ('arm', 'arm_propensities', 'value_arm_propensity', 'cycle_json')
        OR (c.table_name = 'dream_hypothesis' AND c.column_name IN ('ref_a', 'ref_b'))
        OR (c.table_name = 'dream_day' AND c.column_name = 'material')
        OR (c.table_name = 'substrate_world_action_episodes' AND c.column_name = 'settlement_state'))
   AND has_column_privilege('orion_readonly', format('%I.%I', c.table_schema, c.table_name), c.column_name, 'SELECT')
 ORDER BY 1
"""
DEFAULT_ACL_SQL = ("SELECT count(*) FROM pg_default_acl WHERE defaclnamespace IN (0, 'public'::regnamespace) "
                   "AND defaclacl::text LIKE '%orion_readonly=%'")


def granted_relations(sql: str) -> list[str]:
    body = "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
    return re.findall(r"GRANT SELECT ON ([a-z_]+\.[a-z_]+) TO orion_readonly;", body)


def _psql(query: str) -> list[str]:
    out = subprocess.run(["docker", "exec", "orion-athena-sql-db", "psql", "-U", "postgres", "-d", "conjourney",
                          "-Atc", query], capture_output=True, text=True, check=True, timeout=120)
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def problems(read: Callable[[str], list[str]] = _psql) -> list[str]:
    out = [f"orion_readonly can read {col}" for col in read(ARM_COLUMNS_SQL)]
    if read(DEFAULT_ACL_SQL) != ["0"]:
        out.append("a default privilege grants every new public table to orion_readonly")
    rels = granted_relations(GRANT_FILE.read_text())
    if rels:
        q = "SELECT " + ", ".join(
            f"coalesce(has_table_privilege('orion_readonly', to_regclass('{r}'), 'SELECT'), false)" for r in rels)
        flags = read(q)
        vals = flags[0].split("|") if flags else []
        out += [f"orion_readonly cannot read {r}" for r, v in zip(rels, vals) if v != "t"]
        if len(vals) != len(rels):
            out.append("grant check returned no answer")
    return out


def main(read: Callable[[str], list[str]] = _psql) -> int:
    try:
        found = problems(read)
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"UNKNOWN could not read the live database: {exc}")
        return 2
    if not found:
        print("ok orion_readonly: no experiment arm readable, no default grant, every sky-source grant in force")
        return 0
    for p in found:
        print(f"FAIL {p}")
    print(f"fix: {APPLY}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
