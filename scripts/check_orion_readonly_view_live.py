#!/usr/bin/env python3
"""Live gate: does Orion's read-only view orion_scope.substrate_action_outcomes have every column the grant file says?

Why (Orion's review of #4103, round 2, question 5): the grant file is not a migration, so nothing applies it after a
deploy, and the shape test (tests/test_orion_readonly_sky_trail_grants_sql.py) pins only the file's text. When a
migration adds a column (surprise_kind, #4102) and nobody re-applies the file, Orion's own SQL stays blind to it.
Run after any deploy that applies a substrate_action_outcomes migration. Read-only.

Exit 0: the live view has every column the file lists. Exit 1: it lacks some; prints them and the apply command.

Run: python3 scripts/check_orion_readonly_view_live.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

GRANT_FILE = Path(__file__).resolve().parent / "sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql"
VIEW_RE = re.compile(r"CREATE OR REPLACE VIEW orion_scope\.substrate_action_outcomes AS\s+SELECT (.+?)\s+"
                     r"FROM public\.substrate_action_outcomes;", re.S)
LIVE_SQL = ("SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'orion_scope' AND table_name = 'substrate_action_outcomes'")
APPLY = ("docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 "
         "< scripts/sql/2026-11-30_grant_orion_readonly_sky_trail_hops.sql")


def file_columns(sql: str) -> list[str]:
    body = "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
    m = VIEW_RE.search(body)
    if not m:
        raise SystemExit("view orion_scope.substrate_action_outcomes not found in the grant file")
    return [c.strip() for c in m.group(1).split(",")]


def live_columns() -> set[str]:
    out = subprocess.run(["docker", "exec", "orion-athena-sql-db", "psql", "-U", "postgres", "-d", "conjourney",
                          "-Atc", LIVE_SQL], capture_output=True, text=True, check=True, timeout=60)
    return {line.strip() for line in out.stdout.splitlines() if line.strip()}


def missing(want: list[str], have: set[str]) -> list[str]:
    return [c for c in want if c not in have]


# Columns the view must never show live (the blind-arm rule; see the grant file's header).
NEVER = ("arm",)


def main(read_live: Callable[[], set[str]] = live_columns) -> int:
    want = file_columns(GRANT_FILE.read_text())
    have = read_live()
    leaked = [c for c in NEVER if c in have]
    if leaked:
        print(f"FAIL orion_scope.substrate_action_outcomes shows {', '.join(leaked)} to orion_readonly")
        return 1
    gap = missing(want, have)
    if gap:
        print(f"FAIL orion_scope.substrate_action_outcomes lacks {', '.join(gap)}: re-apply the grant file "
              f"(after its migration):\n  {APPLY}")
        return 1
    print(f"ok orion_scope.substrate_action_outcomes has all {len(want)} columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
