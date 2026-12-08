#!/usr/bin/env python3
"""Read-only proof that the hand-applied cortex census view exists and agrees with a hand count.

Why (Orion's review of PR #4617, round 3, question 1): scripts/sql/2026-12-07_cortex_routing_census_7d.sql
is applied by hand, so nothing says when it landed. This prints one dated line that a reader can rerun:

    ok 2026-12-08T04:10:00Z as orion_readonly: to_regclass not null, rows=31, calls=54796,
       cortex_exec_call_share=0.189800 hand_count=0.189800 match=yes

It reads through scripts/orion_sql_read.py, as orion_readonly, so the line shows what Orion can see.
The view share and the hand count come from one statement, so both use the same now().

Exit 0: ok. Exit 1: missing (to_regclass null), empty (zero rows) or mismatch. Exit 2: the read failed
(for example "permission denied": the grant in the SQL file was not applied, or the #4164 table grant
was revoked).

It does not apply anything and it is not run by the deploy run yet (issue #4639).

Run: python3 scripts/check_cortex_census_view_live.py
"""
from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

READER = Path(__file__).resolve().parent / "orion_sql_read.py"
VIEW = "public.cortex_routing_census_7d"
EXISTS_SQL = f"SELECT to_regclass('{VIEW}') IS NOT NULL"
# One statement: view and hand count share now(). The hand count is the query in the SQL file header.
COMPARE_SQL = (
    "WITH v AS (SELECT count(*) AS n, coalesce(sum(calls), 0) AS calls, "
    "max(cortex_exec_call_share) AS s FROM cortex_routing_census_7d), "
    "h AS (SELECT (count(*) FILTER (WHERE holder = 'cortex-exec'))::numeric / nullif(count(*), 0) AS s "
    "FROM llm_call_usage WHERE recorded_at > now() - interval '7 days' AND recorded_at <= now()) "
    "SELECT v.n, v.calls, round(v.s, 6), round(h.s, 6), "
    "(v.s IS NOT DISTINCT FROM h.s) FROM v, h"
)

Runner = Callable[[str], "tuple[int, str]"]


def run_reader(query: str) -> tuple[int, str]:
    proc = subprocess.run([sys.executable, str(READER), query], capture_output=True, text=True,
                          timeout=120, check=False)
    return proc.returncode, (proc.stdout if proc.returncode == 0 else proc.stderr).strip()


def verdict(run: Runner, stamp: str) -> tuple[int, str]:
    head = f"{stamp} as orion_readonly:"
    rc, out = run(EXISTS_SQL)
    if rc != 0:
        return 2, f"failed {head} read_failed {out.splitlines()[-1] if out else ''}".rstrip()
    if out.strip() != "t":
        return 1, f"missing {head} to_regclass('{VIEW}') is null (apply by hand, see the SQL file)"
    rc, out = run(COMPARE_SQL)
    if rc != 0:
        return 2, f"failed {head} read_failed {out.splitlines()[-1] if out else ''}".rstrip()
    n, calls, share, hand, same = out.strip().split("|")
    body = (f"to_regclass not null, rows={n}, calls={calls}, "
            f"cortex_exec_call_share={share or 'null'} hand_count={hand or 'null'}")
    if int(n) == 0:
        return 1, f"empty {head} {body} (zero rows: look at the recorder)"
    if same != "t":
        return 1, f"mismatch {head} {body} match=no"
    return 0, f"ok {head} {body} match=yes"


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    code, line = verdict(run_reader, stamp)
    print(line)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
