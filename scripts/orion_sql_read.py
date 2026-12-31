#!/usr/bin/env python3
"""One read-only query against the live Orion Postgres, for sessions that must show live evidence.

    python3 scripts/orion_sql_read.py "select count(*) from temporal_self_event"

Why it exists: keep-up runs (scripts/orion_review_keepup.py) are denied `docker` and `psql`, because both
reach the database as the postgres superuser, which can write. Their evidence for Orion still needs live
reads (PR #4237, Orion round 3). This script is the one door. It connects as orion_readonly, Orion's own
read role, so it sees exactly what Orion sees and nothing more. On top of that role:

- exactly one statement, starting with SELECT, WITH, TABLE, SHOW, VALUES or EXPLAIN (not EXPLAIN ANALYZE);
- no semicolon inside it, so a second statement cannot follow;
- run inside BEGIN READ ONLY ... ROLLBACK, statement_timeout 60 s.

A table orion_readonly cannot read fails with "permission denied". Report that as cannot-check and name the
grant that would open it.
"""
from __future__ import annotations

import re
import subprocess
import sys

# Fixed, never from env: a run this door constrains must not be able to point it at another database
# container (Orion r2 on PR #4327, q7: athena has six).
CONTAINER = "orion-athena-sql-db"
# Orion's own read role (issue #3567), never postgres: a session's evidence uses the same eyes Orion has, so
# Orion can rerun any number it is given. A table Orion cannot read is "cannot check" here too; the fix for
# that is a grant (scripts/sql/*grant_orion_readonly*.sql), not a wider role for agents.
ROLE = "orion_readonly"
DATABASE = "conjourney"
_START = re.compile(r"^\s*(select|with|table|show|values|explain)\b", re.IGNORECASE)
_ANALYZE = re.compile(r"^\s*explain\b[^;]*\banalyze\b", re.IGNORECASE)
# The role is the boundary (orion_readonly: pg_read_file and friends already answer "permission denied"). This
# list only refuses calls whose effect would outlive the READ ONLY transaction if a grant ever let them run,
# and only as calls (name followed by "("), so a word in a string literal is not refused (Orion r2 on #4327, q6:
# ilike '%copy%' was refused). COPY cannot appear at all: a query must start with SELECT, WITH, ... .
_SIDE_EFFECTS = re.compile(r"\b(pg_terminate_backend|pg_cancel_backend|pg_reload_conf|pg_rotate_logfile|"
                           r"lo_import|lo_export|dblink\w*|set_config)\s*\(", re.IGNORECASE)


def check(query: str) -> str:
    """The query, stripped of one trailing semicolon, or ValueError saying why it is refused."""
    q = query.strip()
    if q.endswith(";"):
        q = q[:-1].rstrip()
    if not q:
        raise ValueError("empty query")
    if ";" in q:
        raise ValueError("one statement only: no semicolon inside the query")
    if not _START.match(q):
        raise ValueError("read only: start with SELECT, WITH, TABLE, SHOW, VALUES or EXPLAIN")
    if _ANALYZE.match(q):
        raise ValueError("EXPLAIN ANALYZE runs the statement: use plain EXPLAIN")
    # Comments and identifier quotes removed first: set_config/**/( and "set_config"( are calls too.
    found = _SIDE_EFFECTS.search(re.sub(r"/\*.*?\*/|--[^\n]*", " ", q, flags=re.DOTALL).replace('"', ""))
    if found:
        raise ValueError(f"{found.group(1)} has effects outside the transaction")
    return q


def argv(query: str) -> list[str]:
    return ["docker", "exec", "-i", CONTAINER, "psql", "-X", "-q", "-v", "ON_ERROR_STOP=1", "-U", ROLE,
            "-d", DATABASE, "-At", "-c", "SET statement_timeout = '60s'", "-c", "BEGIN READ ONLY",
            "-c", query, "-c", "ROLLBACK"]


def main(args: list[str]) -> int:
    if len(args) != 1:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    try:
        query = check(args[0])
    except ValueError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    proc = subprocess.run(argv(query), capture_output=True, text=True, timeout=90, check=False)
    # psql -q prints no command tags (checked live 2026-12-03: "select 'SET' union all select 'ok'" gives
    # "SET\nok\n"), so stdout is passed through whole. A value filter here once ate real rows (Orion r3, q2).
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    if proc.returncode != 0 and (
        "57014" in proc.stderr or "canceling statement due to statement timeout" in proc.stderr.lower()
    ):
        sys.stderr.write(
            "orion_sql_read: statement_timeout sqlstate=57014 "
            "(query canceled by timeout; result is incomplete, not empty)\n"
        )
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
