#!/usr/bin/env python3
"""One read-only query against the live Orion Postgres, for sessions that must show live evidence.

    python3 scripts/orion_sql_read.py "select count(*) from substrate_node_prediction_error_history"

Why it exists: keep-up runs (scripts/orion_review_keepup.py) are denied `docker` and `psql`, because both
reach the database as the postgres superuser, which can write. Their evidence for Orion still needs live
reads, for example PE-table counts that Orion's own read role cannot see (PR #4237, Orion round 3). This
script is the one door, and it only reads:

- exactly one statement, starting with SELECT, WITH, TABLE, SHOW, VALUES or EXPLAIN (not EXPLAIN ANALYZE);
- no semicolon inside it, so a second statement cannot follow;
- run inside BEGIN READ ONLY ... ROLLBACK, so Postgres itself refuses any write the statement tries;
- statement_timeout 60 s.

Limit: it still connects as postgres, so a function that has side effects outside a transaction (for
example pg_terminate_backend) is not blocked. Ticket #4333 asks for a real read-only role.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

CONTAINER = os.environ.get("ORION_SQL_CONTAINER", "orion-athena-sql-db")
DATABASE = os.environ.get("ORION_SQL_DATABASE", "conjourney")
_START = re.compile(r"^\s*(select|with|table|show|values|explain)\b", re.IGNORECASE)
_ANALYZE = re.compile(r"^\s*explain\b[^;]*\banalyze\b", re.IGNORECASE)
_SIDE_EFFECTS = re.compile(r"\b(pg_terminate_backend|pg_cancel_backend|pg_reload_conf|pg_rotate_logfile|"
                           r"lo_import|lo_export|pg_read_server_files|copy|dblink\w*|set_config)\b", re.IGNORECASE)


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
    found = _SIDE_EFFECTS.search(q)
    if found:
        raise ValueError(f"{found.group(1)} has effects outside the transaction")
    return q


def argv(query: str) -> list[str]:
    return ["docker", "exec", "-i", CONTAINER, "psql", "-X", "-q", "-v", "ON_ERROR_STOP=1", "-U", "postgres",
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
    lines = [ln for ln in proc.stdout.splitlines() if ln not in ("SET", "BEGIN", "ROLLBACK")]
    sys.stdout.write("\n".join(lines) + ("\n" if lines else ""))
    sys.stderr.write(proc.stderr)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
