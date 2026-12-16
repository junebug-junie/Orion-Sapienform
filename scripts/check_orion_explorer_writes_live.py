#!/usr/bin/env python3
"""Prove on the live database that orion-explorer can write its own four tables, add a row to the table of closing times, and
write nothing else (issue #5157, task C6), and that it can not read the table behind Orion's view of the sentinels' looks. Read-only.

scripts/check_postgres_live_drift.py compares table grants with the registry for every role. This asks Postgres what the role can do in
fact: through PUBLIC, through the role it may become (orion_readonly), on one column, on a sequence, or by making a table.

Run it on athena after the role file is applied:
  python3 scripts/check_orion_explorer_writes_live.py
Exit 0: the boundary holds. Exit 1: it does not, or could not be read.
"""
from __future__ import annotations

import subprocess
import sys
from typing import Callable

ROLE = "orion_explorer"
OWN = {"public.exploration_work": "INSERT,UPDATE", "public.work_chain": "INSERT,UPDATE", "public.exploration_finding": "INSERT",
       "public.link_candidate": "INSERT,UPDATE", "public.experience_blind_window": "INSERT"}
PSQL = ["docker", "exec", "-u", "postgres", "-i", "orion-athena-sql-db", "psql", "-U", "postgres", "-d", "conjourney"]

CAN_WRITE_SQL = rf"""
WITH me AS (SELECT r.oid, r.rolname FROM pg_roles r WHERE pg_has_role('{ROLE}', r.oid, 'MEMBER'))
SELECT DISTINCT n.nspname || '.' || c.relname || '|' || p.priv
  FROM me, pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
 CROSS JOIN (VALUES ('INSERT'), ('UPDATE'), ('DELETE'), ('TRUNCATE')) p(priv)
 WHERE c.relkind IN ('r', 'p', 'v', 'm', 'f') AND n.nspname NOT LIKE 'pg\_%' AND n.nspname <> 'information_schema'
   AND CASE WHEN p.priv IN ('INSERT', 'UPDATE') THEN has_any_column_privilege(me.oid, c.oid, p.priv)
            ELSE has_table_privilege(me.oid, c.oid, p.priv) END
UNION ALL
SELECT DISTINCT 'sequence ' || n.nspname || '.' || c.relname || '|UPDATE' FROM me, pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
 WHERE c.relkind = 'S' AND has_sequence_privilege(me.oid, c.oid, 'UPDATE')
UNION ALL
SELECT DISTINCT 'schema ' || n.nspname || '|CREATE' FROM me, pg_namespace n WHERE n.nspname NOT LIKE 'pg\_%' AND has_schema_privilege(me.oid, n.oid, 'CREATE')
UNION ALL
SELECT DISTINCT 'public.scout_look|SELECT' FROM me, pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
 WHERE n.nspname = 'public' AND c.relname = 'scout_look' AND has_any_column_privilege(me.oid, c.oid, 'SELECT')
UNION ALL
SELECT 'role ' || rolname || '|is a superuser or may make roles' FROM pg_roles JOIN me USING (oid, rolname) WHERE rolsuper OR rolcreaterole OR rolbypassrls
"""


def verdict(rows: list[str]) -> list[str]:
    """What is wrong; empty when the boundary holds."""
    can = {tuple(r.split("|", 1)) for r in rows if "|" in r}
    want = {(t, p) for t, privs in OWN.items() for p in privs.split(",")}
    return [f"can {p} {t}" for t, p in sorted(can - want)] + [f"cannot {p} {t}, its own table" for t, p in sorted(want - can)]


def _psql(sql: str) -> list[str]:
    got = subprocess.run([*PSQL, "-At", "-v", "ON_ERROR_STOP=1", "-c", "SET default_transaction_read_only = on", "-c", sql],
                         capture_output=True, text=True, timeout=60)
    if got.returncode:
        raise RuntimeError((got.stderr.strip() or "psql failed").splitlines()[0])
    return [line for line in got.stdout.splitlines() if line and line != "SET"]


def main(read: Callable[[str], list[str]] = _psql) -> int:
    try:
        bad = verdict(read(CAN_WRITE_SQL))
    except Exception as exc:  # noqa: BLE001 -- unread is not a pass
        print(f"check_orion_explorer_writes_live: failed reason=unread {exc}")
        return 1
    for line in bad:
        print(f"check_orion_explorer_writes_live: {ROLE} {line}")
    print("check_orion_explorer_writes_live: " + ("failed" if bad else f"ok: {ROLE} writes its own tables and nothing else, and reads scout_look only as Orion does"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
