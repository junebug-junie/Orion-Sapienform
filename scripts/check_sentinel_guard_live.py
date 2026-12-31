#!/usr/bin/env python3
"""Live gate: no stored chronicle row says its surprise is in a unit nobody knows, and no finding says it was independent without a look
that shows it (issue #5158; sentinels design, "A live guard on the tag"). Read-only.

Nothing in the database checks these words, and hunger wakes Prime by them. The rule is orion/temporal_self/sentinel_guard.py refusal,
the one the chronicle asks before it stores a window. This asks it of the rows themselves, so it also sees a writer that changed later.

It reads as orion_durable_runs, the login of the service that writes them, and names public.temporal_self_event in full: orion_readonly
would find the view orion_scope.temporal_self_event first. It fails when that is not a table, when it saw no row, or when anything
could not be read. Run it on athena, after scripts/sql/2026-12-16_grant_orion_durable_runs_prime_agenda.sql:
  python3 scripts/check_sentinel_guard_live.py
Exit 0: every row may stand. Exit 1: one may not, or it could not be read.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sentinel_guard", ROOT / "orion/temporal_self/sentinel_guard.py")  # by path: no pydantic here
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)

ROLE = "orion_durable_runs"
PSQL = ["docker", "exec", "-u", "postgres", "-i", "orion-athena-sql-db", "psql", "-U", "postgres", "-d", "conjourney"]
SHOWN = 10

TABLE_SQL = """
SELECT json_build_object('relkind', (SELECT relkind FROM pg_class WHERE oid = to_regclass('public.temporal_self_event')),
                         'rows', (SELECT count(*) FROM public.temporal_self_event))
"""
# One row for each unit, with one event that says it: a full row for every event would be 100 MB.
UNITS_SQL = """
SELECT json_build_object('source_kind', min(source_kind), 'event_id', min(event_id), 'rows', count(*),
                         'payload', json_build_object('surprise_kind', payload_json->'surprise_kind'))
FROM public.temporal_self_event WHERE payload_json ? 'surprise_kind' GROUP BY payload_json->'surprise_kind'
"""
CLAIMS_SQL = f"""
SELECT json_build_object('source_kind', e.source_kind, 'event_id', e.event_id, 'rows', 1,
  'payload', json_build_object('independent', e.payload_json->'independent'),
  'look', CASE WHEN l.look_id IS NOT NULL THEN json_build_object('independent', l.independent, 'grading_json', l.grading_json) END)
FROM public.temporal_self_event e
LEFT JOIN public.exploration_finding f ON f.finding_id = e.payload_json->>'finding_id'
LEFT JOIN public.scout_look l ON l.look_id = f.look_id
WHERE e.source_kind = '{guard.FINDING_KIND}' AND coalesce(e.payload_json->'independent', 'null'::jsonb) NOT IN ('null'::jsonb, 'false'::jsonb)
"""


def _psql(sql: str) -> list[dict[str, Any]]:
    got = subprocess.run([*PSQL, "-At", "-q", "-v", "ON_ERROR_STOP=1", "-c", "SET default_transaction_read_only = on", "-c", f"SET ROLE {ROLE}",
                          "-c", sql], capture_output=True, text=True, timeout=120)
    if got.returncode:
        raise RuntimeError((got.stderr.strip() or "psql failed").splitlines()[0])
    return [json.loads(line) for line in got.stdout.splitlines() if line]


def problems(read: Callable[[str], list[dict[str, Any]]]) -> tuple[list[str], int, int]:
    """(what is wrong, rows in the table, findings that say independent)."""
    table = read(TABLE_SQL)[0]
    if table["relkind"] not in ("r", "p"):
        raise RuntimeError(f"public.temporal_self_event is not a table (relkind {table['relkind']})")
    if not table["rows"]:
        raise RuntimeError("public.temporal_self_event holds no row")
    claims = read(CLAIMS_SQL)
    bad = [f"{r['event_id']}: {why} ({r['rows']} rows)" for r in [*read(UNITS_SQL), *claims]
           if (why := guard.refusal(r["source_kind"], r["payload"], r.get("look")))]
    return bad, table["rows"], len(claims)


def main(read: Callable[[str], list[dict[str, Any]]] = _psql) -> int:
    try:
        bad, rows, claims = problems(read)
    except Exception as exc:  # noqa: BLE001 -- unread is not a pass
        print(f"check_sentinel_guard_live: failed reason=unread {exc}")
        return 1
    for line in bad[:SHOWN]:
        print(f"check_sentinel_guard_live: {line}")
    print(f"check_sentinel_guard_live: failed, {len(bad)} may not stand" if bad
          else f"check_sentinel_guard_live: ok, {rows} rows read, {claims} findings say independent")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
