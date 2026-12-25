#!/usr/bin/env python3
"""Does a camera's name become a moment on this database? A made-up one, and nothing of it stays.

No camera may say a name for months after the deploy, so a missing grant or a wrong column would show only then. This stores a made-up
turn, belief and correction, takes the role of the service (orion_durable_runs), runs the SQL of the chronicle's two reads and of its insert, and
rolls everything back. All in one transaction that is never committed: no other session sees a row.

  /mnt/scripts/Orion-Sapienform/.venv/bin/python services/orion-durable-runs/scripts/rehearse_name_moment.py [--dsn DSN]

Needs a login that may write these tables and take that role (default: like the other host checks, $POSTGRES_URI, else localhost:55432).
Not covered: the running container, its image, its login, and the reader's own checks before a read. The service's log line
"temporal_self_source_reading kind=name_told" is the sign for those: only a process with this code, the tables and the grant writes it.
Exit 0: both moments were read and stored. Exit 1: the step that failed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

SERVICE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SERVICE.parents[1]), str(SERVICE)]

ROLE = "orion_durable_runs"
NAME = "Rehearsal Person"


def _made_up_rows(conn: Any, key: str, now: datetime) -> None:
    seen, naive = now - timedelta(minutes=30), (now - timedelta(minutes=10)).replace(tzinfo=None)
    told = {"belief_id": key, "visit_id": key, "visit_kind": "story", "person_label": NAME, "stream_id": "walkway", "top_clue": "face",
            "last_seen_at": seen.isoformat()}
    brief = {"compact_text": f"People your cameras knew by their face: {NAME}", "diagnostics": {"face_names_told": [told]}}
    for seq, stage, raw in ((0, "ingress", {"may_resume": True}), (1, "situation", brief)):
        conn.execute("INSERT INTO cockpit_turn_sighting (correlation_id, seq, ts, stage, visor_line, status, summary, raw, producer, created_at)"
                     " VALUES (%s, %s, %s, %s, '', 'ok', '{}', %s::jsonb, 'rehearsal', %s)", (key, seq, naive, stage, json.dumps(raw), naive))
    conn.execute("INSERT INTO harness_turn_trace (correlation_id, created_at, updated_at, run_artifact) VALUES (%s, %s, %s, %s::jsonb)",
                 (key, naive, naive, json.dumps({"fcc_served_model": "rehearsal", "session_continuation": {"reason": "first_attempt"}})))
    conn.execute("INSERT INTO vision_visit_belief (belief_id, visit_id, visit_kind, stream_id, answer_kind, person_label, top_clue, model_version,"
                 " shadow, started_at, ended_at, decided_at) VALUES (%s, %s, 'story', 'walkway', 'known', %s, 'face', 'rehearsal', false, %s, %s, %s)",
                 (key, key, NAME, seen, seen, now))
    conn.execute("INSERT INTO vision_name_correction (correction_id, check_id, stream_id, said_label, true_label, was_told, seen_at, corrected_at)"
                 " VALUES (%s, %s, 'walkway', %s, NULL, true, %s, %s)", (key, key, NAME, seen, now - timedelta(minutes=5)))


def rehearse(conn: Any, now: datetime | None = None) -> list[str]:
    """The stored labels. Raises when a step fails. ``conn``: psycopg, dict rows, no open transaction. Always rolled back."""
    from app.temporal_self_sources import QUERIES
    from app.temporal_self_store import INSERT_EVENT_SQL, event_row
    from orion.temporal_self.sources import ADAPTERS

    now, key = now or datetime.now(timezone.utc), f"rehearsal-{uuid4().hex}"
    window = {"lo": now - timedelta(hours=1), "hi": now + timedelta(minutes=1)}
    labels: list[str] = []
    told = None
    try:
        conn.execute("BEGIN")
        conn.execute("SET LOCAL lock_timeout = '2s'")
        conn.execute("SET LOCAL statement_timeout = '30s'")
        conn.execute("SET LOCAL idle_in_transaction_session_timeout = '30s'")      # stopped halfway (Ctrl-Z), it still lets go
        _made_up_rows(conn, key, now)
        conn.execute(f"SET LOCAL ROLE {ROLE}")
        for kind, field in (("name_told", "belief_id"), ("name_correction", "correction_id")):
            sql = next(q.sql for q in QUERIES if q.kind == kind)
            rows = [r for r in conn.execute(sql, window).fetchall() if r[field] == key]
            if len(rows) != 1:
                raise RuntimeError(f"{kind}: the read found {len(rows)} of 1 made-up rows")
            event = ADAPTERS[kind](rows[0], "America/Denver")
            if event is None:
                raise RuntimeError(f"{kind}: the row that was read made no moment")
            conn.execute(INSERT_EVENT_SQL, event_row(event))
            stored = conn.execute("SELECT label FROM temporal_self_event WHERE event_id = %s AND source_kind = %s", (event.event_id, kind)).fetchone()
            if stored is None:
                raise RuntimeError(f"{kind}: the insert stored nothing")
            labels.append(stored["label"])
            told = event.event_id if kind == "name_told" else told
        if event.related_refs != [told]:
            raise RuntimeError("name_correction: it does not point at the name_told moment")
        return labels
    finally:
        conn.execute("ROLLBACK")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dsn", default=os.environ.get("POSTGRES_URI"))
    dsn = ap.parse_args().dsn
    env = os.environ.get
    where = {} if dsn else dict(host=env("ORION_PG_HOST", "localhost"), port=env("ORION_PG_PORT", "55432"), user=env("ORION_PG_USER", "postgres"),
                                password=env("ORION_PG_PASSWORD", env("PGPASSWORD", "postgres")), dbname=env("ORION_PG_DB", "conjourney"))
    try:
        import psycopg
        from psycopg.rows import dict_row

        with psycopg.connect(dsn or "", autocommit=True, row_factory=dict_row, connect_timeout=10, **where) as conn:
            labels = rehearse(conn)
    except Exception as exc:  # noqa: BLE001 -- one line for the operator
        print(f"FAILED: {type(exc).__name__}: {str(exc).strip()}")
        return 1
    for label in labels:
        print(f"stored and rolled back: {label}")
    print("OK: as " + ROLE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
