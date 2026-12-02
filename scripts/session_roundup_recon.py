#!/usr/bin/env python3
"""Session round-ups: is anything lost, and what do round-ups cost other agent-lane work? Read-only.

  python3 scripts/session_roundup_recon.py recon [--days 14]   # exit 1 when an alert is found
  python3 scripts/session_roundup_recon.py seats [--days 7]    # per-day table, before/after comparison

recon (orion/session_threads/core.py ``recon``, the same check Hub runs every hour and shows on its round-up
status): every session message has an Orion answer after it, or is younger than the bound, or its thread is
``failed`` with a recorded reason. A message past the bound with none of these is OVERDUE; a thread
``reading`` past the run deadline is STUCK. Both are alerts. Carried cut-short work is listed as pending or
expired (the next round then starts from zero).

seats: per UTC day, how long non-review durable runs on the agent lane (``llm.route.agent``) waited from
``run.accepted`` to their first ``run.resource_granted``, and how many GPU seat-hours round-ups held (grant to
release/expiry per lease, from ``durable_resource_events``). Run it before and 7 days after a round-up change.

Reads live Postgres through ``--psql`` (default: the athena sql-db container). Never writes.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orion.session_threads import core  # noqa: E402

DEFAULT_PSQL = "docker exec -i orion-athena-sql-db psql -U postgres -d conjourney"
# The run deadline Hub uses (HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC) plus Hub's own overdue grace.
DEFAULT_READING_MAX_AGE_SEC = 18000 + 1800


def psql_json(psql: str, sql: str):
    out = subprocess.run(shlex.split(psql) + ["-At", "-c", sql], capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip() or "null")


def _ts(value):
    return datetime.fromisoformat(value) if isinstance(value, str) else value


def recon_rows(psql: str, days: int):
    threads = psql_json(psql, (
        "SELECT coalesce(json_agg(t), '[]') FROM (SELECT thread_id, status, status_reason, pr_number, last_roundup_id, "
        f"updated_at FROM orion_session_thread WHERE updated_at >= now() - make_interval(days => {int(days)})) t"))
    turns = psql_json(psql, (
        "SELECT coalesce(json_agg(t), '[]') FROM (SELECT u.thread_id, u.seq, u.speaker, u.created_at, u.meta "
        "FROM orion_session_turn u JOIN orion_session_thread h ON h.thread_id = u.thread_id "
        f"WHERE h.updated_at >= now() - make_interval(days => {int(days)})) t"))
    for row in threads:
        row["updated_at"] = _ts(row.get("updated_at"))
    for row in turns:
        row["created_at"] = _ts(row.get("created_at"))
        row["meta"] = row.get("meta") or {}
    return threads, turns


def cmd_recon(args) -> int:
    threads, turns = recon_rows(args.psql, args.days)
    report = core.recon(threads, turns, datetime.now(timezone.utc),
                        answer_max_age_sec=args.answer_max_age_h * 3600, reading_max_age_sec=args.reading_max_age_sec)
    if args.json:
        print(json.dumps(report, default=str, indent=2))
    else:
        c = report["counts"]
        print(f"threads checked: {len(threads)}  messages waiting (young): {c['pending']}")
        print(f"OVERDUE (no answer, no recorded failure, older than {args.answer_max_age_h} h): {c['overdue']}")
        for r in report["overdue"]:
            print(f"  thread {r['thread_id']} pr={r['pr_number']} status={r['status']} unanswered={r['unanswered']} "
                  f"age={r['age_sec'] / 3600:.1f} h reason={r['reason']}")
        print(f"STUCK reading: {c['stuck']}")
        for r in report["stuck"]:
            print(f"  thread {r['thread_id']} round={r['roundup_id']} age={r['age_sec'] / 3600:.1f} h")
        print(f"recorded failures (thread failed, reason on it): {c['recorded_failures']}")
        for r in report["recorded_failures"]:
            print(f"  thread {r['thread_id']} pr={r['pr_number']} reason={r['reason']}")
        print(f"carried cut-short work: pending {c['carry_pending']}, expired {c['carry_expired']}")
        for r in report["carry_expired"]:
            print(f"  expired: thread {r['thread_id']} from {r['roundup_id']}")
        print("ALERT" if report["alert"] else "OK: nothing lost")
    return 1 if report["alert"] else 0


SEATS_SQL = """
WITH acc AS (
  SELECT run_id, min(generated_at) AS at FROM durable_resource_events WHERE event = 'run.accepted'
  AND generated_at >= now() - make_interval(days => {days}) GROUP BY run_id),
grant1 AS (
  SELECT run_id, min(generated_at) AS at FROM durable_resource_events WHERE event = 'run.resource_granted'
  AND generated_at >= now() - make_interval(days => {days} + 2) GROUP BY run_id),
waits AS (
  SELECT date_trunc('day', a.at) AS day, extract(epoch FROM g.at - a.at) / 60.0 AS wait_min
  FROM acc a JOIN grant1 g USING (run_id) JOIN durable_admission_runs r USING (run_id)
  WHERE r.run_id NOT LIKE 'session-roundup-%' AND r.request->'admission'->>'resource' = 'llm.route.agent'),
grants AS (
  SELECT run_id, payload->'detail'->>'lease_id' AS lease_id, min(generated_at) AS at FROM durable_resource_events
  WHERE event = 'run.resource_granted' AND run_id LIKE 'session-roundup-%'
  AND generated_at >= now() - make_interval(days => {days}) GROUP BY 1, 2),
rel AS (
  SELECT payload->'detail'->>'lease_id' AS lease_id, min(generated_at) AS at FROM durable_resource_events
  WHERE event IN ('resource.lease_released', 'resource.lease_expired') AND run_id LIKE 'session-roundup-%'
  AND generated_at >= now() - make_interval(days => {days}) GROUP BY 1),
held AS (
  SELECT date_trunc('day', g.at) AS day, sum(extract(epoch FROM coalesce(r.at, now()) - g.at)) / 3600.0 AS seat_hours,
         count(*) AS leases
  FROM grants g LEFT JOIN rel r USING (lease_id) GROUP BY 1)
SELECT coalesce(json_agg(x ORDER BY x.day), '[]') FROM (
SELECT to_char(d.day, 'YYYY-MM-DD') AS day,
  (SELECT count(*) FROM waits w WHERE w.day = d.day) AS other_agent_runs,
  round((SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY wait_min) FROM waits w WHERE w.day = d.day)::numeric, 1) AS wait_p50_min,
  round((SELECT percentile_cont(0.9) WITHIN GROUP (ORDER BY wait_min) FROM waits w WHERE w.day = d.day)::numeric, 1) AS wait_p90_min,
  round((SELECT max(wait_min) FROM waits w WHERE w.day = d.day)::numeric, 1) AS wait_max_min,
  round(coalesce((SELECT seat_hours FROM held h WHERE h.day = d.day), 0)::numeric, 2) AS roundup_seat_hours,
  coalesce((SELECT leases FROM held h WHERE h.day = d.day), 0) AS roundup_leases
FROM (SELECT generate_series(date_trunc('day', now() - make_interval(days => {days} - 1)), date_trunc('day', now()),
      interval '1 day') AS day) d) x
"""


def cmd_seats(args) -> int:
    rows = psql_json(args.psql, SEATS_SQL.format(days=int(args.days)))
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    print("Agent-lane wait for non-review durable runs (accepted -> first GPU grant), and round-up seat-hours, per UTC day")
    print(f"{'day':<11} {'runs':>5} {'p50 min':>8} {'p90 min':>8} {'max min':>8} {'roundup seat-h':>15} {'leases':>7}")
    for r in rows:
        f = lambda v: "-" if v is None else str(v)  # noqa: E731
        print(f"{r['day']:<11} {r['other_agent_runs']:>5} {f(r['wait_p50_min']):>8} {f(r['wait_p90_min']):>8} "
              f"{f(r['wait_max_min']):>8} {f(r['roundup_seat_hours']):>15} {r['roundup_leases']:>7}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--psql", default=DEFAULT_PSQL, help="psql command (read-only queries)")
    ap.add_argument("--json", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recon")
    r.add_argument("--days", type=int, default=14)
    r.add_argument("--answer-max-age-h", type=float, default=core.RECON_ANSWER_MAX_AGE_SEC / 3600)
    r.add_argument("--reading-max-age-sec", type=float, default=DEFAULT_READING_MAX_AGE_SEC)
    s = sub.add_parser("seats")
    s.add_argument("--days", type=int, default=7)
    args = ap.parse_args(argv)
    return cmd_recon(args) if args.cmd == "recon" else cmd_seats(args)


if __name__ == "__main__":
    raise SystemExit(main())
