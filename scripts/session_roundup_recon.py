#!/usr/bin/env python3
"""Session round-ups: is anything lost, and what do round-ups cost other agent-lane work? Read-only.

  python3 scripts/session_roundup_recon.py recon [--days 14]   # exit 1 when an alert is found
  python3 scripts/session_roundup_recon.py seats [--days 7]    # per-day table, before/after comparison
  python3 scripts/session_roundup_recon.py rounds [--days 7]   # the per-round record on each Orion answer

recon (orion/session_threads/core.py ``recon``, the same check Hub runs every hour and shows on its round-up
status): every session message has an Orion answer after it, or is younger than the bound, or its thread is
``failed`` with a recorded reason. A message past the bound with none of these is OVERDUE; a thread
``reading`` past the run deadline is STUCK. Both are alerts. Carried cut-short work is listed as pending or
expired (the next round then starts from zero).

seats: per UTC day, how long non-review durable runs on the agent lane (``llm.route.agent``) waited from
``run.accepted`` to their first ``run.resource_granted``, and how many GPU seat-hours round-ups held (grant to
release/expiry per lease, from ``durable_resource_events``). Run it before and 7 days after a round-up change.

rounds: one row per Orion answer that carries the per-round record (turn meta, PR #4254): round-up id, thread,
PR, the PR head the round's diff was cut at, whether Hub still had the heads when it applied the round, and the
answering turn's own id (joins harness_turn_trace.correlation_id and gpu_pool_events.turn_correlation_id). The last
line counts rounds with head_recorded false. Answers older than the record have no row.

Reads live Postgres through ``--psql`` (default: the athena sql-db container). Never writes.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orion.session_threads import core  # noqa: E402
from orion.schemas.consult_turn_run import CONSULT_ORION_TURN_WORKFLOW as CONSULT_WORKFLOW  # noqa: E402

DEFAULT_PSQL = "docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney"
# The run deadline Hub uses. The recon's bounds come from it through core.recon_bounds, the function Hub's own hourly
# recon calls, so the script and Hub cannot disagree (Orion, #4141 r2 Q2). Read in this order: --run-deadline-sec,
# this env key, the live Hub container's env, services/orion-hub/.env, its .env_example, Hub's settings default.
RUN_DEADLINE_KEY = "HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC"
HUB_CONTAINER = "orion-athena-hub"
HUB_SETTINGS_DEFAULT_SEC = 27000.0   # services/orion-hub/app/settings.py; tests/scripts/test_session_roundup_recon.py pins it


def _env_file_value(path: Path, key: str):
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.strip().removeprefix("export ").partition("=")
            value = value.split(" #", 1)[0].strip().strip("'\"")
            if sep and name.strip() == key and value:
                return value
    except OSError:
        return None
    return None


def _container_value(key: str):
    try:
        out = subprocess.run(["docker", "exec", HUB_CONTAINER, "printenv", key], capture_output=True, text=True,
                             timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def hub_run_deadline(environ=None, container=None):
    """(run deadline seconds, where it came from). The first source that has a number wins."""
    env = os.environ if environ is None else environ
    container = container or _container_value   # looked up per call, so a test can replace it
    hub = ROOT / "services" / "orion-hub"
    for source, read in ((f"env {RUN_DEADLINE_KEY}", lambda: env.get(RUN_DEADLINE_KEY)),
                         (f"container {HUB_CONTAINER}", lambda: container(RUN_DEADLINE_KEY)),
                         ("services/orion-hub/.env", lambda: _env_file_value(hub / ".env", RUN_DEADLINE_KEY)),
                         ("services/orion-hub/.env_example", lambda: _env_file_value(hub / ".env_example", RUN_DEADLINE_KEY))):
        value = read()
        try:
            if value is not None and str(value).strip():
                return float(value), source
        except ValueError:
            continue
    return HUB_SETTINGS_DEFAULT_SEC, "Hub settings default"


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


def recon_bounds_for(args):
    """(answer_max_age_sec, reading_max_age_sec, a line saying which bounds and where the deadline came from)."""
    if args.run_deadline_sec is not None:
        deadline, source = float(args.run_deadline_sec), "--run-deadline-sec"
    else:
        deadline, source = hub_run_deadline()
    answer_max, reading_max = core.recon_bounds(deadline)
    if args.answer_max_age_h is not None:
        answer_max, source = args.answer_max_age_h * 3600, source + ", answer bound from --answer-max-age-h"
    if args.reading_max_age_sec is not None:
        reading_max, source = float(args.reading_max_age_sec), source + ", reading bound from --reading-max-age-sec"
    line = (f"bounds: overdue after {answer_max / 3600:.2f} h, stuck after {reading_max / 3600:.2f} h "
            f"(run deadline {deadline:.0f} s from {source}; core.recon_bounds, as Hub)")
    return answer_max, reading_max, {"run_deadline_sec": deadline, "source": source, "answer_max_age_sec": answer_max,
                                     "reading_max_age_sec": reading_max, "line": line}


def cmd_recon(args) -> int:
    answer_max, reading_max, bounds = recon_bounds_for(args)
    threads, turns = recon_rows(args.psql, args.days)
    report = core.recon(threads, turns, datetime.now(timezone.utc),
                        answer_max_age_sec=answer_max, reading_max_age_sec=reading_max)
    if args.json:
        print(json.dumps({**report, "bounds": bounds}, default=str, indent=2))
    else:
        print(bounds["line"])
        c = report["counts"]
        print(f"threads checked: {len(threads)}  messages waiting (young): {c['pending']}")
        print(f"OVERDUE (no answer, no recorded failure, older than {answer_max / 3600:.2f} h): {c['overdue']}")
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
  SELECT date_trunc('day', a.at) AS day, extract(epoch FROM g.at - a.at) / 60.0 AS wait_min,
         r.request->>'workflow' AS workflow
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
  (SELECT count(*) FROM waits w WHERE w.day = d.day AND w.workflow = '{consult}') AS consult_runs,
  round((SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY wait_min) FROM waits w
         WHERE w.day = d.day AND w.workflow = '{consult}')::numeric, 1) AS consult_p50_min,
  round((SELECT percentile_cont(0.9) WITHIN GROUP (ORDER BY wait_min) FROM waits w
         WHERE w.day = d.day AND w.workflow = '{consult}')::numeric, 1) AS consult_p90_min,
  round(coalesce((SELECT seat_hours FROM held h WHERE h.day = d.day), 0)::numeric, 2) AS roundup_seat_hours,
  coalesce((SELECT leases FROM held h WHERE h.day = d.day), 0) AS roundup_leases
FROM (SELECT generate_series(date_trunc('day', now() - make_interval(days => {days} - 1)), date_trunc('day', now()),
      interval '1 day') AS day) d) x
"""


ROUNDS_SQL = """
SELECT coalesce(json_agg(r ORDER BY r.created_at), '[]') FROM (
  SELECT u.created_at, u.roundup_id, u.thread_id, h.pr_number, u.meta->>'head_sha' AS head_sha,
         (u.meta->>'head_recorded')::boolean AS head_recorded, u.meta->>'turn_correlation_id' AS turn_correlation_id,
         u.meta->>'run_correlation_id' AS run_correlation_id
  FROM orion_session_turn u JOIN orion_session_thread h ON h.thread_id = u.thread_id
  WHERE u.speaker = 'orion' AND u.meta ? 'head_recorded' AND u.created_at >= now() - make_interval(days => {days})) r
"""


def cmd_rounds(args) -> int:
    rows = psql_json(args.psql, ROUNDS_SQL.format(days=int(args.days))) or []
    not_recorded = sorted({r["roundup_id"] for r in rows if r.get("head_recorded") is False})
    rounds = sorted({r["roundup_id"] for r in rows})
    if args.json:
        print(json.dumps({"rows": rows, "rounds": len(rounds), "head_not_recorded_rounds": not_recorded}, indent=2))
        return 0
    print(f"{'answered (UTC)':<20} {'round-up':<32} {'thread':<13} {'PR':>6} {'head':<13} {'recorded':<9} turn id")
    for r in rows:
        f = lambda v: "-" if v is None else str(v)  # noqa: E731
        print(f"{str(r['created_at'])[:19]:<20} {f(r['roundup_id']):<32} {f(r['thread_id']):<13} {f(r['pr_number']):>6} "
              f"{f(r['head_sha']):<13} {f(r['head_recorded']):<9} {f(r.get('turn_correlation_id'))}")
    print(f"rounds: {len(rounds)}  with head_recorded false: {len(not_recorded)}"
          + (f" ({', '.join(not_recorded)})" if not_recorded else ""))
    return 0


def cmd_seats(args) -> int:
    rows = psql_json(args.psql, SEATS_SQL.format(days=int(args.days), consult=CONSULT_WORKFLOW))
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    print("Agent-lane wait for non-review durable runs (accepted -> first GPU grant), and round-up seat-hours, per UTC day")
    print(f"consult = {CONSULT_WORKFLOW} runs only (a session asking Orion; they wait on the same agent lane)")
    print(f"{'day':<11} {'runs':>5} {'p50 min':>8} {'p90 min':>8} {'max min':>8} {'consult':>8} {'c p50':>6} "
          f"{'c p90':>6} {'roundup seat-h':>15} {'leases':>7}")
    for r in rows:
        f = lambda v: "-" if v is None else str(v)  # noqa: E731
        print(f"{r['day']:<11} {r['other_agent_runs']:>5} {f(r['wait_p50_min']):>8} {f(r['wait_p90_min']):>8} "
              f"{f(r['wait_max_min']):>8} {f(r.get('consult_runs')):>8} {f(r.get('consult_p50_min')):>6} "
              f"{f(r.get('consult_p90_min')):>6} {f(r['roundup_seat_hours']):>15} {r['roundup_leases']:>7}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--psql", default=DEFAULT_PSQL, help="psql command (read-only queries)")
    ap.add_argument("--json", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recon")
    r.add_argument("--days", type=int, default=14)
    r.add_argument("--run-deadline-sec", type=float, default=None,
                   help=f"Hub's run deadline (default: {RUN_DEADLINE_KEY} from env, the Hub container, .env, .env_example)")
    r.add_argument("--answer-max-age-h", type=float, default=None, help="override the overdue bound")
    r.add_argument("--reading-max-age-sec", type=float, default=None, help="override the stuck bound")
    s = sub.add_parser("seats")
    s.add_argument("--days", type=int, default=7)
    d = sub.add_parser("rounds")
    d.add_argument("--days", type=int, default=7)
    args = ap.parse_args(argv)
    return {"recon": cmd_recon, "seats": cmd_seats, "rounds": cmd_rounds}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
