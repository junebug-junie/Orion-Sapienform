#!/usr/bin/env python3
"""Replay Orion's live operational self-state over past hours. Reads only, writes nothing (Patch 6).

For each hour it builds the snapshot from the rows that existed then, through the live code
(``orion/self_state/operational.py``), and checks:

1. every transition names a stored ``temporal_self_event`` row, and says what that row says;
2. no hour with a missing or old source prints that source as fine;
3. every hour's text says how many faculties the track record cannot judge;
4. how much text a chat turn would have carried (with a "Not known" line in place of the models line).

Not replayed, because nothing stores their past: which model each route served, and how far behind the
Temporal Self fold was (taken as up to date).

    .venv/bin/python scripts/replay_operational_self_state.py --days 14 --show 2

DSN: $ORION_PAGES_DSN, else services/orion-durable-runs/.env POSTGRES_URI on the host port.
Exit 1 when a check fails.
"""
from __future__ import annotations

import argparse
import bisect
import statistics
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from core_page_dry_run import default_dsn  # noqa: E402
from orion.self_state.operational import (  # noqa: E402
    CAR_LINK_KINDS, HOST_WINDOW, MAX_AGE_SEC, TRANSITION_KINDS, TRANSITION_WINDOW, build_state, operational_lines,
)


def _until(rows: list[dict], times: list[datetime], at: datetime) -> list[dict]:
    return rows[: bisect.bisect_right(times, at)]


def load(dsn: str, start: datetime) -> dict[str, list[dict]]:
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(dsn, row_factory=dict_row, autocommit=True) as conn:
        conn.execute("SET default_transaction_read_only = on")

        def q(sql: str, **params) -> list[dict]:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

        return {
            "monitor": q("SELECT computed_at, state_json FROM substrate_self_monitor_history "
                         "WHERE computed_at > %(s)s ORDER BY computed_at", s=start - timedelta(days=1)),
            "events": q("SELECT event_id, occurred_at, source_kind, label, payload_json FROM temporal_self_event "
                        "WHERE source_kind = ANY(%(k)s) AND occurred_at > %(s)s ORDER BY occurred_at",
                        k=list(TRANSITION_KINDS), s=start - timedelta(days=30)),
            # One reading per machine and minute is enough to say who was up.
            "hosts": q('SELECT DISTINCT node, date_trunc(\'minute\', "timestamp"::timestamptz) AS last_seen '
                       'FROM orion_biometrics_summary WHERE "timestamp" > %(s)s ORDER BY 2',
                       s=(start - HOST_WINDOW).strftime("%Y-%m-%d %H:%M:%S")),
            "links": q("SELECT event_id, kind, observed_at FROM embodied_body_event WHERE kind = ANY(%(k)s) "
                       "ORDER BY observed_at", k=list(CAR_LINK_KINDS)),
            "car": q("SELECT observed_at, max(observed_at) FILTER (WHERE kind = 'session_opened' "
                     "OR detail -> 'also' @> '[{\"kind\": \"session_opened\"}]') OVER (ORDER BY observed_at) AS opened_at FROM embodied_body_event ORDER BY observed_at"),
        }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=float, default=14)
    ap.add_argument("--show", type=int, default=1, help="print this many of the newest hours' text")
    args = ap.parse_args()
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=args.days)
    data = load(default_dsn(), start)
    times = {"monitor": [r["computed_at"] for r in data["monitor"]], "events": [r["occurred_at"] for r in data["events"]],
             "hosts": [r["last_seen"] for r in data["hosts"]], "links": [r["observed_at"] for r in data["links"]],
             "car": [r["observed_at"] for r in data["car"]]}
    stored = {r["event_id"]: r for r in data["events"]}
    problems, reasons, chars, texts, transitions = [], Counter(), [], [], set()
    at = start.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    hours = 0
    while at <= end:
        hours += 1
        monitor = _until(data["monitor"], times["monitor"], at)[-1:]
        events = _until(data["events"], times["events"], at)
        seen: dict[str, datetime] = {}
        lo = bisect.bisect_left(times["hosts"], at - HOST_WINDOW)
        for r in data["hosts"][lo: bisect.bisect_right(times["hosts"], at)]:
            seen[r["node"]] = r["last_seen"]
        state = build_state(
            now=at, monitor_rows=monitor, transition_rows=events[bisect.bisect_left(
                times["events"], at - TRANSITION_WINDOW):],
            host_rows=[{"node": n, "last_seen": t} for n, t in seen.items()],
            watermark_rows=[{"watermark": at}],
            rest_rows=[r for r in events if r["source_kind"] == "rest_transition"],
            car_link_rows=_until(data["links"], times["links"], at)[-1:],
            car_last_rows=[{"last_at": r["observed_at"], "opened_at": r["opened_at"]} for r in _until(data["car"], times["car"], at)[-1:]],
            pool_state=None)
        lines = operational_lines({"state": state.model_dump(mode="json"), "reason": "fresh"}, now=at)
        text = "\n".join(lines)
        for t in state.recent_transitions:
            row = stored.get(t.evidence_ref)
            transitions.add(t.evidence_ref)
            said = (row or {}).get("payload_json") or {}
            if row is None or row["occurred_at"] != t.at or t.to_status not in (said.get("to"), said.get("kind")):
                problems.append(f"{at:%m-%d %H}: transition {t.evidence_ref} does not match a stored row")
        old = not monitor or (at - monitor[0]["computed_at"]).total_seconds() > MAX_AGE_SEC
        if old != (not state.capabilities.known) or old != ("my self-monitor record" in text):
            problems.append(f"{at:%m-%d %H}: self-monitor old={old}, but the text does not say so")
        for name in ("capabilities", "transitions_source", "hosts_source", "car_link_source"):
            source = getattr(state, name)
            reasons[f"{name}:{source.reason}"] += 1
        unknown = sum(not getattr(state, n).known for n in (
            "capabilities", "transitions_source", "hosts_source", "models_source", "car_link_source"))
        unknown += state.capabilities.known and bool(state.record_sources_failed)   # sources the self-monitor itself could not read that hour
        if text.count("Not known:") != unknown:
            problems.append(f"{at:%m-%d %H}: {unknown} unknown sources, {text.count('Not known:')} said")
        few, never = state.faculties_unjudged - state.faculties_ungradeable, state.faculties_ungradeable
        said = (not few or f"{few} ha" in text) and (not never or f"{never} cannot be graded as built" in text)
        if state.capabilities.known and state.faculties_judged and not said:
            problems.append(f"{at:%m-%d %H}: the text does not say how much the track record cannot judge")
        chars.append(len(text))
        texts.append(text)
        at += timedelta(hours=1)
    print(f"{hours} hours, {len(transitions)} different transitions, {len(problems)} problems")
    print(f"text per turn: median {statistics.median(chars):.0f} characters, longest {max(chars)}")
    for key, n in sorted(reasons.items()):
        print(f"  {key}: {n}")
    for p in problems[:20]:
        print("PROBLEM", p)
    for text in texts[-args.show:] if args.show else []:
        print("\n" + text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
