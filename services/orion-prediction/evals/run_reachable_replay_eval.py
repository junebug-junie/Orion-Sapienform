"""Replay the Juniper-reachable forecast over real chat history, held-out hour by hour (read-only).

Each hour from day 8 of the history on is forecast from messages strictly before it, with the same
code the service runs (app/reachable.py), then graded with the same verdict. Prints the overall and
cold-hour verdicts and the calibration table as JSON.

Run in the orion-prediction image, POSTGRES_URI and network from orion-athena-prediction:
    python evals/run_reachable_replay_eval.py [--days 120] [--no-hub] [--until 2026-12-01T17:00:00+00:00]
Exit 0 always: the verdict is a report, not a gate (cold is expected to have no skill yet).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[3])]

from app import reachable as R  # noqa: E402
from app.store import PostgresStore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=120.0)
    ap.add_argument("--no-hub", action="store_true", help="replay without the Hub attention inputs (before/after)")
    ap.add_argument("--until", help="ISO end of the replay (default now): fixes the clock so a run can be repeated")
    a = ap.parse_args()
    now = R.hour_floor(datetime.fromisoformat(a.until) if a.until else datetime.now(timezone.utc))
    store = PostgresStore(os.environ["POSTGRES_URI"])
    msgs = store.juniper_messages(now - timedelta(days=a.days) - R.LOOKBACK, now)
    typed = store.juniper_claude_typed(now - timedelta(days=a.days) - R.LOOKBACK, now)
    coverage = store.juniper_typing_coverage(now - timedelta(days=a.days) - R.LOOKBACK - timedelta(hours=6), now)
    hub = [] if a.no_hub else store.juniper_hub_minutes(now - timedelta(days=a.days) - R.LOOKBACK - R.HUB_REACH, now)
    hub_since = None if a.no_hub else store.juniper_hub_since()
    outreach = store.orion_outreach_times(now - timedelta(days=a.days) - R.LOOKBACK - R.HUB_REACH, now)
    store.close()
    if not msgs:
        print(json.dumps({"error": "no messages"}))
        return
    first = R.hour_floor(min(msgs)) + timedelta(days=7)
    start = max(first, now - timedelta(days=a.days))
    rows, o = [], start
    while o + R.WINDOW <= now:
        f = R.forecast(msgs, o, typed, coverage, hub, hub_since, outreach)
        rows.append({**f, "happened": R.outcome(msgs, o)[0]})
        o += R.WINDOW
    v = R.verdict(R.mark_outreach(rows, outreach))    # marked, so outreach_vs_served splits natural / exposed
    # The fair test of the typing features: only origins the typing log covered.
    cov = R.verdict([r for r in rows if r["typing_log_covered"]])
    v["typing_covered_only"] = {k: cov[k] for k in ("all", "cold")}
    # The fair test of the Hub inputs: the same origins with and without them (p_no_hub, the arm the
    # service stores live, #3945), over the full local days the sensor covered (from the first Denver
    # midnight after its first known hour).
    if hub_since is not None:
        first = (hub_since + R.HUB_REACH).astimezone(R.LOCAL_TZ)
        day0 = (first.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)).astimezone(timezone.utc)
        # The same grade the service runs live (full days only, the same gates), on the sensor's days.
        v["hub_paired"] = {"from": day0.isoformat(),
                           **R.hub_vs_no_hub(R.mark_outreach([r for r in rows if r["origin"] >= day0], outreach))}
    # Both arms' fitted coefficients at the last replayed hour (what each live row stores in ``fit``).
    v["fit_last_hour"] = {"origin": rows[-1]["origin"], **rows[-1]["fit"]} if rows else None
    v["replay"] = {"from": start.isoformat(), "to": now.isoformat(), "messages": len(msgs), "claude_typed_windows": len(typed),
                   "hub_minutes": len(hub), "hub_since": hub_since, "outreach_messages": len(outreach),
                   "origins_typing_uncovered": sum(1 for r in rows if not r["typing_log_covered"])}
    print(json.dumps(v, indent=1, default=str))


if __name__ == "__main__":
    main()
