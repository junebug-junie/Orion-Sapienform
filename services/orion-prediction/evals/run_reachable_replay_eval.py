"""Replay the Juniper-reachable forecast over real chat history, held-out hour by hour (read-only).

Each hour from day 8 of the history on is forecast from messages strictly before it, with the same
code the service runs (app/reachable.py), then graded with the same verdict. Prints the overall and
cold-hour verdicts and the calibration table as JSON.

Run in the orion-prediction image, POSTGRES_URI and network from orion-athena-prediction:
    python evals/run_reachable_replay_eval.py [--days 120] [--no-hub] [--until 2026-12-01T17:00:00+00:00]
        [--send-times FILE]

--send-times (issue #5797): FILE is a JSON list of [saved_at, sent_at] pairs, one per Hub turn whose first
cockpit step is known (SEND_TIMES_SQL below, run as orion_readonly). Rows saved before the fix carry the time
the reply ended. This replays the same hours twice, on the stored times and on the send times, and regrades
the forecasts the service really stored against both outcomes. It writes nothing. In the send-time arm a
message is seen by a forecast only once its row was saved, which is what the live service can see.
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

# Save this as the --send-times file: scripts/orion_sql_read.py "<SEND_TIMES_SQL>" > FILE
SEND_TIMES_SQL = (
    "SELECT json_agg(json_build_array(l.created_at, c.t)) FROM chat_history_log l JOIN (SELECT correlation_id, "
    "min(ts) AS t FROM cockpit_turn_sighting GROUP BY 1) c ON c.correlation_id = l.correlation_id "
    "WHERE coalesce(l.prompt, '') <> '' AND c.t < l.created_at")
SAVED_MATCH = timedelta(seconds=2)    # chat_message and chat_history_log stamp the same save this far apart at most


def send_times(saved: list[datetime], pairs: list[tuple[datetime, datetime]]) -> list[tuple[datetime, datetime]]:
    """(sent, saved) per message. The nearest pair within SAVED_MATCH gives the send time, each pair used once;
    a message with none keeps its stored time."""
    left, out = sorted(pairs), []
    for m in sorted(saved):
        best = min(left, key=lambda p: abs(p[0] - m), default=None)
        if best is not None and abs(best[0] - m) <= SAVED_MATCH:
            left.remove(best)
            out.append((best[1], m))
        else:
            out.append((m, m))
    return out


def _grade(rows: list[dict]) -> dict:
    v = R.verdict(rows)
    short = lambda s: {"n_hours_with_message": s["n_hours_with_message"], "log_loss": s["log_loss"],  # noqa: E731
                       "vs_baseline": s["vs_baseline"]}
    return {"all": short(v["all"]), "cold": short(v["cold"])}


def send_time_report(sent: list[tuple[datetime, datetime]], origins: list[datetime], stored_rows: list[dict],
                     inputs: tuple, live_rows: list[dict]) -> dict:
    """Old and new grades side by side. ``stored_rows``: the replay on stored times, one per origin."""
    true_times = [s for s, _ in sent]
    happened = {o: R.outcome(true_times, o)[0] for o in origins}
    new_rows = []
    for o in origins:
        f = R.forecast([s for s, saved in sent if s < o and saved < o], o, *inputs)
        new_rows.append({**f, "happened": happened[o]})
    settled = [r for r in live_rows if r.get("happened") is not None and r["origin"] in happened]
    by_true = [{**r, "happened": happened[r["origin"]]} for r in settled]
    moved = [(s, m) for s, m in sent if s != m]
    hub, hub_since = inputs[2], inputs[3]
    until = origins[-1] + R.WINDOW
    recent = until - timedelta(days=R.SILENT_TRACKER_DAYS) - R.SILENT_TRACKER_LOOK
    silent = lambda ts: {k: v for k, v in R.count_silent_tracker_hours(  # noqa: E731 -- the integrity count, same span as live
        [t for t in ts if t >= recent], [t for t in hub if t >= recent], until=until, hub_since=hub_since).items()
        if k in ("status", "silent_hours", "message_hours", "silent_rate")}
    return {
        "silent_tracker": {"stored_times": silent([m for _, m in sent]), "send_times": silent(true_times)},
        "messages": len(sent), "with_send_time": len(moved),
        "moved_to_another_hour": sum(1 for s, m in moved if R.hour_floor(s) != R.hour_floor(m)),
        "saved_after_settle": sum(1 for s, m in moved if m > R.hour_floor(s) + R.WINDOW + R.SETTLE_GRACE),
        "unsaved_at_next_origin": sum(1 for s, m in moved if m >= R.hour_floor(s) + R.WINDOW),
        "replay": {"stored_times": _grade(stored_rows), "send_times": _grade(new_rows),
                   # the same outcomes for both, so only the forecaster differs
                   "stored_times_forecast_on_true_outcomes": _grade(
                       [{**r, "happened": happened[r["origin"]]} for r in stored_rows])},
        "service_rows": {"n": len(settled),
                         "outcome_flipped": sum(1 for a, b in zip(settled, by_true) if a["happened"] != b["happened"]),
                         "as_settled": _grade(settled) if settled else None,
                         "on_true_outcomes": _grade(by_true) if settled else None}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=120.0)
    ap.add_argument("--no-hub", action="store_true", help="replay without the Hub attention inputs (before/after)")
    ap.add_argument("--until", help="ISO end of the replay (default now): fixes the clock so a run can be repeated")
    ap.add_argument("--send-times", help="JSON [[saved_at, sent_at], ...]: also grade on send times (issue #5797)")
    a = ap.parse_args()
    now = R.hour_floor(datetime.fromisoformat(a.until) if a.until else datetime.now(timezone.utc))
    store = PostgresStore(os.environ["POSTGRES_URI"])
    msgs = store.juniper_messages(now - timedelta(days=a.days) - R.LOOKBACK, now)
    typed = store.juniper_claude_typed(now - timedelta(days=a.days) - R.LOOKBACK, now)
    coverage = store.juniper_typing_coverage(now - timedelta(days=a.days) - R.LOOKBACK - timedelta(hours=6), now)
    hub = [] if a.no_hub else store.juniper_hub_minutes(now - timedelta(days=a.days) - R.LOOKBACK - R.HUB_REACH, now)
    hub_since = None if a.no_hub else store.juniper_hub_since()
    outreach = store.orion_outreach_times(now - timedelta(days=a.days) - R.LOOKBACK - R.HUB_REACH, now)
    live_rows = store.reachable_rows(now - timedelta(days=a.days), settled_only=True) if a.send_times else []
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
    if a.send_times:
        utc = lambda s: (t if (t := datetime.fromisoformat(s)).tzinfo else t.replace(tzinfo=timezone.utc))  # noqa: E731
        pairs = [(utc(s), utc(t)) for s, t in json.loads(Path(a.send_times).read_text())]
        v = {"replay": v["replay"], **send_time_report(
            send_times(msgs, pairs), [r["origin"] for r in rows], rows,
            (typed, coverage, hub, hub_since, outreach), live_rows)}
    print(json.dumps(v, indent=1, default=str))


if __name__ == "__main__":
    main()
