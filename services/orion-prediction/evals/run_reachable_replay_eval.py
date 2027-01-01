"""Replay the Juniper-reachable forecast over real chat history, held-out hour by hour (read-only).

Each hour from day 8 of the history on is forecast from messages strictly before it, with the same
code the service runs (app/reachable.py), then graded with the same verdict. Prints the overall and
cold-hour verdicts and the calibration table as JSON.

Run in the orion-prediction image, POSTGRES_URI and network from orion-athena-prediction:
    python evals/run_reachable_replay_eval.py [--days 120] [--no-hub] [--until 2026-12-01T17:00:00+00:00]
        [--send-times FILE]

--send-times (issue #5797): FILE is a JSON list of [correlation_id, saved_at, first_step_at], one per Hub turn
whose first cockpit step is known (SEND_TIMES_SQL below, run as orion_readonly). Rows saved before the fix carry
the time the reply ended; rows saved after it carry the send time. Both work: a message was sent at the earlier of
its stored time and its turn's first step. This replays the same hours twice, on the stored times and on the send
times, and regrades the forecasts the service really stored against both outcomes. It writes nothing. In the
send-time arm a message is seen by a forecast only once its row was saved, which is what the live service can see.
Both arms use the same cold hours: no message sent in the 3 h before, by the send times.
Set --until at least 6 h back: the service settles an hour 300 min after it ends, and a reply still running has no row,
so newer hours are missing from the stored rows and can read as silent in the replay.
Limits: a message with no known first step keeps its stored time and counts as saved then; before the fix a
message that waited for its lane reads as sent when its turn started.
Exit 0 always: the verdict is a report, not a gate (cold is expected to have no skill yet).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[3])]

from app import reachable as R  # noqa: E402
from app.store import JUNIPER_MESSAGE_SQL, PostgresStore  # noqa: E402

# Save this as the --send-times file: scripts/orion_sql_read.py "<SEND_TIMES_SQL>" > FILE
# One entry per turn, at its first save: a turn that was tried again has more than one row.
# created_at is when the row was saved (the database's now()), before and after the fix. It is never the send time,
# so rows saved after the fix are in the file too, and their save time is what hides them from earlier forecasts.
# Since 2026-12-24 a reply runs under an id of its own (reply_turn_id), and its steps are stored under that one.
SEND_TIMES_SQL = (
    "SELECT json_agg(json_build_array(x.correlation_id, x.saved_at, x.t) ORDER BY x.saved_at, x.correlation_id) FROM "
    "(SELECT l.correlation_id, min(l.created_at) AS saved_at, min(c.t) AS t FROM chat_history_log l "
    "LEFT JOIN (SELECT correlation_id, min(ts) AS t FROM cockpit_turn_sighting GROUP BY 1) c "
    "ON c.correlation_id = coalesce(l.reply_turn_id, l.correlation_id) WHERE coalesce(l.prompt, '') <> '' GROUP BY 1) x "
    "WHERE x.t < x.saved_at")


def send_times(msgs: list[tuple[datetime, str]], turns: dict[str, tuple[datetime, datetime]]
               ) -> list[tuple[datetime, datetime, datetime]]:
    """(sent, saved, stored) per (stored time, correlation id). ``turns``: correlation id -> (saved, first step)."""
    return sorted((min(m, turns[c][1]), max(m, turns[c][0]), m) if c in turns else (m, m, m) for m, c in msgs)


def _grade(rows: list[dict], buckets: dict[datetime, int] | None = None) -> dict:
    """``buckets``: the state bucket to read each hour as, so arms that saw different messages share one cold set.
    None keeps each row's own, which is what the service does."""
    v = R.verdict([{**r, "state_bucket": buckets[r["origin"]]} for r in rows] if buckets else rows)
    keys = ("n_hours", "n_hours_with_message", "log_loss", "vs_baseline")
    return {part: {k: v[part][k] for k in keys} for part in ("all", "cold")}


def _hub_grade(rows: list[dict], outreach, buckets: dict[datetime, int]) -> dict:
    """The live Hub grade (full local days, same gates) on ``rows``, which must carry p_no_hub."""
    v = R.hub_vs_no_hub(R.mark_outreach([{**r, "state_bucket": buckets[r["origin"]]} for r in rows], outreach))
    keys = ("n_hours", "n_days", "n_hours_with_message", "gap_per_day", "gap_se", "prob_better")
    return {part: {k: v[part][k] for k in keys} if v[part] else None for part in ("all", "no_outreach", "cold", "hub_on")}


def _flips(rows: list[dict], happened: dict[datetime, bool], buckets: dict[datetime, int]) -> dict:
    """Which way the outcomes moved, over the hours of ``rows``, with the span they cover."""
    def one(sub):
        return {"message_to_silent": sum(1 for r in sub if r["happened"] and not happened[r["origin"]]),
                "silent_to_message": sum(1 for r in sub if not r["happened"] and happened[r["origin"]])}
    origins = [r["origin"] for r in rows]
    return {"n": len(rows), "first_origin": min(origins, default=None), "last_origin": max(origins, default=None),
            "all": one(rows), "cold": one([r for r in rows if buckets[r["origin"]] >= R.COLD_BUCKET])}


def send_time_report(sent: list[tuple[datetime, datetime, datetime]], origins: list[datetime], stored_rows: list[dict],
                     inputs: tuple, live_rows: list[dict]) -> dict:
    """Old and new grades side by side. ``stored_rows``: the replay on stored times, one per origin."""
    true_times = [s for s, _, _ in sent]
    happened = {o: R.outcome(true_times, o)[0] for o in origins}
    buckets = {}
    for o in origins:
        last = max((s for s in true_times if s < o), default=None)
        buckets[o] = R.state_bucket(None if last is None else (o - last) / timedelta(hours=1))
    new_rows = []
    for o in origins:
        f = R.forecast([s for s, saved, _ in sent if s < o and saved < o], o, *inputs)
        new_rows.append({**f, "happened": happened[o]})
    settled = [r for r in live_rows if r.get("happened") is not None and r["origin"] in happened]
    by_true = [{**r, "happened": happened[r["origin"]]} for r in settled]
    hub, hub_since, outreach = inputs[2], inputs[3], inputs[4]
    # The Hub bar on send times (Orion's review of PR #6128): every arm on the hours the service stored p_no_hub for,
    # full local days only, as hub_vs_no_hub counts them: a one-hour stub would weigh as a day in service_vs_base.
    day = lambda r: r["origin"].astimezone(R.LOCAL_TZ).date()  # noqa: E731
    paired = [r for r in settled if r.get("p_no_hub") is not None]
    per_day = Counter(day(r) for r in paired)
    paired = [r for r in paired if per_day[day(r)] >= R.FULL_DAY_HOURS]
    bar = {r["origin"] for r in paired}
    on_bar = lambda rows: [r for r in rows if r["origin"] in bar]  # noqa: E731
    stored_on_true = [{**r, "happened": happened[r["origin"]]} for r in stored_rows]
    until = origins[-1] + R.WINDOW
    recent = until - timedelta(days=R.SILENT_TRACKER_DAYS) - R.SILENT_TRACKER_LOOK
    silent = lambda ts: {k: v for k, v in R.count_silent_tracker_hours(  # noqa: E731 -- the integrity count, same span as live
        [t for t in ts if t >= recent], [t for t in hub if t >= recent], until=until, hub_since=hub_since).items()
        if k in ("status", "silent_hours", "message_hours", "silent_rate")}
    return {
        "silent_tracker": {"stored_times": silent([m for _, _, m in sent]), "send_times": silent(true_times)},
        "messages": len(sent), "with_send_time": sum(1 for s, saved, _ in sent if s != saved),
        "moved_to_another_hour": sum(1 for s, _, m in sent if R.hour_floor(s) != R.hour_floor(m)),
        "saved_after_settle": sum(1 for s, v, _ in sent if v > R.hour_floor(s) + R.WINDOW + R.SETTLE_GRACE),
        "unsaved_at_next_origin": sum(1 for s, v, _ in sent if v >= R.hour_floor(s) + R.WINDOW),
        "replay": {"stored_times": _grade(stored_rows, buckets), "send_times": _grade(new_rows, buckets),
                   # the same outcomes for both, so only the forecaster differs
                   "stored_times_forecast_on_true_outcomes": _grade(stored_on_true, buckets)},
        "hub_bar": {"flips": _flips(paired, happened, buckets),
                    # the stored forecasts: only the outcomes differ
                    "service_as_settled": _hub_grade(paired, outreach, buckets),
                    "service_on_true_outcomes": _hub_grade(on_bar(by_true), outreach, buckets),
                    # refitted on the same hours: stored times, stored-times forecast on true outcomes, all send times
                    "replay_stored_times": _hub_grade(on_bar(stored_rows), outreach, buckets),
                    "replay_stored_times_on_true_outcomes": _hub_grade(on_bar(stored_on_true), outreach, buckets),
                    "replay_send_times": _hub_grade(on_bar(new_rows), outreach, buckets),
                    # the cold forecast against the base rate, on these hours only
                    "service_vs_base": {"as_settled": _grade(paired, buckets) if paired else None,
                                        "on_true_outcomes": _grade(on_bar(by_true), buckets) if paired else None}},
        "service_rows": {"n": len(settled),
                         "flips": _flips(settled, happened, buckets),
                         "outcome_flipped": sum(1 for a, b in zip(settled, by_true) if a["happened"] != b["happened"]),
                         "as_the_service_grades_them": _grade(settled) if settled else None,
                         "as_settled": _grade(settled, buckets) if settled else None,
                         "on_true_outcomes": _grade(by_true, buckets) if settled else None}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=120.0)
    ap.add_argument("--no-hub", action="store_true", help="replay without the Hub attention inputs (before/after)")
    ap.add_argument("--until", help="ISO end of the replay (default now): fixes the clock so a run can be repeated")
    ap.add_argument("--send-times", help="JSON [[correlation_id, saved_at, first_step_at], ...]: also grade on send times (issue #5797)")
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
    # The same rows as juniper_messages, with the turn each belongs to.
    by_turn = store._all(f"SELECT timestamp AS t, correlation_id AS c FROM chat_message WHERE {JUNIPER_MESSAGE_SQL} "
                         "AND timestamp >= %s AND timestamp < %s", (now - timedelta(days=a.days) - R.LOOKBACK, now)
                         ) if a.send_times else []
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
        turns = {c: (utc(s), utc(t)) for c, s, t in json.loads(Path(a.send_times).read_text())}
        v = {"replay": v["replay"], **send_time_report(
            send_times([(r["t"], r["c"]) for r in by_turn], turns), [r["origin"] for r in rows], rows,
            (typed, coverage, hub, hub_since, outreach), live_rows)}
    print(json.dumps(v, indent=1, default=str))


if __name__ == "__main__":
    main()
