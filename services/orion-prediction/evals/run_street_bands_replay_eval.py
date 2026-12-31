"""Does the walkway band model (orion/prediction/street_bands.py) know the street's hours? Read-only replay.

Each day is forecast from the 28 days before it, exactly as live, and graded on what the camera saw. Printed per
subject: log loss of the stated chance against the flat guess that knows only how busy the street is, what was said
against what came, and for people how often the count was inside the stated range (built to hold about 80 %).

    cd services/orion-prediction && PREDICTION_PG_DSN=postgresql://... PYTHONPATH=../..:. \\
        python evals/run_street_bands_replay_eval.py --days 29 --check

``--check`` exits 1 unless people, dogs and the mail truck each beat the flat guess. That is the rule for keeping a kind
(docs/superpowers/specs/2026-12-30-street-bands-design.md, "Accepted when" 4). There is no committed fixture: when
people walk past one house is not for a public repo. CI runs the planted-street tests in tests/test_street_bands.py.
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

SERVICE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SERVICE), str(SERVICE.parents[1])]

from orion.prediction import street_bands as sb  # noqa: E402
from orion.prediction.surprisal import log_loss  # noqa: E402

MUST_BEAT_FLAT = sb.SUBJECTS   # each kind on its own: one that does not beat it is dropped


def replay(days: list[date], arrivals: dict, minutes: dict, tz: ZoneInfo) -> list[dict]:
    """One graded row per stated band."""
    out = []
    for day in days:
        for f in sb.forecast_day(day, arrivals, minutes, tz=tz):
            count = sb.count_in(arrivals.get(f.subject) or (), f.window_start, f.window_end)
            cov = sb.band_coverage(minutes, f.window_start, f.window_end)
            out.append({"subject": f.subject, "band": f.band_start, "p": f.p, "flat_p": f.flat_p,
                        "status": sb.score(count, cov), "count": count,
                        "in_range": sb.in_range(count, cov, f.count_low, f.count_high)})
    return out


def report(rows: list[dict]) -> dict:
    res: dict = {}
    for subject in sb.SUBJECTS:
        mine = [r for r in rows if r["subject"] == subject]
        graded = [r for r in mine if r["status"] in ("met", "missed")]
        if not graded:
            print(f"{subject}: nothing graded")
            continue
        met = [r["status"] == "met" for r in graded]
        ll = statistics.fmean(log_loss(r["p"], m, sb.P_MIN) for r, m in zip(graded, met))
        flat = statistics.fmean(log_loss(r["flat_p"], m, sb.P_MIN) for r, m in zip(graded, met))
        ranged = [r["in_range"] for r in mine if r["in_range"] is not None]
        res[subject] = {"n": len(graded), "log_loss": ll, "flat_log_loss": flat, "less_wrong": 1.0 - ll / flat,
                        "said": statistics.fmean(r["p"] for r in graded), "came": statistics.fmean(met),
                        "range_held": statistics.fmean(ranged) if ranged else None}
        r = res[subject]
        print(f"{subject}: n {r['n']}  log loss {ll:.3f}  flat {flat:.3f}  ({100 * r['less_wrong']:.0f} % less wrong)  "
              f"said {r['said']:.2f} came {r['came']:.2f}"
              + ("" if r["range_held"] is None else f"  range held {100 * r['range_held']:.0f} %"))
        for start, end in sb.BANDS:
            b = [x for x in graded if x["band"] == start]
            if b:
                print(f"    {start:02d}-{end:02d}  n {len(b):3d}  said {statistics.fmean(x['p'] for x in b):.2f}"
                      f"  came {statistics.fmean(x['status'] == 'met' for x in b):.2f}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=29)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    from app.store import PostgresStore

    tz = ZoneInfo(sb.LOCAL_TZ)
    today = datetime.now(timezone.utc).astimezone(tz).date()
    days = [today - timedelta(days=k) for k in range(args.days, 0, -1)]
    since = sb.band_window(days[0] - timedelta(days=sb.HISTORY_DAYS), sb.BANDS[0], tz)[0]
    until = sb.band_window(days[-1], sb.BANDS[-1], tz)[1]
    store = PostgresStore(os.environ["PREDICTION_PG_DSN"])
    try:
        arrivals = {s: store.street_arrivals(sb.STREAM_ID, s, since, until, sb.ARRIVAL_GAP_SEC) for s in sb.SUBJECTS}
        minutes = store.street_watch_minutes(sb.STREAM_ID, since, until)
    finally:
        store.close()
    print(f"{days[0]} .. {days[-1]}")
    res = report(replay(days, arrivals, minutes, tz))
    failed = [s for s in MUST_BEAT_FLAT if s not in res or res[s]["less_wrong"] <= 0]
    print("PASS" if not failed else f"FAIL: no better than the flat guess for {', '.join(failed)}")
    return 1 if args.check and failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
