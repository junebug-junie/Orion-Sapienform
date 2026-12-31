"""Replay past windows through the organ sentinel's forecast (issue #5157). Reads the live chronicle as orion_readonly; writes nothing.

How many past windows does the fitted forecast call ordinary, region by region, at the bar of 60 looks a day? It answers the metric
gate's question ("at least 90% of past windows are ordinary") and lists every crossing with the other kinds that were odd in the
same hours, so a crossing with a shared cause can be told from a tail that is too thin.

Two readings, and they are not the same evidence:
  fitted      one forecast from the latest 28 days, grading those same 28 days. It flatters the forecast a little.
  before-only each window graded by a forecast of only what came before it. It needs 28 days before the window, so today it covers
              a few days. The hunger road's replay needs 28 days of these (the oldest row plus 56 days).

  PREDICTION_PG_DSN=... python evals/run_sentinel_replay_eval.py [--json]
A kind whose newest window is a silence over the bar has stopped: its windows are right to be odd, so it is listed apart.
Exit 1: a region that still writes has under 90% ordinary windows.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np

SERVICE = Path(__file__).resolve().parents[1]
for p in (str(SERVICE), str(SERVICE.parents[1])):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.scouts import forecast as fc  # noqa: E402
from app.scouts.reads import ChronicleReader, History, utc_now  # noqa: E402

LOOKS = 60
BAR = fc.BAR + fc.charge(LOOKS)     # raw nats
ODD = -math.log(0.02)               # one test in fifty: odd enough to say "this kind moved too"


def silent_hours(counts: np.ndarray, at: int) -> int:
    """Whole empty hours that end ``at`` hours before the window's end."""
    busy = np.flatnonzero(counts[at:])
    return int(busy[0]) if len(busy) else len(counts) - at


def grade_window(f: fc.Forecast, counts: np.ndarray, w: int) -> fc.Grade:
    slot_first = fc.Forecast(**{**f.to_json(), "mean": tuple(f.mean[(w + i) % fc.SLOTS] for i in range(fc.SLOTS))})
    rows = int(counts[w * fc.WINDOW_H:(w + 1) * fc.WINDOW_H].sum())
    return fc.grade(slot_first, rows, silent_hours(counts, w * fc.WINDOW_H), LOOKS)


def replay(h: History) -> dict:
    """``h.counts`` begins at the first whole window before now, so every window in it has been."""
    counts, out = h.counts[fc.WINDOW_H:], {"kind": h.kind, "lag_h": h.lag_s / 3600, "fitted": [], "before_only": []}
    young = np.zeros(len(counts), bool)
    young[-1] = True                                           # the hour the chronicle begins in is only partly there
    f = fc.fit(counts, young, 0)
    out["forecast"] = f.to_json() if f else None
    for w in range(fc.HISTORY_WINDOWS if f else 0):
        g = grade_window(f, counts, w)
        row = {"w": w, "end": (h.window_start - w * timedelta(hours=fc.WINDOW_H)).isoformat(timespec="minutes"), "test": g.test,
               "raw": round(g.raw_nats, 2), "rows": int(counts[w * 6:(w + 1) * 6].sum()), "changed": g.changed}
        out["fitted"].append(row)
        shifted = counts[w * fc.WINDOW_H:]
        past = fc.fit(shifted, young[w * fc.WINDOW_H:], fc.WINDOW_H)
        if past:
            g = grade_window(past, shifted, 0)
            out["before_only"].append(row | {"test": g.test, "raw": round(g.raw_nats, 2), "changed": g.changed})
    return out


def episodes(rows: list[dict]) -> list[list[dict]]:
    """Crossings in windows side by side are one episode, so a long silence counts once. Oldest window first."""
    out: list[list[dict]] = []
    for r in sorted((r for r in rows if r["changed"]), key=lambda r: -r["w"]):
        if out and out[-1][-1]["w"] == r["w"] + 1:
            out[-1].append(r)
        else:
            out.append([r])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dsn", default=os.environ.get("PREDICTION_PG_DSN"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if not args.dsn:
        ap.error("give --dsn or PREDICTION_PG_DSN")
    reader, now = ChronicleReader(args.dsn), utc_now()
    kinds, oldest = reader.kinds()
    found = [replay(reader.history(k, now)) for k in sorted(kinds)]
    ready = [r for r in found if r["forecast"]]
    stopped = [r for r in ready if r["fitted"][0]["changed"] and r["fitted"][0]["test"] == "silence"]
    ready = [r for r in ready if r not in stopped]
    if args.json:
        print(json.dumps({"as_of": now.isoformat(), "oldest_row": oldest.isoformat() if oldest else None, "regions": found}))
    else:
        print(f"as of {now:%Y-%m-%d %H:%M} UTC; oldest row {oldest:%Y-%m-%d %H:%M}; bar {BAR:.2f} raw nats at {LOOKS} looks a day")
        print(f"{'region':24} {'ordinary':>9} {'episodes':>8} {'empty real/fc':>14} {'before-only':>12}")
        for r in ready:
            fit, past = r["fitted"], r["before_only"]
            f = fc.Forecast(**r["forecast"])
            print(f"{r['kind']:24} {1 - np.mean([x['changed'] for x in fit]):>8.1%} {len(episodes(fit)):>8} "
                  f"{np.mean([x['rows'] == 0 for x in fit]):>6.0%} /{f.p_empty_window:>5.0%} "
                  f"{sum(not x['changed'] for x in past):>6} of {len(past)}")
        print("no forecast yet:", ", ".join(r["kind"] for r in found if not r["forecast"]) or "none")
        print("stopped:", ", ".join(f"{r['kind']} ({r['fitted'][0]['raw']} nats)" for r in stopped) or "none")
        looks = [x for r in ready for x in r["fitted"]]
        crossed = sum(x["changed"] for x in looks)
        print(f"\nall: {len(looks)} windows, {crossed} over the bar ({sum(len(episodes(r['fitted'])) for r in ready)} episodes); "
              f"chance alone gives about {len(looks) / (10 * LOOKS):.1f}. By test: "
              f"count {sum(x['changed'] and x['test'] == 'count' for x in looks)}, "
              f"silence {sum(x['changed'] and x['test'] == 'silence' for x in looks)}")
        past = [x for r in ready for x in r["before_only"]]
        print(f"before-only: {len(past)} windows, {sum(x['changed'] for x in past)} over the bar")
        print("\nEvery episode, and what else was odd (1 in 50) within a window of it:")
        for r in ready:
            for e in episodes(r["fitted"]):
                x = max(e, key=lambda y: y["raw"])
                also = [o["kind"] for o in ready if o is not r and any(
                    y["raw"] >= ODD and abs(y["w"] - x["w"]) <= 1 for y in o["fitted"])]
                print(f"  {r['kind']} to {x['end']}: {x['rows']} rows, {x['test']}, {x['raw']} nats, {len(e)} windows | "
                      f"{', '.join(also) or 'nothing'}")
    bad = [r["kind"] for r in ready if np.mean([x["changed"] for x in r["fitted"]]) > 0.1]
    if bad:
        print("under 90% ordinary:", ", ".join(bad), file=sys.stderr)
    return 1 if bad or not ready else 0


if __name__ == "__main__":
    raise SystemExit(main())
