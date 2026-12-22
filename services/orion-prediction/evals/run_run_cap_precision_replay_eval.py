"""How much one run-cap morning can tell, and does the pooled interval keep its promise? (issue #3291, read-only)

Real watts from mornings with nothing held, under randomly drawn arms: the true effect is zero, so every interval that
leaves out zero is a miss. Runs the queue's own design, analysis and pooling, and stops each simulated series the way
the queue does (as soon as the pooled half-width reaches the candidate's precision, from 3 runs on, or at max_runs).
A true effect only moves every run by the same amount, so the same series also give the chance to tell one from zero.

    python evals/run_run_cap_precision_replay_eval.py <watts file> --first-day 2026-12-01 --days 21

The file has one "epoch seconds|watts" line per 5 minutes and starts 14 days before the first day. From the repo root:
    python3 scripts/orion_sql_read.py "select extract(epoch from date_bin('5 minutes', observed_at, timestamptz '2026-01-01'))::bigint, avg((measurements_by_node->'circe'->>'gpu_watts_total')::float) from orion_biometrics_cluster where observed_at >= '2026-11-17' and observed_at < '2026-11-18' group by 1 order by 1"
one day at a time (the read has a row limit). Exit 1 when the stop-early miss rate is above 7%.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(ROOT)]

from app.causal import analyze_switchback, design_switchback, time_of_day_profile  # noqa: E402
from app.experiment_queue import MIN_RUNS, load_config  # noqa: E402
from app.run_cap import pooled  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("watts")
    ap.add_argument("--first-day", required=True)
    ap.add_argument("--days", type=int, required=True)
    ap.add_argument("--draws", type=int, default=40, help="random arm sequences per morning")
    ap.add_argument("--series", type=int, default=2000, help="simulated series of runs")
    ap.add_argument("--noise", type=float, default=1.0, help="widen every run by this factor")
    ap.add_argument("--effects", type=float, nargs="*", default=[15, 20, 23, 30], help="true effects to look for, W")
    a = ap.parse_args()
    cfg = load_config(ROOT / "config/prediction/experiment_queue.v1.yaml")
    c, tz = cfg.candidates[0], ZoneInfo(cfg.timezone)
    rows = [x.strip().split("|") for x in Path(a.watts).read_text().splitlines() if x[:1].isdigit() and "|" in x]
    s = pd.Series({pd.Timestamp(int(t), unit="s", tz="UTC"): float(v) for t, v in rows if v}).sort_index()
    s = s.reindex(pd.date_range(s.index[0], s.index[-1], freq="5min")).interpolate(limit=3)
    runs: list[list[dict]] = []
    for d in range(a.days):
        start = (pd.Timestamp(a.first_day, tz=tz) + pd.Timedelta(days=d)).replace(
            hour=c.start_window[0].hour, minute=c.start_window[0].minute + 10).tz_convert("UTC")
        profile = time_of_day_profile(s[(s.index < start) & (s.index >= start - pd.Timedelta(days=14))].dropna(), 5)
        y = s[(s.index >= start) & (s.index < start + pd.Timedelta(minutes=c.block_min * c.n_blocks))]
        day = []
        for seed in range(a.draws):
            des = design_switchback(start.to_pydatetime(), c.block_min, c.n_blocks, seed, c.max_off_run)
            e = analyze_switchback(y, des["blocks"], c.burn_in_min, 5, profile, design=des)
            if e.effect is not None:
                day.append({"effect": e.effect * a.noise, "ci_lo": e.ci_lo * a.noise, "ci_hi": e.ci_hi * a.noise,
                            "details": {"se": e.details["se"] * a.noise, "dof": e.details["dof"]}})
        if day:
            runs.append(day)
    half = [(r["ci_hi"] - r["ci_lo"]) / 2 for day in runs for r in day]
    print(f"mornings {len(runs)}  one run's 95% half-width, median {np.median(half):.0f}")
    rng, ends, lengths = np.random.default_rng(0), [], []
    for _ in range(a.series):
        order = np.concatenate([rng.permutation(len(runs)) for _ in range(3)])   # past the last morning they repeat
        got: list[dict] = []
        for d in order[:c.max_runs]:
            got.append(runs[d][rng.integers(len(runs[d]))])
            p = pooled(got)
            if len(got) >= MIN_RUNS and p["half_width"] <= c.precision:
                break
        ends.append((p["effect"], p["half_width"]))
        lengths.append(len(got))
    mid, h = np.array(ends).T
    rate = float(np.mean(np.abs(mid) > h))
    print(f"ended without the precision, at {c.max_runs} runs: {np.mean(h > c.precision):.1%}")
    for w in a.effects:
        print(f"a true {w:g} W is told from zero in {np.mean(np.abs(mid + w) > h):.0%} of series")
    print(f"stopping at +-{c.precision:g}: runs needed p10/50/90 {np.percentile(lengths, [10, 50, 90])}, missed zero {rate:.1%}")
    return 1 if rate > 0.07 else 0


if __name__ == "__main__":
    raise SystemExit(main())
