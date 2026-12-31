"""How big should the reading experiment's answer be? (issue #3291, Orion's review of PR #5666, read-only)

Recorded mornings with nothing held. First: how many more GPU watts went with one more active read, between the 40-minute
blocks of a morning (a correlation). Then: how many active reads the queue's own random holds would take out of the
measured part of an OFF block, if held reads are lost, or if they all start in the next ON block.

    python evals/run_run_cap_expected_effect_replay.py <watts file> <acts file> --first-day 2026-12-01 --days 21

Watts file: see run_run_cap_precision_replay_eval.py. Acts file, "start|end" epoch seconds, from the repo root:
    python3 scripts/orion_sql_read.py "select extract(epoch from opened_at)::bigint, extract(epoch from closed_at)::bigint from orion_scope.grammar_acts where actor='hub.world_pulse_read' and verb='look' and opened_at >= '2026-12-01' and opened_at < '2026-12-22' order by 1"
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

from app.causal import design_switchback, time_of_day_profile  # noqa: E402
from app.experiment_queue import load_config  # noqa: E402


def _pairs(path: str) -> list[list[float]]:
    rows = [x.strip().split("|") for x in Path(path).read_text().splitlines()]
    return [[float(v) for v in r] for r in rows if len(r) == 2 and all(r) and r[0][0].isdigit()]


def _active(acts: list, starts: np.ndarray, length: float) -> np.ndarray:
    """Mean number of reads running in each [start, start + length)."""
    out = np.zeros(len(starts))
    for b, e in acts:
        out += np.clip(np.minimum(e, starts + length) - np.maximum(b, starts), 0, length) / length
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("watts")
    ap.add_argument("acts")
    ap.add_argument("--first-day", required=True)
    ap.add_argument("--days", type=int, required=True)
    ap.add_argument("--draws", type=int, default=40)
    a = ap.parse_args()
    cfg = load_config(ROOT / "config/prediction/experiment_queue.v1.yaml")
    c, tz = cfg.candidates[0], ZoneInfo(cfg.timezone)
    s = pd.Series({pd.Timestamp(int(t), unit="s", tz="UTC"): v for t, v in _pairs(a.watts)}).sort_index()
    s = s.reindex(pd.date_range(s.index[0], s.index[-1], freq="5min")).interpolate(limit=3)
    acts = _pairs(a.acts)
    if not acts:   # an open act has no end; a third column drops every line
        raise SystemExit("no 'start|end' lines in the acts file")
    block, burn = c.block_min * 60, c.burn_in_min * 60
    reads, watts, lost, moved = [], [], [], []
    for d in range(a.days):
        start = (pd.Timestamp(a.first_day, tz=tz) + pd.Timedelta(days=d)).replace(
            hour=c.start_window[0].hour, minute=c.start_window[0].minute + 10).tz_convert("UTC")
        t0 = start.timestamp()
        edges = t0 + block * np.arange(c.n_blocks)
        day = [x for x in acts if t0 - 7200 <= x[0] < edges[-1] + block]
        profile = time_of_day_profile(s[(s.index < start) & (s.index >= start - pd.Timedelta(days=14))].dropna(), 5)
        w = []
        for e in edges:
            b0 = pd.Timestamp(e + burn, unit="s", tz="UTC")
            y = s[(s.index >= b0) & (s.index < b0 + pd.Timedelta(seconds=block - burn))]
            tod = (y.index.hour * 60 + y.index.minute) // 5 * 5
            w.append(float((y - profile.reindex(tod).to_numpy()).mean()))   # as the real analysis does
        r = _active(day, edges + burn, block - burn)
        w = np.array(w)
        reads.append(r - r.mean())
        watts.append(w - np.nanmean(w))
        for seed in range(a.draws):
            off = np.array([b["arm"] == "off" for b in design_switchback(
                start.to_pydatetime(), c.block_min, c.n_blocks, seed, c.max_off_run)["blocks"]])
            kept, late = [], []
            for b, e in day:
                i = int((b - t0) // block)
                if b < t0 or not off[i]:
                    kept.append((b, e))
                    late.append((b, e))
                    continue
                while i < c.n_blocks and off[i]:
                    i += 1
                late.append((t0 + i * block, t0 + i * block + e - b))
            for plan, out in ((kept, lost), (late, moved)):
                q = _active(plan, edges + burn, block - burn)
                out.append((q[~off].mean() - q[off].mean(), q[off].mean()))
    x, y = np.array(reads), np.array(watts)
    slope = lambda j: float((x[j] * y[j]).sum() / (x[j] ** 2).sum())  # noqa: E731
    rng = np.random.default_rng(0)
    b = slope(np.arange(len(x)))
    lo, hi = np.percentile([slope(rng.integers(len(x), size=len(x))) for _ in range(2000)], [2.5, 97.5])
    print(f"one more active read went with {b:+.0f} W (95% {lo:.0f} to {hi:.0f}, mornings resampled)")
    for name, out in (("held reads lost", lost), ("held reads all start in the next ON block", moved)):
        diff, left = np.mean(out, axis=0)
        print(f"{name}: {diff:.2f} fewer active reads in OFF blocks ({left:.2f} still running), expect {b * diff:+.0f} W")


if __name__ == "__main__":
    main()
