"""Does the "did the hold work" check tell a held morning from a normal one? (issue #3291, read-only)

Real read starts from mornings with nothing held, under the queue's own randomly drawn arms. A perfect hold is played by
dropping every start in the OFF blocks, a half-obeyed one by dropping each with chance one half, no hold by dropping
none. Each morning then goes through the real check, ``app.run_cap.start_check``.

    python evals/run_run_cap_hold_check_replay_eval.py <acts file> --first-day 2026-12-01 --days 21

Acts file: see run_run_cap_expected_effect_replay.py; only the start column is used. Exit 1 when a perfect hold passes
under 95% of mornings, or no hold passes over 4%.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(ROOT)]

from app.causal import design_switchback  # noqa: E402
from app.experiment_queue import load_config  # noqa: E402
from app.run_cap import PASSED, start_check, subject_of  # noqa: E402


class _Starts:
    """The one read ``start_check`` makes, answered from a list."""

    def __init__(self, starts: list[datetime]):
        self.starts = starts

    def act_starts(self, actor: str, verb: str, since: datetime, until: datetime) -> list[datetime]:
        return [t for t in self.starts if since <= t < until]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("acts")
    ap.add_argument("--first-day", required=True)
    ap.add_argument("--days", type=int, required=True)
    ap.add_argument("--draws", type=int, default=100, help="random arm sequences per morning")
    a = ap.parse_args()
    cfg = load_config(ROOT / "config/prediction/experiment_queue.v1.yaml")
    c, tz = cfg.candidates[0], ZoneInfo(cfg.timezone)
    subject = subject_of(c.action)
    acts = [datetime.fromtimestamp(float(x.split("|")[0]), timezone.utc)
            for x in Path(a.acts).read_text().splitlines() if x[:1].isdigit()]
    rng = np.random.default_rng(0)
    passed: dict[str, list[bool]] = {"perfect hold": [], "half-obeyed hold": [], "no hold": []}
    counts = []
    for d in range(a.days):
        start = (pd.Timestamp(a.first_day, tz=tz) + pd.Timedelta(days=d)).replace(
            hour=c.start_window[0].hour, minute=c.start_window[0].minute + 10).tz_convert("UTC")
        end = start + pd.Timedelta(minutes=c.block_min * c.n_blocks)
        day = [t for t in acts if start <= t < end]
        counts.append(len(day))
        for seed in range(a.draws):
            blocks = design_switchback(start.to_pydatetime(), c.block_min, c.n_blocks, seed, c.max_off_run)["blocks"]
            off = [any(b["arm"] == "off" and pd.Timestamp(b["start"]) <= t < pd.Timestamp(b["end"]) for b in blocks)
                   for t in day]
            for name, drop in (("perfect hold", 1.0), ("half-obeyed hold", 0.5), ("no hold", 0.0)):
                kept = [t for t, o in zip(day, off) if not (o and rng.random() < drop)]
                passed[name].append(start_check(_Starts(kept), subject, blocks)["verdict"] == PASSED)
    if not any(counts):
        raise SystemExit("no read starts in these mornings: check the file and the dates")
    print(f"mornings {a.days}, read starts per morning: median {np.median(counts):.0f}, fewest {min(counts)}")
    rate = {name: float(np.mean(v)) for name, v in passed.items()}
    for name, r in rate.items():
        print(f"{name}: the check says it worked on {r:.1%} of mornings")
    return 1 if rate["perfect hold"] < 0.95 or rate["no hold"] > 0.04 else 0


if __name__ == "__main__":
    raise SystemExit(main())
