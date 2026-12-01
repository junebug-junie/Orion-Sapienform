"""Replay goal-episode verdicts over live history, read-only (act consequence bets Patch 2, #3953).

Grades every episode of a mapped target (config/goals/act_targets.yaml) with the real rules
(orion/attention/field_attention/goal_verdict.py) and Juniper's real reply base rates, in episode order, and replays
the discount state. Writes nothing (a READ ONLY transaction). Prints:

* per target: episodes, how many had serving acts, completed / failed / void / no verdict, the completed share of
  non-void verdicts, and how many episodes would have ended with a discount;
* the go-live check for the shadow: the discount does NOT ship if more than 90% of graded episodes read completed
  (the bind would still be too loose to tell a hard want from an easy one);
* Juniper's reply base rate by Denver hour at the chat-reply (1,800 s) and outreach (36,000 s) horizons: the void mask.

Usage:
  POSTGRES_URI=postgresql://... python services/orion-sql-writer/evals/goal_episode_verdict_replay.py [--days 30]
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion.attention.field_attention.goal_verdict import (  # noqa: E402
    COMPLETED,
    FAILED,
    NON_VOID,
    VOID,
    EpisodeVerdict,
    ServingAct,
    grade_episode,
    load_act_targets,
    next_discount,
)

GO_LIVE_MAX_COMPLETED_SHARE = 0.90


@dataclass
class Replayed:
    episode_id: str
    target: str
    last_ts: datetime
    verdict: Optional[EpisodeVerdict]
    discount_after: Optional[float] = None


@dataclass
class TargetSummary:
    target: str
    episodes: int = 0
    with_acts: int = 0
    counts: dict = field(default_factory=lambda: {COMPLETED: 0, FAILED: 0, VOID: 0, "no_verdict": 0})
    discounted: int = 0

    @property
    def completed_share(self) -> Optional[float]:
        graded = self.counts[COMPLETED] + self.counts[FAILED]
        return None if graded == 0 else self.counts[COMPLETED] / graded


def replay_discounts(replayed: list[Replayed]) -> None:
    """Fill discount_after in episode order per target, as the grader would (verdict time = episode end here)."""
    by_target: dict[str, list[Replayed]] = {}
    for r in sorted(replayed, key=lambda r: r.last_ts):
        by_target.setdefault(r.target, []).append(r)
    for rows in by_target.values():
        history: list[tuple[str, datetime]] = []
        prev: Optional[Replayed] = None
        for r in rows:
            if r.verdict is None:
                continue
            if r.verdict.verdict in NON_VOID:
                history.append((r.verdict.verdict, r.last_ts))
            r.discount_after = next_discount(
                r.verdict.verdict, history, prev_discount=prev.discount_after if prev else None,
                prev_at=prev.last_ts if prev else None, now=r.last_ts)
            if r.verdict.verdict in NON_VOID:
                prev = r


def summarize(replayed: Iterable[Replayed], acts_by_episode: dict[str, int]) -> dict[str, TargetSummary]:
    out: dict[str, TargetSummary] = {}
    for r in replayed:
        s = out.setdefault(r.target, TargetSummary(r.target))
        s.episodes += 1
        s.with_acts += 1 if acts_by_episode.get(r.episode_id) else 0
        s.counts[r.verdict.verdict if r.verdict else "no_verdict"] += 1
        s.discounted += 1 if (r.discount_after or 0) > 0 else 0
    return out


def go_live_ok(summary: TargetSummary) -> bool:
    share = summary.completed_share
    return share is not None and share <= GO_LIVE_MAX_COMPLETED_SHARE


_EPISODES_SQL = """
SELECT episode_id, field_target_id, first_ts, last_ts FROM field_goal_episode
 WHERE field_target_id = ANY(:targets) AND last_ts >= :since ORDER BY last_ts
"""
_ACTS_SQL = """
SELECT act_id, signal_id, opened_at, horizon_sec, closed_at, outcome_value FROM grammar_acts
 WHERE verb = :verb AND actor = ANY(:actors) AND opened_at >= :lo AND opened_at <= :hi ORDER BY opened_at, act_id
"""


def run(dsn: str, days: int) -> int:
    from sqlalchemy import create_engine, text

    from orion.grammar.reply_base_rate import juniper_reply_base_rate

    targets = load_act_targets()
    engine = create_engine(dsn)
    since = datetime.now(timezone.utc) - timedelta(days=days)
    replayed: list[Replayed] = []
    acts_by_episode: dict[str, int] = {}
    with engine.connect() as conn:
        conn.exec_driver_sql("SET TRANSACTION READ ONLY")
        eps = conn.execute(text(_EPISODES_SQL), {"targets": sorted(targets), "since": since}).fetchall()
        for ep in eps:
            t = targets[ep.field_target_id]
            rows = conn.execute(text(_ACTS_SQL), {"verb": t.verb, "actors": sorted(t.actors), "lo": ep.first_ts,
                                                  "hi": ep.last_ts}).fetchall()
            acts_by_episode[ep.episode_id] = len(rows)
            acts = []
            for r in rows:
                rate = None
                if r.signal_id == "juniper_replied" and r.closed_at is not None and r.outcome_value is not None:
                    br = juniper_reply_base_rate(conn, opened_at=r.opened_at, horizon_sec=float(r.horizon_sec))
                    rate = br.rate if br else None
                acts.append(ServingAct(r.act_id, r.closed_at is not None, r.outcome_value, rate))
            replayed.append(Replayed(ep.episode_id, ep.field_target_id, ep.last_ts, grade_episode(acts)))
        replay_discounts(replayed)
        summary = summarize(replayed, acts_by_episode)

        print(f"goal episode verdict replay, last {days} days (read-only)")
        for s in summary.values():
            share = s.completed_share
            print(f"  {s.target}: {s.episodes} episodes, {s.with_acts} with serving acts; "
                  f"completed {s.counts[COMPLETED]}, failed {s.counts[FAILED]}, void {s.counts[VOID]}, "
                  f"no verdict {s.counts['no_verdict']}; completed share "
                  f"{'n/a' if share is None else f'{share:.2f}'}; would end discounted {s.discounted}")
            print(f"    go-live check (completed share <= {GO_LIVE_MAX_COMPLETED_SHARE:.2f}): "
                  f"{'PASS' if go_live_ok(s) else 'FAIL (do not ship the discount)'}")
        tz = ZoneInfo("America/Denver")
        ref = datetime.now(tz).replace(minute=30, second=0, microsecond=0) - timedelta(days=1)
        for horizon in (1800.0, 36000.0):
            cells = []
            for h in range(24):
                br = juniper_reply_base_rate(conn, opened_at=ref.replace(hour=h), horizon_sec=horizon)
                cells.append(f"{h:02d}h {br.rate:.2f}" if br else f"{h:02d}h n/a")
            print(f"  Juniper reply base rate, {int(horizon)} s horizon (Denver): " + ", ".join(cells))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--dsn", default=os.environ.get("POSTGRES_URI", ""))
    args = ap.parse_args()
    if not args.dsn:
        print("set POSTGRES_URI or --dsn", file=sys.stderr)
        return 2
    return run(args.dsn, args.days)


if __name__ == "__main__":
    raise SystemExit(main())
