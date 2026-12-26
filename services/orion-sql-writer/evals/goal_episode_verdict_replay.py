"""Replay goal-episode verdicts over live history, read-only (act consequence bets Patch 2, #3953).

Grades every episode of a mapped target (config/goals/act_targets.yaml) with the real rules
(orion/attention/field_attention/goal_verdict.py) and Juniper's real reply base rates, in episode order, and replays
the discount state. Writes nothing (a READ ONLY transaction). Prints:

* per target: episodes, how many had serving acts, completed / failed / void / no verdict, the completed share of
  non-void verdicts, and how many episodes would have ended with a discount;
* the go-live check for the shadow: the discount does NOT ship if more than 90% of graded episodes read completed
  (the bind would still be too loose to tell a hard want from an easy one);
* Juniper's reply base rate by Denver hour at the chat-reply (1,800 s) and outreach (36,000 s) horizons: the void mask.
* (Orion's review of #4106) the days the episode table actually covers; each mapped actor's own live landing rate;
  observed completed episodes against what those rates alone predict (does a verdict say more than her habit?);
  how many verdicts flip if the void cut moves to --void-rate; verdicts of episodes an outreach act served, by
  Denver hour; and the live shadow rows (announcements that carried failure_discount, with the would-be priority).
* (round 3) every flip condition with PASS/FAIL, the table's own age next to the graded span, how many failed verdicts
  hold a graded act below the void cut, and the stored verdicts by grading rule.

Usage:
  POSTGRES_URI=postgresql://... python services/orion-sql-writer/evals/goal_episode_verdict_replay.py [--days 30] [--void-rate 0.15]
"""

from __future__ import annotations

import argparse
import math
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
    DISCOUNT_MIN,
    GOAL_VERDICT_RULE,
    FAILED,
    VOID,
    VOID_REPLY_BASE_RATE,
    EpisodeVerdict,
    ServingAct,
    grade_episode,
    load_act_targets,
    replay_discount_states,
)

GO_LIVE_MAX_COMPLETED_SHARE = 0.90
# Orion's review of #4106 (Q6): the share check alone passes at Juniper's own reply habit. The flip also needs enough
# graded episodes to mean something, and at least one full discount window (14 d) of episode rows.
GO_LIVE_MIN_GRADED = 20
GO_LIVE_MIN_DAYS = 14.0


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
    """Fill discount_after per target with the grader's own replay (episode-end order)."""
    by_target: dict[str, list[Replayed]] = {}
    for r in sorted(replayed, key=lambda r: r.last_ts):
        if r.verdict is not None:
            by_target.setdefault(r.target, []).append(r)
    for rows in by_target.values():
        for r, state in zip(rows, replay_discount_states([(r.verdict.verdict, r.last_ts) for r in rows])):
            r.discount_after = state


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


def flip_conditions(summary: TargetSummary, graded_span: float) -> list[tuple[str, bool, str]]:
    """Every go-live condition with its own pass/fail (Orion r3 on #4106, Q5), so no failing condition hides behind
    the first one. The days condition measures the GRADED span: days between the first and last completed/failed
    episode end (graded_span_days), not the age of the episode table, which is always at least as long."""
    graded = summary.counts[COMPLETED] + summary.counts[FAILED]
    share = summary.completed_share
    return [
        ("both completed and failed verdicts", bool(summary.counts[COMPLETED] and summary.counts[FAILED]),
         f"completed {summary.counts[COMPLETED]}, failed {summary.counts[FAILED]}"),
        (f"completed share <= {GO_LIVE_MAX_COMPLETED_SHARE:.2f}", go_live_ok(summary),
         "n/a" if share is None else f"{share:.2f}"),
        (f">= {GO_LIVE_MIN_GRADED} graded episodes", graded >= GO_LIVE_MIN_GRADED, f"{graded}"),
        (f"graded span >= {GO_LIVE_MIN_DAYS:.0f} days", graded_span >= GO_LIVE_MIN_DAYS, f"{graded_span:.1f} days"),
    ]


def flip_ready(summary: TargetSummary, days_covered: float) -> tuple[bool, str]:
    """The full go-live check: every condition passes. The reason names every failing condition."""
    failing = [f"{name} ({val})" for name, ok, val in flip_conditions(summary, days_covered) if not ok]
    return (not failing, "ok" if not failing else "; ".join(failing))


def live_written(rows: Iterable[tuple[str, str, datetime]]) -> dict[str, list[Replayed]]:
    """Stored verdicts written LIVE under the current rule, as (target, verdict, episode end) -> Replayed per target."""
    out: dict[str, list[Replayed]] = {}
    for target, verdict, ended in rows:
        out.setdefault(target, []).append(
            Replayed(f"live-{len(out.get(target, []))}", target, ended, EpisodeVerdict(verdict, "", 0, 0)))
    return out


def flip_ready_live(regraded: TargetSummary, regraded_span: float,
                    live: Optional[TargetSummary], live_span: float) -> tuple[bool, str]:
    """The flip needs every condition to pass TWICE: on history re-graded with the code's rule, and on verdicts the
    grader wrote live under the current GOAL_VERDICT_RULE (Orion r4 on #4106). After a rule bump the re-graded column
    can pass at once while no live row carries the new rule; the live column cannot."""
    ok_r, why_r = flip_ready(regraded, regraded_span)
    if live is None:
        return False, ("re-graded: " + why_r + "; " if not ok_r else "") + f"live: no verdict written under rule {GOAL_VERDICT_RULE}"
    ok_l, why_l = flip_ready(live, live_span)
    reasons = ([f"re-graded: {why_r}"] if not ok_r else []) + ([f"live: {why_l}"] if not ok_l else [])
    return ok_r and ok_l, "ok" if ok_r and ok_l else "; ".join(reasons)


def flip_label_preview(target: str, minutes: int, acts_n: int) -> tuple[str, str, str]:
    """The trail line for a failed episode, from the real adapter, as Orion will read it (Orion r4 on #4106): in
    shadow, live with no cut set, and live with the smallest cut."""
    from orion.temporal_self.sources import goal_episode

    now = datetime.now(timezone.utc)
    base = {"episode_id": "preview", "field_target_id": target, "first_artifact_id": None,
            "first_ts": now - timedelta(minutes=minutes), "last_ts": now, "verdict": "failed", "verdict_at": now,
            "acts_n": acts_n, "acts_used_n": 0}
    shadow = goal_episode({**base, "verdict_detail_json": {"discount_shadow": True}})
    live = {**base, "verdict_detail_json": {"discount_shadow": False}}
    no_cut = goal_episode({**live, "failure_discount_after": 0.0})
    cut = goal_episode({**live, "failure_discount_after": DISCOUNT_MIN})
    return shadow.label, no_cut.label, cut.label


def failed_with_low_rate_act(verdict: Optional[EpisodeVerdict], acts: Iterable[ServingAct],
                             cut: float = VOID_REPLY_BASE_RATE) -> bool:
    """A failed verdict that holds at least one graded act whose reply base rate is below the void cut (Orion r3 on
    #4106, Q4): void is all-or-nothing, so a night act's silence can count as a strike when another act was in her day."""
    if verdict is None or verdict.verdict != FAILED:
        return False
    return any(a.outcome_value is not None and a.reply_base_rate is not None and a.reply_base_rate < cut for a in acts)


def expected_completion(actor_rates: Iterable[Optional[float]]) -> Optional[float]:
    """P(at least one serving act lands) if each act landed at its actor's own live rate, independently. None when
    an actor has no rate."""
    p_miss = 1.0
    for p in actor_rates:
        if p is None:
            return None
        p_miss *= 1.0 - p
    return 1.0 - p_miss


def graded_span_days(rows: Iterable[Replayed]) -> float:
    """Days between the first and last graded (completed/failed) episode end: the evidence span, not the table's age."""
    ends = [r.last_ts for r in rows if r.verdict is not None and r.verdict.verdict in (COMPLETED, FAILED)]
    return 0.0 if len(ends) < 2 else (max(ends) - min(ends)).total_seconds() / 86400.0


def baseline_pairs(rows: Iterable[tuple[Optional[EpisodeVerdict], list]],
                   actor_rates: dict[str, Optional[float]]) -> list[tuple[bool, float]]:
    """(completed?, expected P) per settled episode with a graded act. Void counts as NOT completed: dropping it would
    keep low-rate hits and drop low-rate misses, and push z up. Episodes with an act still open are skipped (a
    completed one can close before its other acts settle; a failed one cannot)."""
    out = []
    for verdict, acts in rows:
        if verdict is None or any(a.closed_at is None for a in acts):
            continue
        graded = [a for a in acts if a.outcome_value is not None]
        if not graded:
            continue
        p = expected_completion(actor_rates.get(a.actor) for a in graded)
        if p is not None:
            out.append((verdict.verdict == COMPLETED, p))
    return out


def baseline_check(pairs: Iterable[tuple[bool, float]]) -> tuple[int, int, float, Optional[float]]:
    """(graded, observed completed, expected completed, z) over (completed?, expected P) per graded episode. z near 0
    means the verdicts carry no more than the actors' base rates (Juniper's habit)."""
    pairs = list(pairs)
    obs = sum(1 for c, _ in pairs if c)
    exp = sum(p for _, p in pairs)
    var = sum(p * (1.0 - p) for _, p in pairs)
    return len(pairs), obs, exp, ((obs - exp) / math.sqrt(var) if var > 0 else None)


_EPISODES_SQL = """
SELECT episode_id, field_target_id, first_ts, last_ts, first_payload_json FROM field_goal_episode
 WHERE field_target_id = ANY(:targets) AND last_ts >= :since ORDER BY last_ts
"""
_ACTOR_RATE_SQL = """
SELECT actor, count(*) AS n, sum(outcome_value) AS hits FROM grammar_acts
 WHERE verb = :verb AND actor = ANY(:actors) AND opened_at >= :since AND closed_at IS NOT NULL
   AND outcome_value IS NOT NULL GROUP BY actor ORDER BY actor
"""
_ACTS_SQL = """
SELECT act_id, actor, signal_id, opened_at, horizon_sec, closed_at, outcome_value FROM grammar_acts
 WHERE verb = :verb AND actor = ANY(:actors) AND opened_at >= :lo AND opened_at <= :hi ORDER BY opened_at, act_id
"""


def run(dsn: str, days: int, void_rate: float = 0.15) -> int:
    from sqlalchemy import create_engine, text

    from orion.grammar.reply_base_rate import juniper_reply_base_rate

    targets = load_act_targets()
    engine = create_engine(dsn)
    since = datetime.now(timezone.utc) - timedelta(days=days)
    tz = ZoneInfo("America/Denver")
    replayed: list[Replayed] = []
    acts_by_episode: dict[str, int] = {}
    episode_acts: dict[str, list] = {}
    alt: dict[str, Optional[EpisodeVerdict]] = {}
    shadow: list[tuple[str, float, Optional[float]]] = []
    serving: dict[str, list[ServingAct]] = {}
    held: list[tuple[str, float]] = []
    with engine.connect() as conn:
        conn.exec_driver_sql("SET TRANSACTION READ ONLY")
        eps = conn.execute(text(_EPISODES_SQL), {"targets": sorted(targets), "since": since}).fetchall()
        for ep in eps:
            t = targets[ep.field_target_id]
            rows = conn.execute(text(_ACTS_SQL), {"verb": t.verb, "actors": sorted(t.actors), "lo": ep.first_ts,
                                                  "hi": ep.last_ts}).fetchall()
            acts_by_episode[ep.episode_id] = len(rows)
            episode_acts[ep.episode_id] = rows
            acts = []
            for r in rows:
                rate = None
                if r.signal_id == "juniper_replied" and r.closed_at is not None and r.outcome_value is not None:
                    br = juniper_reply_base_rate(conn, opened_at=r.opened_at, horizon_sec=float(r.horizon_sec))
                    rate = br.rate if br else None
                acts.append(ServingAct(r.act_id, r.closed_at is not None, r.outcome_value, rate))
            serving[ep.episode_id] = acts
            replayed.append(Replayed(ep.episode_id, ep.field_target_id, ep.last_ts, grade_episode(acts)))
            alt[ep.episode_id] = grade_episode(acts, void_rate=void_rate)
            payload = ep.first_payload_json if isinstance(ep.first_payload_json, dict) else {}
            if payload.get("failure_discount") is not None:
                prio = payload.get("priority")
                d = float(payload["failure_discount"])
                shadow.append((ep.episode_id, d, None if prio is None else float(prio) * (1.0 - d)))
                if payload.get("failure_discount_held_s") is not None:
                    held.append((ep.episode_id, float(payload["failure_discount_held_s"])))
        replay_discounts(replayed)
        summary = summarize(replayed, acts_by_episode)

        table_lo = conn.execute(text("SELECT min(first_ts) FROM field_goal_episode")).scalar()
        table_days = 0.0 if table_lo is None else (datetime.now(timezone.utc) - table_lo).total_seconds() / 86400.0
        print(f"goal episode verdict replay, last {days} days (read-only); the episode table itself holds "
              f"{table_days:.1f} days (oldest first_ts {table_lo})")
        has_rule = conn.execute(text("SELECT 1 FROM information_schema.columns WHERE table_name = 'field_goal_episode'"
                                     " AND column_name = 'verdict_rule' AND table_schema = current_schema()")).first() is not None
        if has_rule:
            by_rule = conn.execute(text("SELECT coalesce(verdict_rule, '(none)') AS r, count(*) AS n FROM "
                                        "field_goal_episode WHERE verdict IS NOT NULL GROUP BY 1 ORDER BY 1")).fetchall()
            print(f"  stored verdicts by rule (current {GOAL_VERDICT_RULE}; only current-rule rows feed the "
                  f"discount): " + (", ".join(f"{r.r} {r.n}" for r in by_rule) or "none"))
        else:
            print("  stored verdicts: none (the verdict columns are not migrated yet); every number below is a replay")
        live_rows = live_written(
            (r.field_target_id, r.verdict, r.last_ts) for r in conn.execute(text(
                "SELECT field_target_id, verdict, last_ts FROM field_goal_episode WHERE verdict IS NOT NULL"
                " AND verdict_rule = :rule AND last_ts >= :since ORDER BY last_ts"),
                {"rule": GOAL_VERDICT_RULE, "since": since}).fetchall()) if has_rule else {}
        for s in summary.values():
            t = targets[s.target]
            covered = graded_span_days(r for r in replayed if r.target == s.target)
            share = s.completed_share
            print(f"  {s.target}: {s.episodes} episodes, graded ones span {covered:.1f} days (asked {days}), "
                  f"{s.with_acts} with serving acts; completed {s.counts[COMPLETED]}, failed {s.counts[FAILED]}, "
                  f"void {s.counts[VOID]}, no verdict {s.counts['no_verdict']}; completed share "
                  f"{'n/a' if share is None else f'{share:.2f}'}; would end discounted {s.discounted}")
            print(f"    go-live share check (completed share <= {GO_LIVE_MAX_COMPLETED_SHARE:.2f}): "
                  f"{'PASS' if go_live_ok(s) else 'FAIL (do not ship the discount)'}")
            lrows = live_rows.get(s.target)
            live_s = summarize(lrows, {}).get(s.target) if lrows else None
            live_span = graded_span_days(lrows or [])
            ok, _ = flip_ready_live(s, covered, live_s, live_span)
            print(f"    flip check: {'READY' if ok else 'NOT READY'} (every condition must pass on BOTH columns: history "
                  f"re-graded with rule {GOAL_VERDICT_RULE}, and verdicts written live under it; the days window is the "
                  f"graded span, not table age)")
            live_conds = flip_conditions(live_s, live_span) if live_s else None
            for k, (name, passed, val) in enumerate(flip_conditions(s, covered)):
                lv = "no live rows" if live_conds is None else (
                    f"{'PASS' if live_conds[k][1] else 'FAIL'} {live_conds[k][2]}")
                print(f"      {name}: re-graded {'PASS' if passed else 'FAIL'} {val} | live-written {lv}")
            fails = [r for r in replayed if r.target == s.target and r.verdict and r.verdict.verdict == FAILED]
            ex = fails[-1] if fails else None
            mins = 20 if ex is None else max(1, round((ex.last_ts - next(
                e.first_ts for e in eps if e.episode_id == ex.episode_id)).total_seconds() / 60))
            in_shadow, no_cut, cut = flip_label_preview(s.target, mins, len(episode_acts[ex.episode_id]) if ex else 1)
            print(f"    trail line for a failed episode while the discount is in shadow: {in_shadow}")
            print(f"    the same line once the discount is live, no cut set: {no_cut}")
            print(f"    the same line once the discount is live, a cut set (coloured amber): {cut}")
            mixed = [r.episode_id for r in replayed if r.target == s.target
                     and failed_with_low_rate_act(r.verdict, serving[r.episode_id])]
            print(f"    failed verdicts holding at least one graded act below the void cut "
                  f"{VOID_REPLY_BASE_RATE:.2f}: {len(mixed)} of {s.counts[FAILED]}" + ("" if not mixed else ": " + ", ".join(mixed)))

            totals = {r.actor: (int(r.n), float(r.hits or 0.0)) for r in conn.execute(
                text(_ACTOR_RATE_SQL), {"verb": t.verb, "actors": sorted(t.actors), "since": since}).fetchall()}
            print("    actor live landing rate (all acts in the window): " + ", ".join(
                f"{a} {totals[a][1] / totals[a][0]:.3f} (n {totals[a][0]})" if a in totals and totals[a][0]
                else f"{a} n/a" for a in sorted(t.actors)))
            # The baseline leaves out the serving acts it is tested against (so both sides share no data).
            tested = [r for r in replayed if r.target == s.target]
            served: dict[str, tuple[int, float]] = {}
            for r in tested:
                for a in episode_acts[r.episode_id]:
                    if a.closed_at is not None and a.outcome_value is not None:
                        n0, h0 = served.get(a.actor, (0, 0.0))
                        served[a.actor] = (n0 + 1, h0 + float(a.outcome_value))
            rates: dict[str, Optional[float]] = {}
            for a, (n_all, h_all) in totals.items():
                n_s, h_s = served.get(a, (0, 0.0))
                rates[a] = (h_all - h_s) / (n_all - n_s) if n_all - n_s > 0 else None
            pairs = baseline_pairs(((r.verdict, episode_acts[r.episode_id]) for r in tested), rates)
            n, obs, exp, z = baseline_check(pairs)
            print(f"    vs actor base rates (serving acts left out of the rate; void counts as not completed): {n} "
                  f"settled episodes, completed {obs}, expected {exp:.1f}; z {'n/a' if z is None else f'{z:+.2f}'} (near 0 = the verdict says no more "
                  f"than her reply habit)")

            flips = [(r.episode_id, r.verdict.verdict if r.verdict else None,
                      alt[r.episode_id].verdict if alt[r.episode_id] else None)
                     for r in replayed if r.target == s.target
                     and (r.verdict.verdict if r.verdict else None) != (
                         alt[r.episode_id].verdict if alt[r.episode_id] else None)]
            print(f"    void cut {VOID_REPLY_BASE_RATE:.2f} -> {void_rate:.2f}: {len(flips)} verdict(s) flip"
                  + ("" if not flips else ": " + ", ".join(f"{e} {a}->{b}" for e, a, b in flips)))

            out_rows = []
            for r in replayed:
                if r.target != s.target or r.verdict is None:
                    continue
                outreach = [a for a in episode_acts[r.episode_id] if a.actor == "hub.outreach"]
                if outreach:
                    hour = min(a.opened_at for a in outreach).astimezone(tz).hour
                    out_rows.append((hour, r.verdict.verdict))
            night = [v for h, v in out_rows if h < 6]
            print(f"    episodes an outreach act served: {len(out_rows)} with a verdict "
                  f"({', '.join(f'{h:02d}h {v}' for h, v in sorted(out_rows)) or 'none'}); "
                  f"first outreach 00-05 h Denver: {len(night)}")
        print(f"  live shadow rows (episodes whose first announcement carried failure_discount): {len(shadow)}"
              + ("" if not shadow else "; " + ", ".join(
                  f"{e} d={d:.2f} would-be priority {'n/a' if p is None else f'{p:.3f}'}" for e, d, p in shadow)))
        print(f"  of those, stamped with a HELD discount (the producer's store read was failing): {len(held)}"
              + ("" if not held else "; " + ", ".join(f"{e} held {h / 3600:.1f} h" for e, h in held)))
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
    ap.add_argument("--void-rate", type=float, default=0.15,
                    help="report how many verdicts flip if the void cut moved here (the grader keeps its constant)")
    ap.add_argument("--dsn", default=os.environ.get("POSTGRES_URI", ""))
    args = ap.parse_args()
    if not args.dsn:
        print("set POSTGRES_URI or --dsn", file=sys.stderr)
        return 2
    return run(args.dsn, args.days, args.void_rate)


if __name__ == "__main__":
    raise SystemExit(main())
