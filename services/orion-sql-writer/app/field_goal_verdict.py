"""Grade goal episodes from the acts that served them (act consequence bets, Patch 2, issue #3953).

Spec: docs/superpowers/specs/2026-11-25-act-consequence-bets-design.md, "Patch 2". The rules are pure and live in
``orion/attention/field_attention/goal_verdict.py``; this module is the join and the write.

Once a minute:

1. Candidates: episodes of a mapped target (config/goals/act_targets.yaml) with no verdict, that ended (a newer
   episode exists, or the last goal is older than the 10-min gap) within ``GRADE_LOOKBACK``.
2. Serving acts: grammar_acts rows of the target's (verb, actor) opened between the episode's first_ts and last_ts.
3. Verdict (goal_verdict.grade_episode). For the void rule, each graded juniper_replied act gets Juniper's reply base
   rate for its own opening time and horizon (orion/grammar/reply_base_rate.py, read-only on chat_history_log). An
   episode whose serving act is still open ``UNSETTLED_AFTER`` after it ended is closed void ("a serving act never
   settled"), so it is recorded instead of silently aging out of the lookback.
4. The target's discount state is REPLAYED in episode-end order over its last ``REPLAY_WINDOW`` of verdicts
   (goal_verdict.replay_discount_states) and stored on each row as ``failure_discount_after``. A verdict that lands late
   for an older episode therefore takes its own place in the order and cannot undo newer episodes' failures.
   orion-attention-runtime reads the latest-ending non-void row per target.
5. The goal producer's now cites for this episode (experience_use rows with citing_ref field_goal:<first_artifact_id>,
   orion-attention-runtime app/goal_now.py) are copied into verdict_detail_json, so the goal_episode experience names
   the experiences the want was about.

The verdict is written to field_goal_episode ONLY (never proposal_status). Shadow: the discount is computed and
stored here whatever the consumer does; goal_context applies it only when its shadow constant is off.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import bindparam, text

from orion.attention.field_attention.goal_verdict import (
    GOAL_FAILURE_DISCOUNT_SHADOW,
    GOAL_VERDICT_RULE,
    REPLY_SIGNAL,
    VOID,
    ActTarget,
    EpisodeVerdict,
    ServingAct,
    grade_episode,
    load_act_targets,
    replay_discount_states,
)

from app.field_goal_episode import GOAL_EPISODE_GAP
from app.models.field_goal_episode import FieldGoalEpisodeSQL

logger = logging.getLogger("sql-writer.field_goal_verdict")

# The longest serving-act horizon today is 72 h (spec Q3: say horizons max 72 h; hub.outreach is 10 h), plus a day
# of margin.
GRADE_LOOKBACK = timedelta(days=4)
# An act closes at its horizon plus a 120 s grace (orion/grammar/act_ledger.py EXPIRY_GRACE_SEC). One still open
# 80 h after its episode ended is stuck: the episode is closed void instead of waiting for nothing.
UNSETTLED_AFTER = timedelta(hours=80)
UNSETTLED_REASON = "a serving act never settled"
# A target's discount is replayed over this much verdict history. The state 30 days back has halved at least 7 times
# since (< 0.007), so starting the replay at 0 there changes nothing that matters.
REPLAY_WINDOW = timedelta(days=30)
NOW_CITING_PREFIX = "field_goal"  # orion-attention-runtime app/goal_now.py CITING_PREFIX
NOW_CITES_SLACK = timedelta(hours=1)

_SERVING_ACTS_SQL = text(
    """
    SELECT act_id, signal_id, opened_at, horizon_sec, closed_at, outcome_value
      FROM grammar_acts
     WHERE verb = :verb AND actor IN :actors AND opened_at >= :lo AND opened_at <= :hi
     ORDER BY opened_at, act_id
    """
).bindparams(bindparam("actors", expanding=True))
_TABLE_PRESENT_SQL = text("SELECT to_regclass(:t) IS NOT NULL")
# idx_experience_use_time narrows by cited_at; the producer closes its read seconds after the episode opens.
_NOW_CITES_SQL = text(
    """
    SELECT event_id FROM experience_use
     WHERE citing_ref = :ref AND cited_at >= :lo AND cited_at <= :hi
     ORDER BY cited_at, event_id
    """
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _aware(ts: datetime) -> datetime:
    return ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)


def _reply_rate(sess: Any, row: Any) -> Optional[float]:
    if row.signal_id != REPLY_SIGNAL or row.opened_at is None or not row.horizon_sec:
        return None
    from orion.grammar.reply_base_rate import juniper_reply_base_rate

    rate = juniper_reply_base_rate(sess, opened_at=_aware(row.opened_at), horizon_sec=float(row.horizon_sec))
    return None if rate is None else float(rate.rate)


def serving_acts(sess: Any, episode: FieldGoalEpisodeSQL, target: ActTarget) -> list[Any]:
    return list(sess.execute(_SERVING_ACTS_SQL, {
        "verb": target.verb, "actors": sorted(target.actors),
        "lo": _aware(episode.first_ts), "hi": _aware(episode.last_ts)}).fetchall())


def now_cites(sess: Any, episode: FieldGoalEpisodeSQL) -> list[str]:
    """The experiences the goal producer cited from its now when this episode began (empty when it read none)."""
    if not sess.execute(_TABLE_PRESENT_SQL, {"t": "experience_use"}).scalar():
        return []
    return [r[0] for r in sess.execute(_NOW_CITES_SQL, {
        "ref": f"{NOW_CITING_PREFIX}:{episode.first_artifact_id}",
        "lo": _aware(episode.first_ts) - NOW_CITES_SLACK, "hi": _aware(episode.last_ts) + NOW_CITES_SLACK}).fetchall()]


def _ended(episode: FieldGoalEpisodeSQL, newest_id: Optional[str], now: datetime) -> bool:
    return episode.episode_id != newest_id or _aware(episode.last_ts) < now - GOAL_EPISODE_GAP


def _verdict(sess: Any, episode: FieldGoalEpisodeSQL, rows: list[Any], now: datetime
             ) -> tuple[Optional[EpisodeVerdict], dict[str, Optional[float]]]:
    acts = [ServingAct(act_id=r.act_id, closed=r.closed_at is not None, outcome_value=r.outcome_value) for r in rows]
    verdict = grade_episode(acts)
    if verdict is None:
        if acts and _aware(episode.last_ts) < now - UNSETTLED_AFTER:
            return EpisodeVerdict(VOID, UNSETTLED_REASON, len(acts), 0), {}
        return None, {}
    if verdict.verdict == "completed":
        return verdict, {}
    # Only a no-hit, fully settled episode can be void by the reply rule; the rate is read for its graded acts.
    rates = {r.act_id: _reply_rate(sess, r) for r in rows if r.closed_at is not None and r.outcome_value is not None}
    acts = [ServingAct(act_id=a.act_id, closed=a.closed, outcome_value=a.outcome_value,
                       reply_base_rate=rates.get(a.act_id)) for a in acts]
    return grade_episode(acts), rates


def restate_target(sess: Any, target_id: str, now: datetime) -> None:
    """Replay the target's discount state in episode-end order and store it on every row of the replay window.
    Only verdicts of the current rule count (GOAL_VERDICT_RULE): verdicts are written once, and a window that mixed two
    rules would be evidence for a rule that no longer exists."""
    rows = (
        sess.query(FieldGoalEpisodeSQL)
        .filter(FieldGoalEpisodeSQL.field_target_id == target_id,
                FieldGoalEpisodeSQL.verdict.isnot(None),
                FieldGoalEpisodeSQL.verdict_rule == GOAL_VERDICT_RULE,
                FieldGoalEpisodeSQL.last_ts >= now - REPLAY_WINDOW)
        .order_by(FieldGoalEpisodeSQL.last_ts, FieldGoalEpisodeSQL.episode_id)
        .all()
    )
    states = replay_discount_states([(r.verdict, _aware(r.last_ts)) for r in rows])
    for row, state in zip(rows, states):
        if row.failure_discount_after is None or abs(row.failure_discount_after - state) > 1e-9:
            row.failure_discount_after = state
            row.updated_at = now


def grade_one(sess: Any, episode: FieldGoalEpisodeSQL, target: ActTarget, now: datetime) -> Optional[str]:
    """Grade one ended episode in the caller's session. Returns the verdict written, or None."""
    rows = serving_acts(sess, episode, target)
    verdict, rates = _verdict(sess, episode, rows, now)
    if verdict is None:
        return None
    episode.verdict = verdict.verdict
    episode.verdict_at = now
    episode.acts_n = verdict.acts_n
    episode.acts_used_n = verdict.acts_used_n
    episode.verdict_rule = GOAL_VERDICT_RULE
    episode.verdict_detail_json = {
        "reason": verdict.reason,
        "verb": target.verb,
        "acts": [{"act_id": r.act_id, "outcome_value": r.outcome_value,
                  "reply_base_rate": rates.get(r.act_id)} for r in rows],
        "now_cites": now_cites(sess, episode),
        # The trail says "shadow" on a verdict graded while attention ignored the discount (Orion r3 on #4106).
        "discount_shadow": GOAL_FAILURE_DISCOUNT_SHADOW,
    }
    episode.updated_at = now
    sess.flush()
    restate_target(sess, episode.field_target_id, now)
    return verdict.verdict


def grade_pending(sess: Any, *, now: Optional[datetime] = None,
                  targets: Optional[dict[str, ActTarget]] = None) -> dict[str, int]:
    """One pass. Caller commits."""
    now = now or _utcnow()
    targets = load_act_targets() if targets is None else targets
    # no_verdict: ended episodes still waiting on an open act, or that no act served (they keep verdict NULL).
    counts = {"completed": 0, "failed": 0, "void": 0, "no_verdict": 0}
    if not targets:
        return counts
    newest = (
        sess.query(FieldGoalEpisodeSQL.episode_id)
        .order_by(FieldGoalEpisodeSQL.first_ts.desc(), FieldGoalEpisodeSQL.received_at_first.desc())
        .first()
    )
    newest_id = newest[0] if newest else None
    pending = (
        sess.query(FieldGoalEpisodeSQL)
        .filter(FieldGoalEpisodeSQL.field_target_id.in_(sorted(targets)),
                FieldGoalEpisodeSQL.verdict.is_(None),
                FieldGoalEpisodeSQL.last_ts >= now - GRADE_LOOKBACK)
        .order_by(FieldGoalEpisodeSQL.last_ts)
        .all()
    )
    for ep in pending:
        if not _ended(ep, newest_id, now):
            continue
        out = grade_one(sess, ep, targets[ep.field_target_id], now)
        if out is None:
            counts["no_verdict"] += 1
        else:
            counts[out] += 1
            logger.info("field_goal_verdict episode_id=%s target=%s verdict=%s acts=%s used=%s "
                        "failure_discount_after=%.3f", ep.episode_id, ep.field_target_id, out, ep.acts_n,
                        ep.acts_used_n, ep.failure_discount_after or 0.0)
    return counts


def run_one_pass(now: Optional[datetime] = None) -> dict[str, int]:
    from app.db import get_session, remove_session

    sess = get_session()
    try:
        counts = grade_pending(sess, now=now)
        sess.commit()
        return counts
    except Exception:
        sess.rollback()
        raise
    finally:
        remove_session()


async def field_goal_verdict_loop(settings: Any) -> None:
    interval = float(getattr(settings, "field_goal_verdict_interval_sec", 0.0) or 0.0)
    if interval <= 0:
        logger.warning("field_goal_verdict_loop DISABLED (FIELD_GOAL_VERDICT_INTERVAL_SEC=%s); goal episodes "
                       "get no verdict and the goal producer reads no failure discount", interval)
        return
    logger.info("field_goal_verdict_loop starting interval_sec=%.0f", interval)
    while True:
        try:
            counts = await asyncio.to_thread(run_one_pass)
            if any(counts[k] for k in ("completed", "failed", "void")):
                logger.info("[FIELD_GOAL_VERDICT] tick %s", counts)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("field_goal_verdict_failed error=%s", exc)
        await asyncio.sleep(interval)
