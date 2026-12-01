"""Grade goal episodes from the acts that served them (act consequence bets, Patch 2, issue #3953).

Spec: docs/superpowers/specs/2026-11-25-act-consequence-bets-design.md, "Patch 2". The rules are pure and live in
``orion/attention/field_attention/goal_verdict.py``; this module is the join and the write.

Once a minute:

1. Candidates: episodes of a mapped target (config/goals/act_targets.yaml) with no verdict, that ended (a newer
   episode exists, or the last goal is older than the 10-min gap) within ``GRADE_LOOKBACK``.
2. Serving acts: grammar_acts rows of the target's (verb, actor) opened between the episode's first_ts and last_ts.
3. Verdict (goal_verdict.grade_episode). For the void rule, each graded juniper_replied act gets Juniper's reply base
   rate for its own opening time and horizon (orion/grammar/reply_base_rate.py, read-only on chat_history_log).
4. The target's discount state after the verdict (goal_verdict.next_discount) is stored on the same row as
   ``failure_discount_after``. orion-attention-runtime reads the latest non-void row per target.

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
    NON_VOID,
    REPLY_SIGNAL,
    ActTarget,
    ServingAct,
    grade_episode,
    load_act_targets,
    next_discount,
)

from app.field_goal_episode import GOAL_EPISODE_GAP
from app.models.field_goal_episode import FieldGoalEpisodeSQL

logger = logging.getLogger("sql-writer.field_goal_verdict")

# The longest serving-act horizon today is 72 h (spec Q3: say horizons max 72 h; hub.outreach is 10 h), plus a day
# of margin. An episode with an act still open past this is left without a verdict.
GRADE_LOOKBACK = timedelta(days=4)

_SERVING_ACTS_SQL = text(
    """
    SELECT act_id, signal_id, opened_at, horizon_sec, closed_at, outcome_value
      FROM grammar_acts
     WHERE verb = :verb AND actor IN :actors AND opened_at >= :lo AND opened_at <= :hi
     ORDER BY opened_at, act_id
    """
).bindparams(bindparam("actors", expanding=True))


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


def _ended(episode: FieldGoalEpisodeSQL, newest_id: Optional[str], now: datetime) -> bool:
    return episode.episode_id != newest_id or _aware(episode.last_ts) < now - GOAL_EPISODE_GAP


def grade_one(sess: Any, episode: FieldGoalEpisodeSQL, target: ActTarget, now: datetime) -> Optional[str]:
    """Grade one ended episode in the caller's session. Returns the verdict written, or None."""
    rows = serving_acts(sess, episode, target)
    acts = [ServingAct(act_id=r.act_id, closed=r.closed_at is not None, outcome_value=r.outcome_value) for r in rows]
    verdict = grade_episode(acts)
    if verdict is None:
        return None
    rates: dict[str, Optional[float]] = {}
    if verdict.verdict != "completed":
        # Only a no-hit, fully settled episode can be void; the rate is read for its graded acts only.
        rates = {r.act_id: _reply_rate(sess, r) for r in rows if r.closed_at is not None and r.outcome_value is not None}
        acts = [ServingAct(act_id=a.act_id, closed=a.closed, outcome_value=a.outcome_value,
                           reply_base_rate=rates.get(a.act_id)) for a in acts]
        verdict = grade_episode(acts)
        if verdict is None:  # pragma: no cover - same acts, same settledness
            return None

    graded = (
        sess.query(FieldGoalEpisodeSQL)
        .filter(FieldGoalEpisodeSQL.field_target_id == episode.field_target_id,
                FieldGoalEpisodeSQL.verdict.in_(NON_VOID),
                FieldGoalEpisodeSQL.episode_id != episode.episode_id)
        .all()
    )
    # One pass writes several verdicts with the same verdict_at: the episode's end breaks the tie (the producer's
    # query in orion-attention-runtime orders the same way).
    prev = max(graded, key=lambda e: (_aware(e.verdict_at), _aware(e.last_ts)), default=None)
    history = [(e.verdict, _aware(e.last_ts)) for e in graded]
    if verdict.verdict in NON_VOID:
        history.append((verdict.verdict, _aware(episode.last_ts)))
    discount = next_discount(verdict.verdict, history,
                             prev_discount=prev.failure_discount_after if prev is not None else None,
                             prev_at=prev.verdict_at if prev is not None else None, now=now)

    episode.verdict = verdict.verdict
    episode.verdict_at = now
    episode.acts_n = verdict.acts_n
    episode.acts_used_n = verdict.acts_used_n
    episode.failure_discount_after = discount
    episode.verdict_detail_json = {
        "reason": verdict.reason,
        "verb": target.verb,
        "acts": [{"act_id": r.act_id, "outcome_value": r.outcome_value,
                  "reply_base_rate": rates.get(r.act_id)} for r in rows],
    }
    episode.updated_at = now
    return verdict.verdict


def grade_pending(sess: Any, *, now: Optional[datetime] = None,
                  targets: Optional[dict[str, ActTarget]] = None) -> dict[str, int]:
    """One pass. Caller commits. Episodes are graded oldest first, so a target's history is in order."""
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
            sess.flush()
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
