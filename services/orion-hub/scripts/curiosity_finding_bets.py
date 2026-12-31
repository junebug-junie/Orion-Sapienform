"""Finding bets, Hub side: place the bet a curiosity run stated, and show settled bets at the next kickoff.

Design: docs/superpowers/specs/2026-12-07-motive-from-the-mesh-design.md, section A (PR #4603).
Parser and rules: orion/curiosity/finding_bet.py. Grader: services/orion-prediction/app/finding_bets.py.

After a curiosity turn of either line ends, Hub reads the bet properties the run wrote on its own
``:TurnOutcome`` (the same way it reads ``focus_disposition``) and writes ONE ``curiosity_finding_bet`` row:
``placed`` with the parsed clause, or ``no_bet`` with the reason (stated, absent, unparsed, graph_unread).
The clause is insert-only: the first row for a run wins, so a retried turn never re-bets. A bet may name the one or
two beliefs it tests; when it misses, that belief comes back on a later run's list and ``mark_returned`` records it. The settled row lands in
prediction_turn_self_bet (orion-prediction owns it); this module only reads it back for the kickoff.

Never raises into the turn. Log line: ``curiosity_finding_bet run=<id> status=<s> reason=<r>``.
"""
from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

from orion.curiosity.finding_bet import (FACULTY, SELF_GRADING_TABLES, FindingBetDecision, independence_key,
                                         one_per_observable_thread_day, read_bet)
from orion.curiosity.returned_bets import BeliefBets, belief_bets

logger = logging.getLogger("orion.hub.curiosity_finding_bets")

PRIOR_LIMIT = 4
OBSERVABLE_SHOWN = 240   # characters of the earlier query shown at kickoff

INSERT_BET_SQL = """
INSERT INTO curiosity_finding_bet (
    run_id, line, placed_at, status, no_bet_reason, observable, expected_op, expected_a, expected_b,
    deadline, stated_p, why, clamped, prior_ids, prior_link_reason)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)
ON CONFLICT (run_id) DO NOTHING
"""

# Graded bets that named a belief, for the belief list (orion/curiosity/returned_bets.py). All of them, not only the
# recent ones: a belief's line counts every bet it had. Void bets answered nothing, so they are not read.
BELIEF_BETS_SQL = f"""
SELECT b.run_id, b.prior_ids, b.observable, b.expected_op, b.expected_a, b.expected_b, b.stated_p, b.clamped,
       b.returned_run_id, s.status, s.observed, s.settled_at, o.per_prior
FROM curiosity_finding_bet b
JOIN prediction_turn_self_bet s ON s.bet_id = '{FACULTY}:' || b.run_id
LEFT JOIN curiosity_run_outcomes o ON o.run_id = b.run_id
WHERE b.prior_ids IS NOT NULL AND s.status IN ('happened', 'not_happened')
"""

# The first run a lost bet was shown to, and beside which of its beliefs. Later runs may see it again; this never moves.
MARK_RETURNED_SQL = """
UPDATE curiosity_finding_bet SET returned_run_id = $1, returned_at = $2, returned_prior_ids = $4
WHERE run_id = $3 AND returned_run_id IS NULL
"""

# Settled bets on the thread this run continues: the continued run's own bet and bets of runs whose finding sat
# nearest the same earlier writing (curiosity_finding_register.nearest_ref). $1 the continued run (may be NULL).
_SETTLED = f"""
SELECT b.run_id, b.why, b.observable, b.placed_at, b.expected_op, b.expected_a, b.expected_b, s.status,
       s.void_reason, s.observed, s.settled_at, r.nearest_ref AS thread
FROM curiosity_finding_bet b
JOIN prediction_turn_self_bet s ON s.bet_id = '{FACULTY}:' || b.run_id
LEFT JOIN curiosity_finding_register r ON r.run_id = b.run_id
"""
KIN_BETS_SQL = _SETTLED + """
WHERE b.status = 'placed' AND (b.run_id = $1 OR (r.nearest_ref IS NOT NULL AND r.nearest_ref = (
    SELECT nearest_ref FROM curiosity_finding_register WHERE run_id = $1)))
ORDER BY s.settled_at DESC LIMIT $2
"""
RECENT_BETS_SQL = _SETTLED + """
WHERE b.status = 'placed'
ORDER BY s.settled_at DESC LIMIT $1
"""


@dataclass(frozen=True)
class PriorFindingBet:
    """What the kickoff shows of an earlier bet: the query, the expected value, and what the world said. The
    stated chance is left out on purpose (Orion review pt 10): showing it anchors the next bet's chance."""
    run_id: str
    why: str
    observable: str
    expected: str
    status: str
    void_reason: Optional[str]
    observed: Optional[float]
    kin: bool
    thread: str = ""
    placed_at: Optional[datetime] = None

    def line(self) -> str:
        head = f"run {self.run_id[:12]}: bet that [{self.observable}] is {self.expected} ({self.why})"
        if self.status == "void":
            return f"{head} -> void ({self.void_reason or 'no reason'})"
        word = "held" if self.status == "happened" else "missed"
        obs = "" if self.observed is None else f", observed {_num(self.observed)}"
        return f"{head} -> {word}{obs}"


def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() and abs(x) < 1e15 else f"{x:.4g}"


def _expected_text(op: Any, a: Any, b: Any) -> str:
    if op == "between":
        return f"between {_num(float(a))} and {_num(float(b))}"
    return f"{op} {_num(float(a))}"


def _prior(row: Any, kin: bool) -> Optional[PriorFindingBet]:
    try:
        obs = row["observed"]
        if obs is not None and not math.isfinite(float(obs)):
            return None
        return PriorFindingBet(
            run_id=str(row["run_id"]), why=" ".join(str(row["why"] or "").split())[:160],
            observable=" ".join(str(row.get("observable") or "").split())[:OBSERVABLE_SHOWN],
            expected=_expected_text(row["expected_op"], row["expected_a"], row["expected_b"]),
            status=str(row["status"]), void_reason=row["void_reason"],
            observed=None if obs is None else float(obs), kin=kin,
            thread=str(row.get("thread") or row["run_id"]), placed_at=row.get("placed_at"))
    except (KeyError, TypeError, ValueError):
        return None


# Tables the grader's read role (orion_readonly) may SELECT, minus the self-grading deny set, for the kickoff
# (Orion review pt 5): the run picks an observable from what will actually read, instead of guessing and voiding.
READABLE_TABLES_SQL = """
SELECT c.relname AS name
FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = 'public' AND c.relkind IN ('r', 'v', 'm', 'p')
  AND has_table_privilege('orion_readonly', c.oid, 'SELECT')
ORDER BY 1
"""
READABLE_TABLES_TTL_SEC = 3600.0   # grants change by hand, rarely; one catalog read an hour is plenty
_readable_cache: dict[str, Any] = {"at": None, "tables": ()}


async def read_readable_tables(pool: Any, *, monotonic: Any = None) -> tuple[str, ...]:
    """Readable, legal observable tables, cached for an hour. () on any failure (no pool, no role); a failure
    is not cached, so the next kickoff tries again."""
    import time

    clock = monotonic or time.monotonic
    at = _readable_cache["at"]
    if at is not None and clock() - at < READABLE_TABLES_TTL_SEC:
        return _readable_cache["tables"]
    if pool is None:
        return ()
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(READABLE_TABLES_SQL)
    except Exception as exc:  # noqa: BLE001
        logger.info("curiosity_readable_tables_unreadable err=%s", f"{type(exc).__name__}: {exc}"[:200])
        return ()
    tables = tuple(str(r["name"]) for r in rows if str(r["name"]) not in SELF_GRADING_TABLES)
    _readable_cache.update(at=clock(), tables=tables)
    return tables


async def read_prior_bets(pool: Any, continued_run_id: Optional[str], limit: int = PRIOR_LIMIT
                          ) -> list[PriorFindingBet]:
    """Settled finding bets for the kickoff: the continued thread's first, else the most recent. [] on any
    failure (a missing table, a down pool): the kickoff never waits on this."""
    if pool is None:
        return []
    try:
        async with pool.acquire() as conn:
            if continued_run_id:
                rows = await conn.fetch(KIN_BETS_SQL, continued_run_id, limit)
                kin = _distinct([b for b in (_prior(r, True) for r in rows) if b is not None])
                if kin:
                    return kin
            rows = await conn.fetch(RECENT_BETS_SQL, limit)
        return _distinct([b for b in (_prior(r, False) for r in rows) if b is not None])
    except Exception as exc:  # noqa: BLE001
        logger.info("curiosity_finding_bets_unreadable err=%s", f"{type(exc).__name__}: {exc}"[:200])
        return []


def _distinct(bets: list[PriorFindingBet]) -> list[PriorFindingBet]:
    """At most one shown bet per (query, thread, day): the same look at the world, re-bet, is not news twice."""
    return one_per_observable_thread_day(
        bets, lambda b: independence_key(b.observable, b.thread, b.placed_at or datetime.now(timezone.utc)))


def bet_row(run_id: str, line: str, placed_at: datetime, d: FindingBetDecision) -> tuple:
    exp = d.expected
    return (run_id, line, placed_at, d.status, d.reason, d.observable, exp.op if exp else None,
            exp.a if exp else None, exp.b if exp else None, d.deadline, d.stated_p, d.why, list(d.clamped),
            list(d.prior_ids) or None, d.prior_link_reason)


async def load_belief_bets(pool: Any, now: datetime) -> BeliefBets:
    """What the belief list shows of the bets that named each belief. Empty on any failure, with a warning: the list
    is then the one Orion had before bets came back."""
    if pool is None:
        return BeliefBets()
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(BELIEF_BETS_SQL)
        return belief_bets(rows, now)
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_belief_bets_unreadable err=%s", f"{type(exc).__name__}: {exc}"[:200])
        return BeliefBets()


async def mark_returned(pool: Any, run_id: str, view: Any, now: Optional[datetime] = None) -> list[str]:
    """Record on each lost bet's own row that this run's list showed it. Returns the bets shown. Never raises."""
    beliefs: dict[str, list[str]] = {}
    for p in getattr(view, "live_priors", ()):
        if p.lost_bet_run_id:
            beliefs.setdefault(p.lost_bet_run_id, []).append(p.prior_id)
    shown = sorted(beliefs)
    if not shown or pool is None:
        return shown
    try:
        async with pool.acquire() as conn:
            for bet in shown:
                await conn.execute(MARK_RETURNED_SQL, run_id, now or datetime.now(timezone.utc), bet, beliefs[bet])
        logger.info("curiosity_lost_bets_returned run=%s bets=%s", run_id, shown)
    except Exception as exc:  # noqa: BLE001 -- Orion still sees the note; only the count of returns loses this one
        logger.warning("curiosity_lost_bets_mark_failed run=%s bets=%s err=%s", run_id, shown,
                       f"{type(exc).__name__}: {exc}"[:200])
    return shown


async def place_finding_bet(pool: Any, reader: Any, run_id: str, line: str,
                            now: Optional[datetime] = None) -> Optional[FindingBetDecision]:
    """Read the run's clause from its :TurnOutcome, parse it, write one curiosity_finding_bet row. Returns the
    decision (None when nothing could be written). Never raises."""
    if pool is None or not run_id:
        return None
    placed_at = now or datetime.now(timezone.utc)
    try:
        decision = await asyncio.to_thread(read_bet, reader, run_id, placed_at)
        async with pool.acquire() as conn:
            status = await conn.execute(INSERT_BET_SQL, *bet_row(run_id, line, placed_at, decision))
        logger.info("curiosity_finding_bet run=%s status=%s reason=%s stated_p=%s deadline=%s beliefs=%s "
                    "link_reason=%s written=%s",
                    run_id, decision.status, decision.reason, decision.stated_p,
                    decision.deadline.isoformat() if decision.deadline else None, list(decision.prior_ids),
                    decision.prior_link_reason, str(status).endswith(" 1"))
        return decision
    except Exception as exc:  # noqa: BLE001 -- the turn's own result stands
        logger.warning("curiosity_finding_bet_failed run=%s err=%s", run_id, f"{type(exc).__name__}: {exc}"[:200])
        return None


__all__ = ["BELIEF_BETS_SQL", "INSERT_BET_SQL", "KIN_BETS_SQL", "MARK_RETURNED_SQL", "PRIOR_LIMIT", "PriorFindingBet",
           "READABLE_TABLES_SQL", "RECENT_BETS_SQL", "bet_row", "load_belief_bets", "mark_returned", "place_finding_bet", "read_prior_bets", "read_readable_tables"]
