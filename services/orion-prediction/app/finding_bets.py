"""Finding bets, graded (swing A of docs/superpowers/specs/2026-12-07-motive-from-the-mesh-design.md, PR #4603).

A curiosity run states a bet on its :TurnOutcome; Hub parses it (orion/curiosity/finding_bet.py) and stores the
clause in curiosity_finding_bet. This module grades each placed bet once its deadline has passed:

1. Re-check the SQL's shape (check_observable). A stored clause that no longer passes is void ``refused``.
2. Lexical self-grading check: the SQL names a table the curiosity lane, the intention/project lane or the bet
   tables write (finding_bet.SELF_GRADING_TABLES) -> void ``self_graded:<tables>``. The query never runs.
3. Run it READ ONLY as orion_readonly with a statement timeout (PostgresStore.read_observable). Its EXPLAIN plan is
   checked first, so a view over a denied table is caught by the tables it really reads, before execution.
4. Exactly one finite number -> graded (happened / not_happened against the expected clause); anything else void
   (timeout when the statement timeout cancels the query, query_error, no_row, more_than_one_row, not_one_column, null_value, non_numeric).

One prediction_turn_self_bet row per bet (bet_id 'curiosity.finding:<run_id>'), written insert-only like the
turn self-bets, in the same settle loop. When the grader cannot read at all (role missing, connection
down) the bet waits; EXPIRY_AFTER_DEADLINE after its deadline it settles void ``expired_unread``.

The settled row becomes one temporal_self_event of kind finding_bet in the chronicle (orion/temporal_self/
sources.py), with surprise_nats = outcome_surprisal(stated_p, hit), which hunger reads as an outcome surprisal.
"""
from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime, timezone
from typing import Callable

from app.returned_bets import check_returned_bets
from orion.curiosity import finding_bet as fb

logger = logging.getLogger("orion-prediction.finding_bets")

PENDING_LIMIT = 50


class ReadUnavailable(RuntimeError):
    """The grader could not read at all: the read-only role could not be taken, or the database connection failed
    or timed out at the pool. Not the bet's fault: it waits, and is never voided for this until it expires."""


ReadRoleUnavailable = ReadUnavailable   # the first name, kept for callers and tests


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:200]


def grade_one(store, bet: dict, now: datetime) -> dict | None:
    """The settled row for one placed bet whose deadline has passed, or None while it must wait."""
    def void(reason: str) -> dict:
        return fb.settle_row(bet, now, void_reason=reason)

    try:
        sql = fb.check_observable(bet.get("observable"))
    except ValueError as exc:
        return void(f"refused: {exc}")
    denied = fb.self_graded_tables(sql)
    if denied:
        return void("self_graded:" + ",".join(denied))

    def refuse(plan) -> str | None:
        hit = fb.self_graded_tables(sql, plan)
        if hit:
            return "self_graded:" + ",".join(hit)
        fns = fb.plan_functions(plan)
        return "refused: plan calls " + ",".join(fns) if fns else None

    try:
        rows, refused = store.read_observable(sql, fb.STATEMENT_TIMEOUT_MS, refuse)
    except ReadUnavailable as exc:
        if now - bet["deadline"] > fb.EXPIRY_AFTER_DEADLINE:
            return void(fb.VOID_EXPIRED_UNREAD)
        logger.warning("finding_bet_waiting run=%s err=%s", bet["run_id"], exc)
        return None
    except Exception as exc:  # noqa: BLE001 -- the query's own error: void, never a guess
        if type(exc).__name__ == "InsufficientPrivilege":
            return void(f"permission_denied: {_err(exc)}")
        if type(exc).__name__ == "QueryCanceled":   # the statement timeout fired: slow query, not a broken one
            return void(fb.VOID_TIMEOUT)
        return void(f"query_error: {_err(exc)}")
    if refused:
        return void(refused)
    value, reason = fb.scalar_value(rows)
    if reason:
        return void(reason)
    return fb.settle_row(bet, now, value=value)


class FindingBets:
    def __init__(self, store, clock: Callable[[], datetime] | None = None):
        self.store = store
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.last_pass: dict = {}

    def settle_pending(self) -> dict:
        now = self.clock()
        pending = self.store.pending_finding_bets(now, PENDING_LIMIT)
        rows, waiting, counts = [], 0, Counter()
        for bet in pending:
            row = grade_one(self.store, bet, now)
            if row is None:
                waiting += 1
                continue
            rows.append(row)
            counts[row["status"] if row["status"] != "void" else "void:" + str(row["void_reason"]).split(":")[0]] += 1
        written = self.store.insert_turn_self_bets(rows) if rows else 0
        self.last_pass = {"at": now, "read": len(pending), "settled": len(rows), "waiting": waiting,
                          "rows_written": written, "counts": dict(counts)}
        if written:
            logger.info("finding_bets_settled rows=%s waiting=%s counts=%s", written, waiting, dict(counts))
        try:   # its own try: the grades above are stored either way
            self.last_pass["returned_bets"] = check_returned_bets(self.store, now)
        except Exception as exc:  # noqa: BLE001
            self.last_pass["returned_bets"] = {"error": _err(exc)}
            logger.warning("returned_bets_check_failed err=%s", _err(exc))
        return self.last_pass
