"""Runs the checks Orion left on their lived answers (evolving-self Patch 7; rules in orion/curiosity/answer_check.py).

Each live check runs within a settle pass of being stored, then once a day, the way a finding bet's query runs:
read-only, as orion_readonly, with a statement timeout, always rolled back (PostgresStore.read_observable). Not a bet:
nothing is scored, no surprise is made, and Orion's own tables are allowed. When the database cannot be read at all, the
check waits and no row is written. The query's own error is a reading with a reason, so Orion sees it.
"""
from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime, timezone
from typing import Callable

from app.finding_bets import ReadUnavailable
from orion.curiosity import finding_bet as fb
from orion.curiosity.answer_check import REASON_CAP, REREAD_EVERY

logger = logging.getLogger("orion-prediction.answer_checks")

PER_PASS = 5   # the settle loop is shared: at most 5 x 10 s of slow queries a minute


def _own_fault(exc: ReadUnavailable) -> bool:
    """True when the query itself ran the server out of something (SQLSTATE 53 and 54: disk, memory, limits), not the
    connection. read_observable reports both as unavailable. A check that waited on this would be first in line on every
    pass, and no other check would ever run. 53300 is "too many connections"."""
    state = str(getattr(exc.__cause__, "sqlstate", None) or "")
    return state[:2] in ("53", "54") and state != "53300"


def read_one(store, check: dict, now: datetime) -> dict:
    """One reading. Raises ReadUnavailable when nothing could be read."""
    def unread(reason: str) -> dict:
        return {"check_id": check["check_id"], "read_at": now, "value": None, "holds": None,
                "unread_reason": reason[:REASON_CAP]}

    def refuse(plan) -> str | None:
        fns = fb.plan_functions(plan)
        return "refused: the query calls " + ", ".join(fns) if fns else None

    try:
        sql = fb.check_observable(check["query"])
    except ValueError as exc:
        return unread(f"refused: {exc}")
    try:
        rows, refused = store.read_observable(sql, fb.STATEMENT_TIMEOUT_MS, refuse)
    except ReadUnavailable as exc:
        if _own_fault(exc):
            return unread(str(exc))
        raise
    except Exception as exc:  # noqa: BLE001 -- the query's own error
        name = type(exc).__name__
        return unread({"QueryCanceled": f"too slow: stopped after {fb.STATEMENT_TIMEOUT_MS // 1000} s"}.get(name)
                      or " ".join(f"{name}: {exc}".split()))
    if refused:
        return unread(refused)
    value, reason = fb.scalar_value(rows)
    if reason:
        return unread(reason.replace("_", " "))
    holds = fb.Expected(check["expected_op"], check["expected_a"], check["expected_b"]).holds(value)
    return {"check_id": check["check_id"], "read_at": now, "value": value, "holds": holds, "unread_reason": None}


class AnswerChecks:
    def __init__(self, store, clock: Callable[[], datetime] | None = None):
        self.store = store
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.last_pass: dict = {}

    def read_due(self) -> dict:
        now = self.clock()
        due = self.store.due_answer_checks(now - REREAD_EVERY, PER_PASS)
        counts, waiting = Counter(), None
        for check in due:
            try:
                row = read_one(self.store, check, self.clock())
            except ReadUnavailable as exc:
                waiting = str(exc)[:REASON_CAP]
                logger.warning("answer_checks_waiting err=%s", waiting)
                break
            self.store.insert_answer_check_reading(row)
            counts["unread" if row["holds"] is None else "holds" if row["holds"] else "does_not_hold"] += 1
        self.last_pass = {"at": now, "due": len(due), "counts": dict(counts), "waiting": waiting}
        if counts:
            logger.info("answer_checks_read counts=%s", dict(counts))
        return self.last_pass


__all__ = ["AnswerChecks", "PER_PASS", "read_one"]
