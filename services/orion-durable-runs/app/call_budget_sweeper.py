"""Return model-call slots nobody will settle, and drop old refusal rows, every five minutes.

The counter is ``orion/exploration/call_budget.py`` (issue #5570, issue #5619, issue #5620). A caller that
dies between reserving a call and settling it leaves the row ``reserved``, and that row keeps using up the day.
Each pass refunds those rows as ``orphaned``, unless the call was already sent: the model may have run, so that
one is counted. Then it deletes refusals older than seven days.

A planned call carries the durable run id that planned it (``plan_batch_id``). This service owns the run registry,
so it can say whether that run is over: a finished run's unsent calls go back at once, a running run keeps
them for at most 24 hours while it waits for the Denver hour, and an id the registry has never seen waits for the
four-hour ceiling.

Why the 24 hours (issue #5676): held calls always count, and a live run is not sure to close. After a crash the next
process drives every run whose ``terminal`` is NULL, and ``finish_projection`` closes it when the graph ends, its
deadline passes, it is cancelled, or it keeps failing to resume. A paused run, and a run with no deadline that waits
for a card, reach none of those.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from orion.exploration.call_budget import PostgresCallBudget

logger = logging.getLogger("orion-durable-runs.call-budget-sweeper")

INTERVAL_SEC = 300.0
# The counter's lock is shared with every reserving caller, so a pass gives up instead of queueing behind a stuck one.
SESSION_LIMITS_SQL = ("SET lock_timeout = '10s'", "SET statement_timeout = '60s'")
RUN_STATE_SQL = "SELECT terminal IS NOT NULL FROM durable_admission_runs WHERE run_id = %(run_id)s"


def _connect(dsn: str) -> AbstractContextManager[Any]:
    import psycopg

    # autocommit: call_budget opens its own transaction for each step.
    return psycopg.connect(dsn, autocommit=True, connect_timeout=10)


def run_is_live(conn: Any, run_id: str) -> Optional[bool]:
    """True while the run is unfinished, False once it is over, None when the registry has no such run."""
    row = conn.execute(RUN_STATE_SQL, {"run_id": run_id}).fetchone()
    return None if row is None else not row[0]


def run_once(dsn: str, *, connect: Callable[[str], AbstractContextManager[Any]] = _connect,
             now: Optional[datetime] = None) -> dict[str, Any]:
    """One pass on its own connection. A failed prune is reported beside the sweep, which has already committed."""
    at = now or datetime.now(timezone.utc)
    with connect(dsn) as conn:
        for sql in SESSION_LIMITS_SQL:
            conn.execute(sql)
        budget = PostgresCallBudget(conn)
        swept = budget.sweep_orphaned_reservations(at, is_batch_live=lambda run_id: run_is_live(conn, run_id))
        report: dict[str, Any] = {
            "at": at.isoformat(),
            "refunded": len(swept.refunded_call_ids),
            "hourly_refunded": swept.hourly_refunded,
            "unclaimed_refunded": swept.unclaimed_refunded,
            "held_too_long_refunded": swept.held_too_long_refunded,
            "sent_counted": len(swept.counted_call_ids),
            "refusals_pruned": None,
            "prune_error": None,
        }
        try:
            report["refusals_pruned"] = budget.prune_refusals(at)
        except Exception as exc:  # noqa: BLE001 - e.g. the DELETE grant is missing; the sweep still counts
            report["prune_error"] = f"{type(exc).__name__}: {exc}"[:300]
    return report


class CallBudgetSweeper:
    """The first pass runs at boot, so a service that keeps restarting still sweeps."""

    def __init__(self, dsn: str, *, interval_sec: float = INTERVAL_SEC,
                 runner: Callable[[str], dict[str, Any]] = run_once) -> None:
        self.dsn, self.interval_sec, self._runner = dsn, interval_sec, runner
        self.passes = 0
        self.refunded_total = 0
        self.last: Optional[dict[str, Any]] = None
        self.last_error: Optional[str] = None

    async def tick(self) -> Optional[dict[str, Any]]:
        try:
            report = await asyncio.to_thread(self._runner, self.dsn)
        except Exception as exc:  # noqa: BLE001 - one bad pass must not stop the loop
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("call_budget_sweep_failed error=%s", self.last_error)
            return None
        self.passes += 1
        self.refunded_total += report["refunded"]
        self.last, self.last_error = report, report["prune_error"]
        if report["prune_error"]:
            logger.warning("call_budget_prune_failed error=%s", report["prune_error"])
        logger.info("call_budget_sweep refunded=%s hourly=%s unclaimed=%s held_too_long=%s sent_counted=%s "
                    "refusals_pruned=%s",
                    report["refunded"], report["hourly_refunded"], report["unclaimed_refunded"],
                    report["held_too_long_refunded"], report["sent_counted"], report["refusals_pruned"])
        return report

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await self.tick()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.interval_sec)
            except asyncio.TimeoutError:
                pass

    def health(self) -> dict[str, Any]:
        return {"enabled": True, "interval_sec": self.interval_sec, "passes": self.passes,
                "refunded_total": self.refunded_total, "last": self.last, "last_error": self.last_error}
