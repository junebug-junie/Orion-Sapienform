"""Asks for the integration measure once a week, through cortex (issue #3296, patch 3).

Every POLL_SEC: the latest Monday 00:00 UTC is the end of the due window, from INTEGRATION_MEASURE_START_HOUR_UTC that day
(09:00 UTC by default, the middle of the night in Denver). If that window has a row or a run, nothing. Else ask the verb
skills.integration.measure.v1 for it. The run id comes from the window end, so asking twice is one run and one row.

No window that ends before INTEGRATION_MEASURE_FIRST_WINDOW_END is ever asked for. The first is 2026-12-01 to 2026-12-28,
and the window patches 1 and 2 used (it ends 2026-12-22) is refused by the run's own brief as well.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timezone
from typing import Any, Awaitable, Callable

from orion.schemas.integration_measure import INTEGRATION_MEASURE_SKILL, last_window_end, run_id_for

logger = logging.getLogger("orion-durable-runs.integration_measure_clock")

POLL_SEC = 900.0
# The error is the one the run ended with, from its last event.
RUN_SQL = ("SELECT r.terminal, e.payload->'detail'->>'error' AS error FROM durable_admission_runs r "
           "LEFT JOIN durable_resource_events e ON e.entry_id = r.run_id || ':terminal:' || r.terminal WHERE r.run_id = %s")


def due_window_end(now: datetime, *, start_hour_utc: int, first: date) -> date | None:
    """The Monday whose window should have been measured by ``now``, or None before the first one."""
    monday = last_window_end(now, settle_hours=start_hour_utc)
    return monday if monday >= first else None


def ask_request(window_end: date) -> dict[str, Any]:
    """The order as cortex-orch reads it (CortexClientRequest): one named verb, no memory, no chat stance."""
    run_id = run_id_for(window_end)
    return {
        "mode": "brain", "route_intent": "none", "verb": INTEGRATION_MEASURE_SKILL,
        "options": {"skip_brain_reply_context": True}, "recall": {"enabled": False, "required": False},
        "context": {"messages": [], "raw_user_text": "", "user_message": "", "session_id": "integration-measure",
                    "user_id": "orion-durable-runs", "trace_id": run_id,
                    "metadata": {"skill_args": {"window_end": window_end.isoformat()}}},
    }


class IntegrationMeasureClock:
    def __init__(self, *, settings: Any, pool: Any, ask: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.settings, self.pool, self.ask, self.now = settings, pool, ask, now
        self.last: dict[str, Any] | None = None
        self.told: str | None = None  # the lost week already in the log, so it is said once and not every poll

    async def tick_once(self) -> dict[str, Any]:
        from app.integration_measure_store import has_measure

        now = self.now()
        first = self.settings.integration_measure_first_window_end
        end = due_window_end(now, start_hour_utc=self.settings.integration_measure_start_hour_utc, first=first)
        said: dict[str, Any] = {"at": now.isoformat(), "window_end": end.isoformat() if end else None, "first_window_end": first.isoformat()}
        if end is None:
            self.last = {**said, "did": "waiting_for_the_first_window"}
            return self.last
        run_id = run_id_for(end)
        async with self.pool.connection() as conn:
            run = await (await conn.execute(RUN_SQL, (run_id,))).fetchone()
        if await has_measure(self.pool, run_id):
            self.last = {**said, "run_id": run_id, "did": "measured"}
        elif run is not None and run["terminal"] is None:
            self.last = {**said, "run_id": run_id, "did": "asked_before", "run": "running"}
        elif run is not None:
            # The run is over and left no row: its id is spent, so it is not asked for again, by this clock or by hand.
            self.last = {**said, "run_id": run_id, "did": "week_has_no_row", "run": run["terminal"], "error": run["error"]}
            if self.told != run_id:
                self.told = run_id
                logger.error("integration_measure_week_has_no_row run=%s terminal=%s error=%s", run_id, run["terminal"], run["error"])
        else:
            answer = await self.ask(ask_request(end))
            self.last = {**said, "run_id": run_id, "did": "asked" if answer.get("ok") else "refused",
                         "answer": str(answer.get("status")), "error": answer.get("error")}
            log = logger.info if answer.get("ok") else logger.warning
            log("integration_measure_asked run=%s ok=%s status=%s error=%s", run_id, answer.get("ok"), answer.get("status"), answer.get("error"))
        return self.last

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.tick_once()
            except Exception as exc:  # noqa: BLE001 -- the database or cortex away: logged, and asked again next poll
                self.last = {"at": self.now().isoformat(), "did": "tick_failed", "error": f"{type(exc).__name__}: {exc}"[:300]}
                logger.exception("integration_measure_tick_failed")
            try:
                await asyncio.wait_for(stop.wait(), timeout=POLL_SEC)
            except asyncio.TimeoutError:
                pass

    def health(self) -> dict[str, Any] | None:
        return self.last
