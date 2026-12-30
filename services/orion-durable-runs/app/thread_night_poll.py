"""The clock of the night telling: one memory.thread_night run a Denver night, for the day before.

Every POLL_SEC, between CHAT_THREADS_NIGHT_START_HOUR_LOCAL and CHAT_THREADS_NIGHT_END_HOUR_LOCAL (01:00-05:00):

1. The oldest day of the last week that has no finished night comes first. An older day was missed, and is read now.
2. A day waits until the keeper is through with it: a night that ran first would keep the same words under other threads. Every day
   also waits until this night's day dream has had its turn: both want the same seat, and the dream has fewer hours.
3. One run at a time, and two a night for one day.

After the end of the hours, each day with no row gets one that says ``not_run``, and why. So a night that did not happen shows in the
table, and not only in a log. ``GET /health`` shows the last decision and the days still owed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional

from app import thread_night_store as store
from orion.memory.dream_day import ZONE, night_window
from orion.memory.threads.keeper import prompt_version
from orion.memory.threads.night import LOOK_PROMPT
from orion.schemas.chat_thread import DroppedV1, ThreadNightV1
from orion.schemas.chat_thread_night import THREAD_NIGHT_RUN_PREFIX, THREAD_NIGHT_WORKFLOW, ThreadNightBriefV1, base_run_id
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.resource_admission import ResourceRequirementV1

logger = logging.getLogger("orion-durable-runs.thread_night_poll")

POLL_SEC = 600.0
DAYS_BACK = 7
RUNS_A_NIGHT = 2
RETRY_AFTER = timedelta(minutes=20)
ROOM_TO_START = timedelta(minutes=10)
FORCED_DEADLINE = timedelta(hours=3)
RUNS_SQL = "SELECT run_id, terminal, created_at, updated_at FROM durable_admission_runs WHERE run_id LIKE %s"
DREAM_SQL = """SELECT EXISTS (SELECT 1 FROM dream_day WHERE day = %s) AS dreamt,
                      EXISTS (SELECT 1 FROM durable_admission_runs WHERE run_id LIKE %s AND terminal IS NULL) AS dreaming"""


def run_request(run_id: str, brief: ThreadNightBriefV1, *, now: datetime, deadline: datetime) -> DurableRunRequestV1:
    return DurableRunRequestV1(
        run_id=run_id, workflow=THREAD_NIGHT_WORKFLOW, correlation_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"orion:{THREAD_NIGHT_WORKFLOW}:{run_id}")), requested_at=now, brief=brief,
        admission=ResourceRequirementV1(resource=f"llm.route.{brief.llm_route}", preferred_lane=brief.llm_route, priority="background", deadline_at=deadline))


@dataclass
class TickResult:
    at: str
    decision: str = ""       # submitted | waiting | in_flight | complete | outside_hours | not_begun | spent | wrote_not_run | unreadable | ...
    day: Optional[str] = None
    why: Optional[str] = None
    run_id: Optional[str] = None
    owed_days: list[str] = field(default_factory=list)       # days of the last week with no finished night
    dry_run: bool = False
    request: Optional[DurableRunRequestV1] = field(default=None, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "request"}


class ThreadNightTicker:
    def __init__(self, *, settings: Any, pool: Any, submit: Callable[[DurableRunRequestV1], Awaitable[Any]], now: Callable[[], datetime] | None = None):
        self.settings, self.pool, self.submit = settings, pool, submit
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.last: Optional[TickResult] = None
        self.waited_for: dict[date, str] = {}       # why the day has not started, for its not_run row
        self._lock = asyncio.Lock()

    def hours(self, night: date) -> tuple[datetime, datetime]:
        return night_window(night, int(self.settings.chat_threads_night_start_hour_local), int(self.settings.chat_threads_night_end_hour_local))

    async def tick_once(self, *, dry_run: bool = False) -> TickResult:
        async with self._lock:
            now = self.now()
            result = TickResult(at=now.isoformat(), dry_run=dry_run)
            try:
                await self._tick(now, result)
            except Exception as exc:  # noqa: BLE001 -- a table is missing, or the database is away. It shows in /health, and the next tick tries again
                result.decision, result.why = "unreadable", f"{type(exc).__name__}: {exc}"[:300]
                logger.warning("thread_night_tick_failed %s", result.why)
            if not dry_run:
                self.last = result
            return result

    async def _tick(self, now: datetime, result: TickResult) -> None:
        night = now.astimezone(ZONE).date()
        start, end = self.hours(night)
        began = await store.began(self.pool)
        if began is None:
            result.decision, result.why = "not_begun", "the keeper has read no turn yet"
            return
        newest, first = night - timedelta(days=1), max(store.local_day(began), night - timedelta(days=DAYS_BACK))
        rows = await store.nights(self.pool, store.local_day(began))
        owed = [d for n in range((newest - first).days + 1) if rows.get(d := first + timedelta(days=n)) not in store.NIGHT_DONE]
        result.owed_days = [d.isoformat() for d in owed]
        if now >= end:
            days = (newest - store.local_day(began)).days + 1
            await self._say_not_run([d for n in range(days) if (d := newest - timedelta(days=n)) not in rows], now, result)
            return
        if now < start:
            result.decision = "outside_hours"
            return
        if not owed:
            result.decision = "complete"
            return
        runs = await self._runs(THREAD_NIGHT_RUN_PREFIX)
        if any(r["terminal"] is None for r in runs):
            result.decision = "in_flight"
            return
        for day in owed:
            result.day, result.why = day.isoformat(), None
            mine = [r for r in runs if r["run_id"].startswith(base_run_id(day))]
            tonight = [r for r in mine if r["created_at"] >= start]
            if len(tonight) >= RUNS_A_NIGHT:
                result.decision, result.why = "spent", self._keep(day, f"{RUNS_A_NIGHT} runs ended without a finished night")
                continue
            if tonight and now - max(r["updated_at"] for r in tonight) < RETRY_AFTER:
                result.decision, result.why = "waiting", self._keep(day, "the last run failed a short time ago")
                continue
            why = await self._not_ready(day, now, began, dream=newest)
            if why:
                result.decision, result.why = "waiting", self._keep(day, why)
                continue
            if end - now < ROOM_TO_START:
                result.decision, result.why = "waiting", self._keep(day, "too little of the night was left")
                continue
            await self._submit(day, mine, now, result, start_by=end, deadline=end + timedelta(seconds=self.work_sec) + RETRY_AFTER)
            return

    @property
    def work_sec(self) -> float:
        return float(self.settings.chat_threads_night_work_sec)

    def _keep(self, day: date, why: str) -> str:
        self.waited_for[day] = why
        return why

    async def _runs(self, prefix: str) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            return [dict(r) for r in await (await conn.execute(RUNS_SQL, (prefix + "%",))).fetchall()]

    async def _not_ready(self, day: date, now: datetime, began: datetime, *, dream: date) -> Optional[str]:
        behind = await store.not_kept_yet(self.pool, day, began, now)
        if behind:
            return f"the keeper had not read {behind} of the day's turns"
        if not getattr(self.settings, "dream_day_enabled", True):
            return None
        async with self.pool.connection() as conn:
            row = dict(await (await conn.execute(DREAM_SQL, (dream, f"dream-day-{dream.isoformat()}%"))).fetchone())
        _, dream_end = night_window(now.astimezone(ZONE).date(), int(self.settings.dream_day_start_hour_local), int(self.settings.dream_day_end_hour_local))
        return None if row["dreamt"] or (now >= dream_end and not row["dreaming"]) else "the day dream had not had its turn"

    async def _submit(self, day: date, mine: list[dict[str, Any]], now: datetime, result: TickResult, *, start_by: Optional[datetime], deadline: datetime) -> None:
        taken, base, k = {r["run_id"] for r in mine}, base_run_id(day), 1
        while (run_id := base if k == 1 else f"{base}-a{k}") in taken:
            k += 1
        brief = ThreadNightBriefV1(thread_night=THREAD_NIGHT_WORKFLOW, day=day, start_by=start_by, llm_route=str(self.settings.chat_threads_night_route), work_sec=self.work_sec)
        result.request, result.run_id, result.day = run_request(run_id, brief, now=now, deadline=deadline), run_id, day.isoformat()
        if result.dry_run:
            result.decision = "would_submit"
            return
        try:
            await self.submit(result.request)
        except ValueError:       # the same run id: another tick was first
            result.decision = "duplicate"
            return
        result.decision = "submitted"
        logger.info("thread_night_submitted %s", json.dumps(result.as_dict()))

    async def _say_not_run(self, days: list[date], now: datetime, result: TickResult) -> None:
        """One row for each day that has none, also one from before the last week: a service that was down for long still shows it."""
        result.decision = "outside_hours"
        runs = await self._runs(THREAD_NIGHT_RUN_PREFIX) if days else []
        for day in days:
            mine = [r for r in runs if r["run_id"].startswith(base_run_id(day))]
            if any(r["terminal"] is None for r in mine):
                result.decision, result.day = "in_flight", day.isoformat()
                continue
            ended = f"its last run ended as {max(mine, key=lambda r: r['updated_at'])['terminal']}, with no row" if mine else None
            why = ended or self.waited_for.get(day) or "no run was started in its hours"
            if result.decision == "outside_hours":
                result.decision, result.day, result.why = "wrote_not_run", day.isoformat(), why
            if result.dry_run:
                continue
            logger.error("thread_night_not_run day=%s why=%s", day, why)
            await store.save(self.pool, night=ThreadNightV1(day=day, outcome="not_run", refused=[DroppedV1(reason=why)], prompt_version=prompt_version(LOOK_PROMPT), latency_ms=0,
                                                            finished_at=now))

    async def submit_for(self, day: date, *, dry_run: bool = False) -> TickResult:
        """By hand, at any hour, for a day of the last week that has no finished night."""
        async with self._lock:
            now = self.now()
            result = TickResult(at=now.isoformat(), day=day.isoformat(), dry_run=dry_run)
            today = now.astimezone(ZONE).date()
            if not today - timedelta(days=DAYS_BACK) <= day < today:
                result.decision, result.why = "day_out_of_range", f"a day of the last {DAYS_BACK} that is over"
                return result
            if (done := (await store.nights(self.pool, day)).get(day)) in store.NIGHT_DONE:
                result.decision, result.why = "complete", done
                return result
            runs = await self._runs(THREAD_NIGHT_RUN_PREFIX)
            if any(r["terminal"] is None for r in runs):
                result.decision = "in_flight"
                return result
            began = await store.began(self.pool)
            if began is None or (behind := await store.not_kept_yet(self.pool, day, began, now)):
                result.decision, result.why = ("not_begun", None) if began is None else ("waiting", f"the keeper had not read {behind} of the day's turns")
                return result
            await self._submit(day, [r for r in runs if r["run_id"].startswith(base_run_id(day))], now, result, start_by=None, deadline=now + FORCED_DEADLINE)
            return result

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await self.tick_once()
            try:
                await asyncio.wait_for(stop.wait(), timeout=POLL_SEC)
            except asyncio.TimeoutError:
                pass

    def health(self) -> Optional[dict[str, Any]]:
        if not self.settings.chat_threads_night_enabled:
            return {"decision": "clock_off", "why": "CHAT_THREADS_NIGHT_ENABLED is false: no night starts by itself, and one can be started by hand"}
        return self.last.as_dict() if self.last else None


def start(*, settings: Any, pool: Any, submit: Callable[[DurableRunRequestV1], Awaitable[Any]], stop: asyncio.Event
          ) -> tuple[ThreadNightTicker, Optional[asyncio.Task]]:
    """The ticker, and its clock when the flag is on. With the flag off a night can still be started by hand."""
    ticker = ThreadNightTicker(settings=settings, pool=pool, submit=submit)
    return ticker, asyncio.create_task(ticker.run_forever(stop)) if settings.chat_threads_night_enabled else None
