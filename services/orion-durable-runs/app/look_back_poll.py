"""The daily look-back: the tick that starts one ``look_back.daily`` run a day.

Design: docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md. Every LOOK_BACK_POLL_SEC, inside the Denver
window [LOOK_BACK_HOUR_LOCAL, LOOK_BACK_END_HOUR_LOCAL) (09:00-20:00: after the reminiscence, and outside the shared 7
self-inquiry runs a day):

1. No run of today yet: draw the day (orion/look_back/draw.py), write its sheets, cover the acts' old marks, submit.
2. Today's run failed, 30 minutes ago or more, and time is left: one more run, on the same sheets. It takes no turn for
   what is already answered.
3. Anything else: nothing.

Outside the window, with no run going, a day whose run did not finish still gets its one row in Orion's chronology
(app/look_back_event.py), for today and yesterday.

The run's admission deadline is the end of the window. An act left unanswered then is not asked again."""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Awaitable, Callable

from app import look_back_marks as marks
from app.look_back_event import store_day
from app.look_back_store import LookBackStore
from app.reminiscence_poll import ZONE, window
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.look_back_run import LOOK_BACK_RUN_PREFIX, LOOK_BACK_WORKFLOW, LookBackRunBriefV1, look_back_run_id
from orion.schemas.resource_admission import ResourceRequirementV1

logger = logging.getLogger("orion-durable-runs.look_back_poll")

MAX_RUNS_PER_DAY = 2
RETRY_AFTER_SEC = 1800.0
LANE = "agent"
READ_TIMEOUT_MS = 30_000

RUNS_SQL = "SELECT run_id, terminal, created_at, updated_at FROM durable_admission_runs WHERE run_id LIKE %s"
IN_FLIGHT_SQL = "SELECT count(*) AS n FROM durable_admission_runs WHERE run_id LIKE %s AND terminal IS NULL"


def next_run_id(day: date, runs: list[dict[str, Any]], *, now: datetime, deadline: datetime, min_left_sec: float) -> str | None:
    """The run to submit for ``day``, or None."""
    base = look_back_run_id(day)
    if (deadline - now).total_seconds() < min_left_sec:
        return None
    if not runs:
        return base
    if any(r.get("terminal") in (None, "completed") for r in runs) or len(runs) >= MAX_RUNS_PER_DAY:
        return None
    if now - max(r["updated_at"] for r in runs) < timedelta(seconds=RETRY_AFTER_SEC):
        return None
    return f"{base}-a{len(runs) + 1}"


def run_request(run_id: str, brief: LookBackRunBriefV1, *, now: datetime, deadline: datetime) -> DurableRunRequestV1:
    return DurableRunRequestV1(
        run_id=run_id, workflow=LOOK_BACK_WORKFLOW,
        correlation_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"orion:look_back:{run_id}")),
        requested_at=now, brief=brief,
        admission=ResourceRequirementV1(resource=f"llm.route.{LANE}", preferred_lane=LANE, priority="background", deadline_at=deadline))


def reader(pool: Any) -> Callable[[str, Any], Awaitable[list[dict[str, Any]]]]:
    """One read-only statement at a time, each bounded: a slow read ends the draw, never the service."""
    async def fetch(sql: str, params: Any) -> list[dict[str, Any]]:
        async with pool.connection() as conn, conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await conn.execute("SET LOCAL timezone = 'UTC'")      # chat_history_log times have no zone and are UTC
            await conn.execute(f"SET LOCAL statement_timeout = {READ_TIMEOUT_MS}")
            return [dict(r) for r in await (await conn.execute(sql, params)).fetchall()]
    return fetch


@dataclass
class TickResult:
    at: str
    day: str
    decision: str = ""   # submitted | would_submit | outside_window | nothing_due | waiting_in_flight | stopped | nothing_to_ask | unreadable | duplicate
    run_id: str | None = None
    items: int = 0
    families: dict[str, int] = field(default_factory=dict)
    eligible: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)
    marks_covered: bool | None = None
    chronicled: list[str] = field(default_factory=list)      # days this tick put in the chronology
    deadline_at: str | None = None
    unread_answers: int | None = None      # lines of the answers file this code cannot read, in no count. None: the file could not be looked at
    dry_run: bool = False
    error: str | None = None
    request: DurableRunRequestV1 | None = field(default=None, repr=False)
    drawn: Any = field(default=None, repr=False)

    def as_dict(self) -> dict[str, Any]:
        """For /health and the log: counts and ids, never which act was chosen by whom, and never a word of a sheet."""
        return {k: v for k, v in self.__dict__.items() if k not in ("request", "drawn")}


class LookBackTicker:
    def __init__(self, *, settings: Any, pool: Any, submit: Callable[[DurableRunRequestV1], Awaitable[Any]] | None, store: Any,
                 now: Callable[[], datetime] | None = None, fetch: Any = None):
        self.settings, self.pool, self.submit, self.store = settings, pool, submit, store
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.fetch = fetch or reader(pool)
        self.last: TickResult | None = None
        self._lock = asyncio.Lock()

    async def _runs(self, day: date) -> tuple[list[dict[str, Any]], int]:
        async with self.pool.connection() as conn:
            rows = await (await conn.execute(RUNS_SQL, (look_back_run_id(day) + "%",))).fetchall()
            row = await (await conn.execute(IN_FLIGHT_SQL, (LOOK_BACK_RUN_PREFIX + "%",))).fetchone()
        return [dict(r) for r in rows], int(row["n"]) if row else 0

    async def tick_once(self, *, dry_run: bool = False, ignore_window: bool = False) -> TickResult:
        """One decision. A dry run reads, writes no file, covers nothing and submits nothing."""
        async with self._lock:
            dry_run = dry_run or ignore_window
            result = await self._tick(dry_run=dry_run, ignore_window=ignore_window)
            if not dry_run:
                self.last = result
            return result

    async def _tick(self, *, dry_run: bool, ignore_window: bool) -> TickResult:
        now = self.now()
        day = now.astimezone(ZONE).date()
        lo, hi = window(day, int(self.settings.look_back_hour_local), int(self.settings.look_back_end_hour_local))
        out = TickResult(at=now.isoformat(), day=day.isoformat(), deadline_at=hi.isoformat(), dry_run=dry_run)
        try:      # on every tick: a line that is skipped is in no count, and an act of today could be asked about twice
            out.unread_answers = await asyncio.to_thread(self.store.unread)
        except (OSError, ValueError) as exc:
            logger.warning("look_back_answers_not_looked_at %s", type(exc).__name__)
        if out.unread_answers:
            logger.warning("look_back_answers_unread lines=%d: written by newer code? See scripts/strip_refused_saves.py", out.unread_answers)
        inside = lo <= now < hi
        if not inside and not ignore_window:
            out.decision = "outside_window"
            if not dry_run and not (await self._runs(day))[1]:
                for past in (day - timedelta(days=1), *((day,) if now >= hi else ())):
                    if await store_day(self.pool, self.store, past, str(ZONE)):
                        out.chronicled.append(past.isoformat())
            return out
        timeout = float(self.settings.look_back_turn_timeout_sec)
        runs, in_flight = await self._runs(day)
        run_id = next_run_id(day, runs, now=now if inside else lo, deadline=hi, min_left_sec=2 * timeout)
        if run_id is None or in_flight:
            out.decision = "nothing_due" if run_id is None else "waiting_in_flight"
            return out
        try:
            if await asyncio.to_thread(self.store.stopped):      # before a day is drawn, so no act of it is ever covered
                out.decision = "stopped"
                if not dry_run and not await marks.uncover_all(self.pool):
                    out.error = "marks_not_uncovered"
                return out
            drawn, _new = await self.store.day(self.fetch, day=day, now=now, cover_until=hi, save=not dry_run)
        except Exception as exc:  # noqa: BLE001 -- unread is said, never taken for "nothing to ask"
            out.decision, out.error = "unreadable", f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("look_back_tick_unreadable %s", out.error)
            return out
        out.drawn, out.items, out.eligible, out.skipped = drawn, len(drawn.items), drawn.eligible, drawn.skipped
        for i in drawn.items:
            out.families[i.family] = out.families.get(i.family, 0) + 1
        if not drawn.items:
            out.decision = "nothing_to_ask"
            return out
        brief = LookBackRunBriefV1(look_back="look_back.daily", day=day, items=len(drawn.items), llm_route=LANE, timeout_sec=timeout)
        out.run_id, out.request = run_id, run_request(run_id, brief, now=now, deadline=hi)
        if dry_run:
            out.decision = "would_submit"
            return out
        settled = self.store.answered(day).keys() | self.store.refused(day)
        still_open = [i.act_id for i in drawn.items if i.n not in settled]
        out.marks_covered = await marks.cover(self.pool, still_open, hi)
        try:
            await self.submit(out.request)
        except ValueError as exc:   # duplicate run id (a concurrent tick)
            out.decision = "duplicate"
            logger.info("look_back_tick_duplicate run=%s err=%s", run_id, exc)
            return out
        out.decision = "submitted"
        logger.info("look_back_tick_submitted %s", json.dumps(out.as_dict()))
        return out

    async def run_forever(self, stop: asyncio.Event) -> None:
        interval = max(60.0, float(self.settings.look_back_poll_sec))
        while not stop.is_set():
            try:
                await self.tick_once()
            except Exception:  # noqa: BLE001 -- e.g. the database away: the window allows many tries
                logger.exception("look_back_tick_failed")
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass

    def health(self) -> dict[str, Any] | None:
        return self.last.as_dict() if self.last else None


async def ticker_or_uncover(settings: Any, pool: Any, submit: Any) -> LookBackTicker | None:
    """At the start of the service. With LOOK_BACK_ENABLED=false nobody is asked, so no mark stays covered until its time is up."""
    if settings.look_back_enabled:
        return LookBackTicker(settings=settings, pool=pool, submit=submit, store=LookBackStore(settings.look_back_ledger_dir))
    await marks.uncover_all(pool)
    return None
