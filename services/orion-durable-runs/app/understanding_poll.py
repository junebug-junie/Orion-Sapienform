"""When Orion's standing picture is brought up to date: the one loop that starts ``mind.understanding`` runs (Step 1a, shadow).

Every POLL_SEC, one decision:

1. A run is on its way: nothing. It reads the world when it starts, so it covers what arrives while it waits.
2. A message of Juniper's was stored since the last run read the world: a run for the newest one. Ten in a row are one run.
3. The world was last read over AWAY_AFTER ago, and a thought won Orion's attention since: one run for this part of the day.
4. Prime is off, or a cap is reached: no run, and one ``understanding_miss`` row per trigger says so.

"The last run read the world" is ``created_at`` of the newest version or miss (orion/understanding/record.py). A failed run
stores neither, so its trigger is still new: it is tried again after RETRY_AFTER, MAX_ATTEMPTS times in all, then left
until a newer trigger comes. Run ids come from the trigger, so nothing runs twice.

BLIND. ``attention_win_offer`` is closed to Orion: it says which winners a test held back. Orion reads this service's logs, its
health, its runs and the understanding tables, so none may name a winner. Only "was there one" is read, and an away trigger
is named after its part of the day (``away:<start>``)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from app.understanding_store import FIRST_WINDOW, _all, record_skip
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.presence import PRIME_PRESENCE_KEY, parse_presence, presence_now
from orion.schemas.resource_admission import ResourceRequirementV1
from orion.schemas.understanding import (
    UNDERSTANDING_RUN_PREFIX, UNDERSTANDING_WORKFLOW, UnderstandingMissOutcome, UnderstandingMissV1, UnderstandingRunBriefV1,
    UnderstandingTriggerKind,
)
from orion.understanding.record import skip_id_for
from orion.understanding.sql import JUNIPER_TURNS_SQL

logger = logging.getLogger("orion-durable-runs.understanding.poll")

POLL_SEC = 60.0
AWAY_AFTER = timedelta(hours=6)
MAX_PER_DAY = 40  # Juniper, 2026-12-17
MAX_PER_HOUR = 6
MAX_ATTEMPTS = 3
RETRY_AFTER = timedelta(minutes=20)
DEADLINE = timedelta(hours=6)
CALL_TIMEOUT_SEC = 300.0
SKIPS: tuple[UnderstandingMissOutcome, ...] = ("capped", "skipped_presence_off")

RUNS_LIKE = UNDERSTANDING_RUN_PREFIX + "%"
IN_FLIGHT_SQL = "SELECT run_id FROM durable_admission_runs WHERE run_id LIKE %(like)s AND terminal IS NULL LIMIT 1"
STARTED_SQL = """
SELECT count(*) AS day, count(*) FILTER (WHERE created_at > %(hour)s) AS hour
FROM durable_admission_runs WHERE run_id LIKE %(like)s AND created_at > %(day)s
"""
ATTEMPTS_SQL = "SELECT run_id, terminal, updated_at FROM durable_admission_runs WHERE run_id = ANY(%(ids)s)"
READ_UP_TO_SQL = """
SELECT (SELECT max(created_at) FROM understanding_version) AS version_at,
       (SELECT max(created_at) FROM understanding_miss WHERE outcome <> ALL(%(skips)s)) AS miss_at
"""
NEWEST_WINNER_SQL = """
SELECT won_at FROM attention_win_offer WHERE won_at > %(since)s ORDER BY won_at DESC LIMIT 1
"""


@dataclass(frozen=True)
class Trigger:
    kind: UnderstandingTriggerKind
    ref: str
    at: datetime


@dataclass
class Tick:
    at: str
    decision: str  # submitted | nothing_new | in_flight | already_ran | retry_later | gave_up | duplicate | one of SKIPS
    trigger_ref: Optional[str] = None
    run_id: Optional[str] = None


async def newest_trigger(conn: Any, *, now: datetime) -> Optional[Trigger]:
    """What a run would be for now, or None."""
    [row] = await _all(conn, READ_UP_TO_SQL, {"skips": list(SKIPS)})
    read_up_to = max((t for t in (row["version_at"], row["miss_at"]) if t), default=now - FIRST_WINDOW)
    if turns := await _all(conn, JUNIPER_TURNS_SQL, {"since": read_up_to, "n": 1}):
        return Trigger("chat_turn", str(turns[0]["event_id"]), turns[0]["ingested_at"])
    if now - read_up_to < AWAY_AFTER:
        return None
    if not await _all(conn, NEWEST_WINNER_SQL, {"since": read_up_to}):
        return None
    # At least AWAY_AFTER passes between two of these, so each has a part of the day of its own.
    start = datetime.fromtimestamp(now.timestamp() // AWAY_AFTER.total_seconds() * AWAY_AFTER.total_seconds(), timezone.utc)
    return Trigger("away_winner", f"away:{start:%Y-%m-%dT%H:%MZ}", start)


def run_ids(trigger_ref: str) -> list[str]:
    base = UNDERSTANDING_RUN_PREFIX + hashlib.sha256(trigger_ref.encode()).hexdigest()[:20]
    return [base, *(f"{base}-a{k}" for k in range(2, MAX_ATTEMPTS + 1))]


def next_run(ids: Sequence[str], tried: Sequence[Mapping[str, Any]], *, now: datetime) -> tuple[Optional[str], str]:
    """(the run to start, "") or (None, why not). ``tried``: this trigger's runs so far; none of them is in flight."""
    if any(r["terminal"] != "failed" for r in tried):
        return None, "already_ran"  # completed, or cancelled by a person
    if len(tried) >= len(ids):
        return None, "gave_up"
    if tried and now - max(r["updated_at"] for r in tried) < RETRY_AFTER:
        return None, "retry_later"
    return ids[len(tried)], ""


def run_request(run_id: str, trigger: Trigger, *, now: datetime) -> DurableRunRequestV1:
    brief = UnderstandingRunBriefV1(understanding="mind.understanding", trigger_kind=trigger.kind, trigger_ref=trigger.ref,
                                    trigger_at=trigger.at, timeout_sec=CALL_TIMEOUT_SEC)
    return DurableRunRequestV1(
        run_id=run_id, workflow=UNDERSTANDING_WORKFLOW,
        # Deterministic: a second submit of the same run id is the same request.
        correlation_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"orion:mind.understanding:{run_id}")),
        requested_at=now, brief=brief,
        admission=ResourceRequirementV1(resource=f"llm.route.{brief.llm_route}", preferred_lane=brief.llm_route,
                                        priority="background", deadline_at=now + DEADLINE))


class UnderstandingPoller:
    def __init__(self, pool: Any, redis_getter: Callable[[], Any], submit: Callable[[DurableRunRequestV1], Awaitable[Any]], *,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.pool, self.redis_getter, self.submit, self.now = pool, redis_getter, submit, now
        self.last: Optional[Tick] = None
        self.last_error: Optional[str] = None

    async def tick(self) -> Tick:
        now = self.now()

        def end(decision: str, trigger: Optional[Trigger] = None, run_id: Optional[str] = None) -> Tick:
            self.last, self.last_error = Tick(now.isoformat(), decision, trigger.ref if trigger else None, run_id), None
            return self.last

        async with self.pool.connection() as conn:
            if flying := await _all(conn, IN_FLIGHT_SQL, {"like": RUNS_LIKE}):
                return end("in_flight", run_id=flying[0]["run_id"])
            trigger = await newest_trigger(conn, now=now)
            if trigger is None:
                return end("nothing_new")
            ids = run_ids(trigger.ref)
            run_id, why_not = next_run(ids, await _all(conn, ATTEMPTS_SQL, {"ids": ids}), now=now)
            [started] = await _all(conn, STARTED_SQL, {"like": RUNS_LIKE, "hour": now - timedelta(hours=1), "day": now - timedelta(days=1)})
        if run_id is None:
            return end(why_not, trigger)
        # No answer from Redis raises: whether Prime is on is then not known, and the next tick asks again.
        raw = await asyncio.wait_for(self.redis_getter().get(PRIME_PRESENCE_KEY), timeout=2.0)
        presence, _, why = presence_now(parse_presence(raw), now)
        if presence == "off":
            await self._skip("skipped_presence_off", trigger, f"Prime is off: {why}", now)
            return end("skipped_presence_off", trigger)
        if started["day"] >= MAX_PER_DAY or started["hour"] >= MAX_PER_HOUR:
            await self._skip("capped", trigger, f"{started['hour']} runs in the last hour, {started['day']} in 24 h", now)
            return end("capped", trigger)
        try:
            await self.submit(run_request(run_id, trigger, now=now))
        except ValueError:  # the store knows this id already
            return end("duplicate", trigger, run_id)
        tick = end("submitted", trigger, run_id)
        logger.info("understanding_run_submitted %s", json.dumps(vars(tick)))
        return tick

    async def _skip(self, outcome: UnderstandingMissOutcome, trigger: Trigger, detail: str, now: datetime) -> None:
        miss = UnderstandingMissV1(miss_id=skip_id_for(outcome, trigger.ref), created_at=now, trigger_kind=trigger.kind,
                                   trigger_ref=trigger.ref, outcome=outcome, detail=detail)
        if await record_skip(self.pool, miss):
            logger.info("understanding_run_skipped outcome=%s trigger=%s %s", outcome, trigger.ref, detail)

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.tick()
            except Exception as exc:  # noqa: BLE001 -- e.g. the database is away: say so, look again
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                logger.exception("understanding_poll_failed")
            try:
                await asyncio.wait_for(stop.wait(), timeout=POLL_SEC)
            except asyncio.TimeoutError:
                pass

    def health(self) -> dict[str, Any]:
        return {"last_tick": vars(self.last) if self.last else None, "last_error": self.last_error}
