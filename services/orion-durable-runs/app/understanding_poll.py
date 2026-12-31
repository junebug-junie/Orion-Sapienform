"""When Orion's standing picture is brought up to date: the one loop that starts ``mind.understanding`` runs (Step 1a, shadow).

Every POLL_SEC, one decision:

1. A run is on its way, and its picture is not stored yet: nothing. (One that is only guessing holds nothing up.) It read the world when it started, before it waited for a GPU; what arrived since starts the next.
2. A message of Juniper's was stored since the last run read the world, and over WINDOW_SETTLE ago: a run for the newest one. Ten in a row are one run.
3. A guess of Orion's went wrong by more than the line Feeling sets, and its claim still waits for an answer: a run for that miss.
4. The world was last read over AWAY_AFTER ago, and a thought won Orion's attention since: one run for this part of the day.
   A message whose tries are used up counts as read here, or it would block every away run until the next message.
5. Prime is off, or a cap is reached: no run, and one ``understanding_miss`` row per trigger says so.

"The last run read the world" is ``created_at`` of the newest version or miss (orion/understanding/record.py). A failed run
stores neither, and a ``model_error`` miss read nothing, so that trigger is still new: it is tried again after RETRY_AFTER, MAX_ATTEMPTS times in all, then left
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

from app.expecting_store import feeling_line, read_waiting
from app.understanding_store import FIRST_WINDOW, WINDOW_SETTLE, _all, read_picture, record_skip
from orion.expecting.misses import big
from orion.schemas.durable_run import DurableRunRequestV1
from orion.schemas.presence import PRIME_PRESENCE_KEY, parse_presence, presence_now
from orion.schemas.resource_admission import ResourceRequirementV1
from orion.schemas.understanding import (
    UNDERSTANDING_RUN_PREFIX, UNDERSTANDING_WORKFLOW, UnderstandingMissOutcome, UnderstandingMissV1, UnderstandingRunBriefV1,
    UnderstandingTriggerKind,
)
from orion.understanding.record import miss_id_for, skip_id_for, version_id_for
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
RESULT_WAIT = timedelta(minutes=30)  # then a miss starts its run also without its event in the timeline
SKIPS: tuple[UnderstandingMissOutcome, ...] = ("capped", "skipped_presence_off")
READ_NOTHING: tuple[UnderstandingMissOutcome, ...] = (*SKIPS, "model_error")
USED_UP = ("already_ran", "gave_up")

RUNS_LIKE = UNDERSTANDING_RUN_PREFIX + "%"
IN_FLIGHT_SQL = "SELECT run_id FROM durable_admission_runs WHERE run_id LIKE %(like)s AND terminal IS NULL"
STORED_SQL = """
SELECT version_id AS id FROM understanding_version WHERE version_id = ANY(%(versions)s)
UNION ALL SELECT miss_id FROM understanding_miss WHERE miss_id = ANY(%(misses)s)
"""
STARTED_SQL = """
SELECT count(*) AS day, count(*) FILTER (WHERE created_at > %(hour)s) AS hour
FROM durable_admission_runs WHERE run_id LIKE %(like)s AND created_at > %(day)s
"""
RESULTS_IN_TIMELINE_SQL = "SELECT event_id FROM temporal_self_event WHERE event_id = ANY(%(ids)s) AND ingested_at <= %(by)s"
ATTEMPTS_SQL = "SELECT run_id, terminal, updated_at FROM durable_admission_runs WHERE run_id = ANY(%(ids)s)"
MODEL_ERRORS_SQL = "SELECT miss_id FROM understanding_miss WHERE miss_id = ANY(%(ids)s) AND outcome = 'model_error'"
READ_UP_TO_SQL = """
SELECT (SELECT max(created_at) FROM understanding_version) AS version_at,
       (SELECT max(created_at) FROM understanding_miss WHERE outcome <> ALL(%(read_nothing)s)) AS miss_at
"""
OLDEST_WINNER_SQL = "SELECT min(won_at) AS at FROM attention_win_offer WHERE won_at > %(since)s"
NEWEST_WINNER_SQL = """
SELECT won_at FROM attention_win_offer WHERE won_at > %(since)s ORDER BY won_at DESC LIMIT 1
"""


@dataclass(frozen=True)
class Trigger:
    kind: UnderstandingTriggerKind
    ref: str
    at: datetime
    wake_line: Optional[float] = None  # expectation_miss: the line it passed


@dataclass
class Tick:
    at: str
    decision: str  # submitted | nothing_new | in_flight | already_ran | retry_later | gave_up | duplicate | one of SKIPS
    trigger_ref: Optional[str] = None
    run_id: Optional[str] = None


async def in_flight(conn: Any) -> Optional[str]:
    """A run whose picture is still to come."""
    flying = [r["run_id"] for r in await _all(conn, IN_FLIGHT_SQL, {"like": RUNS_LIKE})]
    if not flying:
        return None
    stored = {r["id"] for r in await _all(conn, STORED_SQL, {"versions": [version_id_for(i) for i in flying], "misses": [miss_id_for(i) for i in flying]})}
    return next((i for i in flying if not {version_id_for(i), miss_id_for(i)} & stored), None)


async def miss_triggers(conn: Any, *, line: float, now: datetime) -> list[Trigger]:
    """The guesses that went wrong by more than the line, and that a claim of the picture still has to answer for.

    The chronicle writes a result into the timeline about five minutes after it settled. A run started before that could not cite it, and a
    new claim that answers the miss would be refused as not linked to the old one. So the run waits for it, up to RESULT_WAIT."""
    _, claims = await read_picture(conn)
    misses, _ = await read_waiting(conn, claims, line=line, now=now)
    found = [(m.expectation_id, datetime.fromisoformat(m.settled_at)) for m in big(misses, line)]
    if not found:
        return []
    there = {r["event_id"] for r in await _all(conn, RESULTS_IN_TIMELINE_SQL, {
        "ids": [f"expectation_result:{name}" for name, _ in found], "by": now - WINDOW_SETTLE})}
    return [Trigger("expectation_miss", f"expectation:{name}", at, line) for name, at in found
            if f"expectation_result:{name}" in there or now - at >= RESULT_WAIT]


async def away_trigger(conn: Any, *, since: datetime, now: datetime) -> Optional[Trigger]:
    if now - since < AWAY_AFTER or not await _all(conn, NEWEST_WINNER_SQL, {"since": since}):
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
                                    trigger_at=trigger.at, timeout_sec=CALL_TIMEOUT_SEC, wake_line=trigger.wake_line)
    return DurableRunRequestV1(
        run_id=run_id, workflow=UNDERSTANDING_WORKFLOW,
        # Deterministic: a second submit of the same run id is the same request.
        correlation_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"orion:mind.understanding:{run_id}")),
        requested_at=now, brief=brief,
        admission=ResourceRequirementV1(resource=f"llm.route.{brief.llm_route}", preferred_lane=brief.llm_route,
                                        priority="background", deadline_at=now + DEADLINE))


async def plan(conn: Any, trigger: Trigger, *, now: datetime) -> tuple[Optional[str], str]:
    ids = run_ids(trigger.ref)
    # A run whose model failed ends as completed with a model_error miss. For its trigger that is a failed try.
    errors = {r["miss_id"] for r in await _all(conn, MODEL_ERRORS_SQL, {"ids": [miss_id_for(i) for i in ids]})}
    tried = [{**r, "terminal": "failed" if miss_id_for(r["run_id"]) in errors else r["terminal"]}
             for r in await _all(conn, ATTEMPTS_SQL, {"ids": ids})]
    return next_run(ids, tried, now=now)


async def choose(conn: Any, *, now: datetime, misses: Sequence[Trigger] = ()) -> tuple[Optional[Trigger], Optional[str], str]:
    """(what a run would be for now, the run to start, why not)."""
    [row] = await _all(conn, READ_UP_TO_SQL, {"read_nothing": list(READ_NOTHING)})
    since = max((t for t in (row["version_at"], row["miss_at"]) if t), default=now - FIRST_WINDOW)
    none: tuple[Optional[Trigger], Optional[str], str] = (None, None, "nothing_new")
    if turns := await _all(conn, JUNIPER_TURNS_SQL, {"since": since, "until": now - WINDOW_SETTLE, "n": 1}):
        turn = Trigger("chat_turn", str(turns[0]["event_id"]), turns[0]["ingested_at"])
        run_id, why_not = await plan(conn, turn, now=now)
        if why_not not in USED_UP:
            return turn, run_id, why_not
        none, since = (turn, None, why_not), turn.at
    for miss in misses:
        run_id, why_not = await plan(conn, miss, now=now)
        if why_not not in USED_UP:  # its one run did not settle it: the next message or away run asks once more
            return miss, run_id, why_not
    if away := await away_trigger(conn, since=since, now=now):
        return (away, *await plan(conn, away, now=now))
    return none


class UnderstandingPoller:
    def __init__(self, pool: Any, redis_getter: Callable[[], Any], submit: Callable[[DurableRunRequestV1], Awaitable[Any]], *,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc), expecting: bool = True) -> None:
        self.pool, self.redis_getter, self.submit, self.now, self.expecting = pool, redis_getter, submit, now, expecting
        self.wake_line: Optional[float] = None  # the last one used
        self.misses_error: Optional[str] = None
        self.last: Optional[Tick] = None
        self.last_error: Optional[str] = None

    async def tick(self) -> Tick:
        now = self.now()

        def end(decision: str, trigger: Optional[Trigger] = None, run_id: Optional[str] = None) -> Tick:
            self.last, self.last_error = Tick(now.isoformat(), decision, trigger.ref if trigger else None, run_id), None
            return self.last

        async with self.pool.connection() as conn:
            if flying := await in_flight(conn):
                return end("in_flight", run_id=flying)
        misses = await self._misses(now)
        async with self.pool.connection() as conn:
            trigger, run_id, why_not = await choose(conn, now=now, misses=misses)
            [started] = await _all(conn, STARTED_SQL, {"like": RUNS_LIKE, "hour": now - timedelta(hours=1), "day": now - timedelta(days=1)})
        if trigger is None or run_id is None:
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

    async def _misses(self, now: datetime) -> list[Trigger]:
        """On a connection of its own. Misses that cannot be read start no run, and never stop the runs a message starts."""
        if not self.expecting:
            return []
        try:
            self.wake_line = await feeling_line(lambda key: self.redis_getter().get(key))
            async with self.pool.connection() as conn:
                found = await miss_triggers(conn, line=self.wake_line, now=now)
        except Exception as exc:  # noqa: BLE001
            self.misses_error = f"{type(exc).__name__}: {exc}"[:300]
            logger.warning("understanding_misses_unread err=%s", self.misses_error)
            return []
        self.misses_error = None
        return found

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
        return {"last_tick": vars(self.last) if self.last else None, "last_error": self.last_error,
                "wake_line": self.wake_line, "misses_error": self.misses_error}
