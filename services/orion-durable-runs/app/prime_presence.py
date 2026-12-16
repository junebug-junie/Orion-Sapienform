"""Prime's presence history, the message that a surprise was stored, and how long surprises wait (issue #5156).

orion-mind owns presence and saves it in Redis (PRIME_PRESENCE_KEY) with its recent changes. It has no database login that
writes, so this service stores each change as a row. A message on orion:prime:presence only says "look now"; a look every minute
finds what a lost message missed. Inserts are ON CONFLICT DO NOTHING."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional

from orion.core.bus.bus_schemas import BaseEnvelope
from orion.prime.hunger import SURPRISE_BAR_FLOOR
from orion.schemas.presence import (PRIME_PRESENCE_KEY, TEMPORAL_SURPRISE_CHANNEL, TEMPORAL_SURPRISE_KIND, TemporalSurpriseV1,
                                    parse_presence, presence_now)
from orion.temporal_self.now import stored_payload_surprise

logger = logging.getLogger("orion-durable-runs.prime_presence")

LOOK_SEC = 60.0
RECORD_TIMEOUT_SEC = 1.0  # Prime gives its hunger read 4 s
SENT_KEPT = 2000
PRUNE_EVERY = timedelta(hours=24)
MAX_IDS = 20  # TemporalSurpriseV1.event_ids

INSERT_EVENT_SQL = """
INSERT INTO prime_presence_event (event_id, seq, at, presence, activation, reason, cause_ref, body, switched_by, switched_why)
VALUES (%(event_id)s, %(seq)s, %(at)s, %(presence)s, %(activation)s, %(reason)s, %(cause_ref)s, %(body)s, %(switched_by)s,
        %(switched_why)s)
ON CONFLICT DO NOTHING
"""
LAST_STORED_SQL = "SELECT seq FROM prime_presence_event ORDER BY stored_at DESC, seq DESC LIMIT 1"
INSERT_READ_SQL = """
INSERT INTO prime_surprise_read (event_id, saved_at, read_at, due_at)
SELECT e.event_id, e.ingested_at, %(read_at)s, greatest(%(due_at)s, %(read_at)s)
FROM temporal_self_event e WHERE e.event_id = ANY(%(ids)s)
ON CONFLICT DO NOTHING
"""


class PresenceRecorder:
    def __init__(self, pool: Any, redis_getter: Callable[[], Any], *, retention_days: int = 180, look_sec: float = LOOK_SEC,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.pool, self.redis_getter, self.retention_days, self.look_sec, self.now = (
            pool, redis_getter, retention_days, look_sec, now)
        self._nudge = asyncio.Event()
        self._stored_seq: dict[str, None] = {}  # ids this process already stored, oldest first
        self._pruned_at: Optional[datetime] = None
        self.stored_total = 0
        self.missed_total = 0  # changes Prime no longer held when this service looked again: never stored
        self.last_error: Optional[str] = None

    def nudge(self) -> None:
        self._nudge.set()

    async def look(self) -> int:
        """Store every change Redis holds that is not stored yet. Returns how many rows were new."""
        redis, now, new = self.redis_getter(), self.now(), 0
        try:
            if redis is None:
                raise RuntimeError("no redis")
            raw = await asyncio.wait_for(redis.get(PRIME_PRESENCE_KEY), timeout=2.0)
            state = parse_presence(raw)
            if raw and state is None:
                raise ValueError("the saved presence is a shape this version does not know")
            todo = [e for e in (state.recent if state else []) if e.event_id not in self._stored_seq]
            if todo or self._pruned_at is None or now - self._pruned_at >= PRUNE_EVERY:
                async with self.pool.connection() as conn:
                    if todo:
                        last = await (await conn.execute(LAST_STORED_SQL)).fetchone()
                        missed = todo[0].seq - 1 - (last["seq"] if last else 0)
                        if missed > 0:
                            self.missed_total += missed
                            logger.warning("prime_presence_changes_missed count=%d before_seq=%d", missed, todo[0].seq)
                    for e in todo:
                        new += (await conn.execute(INSERT_EVENT_SQL, e.model_dump(exclude={"schema_version"}))).rowcount
                    if self._pruned_at is None or now - self._pruned_at >= PRUNE_EVERY:
                        if self.retention_days > 0:
                            cut = {"cut": now - timedelta(days=self.retention_days)}
                            await conn.execute("DELETE FROM prime_presence_event WHERE at < %(cut)s", cut)
                            await conn.execute("DELETE FROM prime_surprise_read WHERE read_at < %(cut)s", cut)
                        self._pruned_at = now
                self._stored_seq = dict.fromkeys(e.event_id for e in state.recent) if state else {}
        except Exception as exc:  # noqa: BLE001 -- said in health and once in the log; Redis still holds the changes
            why = f"{type(exc).__name__}: {str(exc)[:200]}"
            if why != self.last_error:
                logger.warning("prime_presence_not_stored err=%s", why)
            self.last_error = why
            return 0
        self.last_error = None
        self.stored_total += new
        return new

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            self._nudge.clear()
            await self.look()
            waits = [asyncio.ensure_future(stop.wait()), asyncio.ensure_future(self._nudge.wait())]
            try:
                await asyncio.wait(waits, timeout=self.look_sec, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for w in waits:
                    w.cancel()

    def health(self) -> dict[str, Any]:
        return {"look_sec": self.look_sec, "stored_total": self.stored_total, "missed_total": self.missed_total,
                "last_error": self.last_error}


class SurpriseNudge:
    """After a chronicle commit that stored a surprise hunger counts, tell Prime. The rows are already committed. One worker:
    a catch-up commits many windows in a row, and that must not start a hunger read for each. An id is sent once."""

    def __init__(self, hunger_ids: Callable[[], Any], bus_getter: Callable[[], Any], source: Callable[[], Any]) -> None:
        self.hunger_ids, self.bus_getter, self.source = hunger_ids, bus_getter, source
        self.sent = 0
        self.last_error: Optional[str] = None
        self._pending: dict[str, datetime] = {}
        self._sent_ids: dict[str, None] = {}
        self._task: Optional[asyncio.Task] = None

    def committed(self, events: Iterable[Any], now: datetime) -> None:
        """Called by the chronicle after its commit. Never waits and never raises into it."""
        for e in events:
            if e.event_id not in self._sent_ids and (stored_payload_surprise(e.payload) or 0.0) >= SURPRISE_BAR_FLOOR:
                self._pending[e.event_id] = now
        if self._pending and (self._task is None or self._task.done()):
            self._task = asyncio.create_task(self._work(), name="prime-surprise-nudge")

    async def _work(self) -> None:
        while self._pending:
            batch, self._pending = self._pending, {}
            await self.tell(list(batch), max(batch.values()))

    async def tell(self, ids: list[str], now: datetime) -> bool:
        """Only what hunger itself would give Prime (another organ's, not cited, an outcome surprise)."""
        try:
            counted = set(await self.hunger_ids())
            ids = [i for i in ids if i in counted][:MAX_IDS]
            bus = self.bus_getter()
            if not ids or bus is None:
                return False
            await bus.publish(TEMPORAL_SURPRISE_CHANNEL, BaseEnvelope(
                kind=TEMPORAL_SURPRISE_KIND, source=self.source(),
                payload=TemporalSurpriseV1(event_ids=ids, committed_at=now).model_dump(mode="json")))
        except Exception as exc:  # noqa: BLE001 -- Prime reads hunger at its usual time anyway
            self.last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            logger.warning("prime_surprise_not_sent err=%s", self.last_error)
            return False
        self.sent += 1
        self.last_error = None
        self._sent_ids.update(dict.fromkeys(ids))
        while len(self._sent_ids) > SENT_KEPT:
            self._sent_ids.pop(next(iter(self._sent_ids)))
        logger.info("prime_surprise_sent ids=%s", ",".join(ids))
        return True


async def record_reads(pool: Any, ids: list[str], *, read_at: datetime, due_at: Optional[datetime]) -> None:
    """Prime's hunger read was given these surprises. The first time for each is stored. Never fails the read, and holds it
    for at most a second. No ``due_at`` (an older orion-mind): not stored, it can say nothing about the message."""
    if not ids or due_at is None:
        return

    async def store() -> None:
        async with pool.connection() as conn:
            await conn.execute(INSERT_READ_SQL, {"ids": ids, "read_at": read_at, "due_at": due_at})
    try:
        await asyncio.wait_for(store(), timeout=RECORD_TIMEOUT_SEC)
    except Exception as exc:  # noqa: BLE001
        logger.warning("prime_surprise_read_not_stored err=%s: %s", type(exc).__name__, str(exc)[:200])


__all__ = ["PresenceRecorder", "SurpriseNudge", "presence_now", "record_reads"]
