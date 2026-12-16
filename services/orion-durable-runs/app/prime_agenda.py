"""Prime's work agenda, copied from Redis to rows (issue #5158, Stage D).

orion-mind decides every value and saves the agenda in Redis (PRIME_AGENDA_KEY). It has no database login that writes, so this
service copies each item whose ``rev`` grew to ``prime_agenda_item``. A message on orion:prime:agenda only says "look now"; a look every
minute finds what a lost message missed. A row is written over only by a higher rev. ``stored_at`` is when the item was first stored
and never moves: the chronicle reads by it."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional

from psycopg import DataError, IntegrityError
from psycopg.types.json import Jsonb

from orion.schemas.agenda import PRIME_AGENDA_KEY, AgendaItemV1, PrimeAgendaV1

logger = logging.getLogger("orion-durable-runs.prime_agenda")

LOOK_SEC = 60.0
# linked_refs are for the thread rules only, and are emptied with no new rev.
COLUMNS = tuple(f for f in AgendaItemV1.model_fields if f != "linked_refs")
UPSERT_SQL = f"""
INSERT INTO prime_agenda_item ({", ".join(COLUMNS)})
VALUES ({", ".join(f"%({c})s" for c in COLUMNS)})
ON CONFLICT (item_id) DO UPDATE SET {", ".join(f"{c} = excluded.{c}" for c in COLUMNS if c != "item_id")}
WHERE prime_agenda_item.rev < excluded.rev
"""
# Counted from the rows, so a restart forgets nothing. missed: items never stored (n counts from 1 in every epoch, and the saved agenda
# says how many it opened). end_unknown: rows still open whose item Redis no longer holds, so how they ended was never stored.
COUNTS_SQL = """
SELECT (SELECT coalesce(sum(top - held), 0) FROM (
          SELECT max(n) AS top, sum(held) AS held FROM (
            SELECT epoch, n, 1 AS held FROM prime_agenda_item
            UNION ALL SELECT %(epoch)s, %(opened)s, 0) x
          GROUP BY epoch) e)::bigint AS missed,
       (SELECT count(*) FROM prime_agenda_item WHERE state = 'open' AND item_id <> ALL(%(held)s::text[])) AS end_unknown
"""


def _row(item: AgendaItemV1) -> dict[str, Any]:
    row = item.model_dump(include=set(COLUMNS))
    row["refs"] = Jsonb(row["refs"])
    row["direction"] = Jsonb(item.direction.model_dump(mode="json")) if item.direction is not None else None
    return row


class AgendaRecorder:
    def __init__(self, pool: Any, redis_getter: Callable[[], Any], *, look_sec: float = LOOK_SEC) -> None:
        self.pool, self.redis_getter, self.look_sec = pool, redis_getter, look_sec
        self._nudge = asyncio.Event()
        self._stored_rev: dict[str, int] = {}  # what this process already stored of the items Redis holds
        self.stored_total = 0
        self.missed_total: Optional[int] = None         # None: not counted yet
        self.end_unknown_total: Optional[int] = None
        self.agenda_held: Optional[bool] = None         # does Redis hold an agenda? None: not read yet
        self.items_refused: dict[str, str] = {}         # item id -> why the table does not take it, at the last look
        self.last_error: Optional[str] = None

    def nudge(self) -> None:
        self._nudge.set()

    async def look(self) -> int:
        """Store every item that changed since it was last stored. Returns how many rows were written."""
        try:
            redis = self.redis_getter()
            if redis is None:
                raise RuntimeError("no redis")
            raw = await asyncio.wait_for(redis.get(PRIME_AGENDA_KEY), timeout=2.0)
            agenda = PrimeAgendaV1.model_validate_json(raw) if raw else None
            self.agenda_held = agenda is not None
            wrote = 0
            if agenda is not None:
                todo = [i for i in agenda.items if i.rev > self._stored_rev.get(i.item_id, 0)]
                refused: dict[str, str] = {}
                async with self.pool.connection() as conn, conn.transaction():
                    for item in todo:
                        try:
                            async with conn.transaction():   # one item the table refuses must not hold back the others
                                wrote += (await conn.execute(UPSERT_SQL, _row(item))).rowcount
                        except (DataError, IntegrityError) as exc:
                            refused[item.item_id] = f"{type(exc).__name__}: {str(exc)[:200]}"
                    counts = await (await conn.execute(COUNTS_SQL, {"epoch": agenda.epoch, "opened": agenda.items_opened,
                                                                    "held": [i.item_id for i in agenda.items]})).fetchone()
                if counts["missed"] > (self.missed_total or 0):
                    logger.warning("prime_agenda_items_missed total=%d", counts["missed"])
                self.missed_total, self.end_unknown_total = int(counts["missed"]), int(counts["end_unknown"])
                self._stored_rev = {i.item_id: i.rev for i in agenda.items if i.item_id not in refused}
                for item_id, why in refused.items():
                    if item_id not in self.items_refused:
                        logger.error("prime_agenda_item_refused item_id=%s err=%s", item_id, why)
                self.items_refused = refused                 # tried again at each look
        except Exception as exc:  # noqa: BLE001 -- said in health and once in the log; Redis still holds the items
            why = f"{type(exc).__name__}: {str(exc)[:200]}"
            if why != self.last_error:
                logger.warning("prime_agenda_not_stored err=%s", why)
            self.last_error = why
            return 0
        self.last_error = None
        self.stored_total += wrote
        return wrote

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
        return {"look_sec": self.look_sec, "agenda_held": self.agenda_held, "stored_total": self.stored_total,
                "missed_total": self.missed_total, "end_unknown_total": self.end_unknown_total, "items_refused": self.items_refused,
                "last_error": self.last_error}
