"""Reads each finished chat reply once: which of the memories it was offered did it use? (living memory, build 1)

Design: docs/superpowers/specs/2026-12-24-living-memory-design.md. Every LOOK_SEC it takes the oldest unread replies of the
last LOOKBACK, asks a local model through cortex (``memory_use_reading_v1``), and publishes one ``MemoryUseReadingV1`` each.
orion-sql-writer checks it against the stored rows and keeps it. Nothing here changes a reply, a memory or an order.

It never asks while a turn runs, and waits until a reply is SETTLE old. What can go wrong with one reply, and what follows:

* no seat, a hot body, a timeout, any other failed call: not the reply's fault. Asked again later, waiting longer each time.
* the model answered, and not in the asked shape: MAX_ASKS times, then stored as ``unreadable``, so "could not read" is counted
  and never looks like "used nothing". A repaired reader (a new PROMPT_VERSION) reads every reply of the lookback again.
* the reading was sent and is not in the table an hour later (sql-writer was down, or refused it): the same reading is sent
  again, without a new model call.
* MAX_TRIES of any kind: given up until the next restart, counted in the health as ``given_up``.

At most MAX_PER_DAY model calls in 24 hours, whatever they ended in.

``LIVING_MEMORY_READINGS_ENABLED=false`` stops it. The stored rows stay."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional

from psycopg.rows import dict_row

from app.exploration_pick import gateway_reply
from app.understanding_grade import TURN_ACTIVE_SQL, TURN_QUIET
from orion.core.bus.async_service import RpcPublishedToNobody
from orion.living_memory.reading import PROMPT_VERSION, ReadingReplyError, Sheet, Uses, build_prompt, make_sheet, read_answer
from orion.living_memory.sql import TEXTS_SQL, TURNS_SQL, flat
from orion.schemas.durable_run import CHAT_ORION_TURN_WORKFLOW
from orion.schemas.living_memory import MemoryUseReadingV1

logger = logging.getLogger("orion-durable-runs.living_memory")

VERB = "memory_use_reading_v1"
ROUTE = "memory_distill"
LOOK_SEC = 300.0
SETTLE = timedelta(minutes=10)
PER_LOOK = 4
MAX_PER_DAY = 60
MAX_ASKS = 3
MAX_TRIES = 12
RETRY_FIRST = timedelta(minutes=10)
RETRY_MOST = timedelta(hours=6)
STORED_WITHIN = timedelta(hours=1)
SEAT_WAIT_SEC = 60.0
RPC_TIMEOUT_SEC = 300.0

READ_SQL = "SELECT output_ref FROM memory_use_reading WHERE output_at > %(since)s AND prompt_version = %(version)s"
TODAY_SQL = "SELECT count(*) AS n FROM memory_use_reading WHERE read_at > %(since)s"


class NotNow(RuntimeError):
    """The call failed before a model answered. The reply is not the reason, so it never makes it ``unreadable``."""


@dataclass
class Try:
    """What this process knows about one reply that has no stored reading yet."""

    tries: int = 0
    bad_answers: int = 0
    not_before: datetime = datetime.min.replace(tzinfo=timezone.utc)
    reading: Optional[MemoryUseReadingV1] = None  # made, sent, and maybe not stored

    def failed(self, now: datetime) -> None:
        self.tries += 1
        self.not_before = now + min(RETRY_MOST, RETRY_FIRST * 2 ** (self.tries - 1))


def output_ref(turn: Mapping[str, Any]) -> str:
    return f"chat_history_log:{turn['chat_id']}"


def reading_of(turn: Mapping[str, Any], sheet: Sheet, uses: Optional[Uses], *, model_id: str, now: datetime) -> MemoryUseReadingV1:
    """``uses`` None: the model never gave a usable answer."""
    ref = output_ref(turn)
    return MemoryUseReadingV1(
        reading_id="memuse_" + hashlib.sha256(f"{PROMPT_VERSION}|{ref}".encode()).hexdigest()[:24],
        correlation_id=turn["correlation_id"], output_ref=ref, list_refs=[f"recall_telemetry:{i}" for i in turn["list_ids"]][:16],
        output_at=turn["replied_at"].replace(tzinfo=turn["replied_at"].tzinfo or timezone.utc), read_at=now,
        status="read" if uses is not None else "unreadable", offered=sheet.offered, without_text=list(sheet.without_text),
        marks=[{"memory_ref": r, "quote": q} for r, q in (uses.used if uses else [])],
        decoys=sheet.decoys, decoys_claimed=uses.decoys_claimed if uses else [],
        quote_not_in_reply=uses.quote_not_in_reply if uses else 0, unknown_label=uses.unknown_label if uses else 0,
        list_degraded=bool(turn["degraded"]), model_id=model_id, prompt_version=PROMPT_VERSION)


class LivingMemoryReader:
    def __init__(self, *, pool: Any, ask: Callable[..., Awaitable[dict[str, Any]]],
                 publish: Callable[[MemoryUseReadingV1], Awaitable[Any]], lookback_days: float,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.pool, self.ask, self.publish, self.now = pool, ask, publish, now
        self.lookback = timedelta(days=lookback_days)
        self._open: dict[str, Try] = {}
        self._asked_at: deque[datetime] = deque()
        self.read_total = 0
        self.last_look: Optional[str] = None
        self.last_error: Optional[str] = None

    async def _rows(self, sql: str, args: Mapping[str, Any]) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(sql, args)
                return list(await cur.fetchall())

    async def look(self) -> int:
        """How many readings were sent."""
        now = self.now()
        since = now - self.lookback
        self.last_look = now.isoformat()
        stored = {r["output_ref"] for r in await self._rows(READ_SQL, {"since": since, "version": PROMPT_VERSION})}
        for ref in stored & set(self._open):
            del self._open[ref]
        done = 0
        for ref, t in self._open.items():  # sent before, and still not in the table
            if t.reading is not None and t.not_before <= now and t.tries < MAX_TRIES:
                done += await self._send(ref, t)
        while self._asked_at and now - self._asked_at[0] > timedelta(days=1):
            self._asked_at.popleft()
        [today] = await self._rows(TODAY_SQL, {"since": now - timedelta(days=1)})  # a restart forgets the asks, not the rows
        room = min(PER_LOOK, MAX_PER_DAY - max(int(today["n"]), len(self._asked_at)))
        if room <= 0:
            return done
        waiting = {ref for ref, t in self._open.items() if t.reading is not None or t.not_before > now or t.tries >= MAX_TRIES}
        turns = await self._rows(TURNS_SQL, {"since": since, "until": now - SETTLE, "skip": sorted(stored | waiting), "limit": room})
        if not turns:
            return done
        refs = sorted({r for t in turns for r in flat(t["injected"]) + flat(t["candidates"])})
        texts = {r["ref"]: r["text"] for r in await self._rows(TEXTS_SQL, {"refs": refs})}
        for turn in turns:
            if await self._turn_active():
                self.last_error = "not now: a turn is running"
                break
            t = self._open.setdefault(output_ref(turn), Try())
            try:
                t.reading = await self._read(turn, texts, t)
            except NotNow as exc:
                self.last_error = f"not now: {exc}"[:300]
                t.failed(self.now())
                break
            except Exception as exc:  # noqa: BLE001 -- one reply that cannot be read must not stop the others
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                logger.warning("memory_use_reading_failed ref=%s error=%s", output_ref(turn), self.last_error)
                t.failed(self.now())
                continue
            done += await self._send(output_ref(turn), t)
        return done

    async def _send(self, ref: str, t: Try) -> int:
        """Publish. It counts as a try, and stays open until the row is seen: only then is it done."""
        sent = bool(await self.publish(t.reading))
        t.failed(self.now())
        if sent:
            t.not_before = max(t.not_before, self.now() + STORED_WITHIN)
            self.read_total += 1
        else:
            self.last_error = f"the reading of {ref} was not published"
        if t.tries >= MAX_TRIES:
            logger.error("memory_use_reading_given_up ref=%s", ref)
        return int(sent)

    async def _turn_active(self) -> bool:
        now = self.now()
        return bool(await self._rows(TURN_ACTIVE_SQL, {"workflow": CHAT_ORION_TURN_WORKFLOW, "since": now - timedelta(hours=2),
                                                       "quiet": now - TURN_QUIET}))

    async def _read(self, turn: Mapping[str, Any], texts: Mapping[str, str], t: Try) -> MemoryUseReadingV1:
        sheet = make_sheet(turn["correlation_id"], flat(turn["injected"]), flat(turn["candidates"]), texts, seen=flat(turn["seen"]))
        uses: Optional[Uses] = Uses()
        model_id = ""
        if sheet.items:  # none: every offered memory is gone, so there is nothing to ask
            self._asked_at.append(self.now())
            raw, model_id = await self._answer(build_prompt(
                sheet, message=turn["prompt"], reply=turn["response"], earlier=[tuple(e) for e in turn["earlier"] or []]))
            try:
                uses = read_answer(raw, sheet, turn["response"])
            except ReadingReplyError:
                t.bad_answers += 1
                if t.bad_answers < MAX_ASKS:
                    raise
                uses = None
        logger.info("memory_use_reading ref=%s offered=%d used=%d decoys=%d decoys_claimed=%d readable=%s", output_ref(turn),
                    len(sheet.offered), len(uses.used) if uses else 0, len(sheet.decoys), len(uses.decoys_claimed) if uses else 0,
                    uses is not None)
        return reading_of(turn, sheet, uses, model_id=model_id, now=self.now())

    async def _answer(self, prompt: str) -> tuple[str, str]:
        try:
            payload = await self.ask(VERB, {"memory_use_prompt": prompt}, ROUTE, seat_wait_sec=SEAT_WAIT_SEC,
                                     timeout_sec=RPC_TIMEOUT_SEC, options={})
        except (RpcPublishedToNobody, TimeoutError, asyncio.TimeoutError) as exc:
            raise NotNow(type(exc).__name__) from exc
        if not payload.get("ok") or not str(payload.get("final_text") or "").strip():
            raw, _ = gateway_reply(payload)
            raise NotNow(str((raw or {}).get("error") or payload.get("error") or payload.get("status") or "an empty answer"))
        return str(payload.get("final_text") or ""), str((payload.get("metadata") or {}).get("model") or "")

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.look()
            except Exception as exc:  # noqa: BLE001 -- e.g. the table is not there yet: say so, look again
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                logger.warning("living_memory_look_failed error=%s", self.last_error)
            try:
                await asyncio.wait_for(stop.wait(), timeout=LOOK_SEC)
            except asyncio.TimeoutError:
                pass

    def health(self) -> dict[str, Any]:
        return {"last_look": self.last_look, "sent_total": self.read_total, "last_error": self.last_error,
                "waiting": sum(t.tries < MAX_TRIES for t in self._open.values()),
                "given_up": sorted(r for r, t in self._open.items() if t.tries >= MAX_TRIES)[:20]}


def publisher(bus_publish: Callable[..., Awaitable[bool]]) -> Callable[[MemoryUseReadingV1], Awaitable[bool]]:
    """``bus_publish(channel, kind, model, corr)`` -> stored under the turn's own correlation id when that is a uuid."""
    from orion.schemas.living_memory import MEMORY_USE_CHANNEL, MEMORY_USE_KIND

    async def publish(reading: MemoryUseReadingV1) -> bool:
        try:
            corr = uuid.UUID(reading.correlation_id)
        except ValueError:
            corr = uuid.uuid5(uuid.NAMESPACE_URL, f"orion:memory_use:{reading.output_ref}")
        return bool(await bus_publish(MEMORY_USE_CHANNEL, MEMORY_USE_KIND, reading, corr))

    return publish
