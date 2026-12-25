"""Reads each finished chat reply once: which of the memories it was offered did it use? (living memory, build 1)

Design: docs/superpowers/specs/2026-12-24-living-memory-design.md. Every LOOK_SEC it takes the oldest unread replies of the
last LOOKBACK, asks a local model through cortex (``memory_use_reading_v1``), and publishes one ``MemoryUseReadingV1`` each.
orion-sql-writer checks it against the stored rows and keeps it. Nothing here changes a reply, a memory or an order.

It never asks while a turn runs, and waits until a reply is SETTLE old. No seat, or a body too hot, ends the look:
the reply stays unread and is asked about later. An answer that is not the asked shape is tried MAX_ASKS times, then stored
as ``unreadable``, so "could not read" is counted and never looks like "used nothing".

``LIVING_MEMORY_READINGS_ENABLED=false`` stops it. The stored rows stay."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional

from psycopg.rows import dict_row

from app.exploration_pick import gateway_reply
from app.understanding_grade import TURN_ACTIVE_SQL, TURN_QUIET
from orion.core.bus.async_service import RpcPublishedToNobody
from orion.gpu_pool.shed_backoff import gateway_shed_refusal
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
SEAT_WAIT_SEC = 60.0
RPC_TIMEOUT_SEC = 300.0

READ_SQL = "SELECT output_ref FROM memory_use_reading WHERE output_at > %(since)s"
TODAY_SQL = "SELECT count(*) AS n FROM memory_use_reading WHERE read_at > %(since)s"
NOT_NOW = ("gpu_pool_unavailable", "no_pool_grant", "resource_lease_rejected")


class NotNow(RuntimeError):
    """No seat, no worker or no room for heat. The reply is not the reason, so the try does not count."""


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
        self._asked: Counter[str] = Counter()
        self._sent: dict[str, datetime] = {}  # published, and maybe not stored yet
        self.read_total = 0
        self.last_look: Optional[str] = None
        self.last_error: Optional[str] = None

    async def _rows(self, sql: str, args: Mapping[str, Any]) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            async with conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(sql, args)
                return list(await cur.fetchall())

    async def look(self) -> int:
        """How many replies got their reading."""
        now, since = self.now(), self.now() - self.lookback
        self._sent = {k: t for k, t in self._sent.items() if now - t < timedelta(hours=1)}
        [today] = await self._rows(TODAY_SQL, {"since": now - timedelta(days=1)})
        room = min(PER_LOOK, MAX_PER_DAY - int(today["n"]))
        self.last_look = now.isoformat()
        if room <= 0:
            return 0
        have = {r["output_ref"] for r in await self._rows(READ_SQL, {"since": since})} | set(self._sent)
        turns = [t for t in await self._rows(TURNS_SQL, {"since": since, "until": now - SETTLE}) if output_ref(t) not in have][:room]
        if not turns:
            return 0
        refs = sorted({r for t in turns for r in flat(t["injected"]) + flat(t["candidates"])})
        texts = {r["ref"]: r["text"] for r in await self._rows(TEXTS_SQL, {"refs": refs})}
        done = 0
        for turn in turns:
            if await self._turn_active():
                self.last_error = "not now: a turn is running"
                break
            try:
                done += await self._read(turn, texts)
            except NotNow as exc:
                self.last_error = f"not now: {exc}"[:300]
                break
            except Exception as exc:  # noqa: BLE001 -- one reply that cannot be read must not stop the others
                self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                logger.warning("memory_use_reading_failed ref=%s", output_ref(turn), exc_info=True)
        return done

    async def _turn_active(self) -> bool:
        now = self.now()
        return bool(await self._rows(TURN_ACTIVE_SQL, {"workflow": CHAT_ORION_TURN_WORKFLOW, "since": now - timedelta(hours=2),
                                                       "quiet": now - TURN_QUIET}))

    async def _read(self, turn: Mapping[str, Any], texts: Mapping[str, str]) -> int:
        ref = output_ref(turn)
        sheet = make_sheet(turn["correlation_id"], flat(turn["injected"]), flat(turn["candidates"]), texts)
        uses: Optional[Uses] = Uses()
        model_id = ""
        if sheet.items:  # none: every offered memory is gone, so there is nothing to ask
            self._asked[ref] += 1
            try:
                raw, model_id = await self._answer(build_prompt(
                    sheet, message=turn["prompt"], reply=turn["response"], earlier=[tuple(e) for e in turn["earlier"] or []]))
                uses = read_answer(raw, sheet, turn["response"])
            except NotNow:
                self._asked[ref] -= 1
                raise
            except ReadingReplyError as exc:
                self.last_error = f"unreadable answer: {exc}"[:300]
                if self._asked[ref] < MAX_ASKS:
                    return 0
                uses = None
        if not await self.publish(reading_of(turn, sheet, uses, model_id=model_id, now=self.now())):
            raise RuntimeError("the reading was not published")
        self._sent[ref] = self.now()
        self._asked.pop(ref, None)
        self.read_total += 1
        logger.info("memory_use_reading ref=%s offered=%d used=%d decoys=%d decoys_claimed=%d readable=%s", ref, len(sheet.offered),
                    len(uses.used) if uses else 0, len(sheet.decoys), len(uses.decoys_claimed) if uses else 0, uses is not None)
        return 1

    async def _answer(self, prompt: str) -> tuple[str, str]:
        try:
            payload = await self.ask(VERB, {"memory_use_prompt": prompt}, ROUTE, seat_wait_sec=SEAT_WAIT_SEC,
                                     timeout_sec=RPC_TIMEOUT_SEC, options={})
        except (RpcPublishedToNobody, TimeoutError, asyncio.TimeoutError) as exc:
            raise NotNow(type(exc).__name__) from exc
        raw, _ = gateway_reply(payload)
        error = str((raw or {}).get("error") or payload.get("error") or "")
        if gateway_shed_refusal({"raw": raw}):
            raise NotNow("shed for heat")
        if any(word in error for word in NOT_NOW):
            raise NotNow(error)
        if not payload.get("ok"):
            raise ReadingReplyError(f"the call failed: {error or payload.get('status')}")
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
        return {"last_look": self.last_look, "read_total": self.read_total, "last_error": self.last_error}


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
