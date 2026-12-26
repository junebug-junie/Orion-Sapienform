"""Daily work-in-play page: Hub gathers, groups, and upserts one Denver day into orion_dev_arc_roundup."""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

from orion.dev_arcs.gather import gather
from orion.dev_arcs.group import build_payload
from orion.dev_arcs.store import NEWEST_SQL, PRUNE_SQL, UPSERT_SQL, is_missing_table

logger = logging.getLogger(__name__)

TICK_SEC = 60
KEEP_DAYS = 90
RETRY_SEC = 3600         # an incomplete page is gathered again after this
FAILED_RETRY_SEC = 600   # a write that failed is tried again after this; one gather is hundreds of GitHub calls


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _as_obj(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _unread(sources: Any) -> set[str]:
    sources = _as_obj(sources) or {}
    return {name for name, src in sources.items() if str((src or {}).get("status") or "") == "UNREAD"}


def _files_unread(payload: Any) -> int:
    return len((_as_obj(payload) or {}).get("files_unread") or [])


def _is_worse(*, sources: Any, payload: Any, stored: dict[str, Any]) -> bool:
    """True when a retry lost something the stored page has: a source it could read, or more PR file lists."""
    new, old = _unread(sources), _unread(stored.get("sources"))
    if new - old:
        return True
    return "github" not in new | old and _files_unread(payload) > _files_unread(stored.get("payload"))


def _written_at(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def should_retry(*, now: datetime, row: Optional[dict[str, Any]], tz_name: str) -> bool:
    """Retry an incomplete today page after an hour, not on every 60-second tick."""
    if not row or not (_unread(row.get("sources")) or _files_unread(row.get("payload"))):
        return False
    today = now.astimezone(ZoneInfo(tz_name)).date().isoformat()
    if _day_str(row.get("day_id")) != today:
        return False
    written = _written_at(row.get("written_at"))
    if written is None:
        return True
    return (now - written).total_seconds() >= RETRY_SEC


def _day_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return str(value.isoformat())[:10]
    text = str(value).strip()
    return text[:10] if text else None


def should_write(*, now: datetime, newest_day: Optional[str], hour: int, tz_name: str) -> bool:
    """True when today is missing and (Denver hour >= hour, or there is no row at all)."""
    local = now.astimezone(ZoneInfo(tz_name))
    today = local.date().isoformat()
    newest = _day_str(newest_day)
    if newest == today:
        return False
    return local.hour >= hour or newest is None


class ArcsRoundupLoop:
    def __init__(
        self,
        *,
        enabled: bool,
        pool_provider: Callable[[], Any],
        repo: str,
        universe_url: str,
        token: str,
        tz_name: str,
        hour: int,
    ) -> None:
        self.enabled = enabled
        self.pool_provider = pool_provider
        self.repo = repo
        self.universe_url = universe_url
        self.token = token
        self.tz_name = tz_name
        self.hour = hour
        self._tasks: list[asyncio.Task] = []
        self._table_missing = False
        self._last_try: Optional[datetime] = None
        self._lock = asyncio.Lock()  # a slow start write and the first tick must not gather twice

    async def start(self) -> None:
        if not self.enabled:
            logger.info("arcs_roundup_loop_disabled")
            return
        # Spec: 06:00 Denver, or on Hub start later the same day if today's row is missing. A start before
        # 06:00 writes only when the table has no row at all. Scheduled, so boot does not wait on gather.
        self._tasks.append(asyncio.create_task(self._start_write(), name="arcs_roundup_start"))
        self._tasks.append(asyncio.create_task(self._tick_loop(), name="arcs_roundup_tick"))
        logger.info("arcs_roundup_loop_started hour=%s tz=%s", self.hour, self.tz_name)

    async def _start_write(self) -> None:
        await self._tick_at(_now())  # logs its own failure

    async def stop(self) -> None:
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    async def _tick_loop(self) -> None:
        while True:
            await asyncio.sleep(TICK_SEC)
            try:
                await self._tick()
            except Exception:  # noqa: BLE001 -- _tick_at logged it; one bad tick must not stop the loop
                pass

    async def _tick(self) -> None:
        await self._tick_at(_now())

    async def _tick_at(self, now: datetime) -> None:
        """Write today's page when it is due. Every failure logs one arcs_roundup_failed and raises."""
        async with self._lock:
            try:
                row = await self._newest_row()
                if self._table_missing:
                    return
                newest = _day_str(row["day_id"]) if row else None
                retry = should_retry(now=now, row=row, tz_name=self.tz_name)
                due = retry or should_write(now=now, newest_day=newest, hour=self.hour, tz_name=self.tz_name)
                wait = RETRY_SEC if retry else FAILED_RETRY_SEC
                if not due or (self._last_try and (now - self._last_try).total_seconds() < wait):
                    return
                self._last_try = now
            except Exception:
                logger.exception("arcs_roundup_failed")
                raise
            await self.write_today(now=now, stored=row if retry else None)

    async def _newest_row(self) -> Optional[dict[str, Any]]:
        """Newest stored page. A missing table sets _table_missing and logs one line, not a traceback per tick.

        The loop keeps looking every tick, so it writes within a minute of the migration.
        """
        pool = self.pool_provider()
        if pool is None:
            raise RuntimeError("memory_pg_pool is not ready")
        async with pool.acquire() as conn:
            try:
                row = await conn.fetchrow(NEWEST_SQL)
            except Exception as exc:
                if not is_missing_table(exc):
                    raise
                if not self._table_missing:
                    logger.warning("arcs_roundup_table_missing waiting for the migration error=%s", exc)
                self._table_missing = True
                return None
        if self._table_missing:
            self._table_missing = False
            logger.info("arcs_roundup_table_found")
        return dict(row) if row else None

    async def write_today(self, now: Optional[datetime] = None, stored: Optional[dict[str, Any]] = None) -> None:
        """Gather and store today's page. `stored` is the incomplete page a retry may replace, never with a worse one."""
        now = now or _now()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        try:
            pool = self.pool_provider()
            if pool is None:
                raise RuntimeError("memory_pg_pool is not ready")
            prs, sessions, sources = await gather(
                repo=self.repo,
                universe_url=self.universe_url,
                token=self.token,
                now=now,
            )
            local = now.astimezone(ZoneInfo(self.tz_name))
            day = local.date().isoformat()
            payload = build_payload(day=day, prs=prs, sessions=sessions, sources=sources)
            unread = ",".join(sorted(_unread(sources))) or "-"
            if stored and _is_worse(sources=sources, payload=payload, stored=stored):
                logger.warning("arcs_roundup_kept day=%s the retry read less unread=%s pr_files_unread=%s",
                               day, unread, _files_unread(payload))
                return
            cutoff = local.date() - timedelta(days=KEEP_DAYS)
            async with pool.acquire() as conn:
                await conn.execute(
                    UPSERT_SQL,
                    date.fromisoformat(day),
                    now,
                    json.dumps(payload),
                    json.dumps(sources),
                )
                await conn.execute(PRUNE_SQL, cutoff)
            logger.info(
                "arcs_roundup_wrote day=%s arcs=%s unread=%s pr_files_unread=%s",
                day, len(payload.get("arcs") or []), unread, _files_unread(payload),
            )
        except Exception:
            logger.exception("arcs_roundup_failed")
            raise
