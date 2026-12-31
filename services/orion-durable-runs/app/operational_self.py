"""Orion's live operational self-state: read the rows, write the snapshot (evolving self, Patch 6).

Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, part 8. The snapshot is a cache at
Redis ``orion:self:operational:latest`` over rows that other code already stores
(``orion/self_state/operational.py`` turns them into it). It is rebuilt:

* right after the ``self_monitor`` node has written its rows, failed evaluations included;
* after the chronicle commits a faculty, rest or car row;
* and every ``REFRESH_SEC`` on its own timer (``run_forever``), outside the Temporal Self graph. When that graph
  stops, only the change list goes stale and says so; machines, models and the rest stay current.

Nothing here raises into its caller. Off (``OPERATIONAL_SELF_STATE_ENABLED=false``): one snapshot that says
so is written at start, and readers then print nothing.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Iterable, Optional

from orion.schemas.operational_self import OperationalSelfStateV1
from orion.self_state.operational import (
    CAR_LINK_KINDS, HOST_WINDOW, KEY_TTL_SEC, OPERATIONAL_SELF_REDIS_KEY, TRANSITION_KINDS, TRANSITION_WINDOW,
    build_state, disabled_state,
)

logger = logging.getLogger("orion-durable-runs.operational_self")

REFRESH_SEC = 600.0
DISABLE_RETRY_SEC = 30.0
STATEMENT_TIMEOUT = "5s"
# The whole rebuild: seven reads, one pool RPC, one write; normally under 1 s. Postgres enforces
# STATEMENT_TIMEOUT on its side, so a connection that died half-open would hold the lock without this.
REBUILD_TIMEOUT_SEC = 60.0

MONITOR_SQL = "SELECT computed_at, state_json FROM substrate_self_monitor_history ORDER BY computed_at DESC LIMIT 1"
TRANSITIONS_SQL = """
SELECT event_id, occurred_at, source_kind, label, payload_json FROM temporal_self_event
WHERE source_kind = ANY(%(kinds)s) AND occurred_at > %(since)s
  AND coalesce(payload_json ->> 'keepalive', 'false') <> 'true'
ORDER BY occurred_at DESC
"""
# "timestamp" is text in one fixed shape, so max() and the bound compare in time order on the index.
HOSTS_SQL = """
SELECT node, max("timestamp") AS last_seen FROM orion_biometrics_summary
WHERE "timestamp" > %(since)s GROUP BY node
"""
REST_SQL = """
SELECT DISTINCT ON (subject_ref) event_id, occurred_at, label, payload_json FROM temporal_self_event
WHERE source_kind = 'rest_transition' ORDER BY subject_ref, occurred_at DESC
"""
# How far the Temporal Self fold has read: machine and car changes after this are not stored yet.
WATERMARK_SQL = "SELECT watermark FROM temporal_self_state WHERE state_id = 'orion'"
CAR_LINK_SQL = """
SELECT event_id, kind, observed_at FROM embodied_body_event
WHERE kind = ANY(%(kinds)s) ORDER BY observed_at DESC LIMIT 1
"""
# "No loss was ever recorded" means little from a car that has not reported for weeks.
# One row holds one snapshot's changes: the most urgent is ``kind``, the rest are in detail.also.
CAR_LAST_SQL = """
SELECT max(observed_at) AS last_at, max(observed_at) FILTER (
    WHERE kind = 'session_opened' OR detail -> 'also' @> '[{"kind": "session_opened"}]') AS opened_at
FROM embodied_body_event
"""


async def read_rows(pool: Any, now: datetime) -> dict[str, Any]:
    """``build_state``'s row inputs. Each read is its own transaction: one that fails costs one section."""
    reads = {
        "monitor_rows": (MONITOR_SQL, {}),
        "transition_rows": (TRANSITIONS_SQL, {"kinds": list(TRANSITION_KINDS), "since": now - TRANSITION_WINDOW}),
        "host_rows": (HOSTS_SQL, {"since": (now - HOST_WINDOW).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}),
        "watermark_rows": (WATERMARK_SQL, {}),
        "rest_rows": (REST_SQL, {}),
        "car_link_rows": (CAR_LINK_SQL, {"kinds": list(CAR_LINK_KINDS)}),
        "car_last_rows": (CAR_LAST_SQL, {}),
    }
    out: dict[str, Any] = {}
    for name, (sql, params) in reads.items():
        try:
            async with pool.connection() as conn:
                async with conn.transaction():
                    await conn.execute("SET TRANSACTION READ ONLY")
                    await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                    out[name] = [dict(r) for r in await (await conn.execute(sql, params)).fetchall()]
        except Exception as exc:  # noqa: BLE001 - the section says "could not be read"
            logger.warning("operational_self_read_failed source=%s err=%s: %s", name, type(exc).__name__, exc)
            out[name] = exc
    return out


class OperationalSelf:
    def __init__(self, *, pool: Callable[[], Any], redis: Callable[[], Any],
                 pool_state: Callable[[], Awaitable[Optional[dict]]],
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self._pool, self._redis, self._pool_state, self._now = pool, redis, pool_state, now
        self._lock = asyncio.Lock()
        self._task: Optional[asyncio.Task] = None
        self._again = False
        self.last_written_at: Optional[datetime] = None
        self.last_error: Optional[str] = None

    async def refresh(self, reason: str) -> Optional[OperationalSelfStateV1]:
        """Rebuild and write. None (and ``last_error``) when it could not be written."""
        try:
            async with self._lock:
                state = await asyncio.wait_for(self._rebuild(), timeout=REBUILD_TIMEOUT_SEC)
            self.last_written_at, self.last_error = state.computed_at, None
            logger.info("operational_self_written reason=%s notable=%s transitions=%s unknown=%s", reason,
                        len(state.notable), len(state.recent_transitions),
                        ",".join(n for n in ("capabilities", "transitions_source", "hosts_source", "models_source",
                                             "car_link_source") if not getattr(state, n).known) or "-")
            return state
        except Exception as exc:  # noqa: BLE001 - the readers see the old snapshot age
            self.last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            logger.warning("operational_self_write_failed reason=%s", reason, exc_info=True)
            return None

    async def _rebuild(self) -> OperationalSelfStateV1:
        rows = await read_rows(self._pool(), self._now())
        try:
            gpu = await self._pool_state()
        except Exception as exc:  # noqa: BLE001
            gpu = exc
        state = build_state(now=self._now(), pool_state=gpu, **rows)
        await self._redis().set(OPERATIONAL_SELF_REDIS_KEY, state.model_dump_json(), ex=KEY_TTL_SEC)
        return state

    def close(self) -> None:
        """At shutdown, before the database pool closes under a rebuild."""
        if self._task is not None:
            self._task.cancel()

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await self.refresh("tick")
            try:
                await asyncio.wait_for(stop.wait(), timeout=REFRESH_SEC)
            except asyncio.TimeoutError:
                pass

    def request(self, reason: str) -> None:
        """Rebuild soon, in its own task: the caller never waits for the reads and never sees them fail."""
        if self._task is not None and not self._task.done():
            self._again = True   # a row that landed mid-read gets its own pass
            return
        self._task = asyncio.create_task(self._work(reason), name="operational-self")

    def committed(self, events: Iterable[Any]) -> None:
        """Called by the chronicle after each commit."""
        if any(e.source_kind in TRANSITION_KINDS for e in events):
            self.request("change")

    async def _work(self, reason: str) -> None:
        await self.refresh(reason)
        while self._again:
            self._again = False
            await self.refresh("change")

    async def write_disabled(self) -> None:
        """Until it lands: with one failed try, the last live snapshot would go on printing."""
        while True:
            try:
                await self._redis().set(OPERATIONAL_SELF_REDIS_KEY, disabled_state(self._now()).model_dump_json())
                return
            except Exception:  # noqa: BLE001
                logger.warning("operational_self_disable_failed retry_in_sec=%s", DISABLE_RETRY_SEC, exc_info=True)
            await asyncio.sleep(DISABLE_RETRY_SEC)
