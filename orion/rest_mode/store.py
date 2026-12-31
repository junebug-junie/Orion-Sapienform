"""Rest mode I/O: the one Redis key, its readers and its one way to write.

Readers never raise. A key that cannot be read keeps the last good answer for STALE_OK_SEC, then reads as awake, so a
Redis outage can never hide an alarm for longer than that.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from orion.rest_mode.state import LLM_HOST, changed_during, rest_share, rested_during, resting_hosts
from orion.schemas.rest_mode import REST_MODE_REDIS_KEY, RestModeStateV1

logger = logging.getLogger("orion.rest_mode")

CACHE_SEC = 5.0
STALE_OK_SEC = 60.0
READ_TIMEOUT_SEC = 1.0
WRITE_ATTEMPTS = 5


def parse(raw: Any) -> RestModeStateV1:
    """An absent key is an empty state (every host awake). A malformed one raises."""
    return RestModeStateV1() if raw is None else RestModeStateV1.model_validate_json(raw)


async def update(redis: Any, change: Callable[[RestModeStateV1], RestModeStateV1]) -> RestModeStateV1:
    """Read, change, write, as one step: the Hub and orion-equilibrium-service both write this key, so a write that
    raced another is retried on the new value. ``change`` returning its argument writes nothing."""
    from redis.exceptions import WatchError

    for _ in range(WRITE_ATTEMPTS):
        async with redis.pipeline(transaction=True) as pipe:
            await pipe.watch(REST_MODE_REDIS_KEY)
            before = parse(await pipe.get(REST_MODE_REDIS_KEY))
            after = change(before)
            if after is before:
                return before
            pipe.multi()
            pipe.set(REST_MODE_REDIS_KEY, after.model_dump_json())
            try:
                await pipe.execute()
                return after
            except WatchError:
                continue
    raise RuntimeError("rest mode state changed under every write attempt")


class RestReader:
    """The cached view every consumer holds. ``await refresh(redis)`` in async code; ``refresh_sync()`` with a
    ``url`` in a worker thread. ``resting()`` answers from the cache."""

    def __init__(self, url: Optional[str] = None, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._url = url
        self._clock = clock
        self._client: Any = None
        self._state: Optional[RestModeStateV1] = None
        self._read_at: Optional[float] = None
        self._tried_at: Optional[float] = None
        self._failing = False
        self._lock = threading.Lock()

    @property
    def state(self) -> Optional[RestModeStateV1]:
        if self._read_at is None or self._clock() - self._read_at > STALE_OK_SEC:
            return None
        return self._state

    def resting(self, now: Optional[datetime] = None) -> frozenset[str]:
        return resting_hosts(self.state, now or datetime.now(timezone.utc))

    def _due(self) -> bool:
        if self._tried_at is not None and self._clock() - self._tried_at < CACHE_SEC:
            return False
        self._tried_at = self._clock()
        return True

    def _store(self, raw: Any) -> None:
        self._state, self._read_at, self._failing = parse(raw), self._clock(), False

    def _failed(self, exc: Exception) -> None:
        if not self._failing:
            logger.warning("rest_mode_read_failed error=%s: after %.0f s every host reads as awake",
                           type(exc).__name__, STALE_OK_SEC)
        self._failing = True

    async def refresh(self, redis_of: Callable[[], Any]) -> frozenset[str]:
        """``redis_of`` is called inside the guard: OrionBusAsync.redis raises while the bus is not connected."""
        if self._due():
            import asyncio

            try:
                self._store(await asyncio.wait_for(redis_of().get(REST_MODE_REDIS_KEY), timeout=READ_TIMEOUT_SEC))
            except Exception as exc:  # noqa: BLE001 - a reader never raises; unknown reads as awake
                self._failed(exc)
        return self.resting()

    def llm_rested(self, start: datetime, end: datetime) -> bool:
        """Was Orion's model host resting at any time in this span? Blocking with a ``url`` (refreshes the cache);
        unknown reads as no."""
        self.refresh_sync()
        return rested_during(self.state, LLM_HOST, start, end)

    def llm_rest_share(self, start: datetime, end: datetime) -> float:
        """How much of this span the model host rested, 0 to 1 (blocking, like ``llm_rested``)."""
        self.refresh_sync()
        return rest_share(self.state, LLM_HOST, start, end)

    def rest_changed(self, start: datetime, end: datetime) -> bool:
        """Did any host go to rest or wake in this span (blocking)? A forecast across that change misses for a known
        reason; once the host has settled into its rest, the forecasts have too."""
        self.refresh_sync()
        return changed_during(self.state, start, end)

    def refresh_sync(self) -> frozenset[str]:
        with self._lock:   # a second thread waits for the read in flight, never answers from an empty cache
            if self._url and self._due():
                try:
                    if self._client is None:
                        import redis

                        self._client = redis.Redis.from_url(self._url, socket_timeout=READ_TIMEOUT_SEC,
                                                            socket_connect_timeout=READ_TIMEOUT_SEC)
                    self._store(self._client.get(REST_MODE_REDIS_KEY))
                except Exception as exc:  # noqa: BLE001
                    self._failed(exc)
        return self.resting()
