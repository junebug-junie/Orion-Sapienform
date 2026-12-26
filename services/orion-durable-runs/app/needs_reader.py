"""The physiology tick's need reads (needs-not-cost drive design, Patch 1: M1 + M2, SHADOW).

Pure math is orion/physiology/needs.py; this module only fetches, each read failing on its own into an
"unread" need, never 0:

* Prime's held concerns and open intentions: Redis ``orion:prime:state`` / ``orion:prime:intentions``, read-only
  (the same keys Prime writes; dream_day_store reads the first the same way).
* the hunger inputs: the same ``TemporalHungerInputsV1`` GET /temporal-self/hunger?organ=prime serves Prime,
  built in-process (app.main ``hunger_inputs_body``), so both readers share one code path.
* the funded event wants: the same menu GET /physiology/event-wants serves Prime (24 h, top 8: Prime's defaults
  PRIME_EVENT_WANTS_HOURS / PRIME_EVENT_WANTS_LIMIT).
* learning progress: orion-prediction GET /learning-progress, the read Prime makes (PRIME_PREDICTION_URL).

Prime's own reads run every 300 s (PRIME_HUNGER_READ_SEC); the physiology tick is ~120 s, so the three Postgres /
HTTP reads are cached for ``cache_sec`` (300 s). Prime's state is read every tick (one Redis GET).
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.request
from datetime import datetime
from typing import Any, Awaitable, Callable, Optional

from orion.physiology.needs import need_vector
from orion.prime import intention as it
from orion.prime.block import PRIME_STATE_KEY
from orion.prime.state import PrimeStateV1
from orion.schemas.physiology import PhysiologyNeedsV1, PhysiologyStateV1

logger = logging.getLogger("orion-durable-runs.needs_reader")

LEARNING_PATH = "/learning-progress"
CACHE_SEC = 300.0
HTTP_TIMEOUT_SEC = 3.0


def _get_json(url: str, timeout: float) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 -- fixed in-cluster URL from settings
        return json.loads(resp.read().decode("utf-8"))


async def read_learning(base_url: str, get_json: Callable[[str, float], Any] = _get_json) -> Any:
    """orion-prediction GET /learning-progress, or None with no URL. Raises on a failed or odd answer."""
    if not base_url:
        return None
    raw = await asyncio.to_thread(get_json, f"{base_url.rstrip('/')}{LEARNING_PATH}", HTTP_TIMEOUT_SEC)
    if not isinstance(raw, dict) or not isinstance(raw.get("series"), list):
        raise ValueError("no series list")
    return raw


class NeedsReader:
    """One per durable-runs process. Call: (now, priced state) -> PhysiologyNeedsV1."""

    def __init__(self, *, redis_getter: Callable[[], Any], hunger_inputs: Callable[[], Awaitable[dict]],
                 event_wants: Optional[Callable[[], Awaitable[dict]]], prediction_url: str,
                 cache_sec: float = CACHE_SEC, get_json: Callable[[str, float], Any] = _get_json) -> None:
        self._redis_getter = redis_getter
        self._hunger_fn = hunger_inputs
        self._events_fn = event_wants
        self._prediction_url = (prediction_url or "").strip()
        self._cache_sec = cache_sec
        self._get_json = get_json
        self._cache: dict[str, tuple[datetime, Any]] = {}
        self.counts = {"ticks": 0, "prime_unread": 0, "hunger_unread": 0, "events_unread": 0, "learning_unread": 0}

    async def _cached(self, key: str, now: datetime, fn: Callable[[], Awaitable[Any]]) -> Any:
        hit = self._cache.get(key)
        if hit is not None and 0.0 <= (now - hit[0]).total_seconds() < self._cache_sec:
            return hit[1]
        try:
            val = await fn()
        except Exception:  # noqa: BLE001 -- one failed read is one unread need
            logger.warning("physiology_needs_read_failed source=%s", key, exc_info=True)
            self._cache.pop(key, None)
            return None
        self._cache[key] = (now, val)
        return val

    async def _prime(self) -> tuple[Optional[PrimeStateV1], Optional[it.PrimeIntentionsStateV1]]:
        redis = self._redis_getter()
        if redis is None:
            return None, None
        try:
            raw_state, raw_int = await asyncio.gather(redis.get(PRIME_STATE_KEY), redis.get(it.INTENTIONS_KEY))
        except Exception:  # noqa: BLE001
            logger.warning("physiology_needs_prime_read_failed", exc_info=True)
            return None, None
        state = intentions = None
        if raw_state is not None:
            try:
                state = PrimeStateV1.model_validate_json(raw_state)
            except Exception:  # noqa: BLE001 -- unreadable is unread, never "no concerns"
                logger.warning("physiology_needs_prime_state_unreadable", exc_info=True)
        if raw_int is not None:
            try:
                intentions = it.PrimeIntentionsStateV1.model_validate_json(raw_int)
            except Exception:  # noqa: BLE001
                logger.warning("physiology_needs_prime_intentions_unreadable", exc_info=True)
        return state, intentions

    async def _learning(self) -> Any:
        return await read_learning(self._prediction_url, self._get_json)

    async def __call__(self, now: datetime, model: PhysiologyStateV1) -> PhysiologyNeedsV1:
        self.counts["ticks"] += 1
        state, intentions = await self._prime()
        hunger = await self._cached("hunger", now, self._hunger_fn)
        events = await self._cached("events", now, self._events_fn) if self._events_fn is not None else None
        learning = await self._cached("learning", now, self._learning)
        for k, v in (("prime_unread", state), ("hunger_unread", hunger), ("events_unread", events),
                     ("learning_unread", learning)):
            if v is None:
                self.counts[k] += 1
        out = need_vector(now, model.constraints, prime_state=state, hunger_inputs=hunger, learning=learning,
                          events=events, taken_on=it.open_ids(intentions) if intentions is not None else (),
                          horizon_of=it.horizon_for if intentions is not None else None)
        logger.info("physiology_needs drive=%s unread=%d %s origins=%s", out.drive, out.unread,
                    " ".join(f"{n.need}={n.deficit if n.deficit is not None else n.no_reading}" for n in out.needs),
                    out.concern_origins)
        return out


__all__ = ["NeedsReader", "read_learning"]
