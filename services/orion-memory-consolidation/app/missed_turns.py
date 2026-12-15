"""Put chat turns the live path missed into episodes (issue #5194).

``orion:memory:turn:persisted`` is pub/sub: a turn published while this service is down or
restarting is never sent again. The degraded-classify retry later scored such a turn from
chat_history_log, which made it look finished, but nothing put it in an episode, so it never
became a memory. Orion's own messages have no prompt, so nothing looked for them at all.

Each pass finds saved turns that no episode holds and hands them to
``EpisodeShadowStore.place_missed_turns``. It needs no model: a turn that has no boundary score yet
is placed by the clock (Rule 3's fallback), and the classify retry still scores it afterwards.
The legacy consolidation windows are left alone, as they are for Orion's own messages.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from app.settings import settings
from app.worker import publish_closed_episodes
from orion.schemas.memory_consolidation import MemoryTurnPersistedV1

logger = logging.getLogger(__name__)

# Leave a turn this young to the live path: it may still be classifying it.
GRACE_MINUTES = 10
LOOKBACK_HOURS = 72

# An episode holding the turn cannot have ended before the turn was saved (one minute of slack for
# the two clocks), which keeps the NOT EXISTS off the older episodes. created_at is naive UTC.
MISSED_TURNS_SQL = """
SELECT c.correlation_id, c.prompt, c.response, c.spark_meta, c.client_meta, c.turn_origin,
       c.session_id, c.created_at
FROM chat_history_log c
WHERE coalesce(trim(c.response), '') <> ''
  AND c.correlation_id IS NOT NULL
  AND c.created_at > (now() AT TIME ZONE 'UTC') - make_interval(hours => $1)
  AND c.created_at < (now() AT TIME ZONE 'UTC') - make_interval(mins => $2)
  AND NOT EXISTS (
    SELECT 1 FROM memory_episode_shadow e
    WHERE e.last_turn_at >= (c.created_at AT TIME ZONE 'UTC') - interval '1 minute'
      AND e.turns @> jsonb_build_array(jsonb_build_object('correlation_id', c.correlation_id))
  )
ORDER BY c.created_at ASC
"""


def _decoded(raw: Any) -> Any:
    """asyncpg hands jsonb back as text."""
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None
    return raw


def memory_turn_initiator(prompt: str, client_meta: Any, turn_origin: str | None) -> str | None:
    """orion-sql-writer's ``_memory_turn_initiator``: which saved turns are memory, and who opened
    them. tests/test_missed_turns.py runs both on the same cases so they cannot drift."""
    meta = _decoded(client_meta)
    if isinstance(meta, dict) and meta.get("room_claude"):
        return None
    if str(turn_origin or "").strip() == "car_clock":
        return "orion"
    if prompt:
        return "juniper"
    if isinstance(client_meta, dict) and client_meta.get("unsolicited") is True:
        return "orion"
    return None


def _source_platform(client_meta: Any) -> str | None:
    room = client_meta.get("external_room") if isinstance(client_meta, dict) else None
    platform = room.get("platform") if isinstance(room, dict) else None
    return str(platform) if platform else None


def turn_from_row(row: Any) -> tuple[MemoryTurnPersistedV1, dict[str, Any]] | None:
    """(turn, its saved scores), or None when the live path would not have sent this row."""
    prompt = str(row["prompt"] or "").strip()
    client_meta = _decoded(row["client_meta"])
    initiated_by = memory_turn_initiator(prompt, client_meta, row["turn_origin"])
    platform = _source_platform(client_meta)
    if initiated_by is None or (platform and platform in settings.discard_platforms):
        return None
    spark_meta = _decoded(row["spark_meta"])
    spark_meta = spark_meta if isinstance(spark_meta, dict) else {}
    turn = MemoryTurnPersistedV1(
        correlation_id=str(row["correlation_id"]),
        prompt=prompt,
        response=str(row["response"]).strip(),
        spark_meta=spark_meta,
        session_id=row["session_id"],
        created_at=row["created_at"],
        source_platform=platform,
        initiated_by=initiated_by,
    )
    return turn, spark_meta


async def place_missed_turns(*, pool, bus, episode_store) -> int:
    """One pass. Returns how many turns were missing."""
    if episode_store is None or not (
        settings.MEMORY_CONSOLIDATION_ENABLED and settings.MEMORY_EPISODE_SHADOW_ENABLED
    ):
        return 0
    rows = await pool.fetch(MISSED_TURNS_SQL, LOOKBACK_HOURS, GRACE_MINUTES)
    missed = [m for m in map(turn_from_row, rows) if m is not None]
    if not missed:
        return 0
    logger.warning(
        "memory_turns_missed_live count=%s corrs=%s", len(missed), ",".join(t.correlation_id for t, _ in missed)
    )
    closed = await episode_store.place_missed_turns(missed)
    await publish_closed_episodes(bus, episode_store, closed)
    logger.info("memory_missed_turns_placed count=%s episodes_closed=%s", len(missed), len(closed))
    return len(missed)
