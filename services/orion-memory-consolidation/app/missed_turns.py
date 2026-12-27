"""Put chat turns the live path missed into episodes (issue #5194).

``orion:memory:turn:persisted`` is pub/sub: a turn published while this service is down or
restarting is never sent again. The degraded-classify retry later scored such a turn from
chat_history_log, which made it look finished, but nothing put it in an episode, so it never
became a memory. Orion's own messages have no prompt, so nothing looked for them at all.

Each pass finds saved turns that no episode holds; a turn still missing on the next pass is handed
to ``EpisodeShadowStore.place_missed_turns``. (One pass is not enough: created_at is when Juniper
sent her message, so a long turn can be past the grace before the live path has even seen it. After
an hour it is placed on the first pass.) It needs no model: the conversation phase is recomputed
from the clock the live stamp uses, and the classify retry still scores the turn afterwards.
The legacy consolidation windows are left alone, as they are for Orion's own messages.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from app.settings import settings
from app.worker import publish_closed_episodes
from orion.situational.conversation_clock import classify_conversation_phase
from orion.schemas.memory_consolidation import MemoryTurnPersistedV1

logger = logging.getLogger(__name__)

# Leave a turn this young to the live path: it may still be classifying it.
GRACE_MINUTES = 10
LOOKBACK_HOURS = 72

# No turn takes this long, so it is missed, not slow: place it on the first sighting. A service that
# keeps crashing before its second pass still places these at boot.
SURELY_MISSED_MINUTES = 60

# Missing on the previous pass.
_seen_missing: set[str] = set()

# last_turn_at only keeps the NOT EXISTS off old episodes; a day of slack is more than enough.
# created_at is naive UTC. prior_prompt_at is the live phase clock: Juniper's last message before
# this one in the session (session_turn_state.last_user_turn_at).
MISSED_TURNS_SQL = """
SELECT c.correlation_id, c.prompt, c.response, c.spark_meta, c.client_meta, c.turn_origin,
       c.session_id, c.created_at,
       (SELECT max(p.created_at) FROM chat_history_log p
        WHERE p.session_id = c.session_id AND p.created_at < c.created_at
          AND coalesce(trim(p.prompt), '') <> '') AS prior_prompt_at
FROM chat_history_log c
WHERE coalesce(trim(c.response), '') <> ''
  AND c.correlation_id IS NOT NULL
  AND c.created_at > (now() AT TIME ZONE 'UTC') - make_interval(hours => $1)
  AND c.created_at < (now() AT TIME ZONE 'UTC') - make_interval(mins => $2)
  AND NOT EXISTS (
    SELECT 1 FROM memory_episode_shadow e
    WHERE e.last_turn_at > now() - make_interval(hours => $1 + 24)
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
    # The raw value, not the parsed one: a JSON-string client_meta is never outreach.
    if isinstance(client_meta, dict) and client_meta.get("unsolicited") is True:
        return "orion"
    # Orion's deeper reply behind a short one: the short reply's row holds her message (orion/hub/turn_depth.py).
    if isinstance(meta, dict) and meta.get("turn_depth") == "thin_then_deep" and meta.get("parent_correlation_id"):
        return "orion"
    return None


def _source_platform(client_meta: Any) -> str | None:
    room = client_meta.get("external_room") if isinstance(client_meta, dict) else None
    platform = room.get("platform") if isinstance(room, dict) else None
    return str(platform) if platform else None


def _utc(value: datetime | None) -> datetime | None:
    return value.replace(tzinfo=timezone.utc) if value is not None and value.tzinfo is None else value


def turn_from_row(row: Any) -> tuple[MemoryTurnPersistedV1, dict[str, Any]] | None:
    """(turn, its saved scores), or None when the live path would not have sent this row."""
    prompt = str(row["prompt"] or "").strip()
    client_meta = _decoded(row["client_meta"])
    initiated_by = memory_turn_initiator(prompt, client_meta, row["turn_origin"])
    platform = _source_platform(client_meta)
    response = str(row["response"] or "").strip()
    if not response or initiated_by is None or (platform and platform in settings.discard_platforms):
        return None
    spark_meta = _decoded(row["spark_meta"])
    spark_meta = dict(spark_meta) if isinstance(spark_meta, dict) else {}
    if not isinstance(spark_meta.get("conversation_phase"), dict):
        phase = classify_conversation_phase(
            _utc(row["prior_prompt_at"]), _utc(row["created_at"]), settings.MEMORY_EPISODE_REPORT_TZ
        )
        spark_meta["conversation_phase"] = {
            "phase_change": phase["phase_change"],
            "delta_user_seconds": phase["delta_user_seconds"],
            "source": "missed_turn_recomputed",
        }
    turn = MemoryTurnPersistedV1(
        correlation_id=str(row["correlation_id"]),
        prompt=prompt,
        response=response,
        spark_meta=spark_meta,
        session_id=row["session_id"],
        created_at=row["created_at"],
        source_platform=platform,
        initiated_by=initiated_by,
        parent_correlation_id=(client_meta or {}).get("parent_correlation_id") if not prompt and isinstance(client_meta, dict) else None,
    )
    return turn, spark_meta


async def place_missed_turns(*, pool, bus, episode_store) -> int:
    """One pass. Returns how many turns it handed to the tracker."""
    if episode_store is None or not (
        settings.MEMORY_CONSOLIDATION_ENABLED and settings.MEMORY_EPISODE_SHADOW_ENABLED
    ):
        return 0
    rows = await pool.fetch(MISSED_TURNS_SQL, LOOKBACK_HOURS, GRACE_MINUTES)
    found: dict[str, tuple[MemoryTurnPersistedV1, dict[str, Any]]] = {}
    for row in rows:
        try:
            turn = turn_from_row(row)
        except Exception:
            logger.exception("memory_missed_turn_unreadable corr=%s", row["correlation_id"])
            continue
        if turn is not None:
            found.setdefault(turn[0].correlation_id, turn)
    surely = datetime.now(timezone.utc) - timedelta(minutes=SURELY_MISSED_MINUTES)
    missed = [m for corr, m in found.items() if corr in _seen_missing or _utc(m[0].created_at) < surely]
    _seen_missing.clear()
    _seen_missing.update(found)
    if not missed:
        return 0
    logger.warning(
        "memory_turns_missed_live count=%s corrs=%s", len(missed), ",".join(t.correlation_id for t, _ in missed)
    )
    closed = await episode_store.place_missed_turns(missed)
    await publish_closed_episodes(bus, episode_store, closed)
    logger.info("memory_missed_turns_placed count=%s episodes_closed=%s", len(missed), len(closed))
    return len(missed)
