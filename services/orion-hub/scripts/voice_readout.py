"""Voice mirror readout: Hub reads Orion's recent Hub replies and turns them into numbers.

Spec: docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md, section 2. Runs inside a
self-inquiry run that picked ``lived.voice``, before the prompt is built. Read-only. Reply text is
held in memory for the count and never stored: only ``VoiceReadout.as_constants()`` (numbers, the
model name, the choices) goes into the run's decision row.

Errors are visible: a failed read gives a readout with ``error`` set (shown to Orion in plain words,
with the date of the last good readout from the decision rows), never an empty "no data" readout.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional, Sequence

from orion.personality.voice_habits import VOICE_SOURCE
from orion.personality.voice_mirror import (
    READOUT_WINDOW_DAYS,
    ReplyRow,
    VoiceReadout,
    build_readout,
    failed_readout,
)

logger = logging.getLogger("orion-hub.voice_readout")

# Orion's Hub replies in the window, newest first, each with the model its finalize stage reports.
# The CASE makes Postgres check the stage before reading raw (raw holds whole motor prompts; the
# plain AND form read raw for every stage row and timed out, scripts/analysis/
# measure_tone_dial_baseline.py, 2026-12-02). cockpit_turn_sighting is read only through its
# primary key (correlation_id, seq).
READOUT_SQL = """
SELECT h.correlation_id, h.response, m.served_model, h.source
FROM chat_history_log h
LEFT JOIN LATERAL (
  SELECT s.raw->>'fcc_served_model' AS served_model
  FROM cockpit_turn_sighting s
  WHERE s.correlation_id = coalesce(h.reply_turn_id, h.correlation_id)
    AND CASE WHEN s.stage = 'finalize' THEN s.raw->>'fcc_served_model' IS NOT NULL ELSE false END
  ORDER BY s.seq DESC
  LIMIT 1
) m ON true
WHERE h.source = 'hub_orion'
  -- chat_history_log.created_at is timestamp without time zone; bind naive UTC
  -- args (no ::timestamp cast: a future timestamptz migration must fail loud,
  -- not silently shift the window via session TimeZone). Aware binds raise
  -- DataError on today's column (live 2026-12-03/07).
  AND h.created_at >= $1 AND h.created_at < $2
  AND coalesce(btrim(h.response), '') <> ''
ORDER BY h.created_at DESC
"""

# The newest self-inquiry decision row whose readout did not fail AND showed Orion a number (Orion
# on PR #4325 round 3, Q5): a run that read fine but cleared no habit showed nothing, so it is not
# "the last good count".
LAST_GOOD_SQL = """
SELECT decided_at FROM curiosity_offer_decisions
WHERE arm = $1 AND constants ? 'voice_readout'
  AND (constants->'voice_readout'->>'error') IS NULL
  AND jsonb_array_length(coalesce(constants->'voice_readout'->'shown_habits', '[]'::jsonb)) > 0
ORDER BY decided_at DESC LIMIT 1
"""

READOUT_TIMEOUT_SEC = 45.0
LAST_GOOD_TIMEOUT_SEC = 5.0


async def _last_good_date(pool: Any, arm: str) -> Optional[str]:
    async def _read() -> Any:
        async with pool.acquire() as conn:
            return await conn.fetchval(LAST_GOOD_SQL, arm)

    try:
        # This runs right after a failed read, most likely a busy pool: bounded, never a hang.
        value = await asyncio.wait_for(_read(), timeout=LAST_GOOD_TIMEOUT_SEC)
    except Exception:  # noqa: BLE001 -- the date is context for an error line, never a new failure
        return None
    return value.date().isoformat() if value is not None else None


async def read_voice_readout(
    pool: Any,
    *,
    now: datetime,
    shown_habits: Sequence[str],
    choices: Mapping[str, str],
    arm: str,
    window_days: int = READOUT_WINDOW_DAYS,
    timeout_sec: float = READOUT_TIMEOUT_SEC,
) -> VoiceReadout:
    """The readout for this run. Never raises; a failure is a readout with ``error`` set."""
    anchor = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    if pool is None:
        return failed_readout(
            "no_database_pool", choices=choices, failed_at=anchor.date().isoformat()
        )
    start = anchor - timedelta(days=window_days)
    # Column is timestamp without time zone; asyncpg encodes aware datetimes as timestamptz
    # and then fails the bind. Pass naive UTC wall times.
    start_naive = start.astimezone(timezone.utc).replace(tzinfo=None)
    anchor_naive = anchor.astimezone(timezone.utc).replace(tzinfo=None)
    try:
        async def _read() -> list:
            async with pool.acquire() as conn:
                # The server stops the query too, so a timed-out read does not keep running.
                async with conn.transaction():
                    await conn.execute(f"SET LOCAL statement_timeout = {int(timeout_sec * 1000)}")
                    return await conn.fetch(READOUT_SQL, start_naive, anchor_naive)

        rows = await asyncio.wait_for(_read(), timeout=timeout_sec)
    except Exception as exc:  # noqa: BLE001
        error = type(exc).__name__
        logger.warning("voice_readout_failed err=%s", error)
        return failed_readout(
            error,
            choices=choices,
            failed_at=anchor.date().isoformat(),
            last_good_at=await _last_good_date(pool, arm),
        )
    replies = [
        ReplyRow(
            correlation_id=str(r["correlation_id"] or ""),
            response=str(r["response"] or ""),
            served_model=r["served_model"],
            source=r.get("source", VOICE_SOURCE),
        )
        for r in rows
    ]
    readout = build_readout(
        replies, shown_habits=shown_habits, choices=choices, window_days=window_days
    )
    logger.info(
        "voice_readout_built model=%s n=%s shown=%s left_out=%s",
        readout.model,
        (readout.rates or {}).get("n"),
        ",".join(readout.shown_habits) or "-",
        readout.left_out,
    )
    return readout
