"""Shadow episode tracker: boundary Rule 3, recorded beside the live windows.

Spec: docs/superpowers/specs/2026-09-30-memory-episode-redesign-design.md
("The episode-boundary contract"), Stage 1.

The live consolidation windows keep closing under the legacy rule. This module
runs Rule 3 on the same turns, in the same order, and keeps its own episodes in
``memory_episode_shadow``. Nothing reads these rows to change live behavior.
When a shadow episode closes it publishes ``memory.episode.closed.v1``, which
is what the Stage 1 distiller (PR 2) and the old-vs-new report consume.

Two deliberate differences from the legacy window, both from the spec:
- The turn that crosses a boundary OPENS the next episode; it is not also the
  last turn of the closed one (the legacy window carries it into both).
- Rule 3 never needs a second LLM call and never closes on a timer.

Turns that the live path missed (the bus does not resend) are placed later by
``place_missed_turns``, fed by app/missed_turns.py (issue #5194).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from app.boundary import rule3_boundary, turn_phase
from orion.schemas.memory_consolidation import MemoryTurnPersistedV1
from orion.schemas.memory_episode import CLOSE_MISSED_TURN, MemoryEpisodeClosedV1

logger = logging.getLogger(__name__)

SKIP_COMMAND_ONLY = "command_only"
SKIP_NO_JUNIPER_TURN = "no_juniper_turn"  # only Orion's own messages, no reply from Juniper

# The bus handler and the missed-turn loop both write episodes. One transaction at a time, so
# neither can open a second open episode or place one turn twice.
# A wait is a few milliseconds; if a stuck session ever holds the lock, the live turn gives up after
# 5 s (logged) rather than blocking the bus handler, and the missed-turn loop places it later.
_TRACKER_LOCK_SQL = """
SET LOCAL lock_timeout = '5s';
SELECT pg_advisory_xact_lock(hashtext('memory_episode_shadow'));
"""


def is_workflow_command_turn(response: str | None) -> bool:
    """One detector for the boundary tracker and the distiller (orion.memory.episode.distill)."""
    from orion.memory.episode.distill import is_workflow_command_reply

    return is_workflow_command_reply(response)


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _parse_ts(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return _as_utc(value)
    if isinstance(value, str) and value:
        try:
            return _as_utc(datetime.fromisoformat(value.replace("Z", "+00:00")))
        except ValueError:
            return None
    return None


@dataclass(frozen=True)
class ShadowTurn:
    correlation_id: str
    at: datetime
    phase_change: Optional[str]
    delta_user_seconds: Optional[float]
    phase_source: Optional[str]
    boundary_score: Optional[float]
    is_command: bool
    legacy_close_reason: Optional[str]
    initiated_by: str = "juniper"
    parent_correlation_id: Optional[str] = None

    @classmethod
    def from_turn(
        cls,
        turn: MemoryTurnPersistedV1,
        scores: dict[str, Any],
        *,
        arrived_at: datetime,
        legacy_close_reason: Optional[str],
    ) -> "ShadowTurn":
        stamp = turn.spark_meta.get("conversation_phase")
        stamp = stamp if isinstance(stamp, dict) else {}
        score = scores.get("conversation_boundary_score")
        delta = stamp.get("delta_user_seconds")
        return cls(
            correlation_id=turn.correlation_id,
            at=_as_utc(turn.created_at) if turn.created_at else _as_utc(arrived_at),
            phase_change=turn_phase(turn),
            delta_user_seconds=float(delta) if isinstance(delta, (int, float)) else None,
            phase_source=str(stamp.get("source")) if stamp.get("source") else None,
            boundary_score=float(score) if isinstance(score, (int, float)) else None,
            is_command=is_workflow_command_turn(turn.response),
            legacy_close_reason=legacy_close_reason,
            initiated_by=turn.initiated_by,
            parent_correlation_id=turn.parent_correlation_id,
        )

    @classmethod
    def from_entry(cls, entry: dict[str, Any], *, at: datetime) -> "ShadowTurn":
        """A turn already in an episode, for judging it against other turns before it."""
        return cls(
            correlation_id=str(entry.get("correlation_id")),
            at=_parse_ts(entry.get("at")) or at,
            phase_change=entry.get("phase_change"),
            delta_user_seconds=entry.get("delta_user_seconds"),
            phase_source=entry.get("phase_source"),
            boundary_score=entry.get("boundary_score"),
            is_command=bool(entry.get("is_command")),
            legacy_close_reason=entry.get("legacy_close_reason"),
            initiated_by=entry.get("initiated_by") or "juniper",
            parent_correlation_id=entry.get("parent_correlation_id"),
        )

    def entry(self, *, v2_boundary: bool, v2_reason: str) -> dict[str, Any]:
        return {
            "correlation_id": self.correlation_id,
            "at": self.at.isoformat(),
            "phase_change": self.phase_change,
            "delta_user_seconds": self.delta_user_seconds,
            "phase_source": self.phase_source,
            "boundary_score": self.boundary_score,
            "is_command": self.is_command,
            "legacy_close_reason": self.legacy_close_reason,
            "initiated_by": self.initiated_by,
            # Orion's deeper reply names the turn it goes on from.
            **({"parent_correlation_id": self.parent_correlation_id} if self.parent_correlation_id else {}),
            "v2_boundary": v2_boundary,
            "v2_reason": v2_reason,
        }


def _entries(row: Any) -> list[dict[str, Any]]:
    turns = json.loads(row["turns"]) if row["turns"] else []
    return [t for t in turns if isinstance(t, dict)] if isinstance(turns, list) else []


def _juniper_turns(turns: list[Any]) -> int:
    return sum(1 for t in turns if isinstance(t, dict) and not t.get("is_command")
               and t.get("initiated_by", "juniper") != "orion")


def episode_boundary(turns: list[Any], shadow: "ShadowTurn", gap_sec: float, settings) -> tuple[bool, str]:
    """Rule 3, plus where Orion's own messages fall (2026-10-09):

    * an Orion turn closes the open episode only after MEMORY_EPISODE_ORION_CLOSE_GAP_SEC of
      silence; otherwise it joins the conversation it follows;
    * a Juniper turn joins an episode that holds only Orion's messages when it arrives within
      MEMORY_EPISODE_ORION_REPLY_WINDOW_SEC of the last one: she is answering Orion, even though
      her own phase stamp (measured from HER last turn) says long_gap;
    * everything else is Rule 3 unchanged.
    """
    if shadow.initiated_by == "orion":
        if gap_sec >= float(settings.MEMORY_EPISODE_ORION_CLOSE_GAP_SEC):
            return True, "v2:orion_after_silence"
        return False, "v2:orion_joins"
    orion_only = bool(turns) and _juniper_turns(turns) == 0 and any(
        isinstance(t, dict) and t.get("initiated_by") == "orion" for t in turns)
    if orion_only and gap_sec <= float(settings.MEMORY_EPISODE_ORION_REPLY_WINDOW_SEC):
        return False, "v2:reply_to_orion"
    return rule3_boundary(phase=shadow.phase_change, boundary_score=shadow.boundary_score,
                          gap_sec=gap_sec, settings=settings)


def build_closed_event(
    *,
    episode_id: str,
    source_platform: Optional[str],
    turns: list[dict[str, Any]],
    started_at: datetime,
    closing: Optional[ShadowTurn],
    close_reason: str,
    closed_at: Optional[datetime] = None,
) -> MemoryEpisodeClosedV1:
    """The close event for an episode, given its turns and the turn that crossed the boundary.

    ``closed_at`` is the closing turn's own time, unless the close happened later: a missed turn
    closes an episode when it is found, and no turn at all closes an episode of missed turns."""
    closed_at = closed_at or closing.at
    real_turns = [t for t in turns if isinstance(t, dict)]
    ended_at = max((_parse_ts(t.get("at")) for t in real_turns if _parse_ts(t.get("at"))), default=started_at)
    commands = sum(1 for t in real_turns if t.get("is_command"))
    orion_only = sum(1 for t in real_turns if not t.get("is_command") and t.get("initiated_by") == "orion")
    juniper = len(real_turns) - commands - orion_only
    status = "skipped" if real_turns and juniper == 0 else "closed"
    # An episode of only Orion's own messages (no reply from Juniper) is not distilled.
    skip_reason = (SKIP_COMMAND_ONLY if not orion_only else SKIP_NO_JUNIPER_TURN) if status == "skipped" else None
    return MemoryEpisodeClosedV1(
        episode_id=episode_id,
        source_platform=source_platform,
        started_at=started_at,
        ended_at=ended_at,
        closed_at=closed_at,
        turn_ids=[str(t.get("correlation_id")) for t in real_turns],
        juniper_turn_count=juniper,
        command_turn_count=commands,
        close_reason=close_reason,
        phase_at_close=closing.phase_change if closing is not None else None,
        boundary_score_at_close=closing.boundary_score if closing is not None else None,
        close_lag_sec=max(0.0, (closed_at - ended_at).total_seconds()),
        closing_turn_id=closing.correlation_id if closing is not None else None,
        episode_status=status,  # type: ignore[arg-type]
        skip_reason=skip_reason,
    )


class EpisodeShadowStore:
    """Postgres-backed shadow episodes, one open episode per source_platform."""

    def __init__(self, pool, settings):
        self._pool = pool
        self._settings = settings

    async def observe_turn(
        self,
        turn: MemoryTurnPersistedV1,
        scores: dict[str, Any],
        *,
        legacy_close_reason: Optional[str],
        arrived_at: Optional[datetime] = None,
    ) -> Optional[MemoryEpisodeClosedV1]:
        """Apply Rule 3 to one arriving turn. Returns the close event if an episode closed."""
        shadow = ShadowTurn.from_turn(
            turn,
            scores,
            arrived_at=arrived_at or datetime.now(timezone.utc),
            legacy_close_reason=legacy_close_reason,
        )
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(_TRACKER_LOCK_SQL)
                return await self._observe(
                    conn, shadow, turn.source_platform, await self._open_row(conn, turn.source_platform)
                )

    async def _observe(
        self, conn, shadow: ShadowTurn, platform: Optional[str], row, *, closed_at: Optional[datetime] = None
    ) -> Optional[MemoryEpisodeClosedV1]:
        """``observe_turn`` inside the caller's transaction, with the open episode already read."""
        if row is None:
            await self._open(conn, [shadow.entry(v2_boundary=False, v2_reason="v2:first_turn")], platform)
            return None
        turns = _entries(row)
        if any(t.get("correlation_id") == shadow.correlation_id for t in turns):
            return None  # duplicate publish of a turn already placed
        if await self._in_closed_episode(conn, shadow.correlation_id):
            # Orion turns skip the window dedup, and a turn placed by place_missed_turns is in no
            # window, so a late copy of either must not land in a second episode.
            return None
        gap = (shadow.at - _as_utc(row["last_turn_at"])).total_seconds()
        is_boundary, reason = episode_boundary(turns, shadow, gap, self._settings)
        entry = shadow.entry(v2_boundary=is_boundary, v2_reason=reason)
        if not is_boundary:
            await self._set_turns(conn, row["episode_id"], turns + [entry])
            return None
        return await self._close_and_reopen(
            conn, row, platform, before=turns, after=[entry], closing=shadow, reason=reason, closed_at=closed_at
        )

    async def _set_turns(self, conn, episode_id: str, turns: list[dict[str, Any]]) -> None:
        await conn.execute(
            """
            UPDATE memory_episode_shadow
            SET turns = $2::jsonb, started_at = LEAST(started_at, $3), last_turn_at = GREATEST(last_turn_at, $4)
            WHERE episode_id = $1
            """,
            episode_id,
            json.dumps(turns),
            _parse_ts(turns[0].get("at")),
            _parse_ts(turns[-1].get("at")),
        )

    async def _close_and_reopen(
        self, conn, row, platform: Optional[str], *, before: list[dict[str, Any]], after: list[dict[str, Any]],
        closing: ShadowTurn, reason: str, closed_at: Optional[datetime] = None,
    ) -> MemoryEpisodeClosedV1:
        """Close the open episode with the turns ``before`` and open the next one with ``after``."""
        event = build_closed_event(
            episode_id=row["episode_id"],
            source_platform=platform,
            turns=before,
            started_at=_as_utc(row["started_at"]),
            closing=closing,
            close_reason=reason,
            closed_at=closed_at,
        )
        await conn.execute(
            """
            UPDATE memory_episode_shadow
            SET status = 'closed', episode_status = $2, skip_reason = $3,
                closed_at = $4, closing_correlation_id = $5, close_reason = $6,
                phase_at_close = $7, boundary_score_at_close = $8, close_lag_sec = $9,
                juniper_turn_count = $10, command_turn_count = $11,
                turns = $12::jsonb, last_turn_at = $13
            WHERE episode_id = $1
            """,
            event.episode_id,
            event.episode_status,
            event.skip_reason,
            event.closed_at,
            event.closing_turn_id,
            event.close_reason,
            event.phase_at_close,
            event.boundary_score_at_close,
            event.close_lag_sec,
            event.juniper_turn_count,
            event.command_turn_count,
            json.dumps(before),
            event.ended_at,
        )
        await self._open(conn, after, platform)
        return event

    async def _open_row(self, conn, platform: Optional[str]):
        return await conn.fetchrow(
            """
            SELECT episode_id, turns, started_at, last_turn_at
            FROM memory_episode_shadow
            WHERE status = 'open' AND source_platform IS NOT DISTINCT FROM $1
            ORDER BY started_at ASC
            LIMIT 1
            FOR UPDATE
            """,
            platform,
        )

    async def _in_closed_episode(self, conn, correlation_id: str) -> bool:
        return bool(
            await conn.fetchval(
                """
                SELECT 1 FROM memory_episode_shadow
                WHERE status = 'closed' AND closed_at > now() - interval '3 days'
                  AND turns @> $1::jsonb
                LIMIT 1
                """,
                json.dumps([{"correlation_id": correlation_id}]),
            )
        )

    async def place_missed_turns(
        self, missed: list[tuple[MemoryTurnPersistedV1, dict[str, Any]]]
    ) -> list[MemoryEpisodeClosedV1]:
        """Put turns the live path never saw into episodes. Returns the episodes this closed.

        ``missed`` is [(turn, scores)], each turn with its own ``created_at``. Oldest first:

        * newer than the open episode's last turn: judged exactly as if it had just arrived;
        * inside the open episode: put there in time order, or, when the boundary rule says it
          starts something new, the episode is split at it;
        * older than the open episode: the episode it belonged beside is closed and probably already
          distilled, so these turns get their own closed episode(s), split by the same rule. The
          exception is a group the open episode's first turn would have joined (Orion's message was
          missed, Juniper's reply was not): that group goes to the front of the open episode.
        """
        closed: list[MemoryEpisodeClosedV1] = []
        older: dict[Optional[str], list[ShadowTurn]] = {}
        for turn, scores in sorted(missed, key=lambda m: _as_utc(m[0].created_at)):
            platform = turn.source_platform
            try:
                shadow = ShadowTurn.from_turn(
                    turn, scores, arrived_at=_as_utc(turn.created_at), legacy_close_reason=None
                )
                async with self._pool.acquire() as conn:
                    async with conn.transaction():
                        await conn.execute(_TRACKER_LOCK_SQL)
                        row = await self._open_row(conn, platform)
                        if row is not None and shadow.at < _as_utc(row["started_at"]):
                            older.setdefault(platform, []).append(shadow)
                            continue
                        now = datetime.now(timezone.utc)
                        if row is None or shadow.at >= _as_utc(row["last_turn_at"]):
                            event = await self._observe(conn, shadow, platform, row, closed_at=now)
                        else:
                            event = await self._insert_inside(conn, shadow, platform, row, now)
                if event is not None:
                    closed.append(event)
            except Exception:
                logger.exception("memory_missed_turn_place_failed corr=%s", turn.correlation_id)
        for platform, shadows in older.items():
            try:
                closed.extend(await self._place_older(shadows, platform))
            except Exception:
                logger.exception(
                    "memory_missed_turn_place_failed corrs=%s", ",".join(s.correlation_id for s in shadows)
                )
        return closed

    async def _insert_inside(
        self, conn, shadow: ShadowTurn, platform: Optional[str], row, now: datetime
    ) -> Optional[MemoryEpisodeClosedV1]:
        turns = _entries(row)
        if any(t.get("correlation_id") == shadow.correlation_id for t in turns):
            return None
        before = [t for t in turns if (_parse_ts(t.get("at")) or shadow.at) <= shadow.at]
        after = [t for t in turns if (_parse_ts(t.get("at")) or shadow.at) > shadow.at]
        is_boundary, reason = False, "v2:first_turn"
        if before:
            gap = (shadow.at - (_parse_ts(before[-1].get("at")) or shadow.at)).total_seconds()
            is_boundary, reason = episode_boundary(before, shadow, gap, self._settings)
        rest = [shadow.entry(v2_boundary=is_boundary, v2_reason=reason), *after]
        if not is_boundary:
            await self._set_turns(conn, row["episode_id"], before + rest)
            return None
        return await self._close_and_reopen(
            conn, row, platform, before=before, after=rest, closing=shadow, reason=reason, closed_at=now
        )

    async def _place_older(
        self, shadows: list[ShadowTurn], platform: Optional[str]
    ) -> list[MemoryEpisodeClosedV1]:
        events: list[MemoryEpisodeClosedV1] = []
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(_TRACKER_LOCK_SQL)
                groups: list[list[dict[str, Any]]] = []
                last_at = shadows[0].at
                for shadow in shadows:
                    if await self._in_closed_episode(conn, shadow.correlation_id):
                        continue
                    is_boundary, reason = False, "v2:first_turn"
                    if groups:
                        gap = (shadow.at - last_at).total_seconds()
                        is_boundary, reason = episode_boundary(groups[-1], shadow, gap, self._settings)
                    if is_boundary or not groups:
                        groups.append([])
                    groups[-1].append(shadow.entry(v2_boundary=is_boundary, v2_reason=reason))
                    last_at = shadow.at
                row = await self._open_row(conn, platform)
                if groups and row is not None:
                    open_turns = _entries(row)
                    first = ShadowTurn.from_entry(open_turns[0], at=_as_utc(row["started_at"]))
                    gap = (first.at - last_at).total_seconds()
                    is_boundary, reason = episode_boundary(groups[-1], first, gap, self._settings)
                    if not is_boundary:
                        open_turns[0] = first.entry(v2_boundary=False, v2_reason=reason)
                        await self._set_turns(conn, row["episode_id"], groups.pop() + open_turns)
                now = datetime.now(timezone.utc)
                for turns in groups:
                    event = build_closed_event(
                        episode_id=str(uuid4()),
                        source_platform=platform,
                        turns=turns,
                        started_at=_parse_ts(turns[0]["at"]) or now,
                        closing=None,
                        closed_at=now,
                        close_reason=CLOSE_MISSED_TURN,
                    )
                    await conn.execute(
                        """
                        INSERT INTO memory_episode_shadow
                          (episode_id, source_platform, status, episode_status, skip_reason, boundary_rule,
                           turns, started_at, last_turn_at, closed_at, close_reason, close_lag_sec,
                           juniper_turn_count, command_turn_count)
                        VALUES ($1, $2, 'closed', $3, $4, 'v2', $5::jsonb, $6, $7, $8, $9, $10, $11, $12)
                        """,
                        event.episode_id,
                        platform,
                        event.episode_status,
                        event.skip_reason,
                        json.dumps(turns),
                        event.started_at,
                        event.ended_at,
                        event.closed_at,
                        event.close_reason,
                        event.close_lag_sec,
                        event.juniper_turn_count,
                        event.command_turn_count,
                    )
                    events.append(event)
        return events

    async def _open(self, conn, turns: list[dict[str, Any]], platform: Optional[str]) -> None:
        await conn.execute(
            """
            INSERT INTO memory_episode_shadow
              (episode_id, source_platform, status, boundary_rule, turns, started_at, last_turn_at)
            VALUES ($1, $2, 'open', 'v2', $3::jsonb, $4, $5)
            """,
            str(uuid4()),
            platform,
            json.dumps(turns),
            _parse_ts(turns[0].get("at")),
            _parse_ts(turns[-1].get("at")),
        )

    async def mark_published(self, episode_id: str) -> None:
        await self._pool.execute(
            "UPDATE memory_episode_shadow SET closed_event_published_at = now() WHERE episode_id = $1",
            episode_id,
        )

    async def unpublished_closed(self, *, limit: int = 5) -> list[MemoryEpisodeClosedV1]:
        """Closed episodes whose event never went out (bus down at close time)."""
        rows = await self._pool.fetch(
            """
            SELECT * FROM memory_episode_shadow
            WHERE status = 'closed' AND closed_event_published_at IS NULL
            ORDER BY closed_at ASC
            LIMIT $1
            """,
            int(limit),
        )
        return [event_from_row(dict(r)) for r in rows]


def event_from_row(row: dict[str, Any]) -> MemoryEpisodeClosedV1:
    turns = row.get("turns")
    turns = json.loads(turns) if isinstance(turns, str) else (turns or [])
    ends = [_parse_ts(t.get("at")) for t in turns if isinstance(t, dict)]
    ends = [e for e in ends if e is not None]
    started = _as_utc(row["started_at"])
    return MemoryEpisodeClosedV1(
        episode_id=row["episode_id"],
        source_platform=row.get("source_platform"),
        started_at=started,
        ended_at=max(ends, default=started),
        closed_at=_as_utc(row["closed_at"]),
        turn_ids=[str(t.get("correlation_id")) for t in turns if isinstance(t, dict)],
        juniper_turn_count=int(row.get("juniper_turn_count") or 0),
        command_turn_count=int(row.get("command_turn_count") or 0),
        close_reason=str(row.get("close_reason") or ""),
        phase_at_close=row.get("phase_at_close"),
        boundary_score_at_close=row.get("boundary_score_at_close"),
        close_lag_sec=row.get("close_lag_sec"),
        closing_turn_id=row.get("closing_correlation_id"),
        episode_status=row.get("episode_status") or "closed",
        skip_reason=row.get("skip_reason"),
    )
