"""Hub's copy of Orion's last known words, and one row for each change of mind (WAY_ROUND_CHANGES_ENABLED).

Contract: docs/superpowers/plans/2026-12-31-way-round-build.md, part 6d. The rules are in orion/curiosity/last_words.py; this file holds
the clock, the list of open turns and the two tables. With the switch off there is no desk, and nothing here runs.

The graph is read at the start and the end of each curiosity run and once an hour. Orion's writes are never waited for, checked or
refused. Orion can also change a belief with `dig belief change`: Hub reads the old words first, and keeps Orion's reason with the change.

Log lines: ``mind_change_compared``, ``mind_change_not_compared`` (why), ``last_words_unreadable``, ``last_words_read_cut``.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from orion.curiosity import last_words as L
from orion.curiosity.mind_change import CHANGE_KINDS
from orion.hub import live_turns

logger = logging.getLogger("orion-hub.mind_changes")

HOURLY = timedelta(hours=1)
#: How long a belief Orion is changing by command is left alone by the other comparisons.
DIG_HOLD = timedelta(minutes=2)
ENDED_KEPT = 2000

LAST_COLUMNS = ("node_key", "label", "node_id", "words", "words_property", "words_sha", "confidence", "status", "times_tested", "run_id",
                "last_run_id")
READ_LAST_SQL = f"SELECT {', '.join(LAST_COLUMNS)}, seen_at, gone_at FROM worldview_last_words"
KEEP_LAST_SQL = f"""
INSERT INTO worldview_last_words ({', '.join(LAST_COLUMNS)}, seen_at)
VALUES ({', '.join(f'${i}' for i in range(1, len(LAST_COLUMNS) + 2))})
ON CONFLICT (node_key) DO UPDATE SET {', '.join(f'{c} = EXCLUDED.{c}' for c in LAST_COLUMNS[1:])}, seen_at = EXCLUDED.seen_at, gone_at = NULL
"""
SEEN_SQL = "UPDATE worldview_last_words SET seen_at = $1 WHERE gone_at IS NULL AND NOT (node_key = ANY($2::text[]))"
GONE_SQL = "UPDATE worldview_last_words SET gone_at = $1 WHERE gone_at IS NULL AND node_key = ANY($2::text[])"
OLDEST_SQL = "SELECT min(seen_at) FROM worldview_last_words WHERE gone_at IS NULL"
CHANGE_COLUMNS = ("change_id", "node_key", "kind", "old_words", "new_words", "old_status", "new_status", "times_tested", "reason", "made_by",
                  "run_id", "between_from", "between_to", "event_ids")
KEEP_CHANGE_SQL = f"""
INSERT INTO mind_change ({', '.join(CHANGE_COLUMNS)})
VALUES ({', '.join(f'${i}' for i in range(1, len(CHANGE_COLUMNS) + 1))}) ON CONFLICT (change_id) DO NOTHING
"""
FIND_CHANGE_SQL = """
SELECT change_id, node_key FROM mind_change WHERE (change_id = $1 OR node_key = $1) AND kind = ANY($2::text[])
ORDER BY created_at DESC, change_id LIMIT 1
"""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class OpenTurns:
    """Which turns were open when. Curiosity runs are told to it; every other turn is read from orion/hub/live_turns.py."""

    def __init__(self, now: Callable[[], datetime] = _utcnow) -> None:
        self._now = now
        self.since = now()  # nobody kept a list before this
        self._runs: dict[str, L.Turn] = {}
        self._ended: deque[L.Turn] = deque()

    def run_opened(self, run_id: str, correlation_id: str) -> None:
        self._runs[correlation_id] = L.Turn(correlation_id, run_id, self._now())

    def run_closed(self, correlation_id: str) -> None:
        turn = self._runs.pop(correlation_id, None)
        if turn is not None:
            self._end(turn)

    def turn_ended(self, live: live_turns.LiveTurn) -> None:
        if live.correlation_id not in self._runs:  # a run's own turn ends inside it
            self._end(self._other(live))

    def run_of(self, correlation_id: str) -> Optional[str]:
        turn = self._runs.get(correlation_id)
        return turn.run_id if turn else None

    def all(self) -> list[L.Turn]:
        others = [self._other(t) for t in live_turns.now_open() if t.correlation_id not in self._runs]
        return [*self._ended, *self._runs.values(), *others]

    def _other(self, live: live_turns.LiveTurn) -> L.Turn:
        return L.Turn(live.correlation_id, None, self._now() - timedelta(seconds=max(0.0, time.monotonic() - live.started_mono)))

    def _end(self, turn: L.Turn) -> None:
        self._ended.append(L.Turn(turn.turn_id, turn.run_id, turn.started_at, self._now()))
        if len(self._ended) > ENDED_KEPT:
            self.since = max(self.since, self._ended.popleft().ended_at)


@dataclass(frozen=True)
class ByCommand:
    """Orion changed this one with `dig belief change`."""

    node_key: str
    turn_id: str
    reason: Optional[str]


class MindChangeDesk:
    def __init__(self, *, reader: Any, pool_provider: Callable[[], Any], now: Callable[[], datetime] = _utcnow) -> None:
        self._reader = reader
        self._pool_provider = pool_provider
        self._now = now
        self._lock = asyncio.Lock()
        self._held: dict[str, datetime] = {}  # node_key -> until: Orion is changing it by command
        self.turns = OpenTurns(now)

    async def hourly(self) -> None:
        """Compare when the last full read is an hour old. Called from the curiosity loop, every few minutes."""
        pool = self._pool_provider()
        if pool is None:
            return
        async with pool.acquire() as conn:
            oldest = await conn.fetchval(OLDEST_SQL)
        if oldest is None or self._now() - oldest >= HOURLY:
            await self.compare("hourly")

    async def compare(self, why: str, *, command: Optional[ByCommand] = None) -> Optional[dict[str, dict[str, Any]]]:
        """Read the graph, keep what it says now, and store one row for each change. node_key -> change row; None when nothing was
        compared."""
        async with self._lock:
            pool = self._pool_provider()
            if self._reader is None or pool is None:
                logger.info("mind_change_not_compared why=%s reason=no_graph_or_pool", why)
                return None
            seen_at = self._now()
            nodes = await asyncio.to_thread(L.read_nodes, self._reader)
            if nodes is None:
                return None
            read_until = self._now()
            held = {k for k, until in self._held.items() if until > read_until and not (command and command.node_key == k)}
            turns = self.turns.all()
            async with pool.acquire() as conn, conn.transaction():
                stored = {r["node_key"]: dict(r) for r in await conn.fetch(READ_LAST_SQL)}
                if empty := L.emptied(stored.values(), nodes):
                    logger.warning("mind_change_not_compared why=%s reason=empty_label labels=%s", why, ",".join(empty))
                    return None
                changes: dict[str, dict[str, Any]] = {}
                keep: list[tuple] = []
                for key, node in nodes.items():
                    if key in held:
                        continue
                    old = stored.get(key)
                    row = L.last_row(node, old)
                    if old is None or old["gone_at"] is not None or any(old[c] != row[c] for c in LAST_COLUMNS):
                        keep.append((*(row[c] for c in LAST_COLUMNS), seen_at))
                    change = L.change_between(old, row) if old else None
                    if change is not None:
                        changes[key] = self._row(node, old, row, change, turns, read_until, command)
                gone = [k for k, r in stored.items() if r["gone_at"] is None and k not in nodes and k not in held]
                for key in gone:
                    node, row, change = L.gone_from(stored[key])
                    changes[key] = self._row(node, stored[key], row, change, turns, read_until, command)
                if keep:
                    await conn.executemany(KEEP_LAST_SQL, keep)
                if changes:
                    await conn.executemany(KEEP_CHANGE_SQL, [tuple(c[k] for k in CHANGE_COLUMNS) for c in changes.values()])
                if gone:
                    await conn.execute(GONE_SQL, read_until, gone)
                await conn.execute(SEEN_SQL, seen_at, sorted(held))
        logger.info("mind_change_compared why=%s nodes=%s first_seen=%s changed=%s unknown_hand=%s gone=%s", why, len(nodes),
                    sum(k not in stored for k in nodes), len(changes), sum(c["made_by"] == "unknown" for c in changes.values()), len(gone))
        return changes

    def _row(self, node: L.NodeNow, old: dict[str, Any], row: dict[str, Any], change: L.Change, turns: list[L.Turn], read_until: datetime,
             command: Optional[ByCommand]) -> dict[str, Any]:
        since = old["gone_at"] or old["seen_at"]
        if command and command.node_key == node.key:
            run_id, made_by, reason = self.turns.run_of(command.turn_id), "orion_dig", command.reason
            event_ids = [f"correlation:{command.turn_id}"]
        else:
            run_id = L.run_behind(node, old, turns, between_from=since, between_to=read_until, watching_since=self.turns.since)
            made_by, reason, event_ids = ("run" if run_id else "unknown"), None, []
        if run_id:
            event_ids.append(f"curiosity_run:{run_id}")
        return {
            "change_id": L.change_id(node.key, old, row), "node_key": node.key, "kind": change.kind, "old_words": change.old_words,
            "new_words": change.new_words, "old_status": change.old_status, "new_status": change.new_status, "times_tested": node.times_tested,
            "reason": reason, "made_by": made_by, "run_id": run_id, "between_from": since, "between_to": read_until,
            "event_ids": event_ids,
        }

    # --- Orion's own command ---------------------------------------------------------------------------------------------------

    async def begin(self, node_key: str) -> Optional[dict[str, Any]]:
        """What it says now, and where its sentence stands. None: there is no such belief, finding or concept. Raises when the graph or
        the store cannot be read: without the old words nothing is started."""
        if await self.compare("before_command") is None:
            raise RuntimeError("the graph could not be read whole")
        async with self._pool_provider().acquire() as conn:
            row = await conn.fetchrow(READ_LAST_SQL + " WHERE node_key = $1 AND gone_at IS NULL", node_key)
        if row is None:
            return None
        self._held[node_key] = self._now() + DIG_HOLD
        return {"node_key": node_key, "label": row["label"], "node_id": row["node_id"], "words": row["words"],
                "property": row["words_property"] or L.LABELS[row["label"]][1][0]}

    async def done(self, command: ByCommand) -> Optional[dict[str, Any]]:
        """Store the change Orion just made. None: the graph says the same as before."""
        try:
            changes = await self.compare("command", command=command)
        finally:
            self._held.pop(command.node_key, None)
        if changes is None:
            raise RuntimeError("the graph could not be read whole")
        return changes.get(command.node_key)

    async def add_reason(self, target: str, reason: str, turn_id: str) -> Optional[str]:
        """Keep why, for a change that is stored already (its id, or the belief's: then the newest). Its id, or None: no such change."""
        async with self._pool_provider().acquire() as conn:
            found = await conn.fetchrow(FIND_CHANGE_SQL, target, list(CHANGE_KINDS))
            if found is None:
                return None
            at, about = self._now(), f"mind_change:{found['change_id']}"
            run_id = self.turns.run_of(turn_id)
            own = "mr_" + hashlib.sha256(f"{about}|{turn_id}|{reason}".encode()).hexdigest()[:24]
            values = {"change_id": own, "node_key": found["node_key"], "kind": "reason_added", "reason": reason, "made_by": "orion_dig",
                      "run_id": run_id, "between_from": at, "between_to": at, "event_ids": [about, f"correlation:{turn_id}"]}
            await conn.execute(KEEP_CHANGE_SQL, *(values.get(c) for c in CHANGE_COLUMNS))
        return str(found["change_id"])
