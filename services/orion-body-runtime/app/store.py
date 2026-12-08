"""Local durable store on the Pi: event outbox + action dedupe.

One SQLite file (default /data/body.sqlite, a named Docker volume) so it
survives container restarts and Hermes reboots.

Outbox: every body event is written here first, then a pump publishes it to
the bus. Bus or network down -> rows wait. Heartbeat rows are marked
droppable: when they are older than HEARTBEAT_MAX_AGE_S at send time they are
discarded instead of replayed, so a reconnect does not flood readers with old
idle beats. Change events and drive outcomes are never droppable.

Durable acknowledgement: a row is marked sent when PUBLISH succeeds. A
SQL-writer ack is Phase 4; until then delivery is at-least-once to whoever is
subscribed at publish time (UNVERIFIED beyond that).

Actions: every motion request's action_id is recorded with its terminal
status for at least DEDUPE_WINDOW_S. A repeated action_id is refused.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

DEDUPE_WINDOW_S = 24 * 3600
HEARTBEAT_MAX_AGE_S = 10.0
OUTBOX_MAX_UNSENT = 20000
SENT_RETENTION_S = 24 * 3600
OUTCOME_CHANNEL_NAME = "orion:physical_body:outcome"


@dataclass(frozen=True)
class OutboxRow:
    rowid: int
    event_id: str
    channel: str
    body: str
    created_at: float
    droppable: bool


class BodyStore:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS outbox (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              event_id TEXT NOT NULL UNIQUE,
              channel TEXT NOT NULL,
              body TEXT NOT NULL,
              created_at REAL NOT NULL,
              droppable INTEGER NOT NULL DEFAULT 0,
              sent_at REAL
            );
            CREATE INDEX IF NOT EXISTS outbox_unsent ON outbox(sent_at, id);
            CREATE TABLE IF NOT EXISTS actions (
              action_id TEXT PRIMARY KEY,
              source TEXT NOT NULL,
              status TEXT NOT NULL,
              created_at REAL NOT NULL,
              updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);
            """
        )

    # --- meta -----------------------------------------------------------
    def _meta_get(self, k: str) -> Optional[str]:
        row = self._db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def _meta_add(self, k: str, n: int) -> None:
        cur = int(self._meta_get(k) or 0)
        self._db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (k, str(cur + n)))

    def dropped_total(self) -> int:
        with self._lock:
            return int(self._meta_get("outbox_dropped") or 0)

    # --- outbox ---------------------------------------------------------
    def enqueue(self, event_id: str, channel: str, body: str, *, droppable: bool = False,
                now: Optional[float] = None) -> bool:
        """Insert once. A repeated event_id is ignored (idempotent)."""
        ts = time.time() if now is None else now
        with self._lock:
            cur = self._db.execute(
                "INSERT OR IGNORE INTO outbox(event_id, channel, body, created_at, droppable) "
                "VALUES(?, ?, ?, ?, ?)",
                (event_id, channel, body, ts, 1 if droppable else 0),
            )
            inserted = cur.rowcount == 1
            unsent = self._db.execute("SELECT COUNT(*) FROM outbox WHERE sent_at IS NULL").fetchone()[0]
            over = unsent - OUTBOX_MAX_UNSENT
            if over > 0:
                # Drop heartbeats first, then the oldest state changes. Drive
                # outcomes (the record of what the body did) go last.
                self._db.execute(
                    "DELETE FROM outbox WHERE id IN (SELECT id FROM outbox WHERE sent_at IS NULL "
                    "ORDER BY droppable DESC, (channel = ?) ASC, id ASC LIMIT ?)",
                    (OUTCOME_CHANNEL_NAME, over),
                )
                self._meta_add("outbox_dropped", over)
            return inserted

    def pending(self, limit: int = 50) -> list[OutboxRow]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, event_id, channel, body, created_at, droppable FROM outbox "
                "WHERE sent_at IS NULL ORDER BY id ASC LIMIT ?",
                (limit,),
            ).fetchall()
        return [OutboxRow(r[0], r[1], r[2], r[3], r[4], bool(r[5])) for r in rows]

    def unsent_count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM outbox WHERE sent_at IS NULL").fetchone()[0])

    def mark_sent(self, rowid: int, now: Optional[float] = None) -> None:
        with self._lock:
            self._db.execute("UPDATE outbox SET sent_at=? WHERE id=?", (time.time() if now is None else now, rowid))

    def drop_stale_heartbeat(self, rowid: int) -> None:
        with self._lock:
            self._db.execute("DELETE FROM outbox WHERE id=? AND droppable=1", (rowid,))

    def prune(self, now: Optional[float] = None) -> None:
        ts = time.time() if now is None else now
        with self._lock:
            self._db.execute("DELETE FROM outbox WHERE sent_at IS NOT NULL AND sent_at < ?", (ts - SENT_RETENTION_S,))
            self._db.execute("DELETE FROM actions WHERE updated_at < ?", (ts - DEDUPE_WINDOW_S,))

    # --- actions (dedupe) -----------------------------------------------
    def action_status(self, action_id: str) -> Optional[str]:
        with self._lock:
            row = self._db.execute("SELECT status FROM actions WHERE action_id=?", (action_id,)).fetchone()
        return row[0] if row else None

    def record_action(self, action_id: str, source: str, status: str, now: Optional[float] = None) -> None:
        ts = time.time() if now is None else now
        with self._lock:
            self._db.execute(
                "INSERT INTO actions(action_id, source, status, created_at, updated_at) VALUES(?, ?, ?, ?, ?) "
                "ON CONFLICT(action_id) DO UPDATE SET status=excluded.status, updated_at=excluded.updated_at",
                (action_id, source, status, ts, ts),
            )

    def action_count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM actions").fetchone()[0])

    def mark_dedupe_synced(self, now: Optional[float] = None) -> None:
        """Called when an authority sync completes (Phase 4: PostgreSQL)."""
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO meta(k, v) VALUES('dedupe_synced_at', ?)",
                (str(time.time() if now is None else now),),
            )

    def dedupe_known(self) -> bool:
        """False when the local dedupe store is blank and was never synced
        (fresh SD card / reflash). Orion motion must not trust a blank store."""
        with self._lock:
            synced = self._meta_get("dedupe_synced_at") is not None
            n = int(self._db.execute("SELECT COUNT(*) FROM actions").fetchone()[0])
        return synced or n > 0

    def close(self) -> None:
        with self._lock:
            self._db.close()
