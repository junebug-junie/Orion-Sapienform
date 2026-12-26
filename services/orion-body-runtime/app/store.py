"""Local durable store on the Pi: event outbox + action dedupe.

One SQLite file (default /data/body.sqlite, a named Docker volume) so it
survives container restarts and Hermes reboots.

Outbox: every body event is written here first, then a pump publishes it to
the bus. Bus or network down -> rows wait. Heartbeat rows are marked
droppable: when they are older than HEARTBEAT_MAX_AGE_S at send time they are
discarded instead of replayed, so a reconnect does not flood readers with old
idle beats. Change events and drive outcomes are never droppable.

Durable acknowledgement (Phase 4 §4.2): a row that needs an ack (an outcome, or
a state row the runtime marked with change_kind) is done only when sql-writer's
PhysicalBodyStoredV1 ack names it (acked_at set). Until then it is republished
with backoff (60 s, doubling, capped at 1 h), never pruned by age, and counts
against OUTBOX_MAX_UNSENT. Rows that need no ack (heartbeats, publish-only
change states, or every row with ORION_BODY_REQUIRE_DURABLE_ACK=0) are done the
moment PUBLISH returns. Postgres is the real durability: sql-writer inserts are
idempotent, so a republish is always safe.

Actions: every motion request's action_id is recorded with its terminal
status for at least DEDUPE_WINDOW_S. A repeated action_id is refused.

Leases (Phase 6): the Orion session lease is minted on the Pi and kept here,
so a restart can end a lease that was still open (runtime_restart) and a
request that names an old lease is answered lease_ended, not lease_unknown.
A blank store holds no lease: every Orion request is refused until a new arm.
That is what replaced the Phase 2 blank-store dedupe rule.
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
SENT_RETENTION_S = 24 * 3600  # done rows are pruned this long after acked_at
RETRY_BASE_S = 60.0
RETRY_MAX_S = 3600.0
# 60 * 2**6 = 3840 > RETRY_MAX_S, so the shift never needs to go past 6.
_RETRY_SHIFT_CAP = 6
OUTCOME_CHANNEL_NAME = "orion:physical_body:outcome"


def retry_delay_s(attempts: int) -> float:
    """Wait after the attempts-th send before the next republish: 60, 120, 240 ... capped at 3600."""
    n = max(1, int(attempts))
    return min(RETRY_MAX_S, RETRY_BASE_S * (1 << min(n - 1, _RETRY_SHIFT_CAP)))


@dataclass(frozen=True)
class OutboxRow:
    rowid: int
    event_id: str
    channel: str
    body: str
    created_at: float
    droppable: bool
    needs_ack: bool = False
    attempts: int = 0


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
            CREATE TABLE IF NOT EXISTS leases (
              lease_id TEXT PRIMARY KEY,
              who TEXT NOT NULL,
              status TEXT NOT NULL,
              armed_at REAL NOT NULL,
              live_at REAL,
              expires_at REAL NOT NULL,
              moves_used INTEGER NOT NULL DEFAULT 0,
              moves_max INTEGER NOT NULL,
              ended_reason TEXT,
              ended_at REAL,
              uno_session TEXT
            );
            """
        )
        self._migrate_ack_columns()

    def _migrate_ack_columns(self) -> None:
        """Phase 4: add ack columns to an existing outbox file in place (idempotent)."""
        cols = {r[1] for r in self._db.execute("PRAGMA table_info(outbox)").fetchall()}
        added = False
        for name, ddl in (
            ("acked_at", "ALTER TABLE outbox ADD COLUMN acked_at REAL"),
            ("attempts", "ALTER TABLE outbox ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0"),
            ("needs_ack", "ALTER TABLE outbox ADD COLUMN needs_ack INTEGER NOT NULL DEFAULT 0"),
        ):
            if name not in cols:
                self._db.execute(ddl)
                added = True
        if added:
            # Rows already sent before acks existed are history: done, never republished.
            # Outcomes still waiting to send are the record of a drive: they wait for an ack.
            self._db.execute("UPDATE outbox SET acked_at = sent_at, attempts = 1 "
                             "WHERE sent_at IS NOT NULL AND acked_at IS NULL")
            self._db.execute("UPDATE outbox SET needs_ack = 1 WHERE sent_at IS NULL AND channel = ?",
                             (OUTCOME_CHANNEL_NAME,))
        self._db.execute("CREATE INDEX IF NOT EXISTS outbox_unacked ON outbox(acked_at, needs_ack, sent_at)")
    # --- meta -----------------------------------------------------------
    def _meta_get(self, k: str) -> Optional[str]:
        row = self._db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def _meta_add(self, k: str, n: int) -> None:
        cur = int(self._meta_get(k) or 0)
        self._db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (k, str(cur + n)))

    def meta_get(self, k: str) -> Optional[str]:
        with self._lock:
            return self._meta_get(k)

    def meta_set(self, k: str, v: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (k, str(v)))

    # --- roam: learned pace floors (free roam spec 2026-12-25) ------------------
    _ROAM_FLOOR_PREFIX = "roam_floor:"

    def roam_floors(self) -> dict[str, int]:
        """The lowest speed each pace word is driven at, as the roam driver learned it. {} when nothing
        was learned: the table in orion/embodiment/body_motion_table.py stands."""
        with self._lock:
            rows = self._db.execute("SELECT k, v FROM meta WHERE substr(k, 1, ?) = ?",
                                    (len(self._ROAM_FLOOR_PREFIX), self._ROAM_FLOOR_PREFIX)).fetchall()
        out: dict[str, int] = {}
        for k, v in rows:
            try:
                out[k[len(self._ROAM_FLOOR_PREFIX):]] = int(v)
            except ValueError:
                continue
        return out

    def save_roam_floor(self, pace: str, speed: int) -> None:
        self.meta_set(self._ROAM_FLOOR_PREFIX + pace, str(int(speed)))

    def clear_roam_floors(self, pace: Optional[str] = None) -> int:
        """Drop one learned floor, or all of them. Returns how many there were."""
        with self._lock:
            if pace is not None:
                return max(0, self._db.execute("DELETE FROM meta WHERE k = ?", (self._ROAM_FLOOR_PREFIX + pace,)).rowcount)
            cur = self._db.execute("DELETE FROM meta WHERE substr(k, 1, ?) = ?",
                                   (len(self._ROAM_FLOOR_PREFIX), self._ROAM_FLOOR_PREFIX))
            return max(0, cur.rowcount)

    # --- roam: the roam that is running ------------------------------------------
    _OPEN_ROAM_KEY = "open_roam"

    def open_roam(self) -> Optional[str]:
        """What is needed to close the roam that was running when the daemon died (JSON). None: no roam
        was running. Written at the start of a roam and with each segment, never more often."""
        return self.meta_get(self._OPEN_ROAM_KEY)

    def _set_open_roam(self, record: Optional[str]) -> None:
        if record is None:
            self._db.execute("DELETE FROM meta WHERE k = ?", (self._OPEN_ROAM_KEY,))
        else:
            self._db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (self._OPEN_ROAM_KEY, record))

    def save_open_roam(self, record: Optional[str]) -> None:
        with self._lock:
            self._set_open_roam(record)

    def enqueue_segment(self, event_id: str, channel: str, body: str, *, needs_ack: bool,
                        open_roam: Optional[str], now: Optional[float] = None) -> bool:
        """Queue one roam segment and set (or, with None, clear) the open roam record in ONE transaction.
        So a crash can not leave a roam that is both ended in the outbox and still open here."""
        ts = time.time() if now is None else now
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                inserted = self._enqueue(event_id, channel, body, False, needs_ack, ts)
                self._set_open_roam(open_roam)
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            return inserted

    def outcome_rows(self, action_id: str) -> list[tuple[str, str]]:
        """(event_id, body) of every outcome row of one action still in the outbox, oldest first.
        Done rows are pruned 24 h after their ack, so an older action has none."""
        prefix = f"pbo-{action_id}-"
        with self._lock:
            rows = self._db.execute(
                "SELECT event_id, body FROM outbox WHERE channel = ? AND substr(event_id, 1, ?) = ? ORDER BY id ASC",
                (OUTCOME_CHANNEL_NAME, len(prefix), prefix)).fetchall()
        return [(str(r[0]), str(r[1])) for r in rows]

    def dropped_total(self) -> int:
        with self._lock:
            return int(self._meta_get("outbox_dropped") or 0)

    # --- outbox ---------------------------------------------------------
    def enqueue(self, event_id: str, channel: str, body: str, *, droppable: bool = False,
                needs_ack: bool = False, now: Optional[float] = None) -> bool:
        """Insert once. A repeated event_id is ignored (idempotent).

        needs_ack: the row is done only when a durable ack names it (mark_acked).
        A droppable row never needs an ack."""
        ts = time.time() if now is None else now
        with self._lock:
            return self._enqueue(event_id, channel, body, droppable, needs_ack, ts)

    def _enqueue(self, event_id: str, channel: str, body: str, droppable: bool, needs_ack: bool, ts: float) -> bool:
        """enqueue() for a caller that holds the lock."""
        cur = self._db.execute(
            "INSERT OR IGNORE INTO outbox(event_id, channel, body, created_at, droppable, needs_ack) "
            "VALUES(?, ?, ?, ?, ?, ?)",
            (event_id, channel, body, ts, 1 if droppable else 0, 1 if (needs_ack and not droppable) else 0),
        )
        inserted = cur.rowcount == 1
        # Not done = never sent, or sent and still waiting for its ack. Both count.
        waiting = self._db.execute("SELECT COUNT(*) FROM outbox WHERE acked_at IS NULL").fetchone()[0]
        over = waiting - OUTBOX_MAX_UNSENT
        if over > 0:
            # Drop heartbeats first, then the oldest state changes. Drive
            # outcomes (the record of what the body did) go last.
            self._db.execute(
                "DELETE FROM outbox WHERE id IN (SELECT id FROM outbox WHERE acked_at IS NULL "
                "ORDER BY droppable DESC, (channel = ?) ASC, id ASC LIMIT ?)",
                (OUTCOME_CHANNEL_NAME, over),
            )
            self._meta_add("outbox_dropped", over)
        return inserted

    _COLS = "id, event_id, channel, body, created_at, droppable, needs_ack, attempts"

    @staticmethod
    def _rows(rows) -> list[OutboxRow]:
        return [OutboxRow(r[0], r[1], r[2], r[3], r[4], bool(r[5]), bool(r[6]), int(r[7] or 0)) for r in rows]

    def pending(self, limit: int = 50) -> list[OutboxRow]:
        """Rows never sent, oldest first."""
        with self._lock:
            rows = self._db.execute(
                f"SELECT {self._COLS} FROM outbox WHERE sent_at IS NULL ORDER BY id ASC LIMIT ?",
                (limit,),
            ).fetchall()
        return self._rows(rows)

    def due_republish(self, now: Optional[float] = None, limit: int = 50) -> list[OutboxRow]:
        """Sent rows still waiting for an ack whose backoff has run out, oldest first."""
        ts = time.time() if now is None else now
        with self._lock:
            rows = self._db.execute(
                f"SELECT {self._COLS} FROM outbox WHERE acked_at IS NULL AND needs_ack = 1 "
                "AND sent_at IS NOT NULL "
                "AND sent_at + MIN(?, ? * (1 << MIN(MAX(attempts, 1) - 1, ?))) <= ? "
                "ORDER BY id ASC LIMIT ?",
                (RETRY_MAX_S, RETRY_BASE_S, _RETRY_SHIFT_CAP, ts, limit),
            ).fetchall()
        return self._rows(rows)

    def unacked_sent(self, after_id: int = 0, limit: int = 200,
                     sent_before: Optional[float] = None) -> list[OutboxRow]:
        """Every sent row still waiting for an ack (reconnect reconciliation), by id.
        sent_before skips rows sent at or after that time (just sent: no need to resend)."""
        cutoff = float("inf") if sent_before is None else sent_before
        with self._lock:
            rows = self._db.execute(
                f"SELECT {self._COLS} FROM outbox WHERE acked_at IS NULL AND needs_ack = 1 "
                "AND sent_at IS NOT NULL AND sent_at < ? AND id > ? ORDER BY id ASC LIMIT ?",
                (cutoff, after_id, limit),
            ).fetchall()
        return self._rows(rows)

    def unsent_count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM outbox WHERE sent_at IS NULL").fetchone()[0])

    def unacked_count(self) -> int:
        """Rows that need a durable ack and have none yet (sent or not)."""
        with self._lock:
            return int(self._db.execute(
                "SELECT COUNT(*) FROM outbox WHERE needs_ack = 1 AND acked_at IS NULL").fetchone()[0])

    def oldest_unacked_created_at(self) -> Optional[float]:
        with self._lock:
            row = self._db.execute(
                "SELECT MIN(created_at) FROM outbox WHERE needs_ack = 1 AND acked_at IS NULL").fetchone()
        return None if row is None or row[0] is None else float(row[0])

    def mark_sent(self, rowid: int, now: Optional[float] = None) -> None:
        """Record one send. A row that needs no ack is done now."""
        ts = time.time() if now is None else now
        with self._lock:
            self._db.execute(
                "UPDATE outbox SET sent_at = ?, attempts = attempts + 1, "
                "acked_at = CASE WHEN needs_ack = 1 THEN acked_at ELSE ? END WHERE id = ?",
                (ts, ts, rowid),
            )

    def mark_acked(self, event_ids, now: Optional[float] = None) -> int:
        """A durable ack names these outbox ids: they are done. Returns rows newly acked."""
        ids = [str(e) for e in event_ids if e]
        if not ids:
            return 0
        ts = time.time() if now is None else now
        n = 0
        with self._lock:
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                marks = ",".join("?" * len(chunk))
                cur = self._db.execute(
                    f"UPDATE outbox SET acked_at = ? WHERE acked_at IS NULL AND event_id IN ({marks})",
                    (ts, *chunk),
                )
                n += max(0, cur.rowcount)
        return n

    def is_acked(self, event_id: str) -> Optional[bool]:
        with self._lock:
            row = self._db.execute("SELECT acked_at FROM outbox WHERE event_id = ?", (event_id,)).fetchone()
        return None if row is None else row[0] is not None

    def drop_stale_heartbeat(self, rowid: int) -> None:
        with self._lock:
            self._db.execute("DELETE FROM outbox WHERE id=? AND droppable=1", (rowid,))

    def prune(self, now: Optional[float] = None) -> None:
        """Delete done rows 24 h after they were acked. A row waiting for an ack is never pruned by age."""
        ts = time.time() if now is None else now
        with self._lock:
            self._db.execute("DELETE FROM outbox WHERE acked_at IS NOT NULL AND acked_at < ?", (ts - SENT_RETENTION_S,))
            self._db.execute("DELETE FROM actions WHERE updated_at < ?", (ts - DEDUPE_WINDOW_S,))
            # An ended lease is kept as long as an action_id, so an old request still reads lease_ended.
            self._db.execute("DELETE FROM leases WHERE status = 'ended' AND ended_at IS NOT NULL AND ended_at < ?",
                             (ts - DEDUPE_WINDOW_S,))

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

    # --- leases (Phase 6 session lease) ------------------------------------
    _LEASE_COLS = ("lease_id", "who", "status", "armed_at", "live_at", "expires_at", "moves_used", "moves_max",
                   "ended_reason", "ended_at", "uno_session")

    def save_lease(self, *, lease_id: str, who: str, status: str, armed_at: float, live_at: Optional[float],
                   expires_at: float, moves_used: int, moves_max: int, ended_reason: Optional[str],
                   ended_at: Optional[float], uno_session: Optional[str]) -> None:
        """Insert or update one lease. An ended lease is never rewritten: it cannot revive."""
        with self._lock:
            self._db.execute(
                "INSERT INTO leases(lease_id, who, status, armed_at, live_at, expires_at, moves_used, moves_max, "
                "ended_reason, ended_at, uno_session) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(lease_id) DO UPDATE SET status=excluded.status, live_at=excluded.live_at, "
                "moves_used=excluded.moves_used, ended_reason=excluded.ended_reason, ended_at=excluded.ended_at "
                "WHERE leases.status != 'ended'",
                (lease_id, who, status, armed_at, live_at, expires_at, moves_used, moves_max, ended_reason,
                 ended_at, uno_session),
            )

    def lease(self, lease_id: str) -> Optional[dict]:
        with self._lock:
            row = self._db.execute(f"SELECT {', '.join(self._LEASE_COLS)} FROM leases WHERE lease_id = ?",
                                   (str(lease_id),)).fetchone()
        return None if row is None else dict(zip(self._LEASE_COLS, row))

    def open_leases(self) -> list[dict]:
        """Leases not ended yet, oldest first. After a restart each of these ends with runtime_restart."""
        with self._lock:
            rows = self._db.execute(f"SELECT {', '.join(self._LEASE_COLS)} FROM leases WHERE status != 'ended' "
                                    "ORDER BY armed_at ASC").fetchall()
        return [dict(zip(self._LEASE_COLS, r)) for r in rows]

    def lease_count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM leases").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._db.close()
