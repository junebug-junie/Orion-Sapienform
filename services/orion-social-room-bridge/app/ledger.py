"""Orion's ledger of outside threads: what was said in each, what is still owed an answer, and which lane has it.

Design: docs/superpowers/specs/2026-12-31-callsyne-threads-design.md. Pure: no I/O and no clock of its own, every time is
passed in. The permanent record is ``external_room_messages``; after a restart ``restore`` rebuilds this from its rows.

One thread has one claim, so it never has two turns at once. A message that comes while its thread is being answered stays
owed for the next turn.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Deque, Dict, Iterable, List, Literal, Mapping, Optional, Sequence

from orion.schemas.social_bridge import CallSyneRoomMessageV1

logger = logging.getLogger("orion-social-room-bridge")

Lane = Literal["chat", "deep"]
MAX_ATTEMPTS = 2


@dataclass
class Line:
    """One thing said in a thread. ``by_orion``: Orion's own posted reply."""

    text: str
    at: str
    who: str = ""
    message_id: str = ""
    by_orion: bool = False


@dataclass
class Owed:
    message: CallSyneRoomMessageV1
    since: float
    extras: Dict[str, Any] = field(default_factory=dict)
    attempts: int = 0


@dataclass
class Thread:
    key: str
    platform: str
    room_id: str
    thread_id: Optional[str]
    lines: Deque[Line]
    owed: Dict[str, Owed] = field(default_factory=dict)
    claimed_by: Optional[Lane] = None
    not_before: float = 0.0

    @property
    def waiting_since(self) -> Optional[float]:
        return min((o.since for o in self.owed.values()), default=None)


@dataclass(frozen=True)
class Taken:
    """What one turn answers: the messages owed when it started, and what was said in the thread besides them."""

    key: str
    owed: List[Owed]
    history: List[Line]

    @property
    def ids(self) -> List[str]:
        return [o.message.message_id for o in self.owed]


def thread_key(message: CallSyneRoomMessageV1) -> str:
    return f"{message.platform}:{message.room_id}:{message.thread_id or 'room'}"


def _who(message: CallSyneRoomMessageV1) -> str:
    return str(message.sender_name or message.sender_id or "someone")


class Ledger:
    def __init__(self, *, max_lines: int = 20, keep_sec: float = 48 * 3600.0) -> None:
        self._max_lines = max(1, int(max_lines))
        self._keep_sec = float(keep_sec)
        self._threads: Dict[str, Thread] = {}
        self._seen: Dict[str, float] = {}
        self._done: set[str] = set()        # answered or skipped before the last restart

    # -- which messages are known ----------------------------------------------------------------

    @staticmethod
    def _seen_key(platform: str, room_id: str, message_id: str) -> str:
        return f"{platform}:{room_id}:{message_id}"

    def first_sight(self, message: CallSyneRoomMessageV1, *, now: float) -> bool:
        """True once per message id. It marks the id at once, so two deliveries at the same moment give one turn."""
        self._seen = {k: at for k, at in self._seen.items() if now - at <= self._keep_sec}
        key = self._seen_key(message.platform, message.room_id, message.message_id)
        if key in self._seen:
            return False
        self._seen[key] = now
        return True

    def forget(self, message: CallSyneRoomMessageV1) -> None:
        """Taking the message in failed: a resend must count as new."""
        self._seen.pop(self._seen_key(message.platform, message.room_id, message.message_id), None)

    # -- what was said ---------------------------------------------------------------------------

    def _thread(self, message: CallSyneRoomMessageV1) -> Thread:
        key = thread_key(message)
        if key not in self._threads:
            self._threads[key] = Thread(key=key, platform=message.platform, room_id=message.room_id,
                                        thread_id=message.thread_id, lines=deque(maxlen=self._max_lines))
        return self._threads[key]

    def add_inbound(self, message: CallSyneRoomMessageV1, *, now: float, owed: bool,
                    extras: Optional[Mapping[str, Any]] = None) -> None:
        """A message sent again while the ledger was being rebuilt may come here after its own stored row: its line is there
        already, and it is not owed when it was done with."""
        thread = self._thread(message)
        if not message.message_id or all(line.by_orion or line.message_id != message.message_id for line in thread.lines):
            thread.lines.append(Line(text=message.text, at=message.created_at, who=_who(message), message_id=message.message_id))
        if owed and self._seen_key(message.platform, message.room_id, message.message_id) not in self._done:
            thread.owed[message.message_id] = Owed(message=message, since=now, extras=dict(extras or {}))

    # -- who answers what ------------------------------------------------------------------------

    def claim(self, limit: int, lane: Lane, *, now: float) -> List[str]:
        """Up to ``limit`` threads for ``lane``, the longest waiting first. Never one that has a claim."""
        free = [t for t in self._threads.values() if t.owed and t.claimed_by is None and t.not_before <= now]
        free.sort(key=lambda t: (t.waiting_since, t.key))
        for thread in free[: max(0, int(limit))]:
            thread.claimed_by = lane
        return [t.key for t in free[: max(0, int(limit))]]

    def take(self, key: str) -> Taken:
        """Read when the turn STARTS, not when the thread was claimed: what came in between is answered with it."""
        thread = self._threads[key]
        owed = sorted(thread.owed.values(), key=lambda o: o.since)    # restored ones may have been added after a live one
        ids = {o.message.message_id for o in owed}
        return Taken(key=key, owed=owed, history=[line for line in thread.lines if line.message_id not in ids])

    def settle(self, key: str, ids: Iterable[str], *, reply: str = "", at: str = "", message_id: str = "") -> None:
        """These messages are done with. ``reply``: what Orion posted; empty for a hold, a silence or a skip."""
        thread = self._threads[key]
        for one in ids:
            thread.owed.pop(one, None)
        if reply:
            thread.lines.append(Line(text=reply, at=at, message_id=message_id, by_orion=True))
        thread.claimed_by = None

    def settle_if_claimed(self, key: str, ids: Iterable[str], lane: Lane) -> bool:
        """After an unexpected error: done with, but only if this lane still has the thread."""
        if self._threads[key].claimed_by != lane:
            return False
        self.settle(key, ids)
        return True

    def owed_ids(self, key: str) -> List[str]:
        return list(self._threads[key].owed)

    def release(self, key: str, *, not_before: float = 0.0) -> None:
        """Give the thread back unanswered, without counting a try: the lane was at fault, not the message."""
        thread = self._threads[key]
        thread.claimed_by = None
        thread.not_before = not_before

    def failed(self, key: str, ids: Iterable[str], *, not_before: float) -> List[Owed]:
        """A turn failed. Returns the messages that have had their last try; they are owed no more."""
        thread = self._threads[key]
        given_up: List[Owed] = []
        for one in ids:
            owed = thread.owed.get(one)
            if owed is None:
                continue
            owed.attempts += 1
            if owed.attempts >= MAX_ATTEMPTS:
                given_up.append(thread.owed.pop(one))
        self.release(key, not_before=not_before)
        return given_up

    # -- after a restart -------------------------------------------------------------------------

    def restore(self, rows: Sequence[Mapping[str, Any]], *, now: float) -> int:
        """Rebuild from ``external_room_messages`` rows, oldest first. Returns how many messages are owed because of it.

        Owed: an inbound row that no delivered outbound row and no skipped row names. A message that came in while this was
        being read is known already, and keeps its place after the restored ones."""
        done: set[str] = set()
        for row in rows:
            room = (row.get("platform"), row.get("room_id"))
            if row.get("direction") == "skipped":
                done.add(self._seen_key(*room, str(row.get("transport_message_id"))))
            elif row.get("direction") == "outbound" and row.get("delivery_ok"):
                named = row.get("answers") or [row.get("reply_to_message_id")]
                done.update(self._seen_key(*room, str(one)) for one in named if one)
        messages = [(row, message) for row in rows if (message := _message_of(row)) is not None]
        self._done = done
        stored = {self._seen_key(row.get("platform"), row.get("room_id"), str(row.get("transport_message_id")))
                  for row in rows if row.get("direction") == "inbound"}
        came_since: Dict[str, List[Line]] = {}
        for key, thread in self._threads.items():
            def of(message_id: str, room: Thread = thread) -> str:
                return self._seen_key(room.platform, room.room_id, message_id)
            # Sent again before the rebuild, and answered or skipped before the restart: it is not owed, and its line
            # stands where it was first said.
            thread.owed = {one: owed for one, owed in thread.owed.items() if of(one) not in done}
            came_since[key] = [line for line in thread.lines if of(line.message_id) not in stored]
            thread.lines.clear()
        owed = 0
        for row, message in messages:
            if row["direction"] == "outbound":
                self._thread(message).lines.append(
                    Line(text=message.text, at=message.created_at, message_id=message.message_id, by_orion=True))
                continue
            seen = self._seen_key(message.platform, message.room_id, message.message_id)
            if seen in self._seen:
                self.add_inbound(message, now=now, owed=False)
                continue
            self._seen[seen] = now
            is_owed = seen not in done
            self.add_inbound(message, now=_epoch(row.get("created_at"), now), owed=is_owed)
            owed += is_owed
        for key, lines in came_since.items():
            self._threads[key].lines.extend(lines)
        return owed

    # -- what others may see ---------------------------------------------------------------------

    def open_threads(self, *, besides: str) -> List[Thread]:
        """The other threads with something owed, the longest waiting first."""
        found = [t for t in self._threads.values() if t.owed and t.key != besides]
        return sorted(found, key=lambda t: (t.waiting_since, t.key))

    def snapshot(self) -> List[Dict[str, Any]]:
        """For ``GET /ledger``: who waits, since when and which lane has it. No text."""
        return [{
            "thread": t.key, "lines": len(t.lines), "owed": len(t.owed), "waiting_since": t.waiting_since,
            "waiting_on": sorted({_who(o.message) for o in t.owed.values()}), "lane": t.claimed_by,
        } for t in sorted(self._threads.values(), key=lambda t: (t.waiting_since is None, t.waiting_since or 0.0, t.key))]


def _message_of(row: Mapping[str, Any]) -> Optional[CallSyneRoomMessageV1]:
    """None for a row that says nothing in a thread, and for one that cannot be read: it must not stop all the others."""
    if row.get("direction") not in ("inbound", "outbound") or (row["direction"] == "outbound" and not row.get("delivery_ok")):
        return None
    try:
        return CallSyneRoomMessageV1(
            platform=row["platform"], room_id=row["room_id"], thread_id=row.get("thread_id") or None,
            message_id=str(row["transport_message_id"]), sender_id=row["sender_id"], sender_name=row.get("sender_name"),
            sender_kind=row.get("sender_kind") or "unknown", text=row["text"],
            created_at=str(row.get("transport_ts") or row.get("created_at") or ""),
            reply_to_message_id=row.get("reply_to_message_id"))
    except (KeyError, ValueError) as exc:
        logger.error("room_row_unreadable message_id=%s error=%s", row.get("transport_message_id"), type(exc).__name__)
        return None


def _epoch(value: Any, otherwise: float) -> float:
    if isinstance(value, datetime):
        return value.timestamp()
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return otherwise
