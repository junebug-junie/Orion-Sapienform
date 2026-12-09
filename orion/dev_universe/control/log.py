"""The coordination log: one append-only JSON line per event, in
~/.orion/dev-universe/log.jsonl (mode 600).

Every event has the shape {v: 1, id, at, kind, actor, authority_class, command_id?,
session_id?, ...}. Hooks, the CLI and the control plane all append here; nothing edits
or deletes a line.

A cursor is a byte offset into the file. A reader keeps the cursor it got back and asks
for everything after it. Offsets only grow, because the file is append-only.

Edit events live in their own file, edits.jsonl (EditLog), because there are many of them
and the flagger needs only the last minutes. edits.jsonl moves to edits.jsonl.1 when it
passes 5 MB; one old file is kept. Older logs may still hold edit lines in log.jsonl.

ORION_DEV_UNIVERSE_STATE overrides the folder (tests), the same as the poke hook.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

LOG_NAME = "log.jsonl"
EDITS_NAME = "edits.jsonl"
EDITS_LOCK_NAME = "edits.lock"
# edits.jsonl moves to edits.jsonl.1 once it passes this size. One old file is kept.
EDITS_ROTATE_BYTES = 5 * 1024 * 1024
ACTORS_FIXED = ("juniper", "prime", "hook")
AUTHORITY_CLASSES = ("observe", "propose", "coordinate", "execute")
# A session id: no ']', space or newline, so an actor cannot fake a "[from ...]" header.
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def state_dir(override: Path | str | None = None) -> Path:
    if override is not None:
        return Path(override)
    env = os.environ.get("ORION_DEV_UNIVERSE_STATE")
    return Path(env) if env else Path.home() / ".orion" / "dev-universe"


def valid_actor(actor: Any) -> bool:
    """juniper, prime, hook, or session:<id> (id: letters, digits, '_' or '-', at most 80)."""
    if not isinstance(actor, str):
        return False
    if actor in ACTORS_FIXED:
        return True
    return actor.startswith("session:") and bool(SESSION_ID_RE.match(actor[len("session:"):]))


def iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).isoformat()


def ts_of(event: dict) -> float | None:
    """The event's time as epoch seconds, or None."""
    raw = event.get("at")
    if not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class EventLog:
    def __init__(self, state: Path | str | None = None):
        self.dir = state_dir(state)
        self.path = self.dir / LOG_NAME

    def _ensure_dir(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.dir, 0o700)
        except OSError:
            pass

    def append(self, kind: str, *, actor: str, authority_class: str, command_id: str | None = None,
               session_id: str | None = None, at: float | None = None, **fields: Any) -> dict:
        """Append one event and return it. One write call under an exclusive lock, so
        lines from hooks and the server never interleave."""
        if authority_class not in AUTHORITY_CLASSES:
            raise ValueError(f"unknown authority_class {authority_class!r}")
        if not valid_actor(actor):
            raise ValueError(f"bad actor {actor!r}")
        event: dict[str, Any] = {"v": 1, "id": uuid.uuid4().hex[:16], "at": iso(at), "kind": kind,
                                 "actor": actor, "authority_class": authority_class}
        if command_id is not None:
            event["command_id"] = command_id
        if session_id is not None:
            event["session_id"] = session_id
        for k, v in fields.items():
            if k not in event:
                event[k] = v
        line = (json.dumps(event, sort_keys=True, default=str) + "\n").encode()
        self._ensure_dir()
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            os.write(fd, line)
        finally:
            os.close(fd)
        return event

    def size(self) -> int:
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    def read_since(self, cursor: int = 0, *, contains: str | None = None) -> tuple[list[dict], int]:
        """Events after the byte offset cursor, and the new cursor. A torn last line (a
        write still in progress) is left for the next read. A bad line is skipped.
        contains: a cheap substring filter applied before JSON parsing."""
        try:
            fh = self.path.open("rb")
        except OSError:
            return [], max(int(cursor or 0), 0)
        with fh:
            return read_lines(fh, cursor, contains=contains)

    def all(self, *, contains: str | None = None) -> list[dict]:
        return self.read_since(0, contains=contains)[0]

    def find_command(self, command_id: str) -> dict | None:
        """The first `command` event recorded for this command_id, or None."""
        for ev in self.all(contains=command_id):
            if ev.get("kind") == "command" and ev.get("command_id") == command_id:
                return ev
        return None


def read_lines(fh, cursor: int, *, contains: str | None = None) -> tuple[list[dict], int]:
    """JSON objects in an open binary file after the byte offset cursor, and the new cursor.
    The cursor is clamped to the file size. A torn last line is left for the next read."""
    size = os.fstat(fh.fileno()).st_size
    cursor = max(0, min(int(cursor or 0), size))
    fh.seek(cursor)
    data = fh.read(size - cursor)
    end = data.rfind(b"\n")
    if end < 0:
        return [], cursor
    needle = contains.encode() if contains else None
    out: list[dict] = []
    for raw in data[: end + 1].splitlines():
        if not raw.strip() or (needle is not None and needle not in raw):
            continue
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out, cursor + end + 1


class EditLog:
    """edits.jsonl: one `edit` event per Edit, Write, MultiEdit or NotebookEdit call.

    Appends hold an exclusive lock on edits.lock, so a rotation never cuts a line in two and
    no writer appends to the old file after the move. Past rotate_bytes the file moves to
    edits.jsonl.1 (the one before that is dropped) and a new edits.jsonl starts."""

    def __init__(self, state: Path | str | None = None, *, rotate_bytes: int = EDITS_ROTATE_BYTES):
        self.dir = state_dir(state)
        self.path = self.dir / EDITS_NAME
        self.old = self.dir / (EDITS_NAME + ".1")
        self.rotate_bytes = rotate_bytes

    def append(self, *, session_id: str, at: float | None = None, **fields: Any) -> dict:
        event: dict[str, Any] = {"v": 1, "id": uuid.uuid4().hex[:16], "at": iso(at), "kind": "edit",
                                 "actor": "hook", "authority_class": "observe", "session_id": session_id}
        for k, v in fields.items():
            if k not in event:
                event[k] = v
        line = (json.dumps(event, sort_keys=True, default=str) + "\n").encode()
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.dir, 0o700)
        except OSError:
            pass
        lock = os.open(self.dir / EDITS_LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                size = self.path.stat().st_size
            except OSError:
                size = 0
            if size and size >= self.rotate_bytes:
                os.replace(self.path, self.old)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        finally:
            os.close(lock)
        return event

    def all(self) -> list[dict]:
        """Every edit still on disk, old file first. For tests and one-off reads."""
        out: list[dict] = []
        for p in (self.old, self.path):
            try:
                with p.open("rb") as fh:
                    out += read_lines(fh, 0)[0]
            except OSError:
                pass
        return out


class EditTail:
    """Reads edits.jsonl from a remembered byte offset, so each call reads only new lines.

    It follows a rotation: when edits.jsonl is a new file, it first reads the rest of the
    file it was on (now edits.jsonl.1), then the new file from the start."""

    def __init__(self, log: EditLog):
        self.log = log
        self.ino: int | None = None
        self.offset = 0
        # The last whole line read (bytes). An inode alone cannot say edits.jsonl.1 is the file
        # this tail was on: after two rotations the deleted file's inode is often reused.
        self.last_line = b""
        # Set by read_new when lines were lost: the file it was reading rotated twice between
        # two reads, so its unread tail was deleted. The caller logs it, then clears it.
        self.gap: dict | None = None

    def read_new(self) -> list[dict]:
        out: list[dict] = []
        try:
            fh = self.log.path.open("rb")
        except OSError:
            fh = None
        try:
            ino = os.fstat(fh.fileno()).st_ino if fh else None
            # Rotated when the inode changed, or when the same inode (reused after two rotations)
            # no longer holds the last line read at the remembered offset.
            if self.ino is not None and (ino != self.ino or not self._ends_at(fh, self.offset)):
                # One rotation: the old file is edits.jsonl.1; read its rest. Two or more: the old
                # file is gone and .1 is a later file never read; read all of .1 and record the gap.
                lost_from = None
                try:
                    with self.log.old.open("rb") as ofh:
                        if os.fstat(ofh.fileno()).st_ino == self.ino and self._ends_at(ofh, self.offset):
                            out += read_lines(ofh, self.offset)[0]
                        else:
                            lost_from = self.offset
                            out += read_lines(ofh, 0)[0]
                except OSError:
                    lost_from = self.offset
                if lost_from is not None:
                    self.gap = {"lost_after_byte": lost_from, "file_inode": self.ino,
                                "note": "edits.jsonl rotated more than once between two reads; the unread "
                                        "tail of the older file is gone"}
                self.ino, self.offset = None, 0
            if fh is None:
                return out
            if self.ino is None:
                self.ino, self.offset = ino, 0
            if os.fstat(fh.fileno()).st_size < self.offset:  # cut short in place: start over
                self.offset = 0
            got, self.offset = read_lines(fh, self.offset)
            self.last_line = self._line_before(fh, self.offset)
            return out + got
        finally:
            if fh:
                fh.close()

    @staticmethod
    def _line_before(fh, offset: int) -> bytes:
        """The whole line that ends at byte offset (up to 8 KB of it), or b"" at offset 0."""
        if offset <= 0:
            return b""
        start = max(0, offset - 8192)
        fh.seek(start)
        data = fh.read(offset - start)
        cut = data.rfind(b"\n", 0, len(data) - 1)
        return data[cut + 1:] if cut >= 0 else data

    def _ends_at(self, fh, offset: int) -> bool:
        """True when this file holds, just before offset, the last line this tail read."""
        if not self.last_line:
            return offset == 0
        if os.fstat(fh.fileno()).st_size < offset:
            return False
        return self._line_before(fh, offset) == self.last_line


def of_kind(events: Iterable[dict], *kinds: str) -> list[dict]:
    return [e for e in events if e.get("kind") in kinds]
