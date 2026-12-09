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
import contextlib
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

    A file is known by its inode plus its first line (each line has a unique id): after two
    rotations the deleted file's inode is often reused, so the inode alone is not enough.
    - One rotation: the file it was on is now edits.jsonl.1; it reads the rest of it first.
    - Two or more: .1 is a later file it never read; it reads .1 whole, and sets gap, because
      the unread end of its own file is gone. The caller logs the gap and clears it.
    - Cut short or rewritten in place, with .1 the file it already finished: it starts the
      current file from 0, with no gap and no second read of .1."""

    def __init__(self, log: EditLog):
        self.log = log
        self.ino: int | None = None
        self.first = b""  # first line of the current file, once a whole line was read
        self.offset = 0
        self.done: tuple[int, bytes] | None = None  # the file it finished at the last rotation
        self.gap: dict | None = None

    @staticmethod
    def _first_line(fh) -> bytes:
        fh.seek(0)
        data = fh.read(8192)
        i = data.find(b"\n")
        return data[: i + 1] if i >= 0 else b""

    def _same(self, ident: tuple[int, bytes] | None) -> bool:
        if ident is None or ident[0] != self.ino:
            return False
        return not self.first or ident[1] == self.first

    def read_new(self) -> list[dict]:
        out: list[dict] = []
        try:
            fh = self.log.path.open("rb")
        except OSError:
            fh = None
        try:
            cur = (os.fstat(fh.fileno()).st_ino, self._first_line(fh)) if fh else None
            if self.ino is not None and not self._same(cur):
                try:
                    ofh = self.log.old.open("rb")
                except OSError:
                    ofh = None
                with ofh if ofh else contextlib.nullcontext():
                    old = (os.fstat(ofh.fileno()).st_ino, self._first_line(ofh)) if ofh else None
                    if self._same(old):  # one rotation
                        out += read_lines(ofh, self.offset)[0]
                        self.done = old
                    elif old is not None and old == self.done:  # rewritten in place: nothing lost
                        pass
                    elif self.offset == 0:  # it had read nothing of its file: nothing lost
                        if ofh:
                            out += read_lines(ofh, 0)[0]
                            self.done = old
                    else:
                        self.gap = {"lost_after_byte": self.offset, "file_inode": self.ino,
                                    "note": "edits.jsonl rotated more than once between two reads; the "
                                            "unread tail of the older file is gone"}
                        if ofh:
                            out += read_lines(ofh, 0)[0]
                            self.done = old
                self.ino, self.first, self.offset = None, b"", 0
            if fh is None:
                return out
            if self.ino is None:
                self.ino, self.offset = cur[0], 0
            if os.fstat(fh.fileno()).st_size < self.offset:  # cut short, first line kept: start over
                self.offset = 0
            got, self.offset = read_lines(fh, self.offset)
            if self.offset and not self.first:
                self.first = self._first_line(fh)
            return out + got
        finally:
            if fh:
                fh.close()


def of_kind(events: Iterable[dict], *kinds: str) -> list[dict]:
    return [e for e in events if e.get("kind") in kinds]
