"""The coordination log: one append-only JSON line per event, in
~/.orion/dev-universe/log.jsonl (mode 600).

Every event has the shape {v: 1, id, at, kind, actor, authority_class, command_id?,
session_id?, ...}. Hooks, the CLI and the control plane all append here; nothing edits
or deletes a line.

A cursor is a byte offset into the file. A reader keeps the cursor it got back and asks
for everything after it. Offsets only grow, because the file is append-only.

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
        out: list[dict] = []
        with fh:
            size = os.fstat(fh.fileno()).st_size
            cursor = max(0, min(int(cursor or 0), size))
            fh.seek(cursor)
            data = fh.read(size - cursor)
        end = data.rfind(b"\n")
        if end < 0:
            return [], cursor
        needle = contains.encode() if contains else None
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

    def all(self, *, contains: str | None = None) -> list[dict]:
        return self.read_since(0, contains=contains)[0]

    def find_command(self, command_id: str) -> dict | None:
        """The first `command` event recorded for this command_id, or None."""
        for ev in self.all(contains=command_id):
            if ev.get("kind") == "command" and ev.get("command_id") == command_id:
                return ev
        return None


def of_kind(events: Iterable[dict], *kinds: str) -> list[dict]:
    return [e for e in events if e.get("kind") in kinds]
