"""One cached fold of the coordination log, for the control plane.

The control plane asks the log the same questions many times a minute: the tangents, which
session a spawn became, the handoffs, Prime's cursor, a command_id seen before, the flags
already raised. Reading the whole log for each question grows with the log. Instead this
fold keeps the answers and, on each refresh(), reads only the lines after the byte offset it
reached last time. If the log file is replaced or cut short, it starts over from 0.

Edit events are not here: they live in edits.jsonl (log.EditLog) and only the flagger reads
them. The snapshot (snapshot.read_coordination) still reads log.jsonl whole; it runs at most
every few seconds and the log no longer holds edits.
"""

from __future__ import annotations

import os
import threading
from typing import Any

from orion.dev_universe.control import tangents as tangents_mod
from orion.dev_universe.control.log import EventLog, ts_of


class LogFold:
    def __init__(self, log: EventLog):
        self.log = log
        self._lock = threading.Lock()
        self._reset()

    def _reset(self) -> None:
        self.offset = 0
        self.ino: int | None = None
        self._tangents: dict[str, dict[str, Any]] = {}
        self._bindings: dict[str, str] = {}  # spawn id -> session id (first binding wins)
        self._handoffs: list[dict] = []
        self._prime_cursor = 0
        self._commands: dict[str, dict] = {}  # command_id -> first `command` event
        self._flag_causes: dict[str, float] = {}  # cause -> when it was last raised
        self._spawned_tmux: dict[str, str] = {}  # spawn id -> tmux name
        self._spawned_at: dict[str, float] = {}  # spawn id -> when it was logged

    def _apply(self, e: dict) -> None:
        kind = e.get("kind")
        if isinstance(kind, str) and kind.startswith("tangent_"):
            tangents_mod.apply(self._tangents, e)
        elif kind == "session_bound":
            if e.get("spawn_id") and e.get("session_id"):
                self._bindings.setdefault(e["spawn_id"], e["session_id"])
        elif kind == "handoff":
            self._handoffs.append(e)
        elif kind == "prime_read":
            if isinstance(e.get("cursor"), int) and not isinstance(e.get("cursor"), bool):
                self._prime_cursor = e["cursor"]
        elif kind == "command":
            cid = e.get("command_id")
            if isinstance(cid, str):
                self._commands.setdefault(cid, e)
        elif kind == "flag":
            if isinstance(e.get("cause"), str):
                c = e["cause"]
                self._flag_causes[c] = max(self._flag_causes.get(c, 0.0), ts_of(e) or 0.0)
        elif kind == "spawned":
            if e.get("spawn_id") and e.get("tmux"):
                self._spawned_tmux.setdefault(e["spawn_id"], e["tmux"])
                if e.get("binds") is True:  # only a checkout whose hook can log session_bound
                    self._spawned_at.setdefault(e["spawn_id"], ts_of(e) or 0.0)

    def refresh(self) -> None:
        """Fold in every complete line written since the last refresh."""
        with self._lock:
            try:
                st = os.stat(self.log.path)
            except OSError:
                st = None
            if st is None:
                if self.offset:
                    self._reset()
                return
            if self.ino is not None and (st.st_ino != self.ino or st.st_size < self.offset):
                self._reset()
            self.ino = st.st_ino
            events, self.offset = self.log.read_since(self.offset)
            for e in events:
                self._apply(e)

    # Each reader refreshes first and returns a copy, so a caller never sees a half-applied event.
    def tangents(self) -> dict[str, dict[str, Any]]:
        self.refresh()
        with self._lock:
            # A field-by-field copy: deepcopy took about 0.1 s for 10,000 tangents.
            return {k: {**t, "parked_by": list(t["parked_by"]), "sources": list(t["sources"]),
                        "lineages": list(t["lineages"]),
                        "resolution": dict(t["resolution"]) if t["resolution"] else None}
                    for k, t in self._tangents.items()}

    def bindings(self) -> dict[str, str]:
        self.refresh()
        with self._lock:
            return dict(self._bindings)

    def handoffs(self) -> list[dict]:
        self.refresh()
        with self._lock:
            return list(self._handoffs)

    def prime_cursor(self) -> int:
        self.refresh()
        with self._lock:
            return self._prime_cursor

    def find_command(self, command_id: str) -> dict | None:
        self.refresh()
        with self._lock:
            return self._commands.get(command_id)

    def flag_causes(self) -> dict[str, float]:
        self.refresh()
        with self._lock:
            return dict(self._flag_causes)

    def unbound_spawns(self, *, older_than: float, newer_than: float) -> list[dict]:
        """Spawns logged between newer_than and older_than (epoch seconds), into a checkout whose
        hook can bind (binds: true), that no session_bound names yet: claude started but never
        ran a turn (a trust prompt, say)."""
        self.refresh()
        with self._lock:
            return [{"spawn_id": s, "tmux": self._spawned_tmux.get(s), "at": t}
                    for s, t in sorted(self._spawned_at.items(), key=lambda kv: kv[1])
                    if newer_than <= t <= older_than and s not in self._bindings]

    def spawned_tmux(self, spawn_id: str) -> str | None:
        self.refresh()
        with self._lock:
            return self._spawned_tmux.get(spawn_id)
