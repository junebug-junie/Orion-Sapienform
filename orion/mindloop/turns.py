"""Juniper first: her live turns through run_mind, shared by every loop instance in the process.

``services/orion-mind/app/main.py`` wraps a positively marked Juniper turn in ``JUNIPER_TURNS.turn()``. A loop
does not bid while a turn runs, and a thought whose model call overlapped one is recorded ``preempted`` and
discarded (``orion/mindloop/runtime.py``). One tracker per process, so every instance yields to the same turn.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Iterator


class JuniperTurns:
    """Juniper's live turns through run_mind. Thread-safe: run_mind runs on the request path."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = 0
        self._last_started = 0.0
        self._marked: dict[str, float] = {}  # turn -> when its mark runs out (monotonic)

    def mark(self, turn_id: str, seconds: float) -> None:
        """A live turn that does not go through run_mind (Intent's head start, Hub's short path). It counts for ``seconds``, or until marked again
        with 0. The limit is there because the end can get lost."""
        with self._lock:
            self._marked.pop(turn_id, None)
            if seconds > 0:
                self._last_started = time.monotonic()
                self._marked[turn_id] = self._last_started + seconds

    def _running(self) -> bool:
        now = time.monotonic()
        self._marked = {t: until for t, until in self._marked.items() if until > now}
        return self._active > 0 or bool(self._marked)

    @contextmanager
    def turn(self) -> Iterator[None]:
        with self._lock:
            self._active += 1
            self._last_started = time.monotonic()
        try:
            yield
        finally:
            with self._lock:
                self._active -= 1

    def active(self) -> bool:
        with self._lock:
            return self._running()

    def started_since(self, mono: float) -> bool:
        with self._lock:
            return self._running() or self._last_started >= mono


JUNIPER_TURNS = JuniperTurns()
