"""One log line each time the main loop is held for over a second (issue #5219).

A short sleep that wakes late means something kept the loop from running. The line says how late, and how much of
that was Python's garbage collection, how much CPU the loop's own thread used, and how much the whole process used:

* ``gc_sec`` near ``held_sec``: a full collection stopped every thread. Look for what keeps many objects alive.
* ``loop_cpu_sec`` near ``held_sec`` and little gc: a function computed on the loop. Move it off.
* both small, ``process_cpu_sec`` large: another thread was busy. The loop waited for it, or on a blocking call.
* all small: the loop waited on a blocking call, or the host gave this process no CPU.

It cannot name the function. It gives the time to look at.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import time
from collections import deque
from typing import Any

logger = logging.getLogger("orion-durable-runs.loop_stall")

TICK_SEC = 0.25
HELD_SEC = 1.0
GC_KEEP_SEC = 0.02   # shorter collections cannot add up to a stall worth naming


class LoopStallWatch:
    def __init__(self, *, tick_sec: float = TICK_SEC, held_sec: float = HELD_SEC):
        self._tick = tick_sec
        self._held = held_sec
        self._gc_started: float | None = None
        self._gc_spans: deque[tuple[float, float]] = deque(maxlen=256)

    def _on_gc(self, phase: str, _info: dict[str, Any]) -> None:
        now = time.monotonic()
        if phase == "start":
            self._gc_started = now
        elif self._gc_started is not None:
            if now - self._gc_started >= GC_KEEP_SEC:
                self._gc_spans.append((self._gc_started, now))
            self._gc_started = None

    def _gc_inside(self, lo: float, hi: float) -> float:
        return sum(max(0.0, min(hi, end) - max(lo, start)) for start, end in list(self._gc_spans))

    async def run_forever(self) -> None:
        gc.callbacks.append(self._on_gc)
        try:
            while True:
                loop_cpu, process_cpu = time.thread_time(), time.process_time()
                due = time.monotonic() + self._tick
                await asyncio.sleep(self._tick)
                now = time.monotonic()
                if now - due > self._held:
                    logger.warning(
                        "event_loop_stalled held_sec=%.2f gc_sec=%.2f loop_cpu_sec=%.2f process_cpu_sec=%.2f",
                        now - due, self._gc_inside(due, now), time.thread_time() - loop_cpu,
                        time.process_time() - process_cpu)
        finally:
            gc.callbacks.remove(self._on_gc)


__all__ = ["LoopStallWatch"]
