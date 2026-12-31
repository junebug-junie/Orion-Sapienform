"""Name a long garbage-collection pause in Hub's log.

A full collection stops every thread, so every Hub page waits for it, and it leaves no trace. On
2026-12-30 Hub froze for 12 s with an 11.9 GB heap and nothing in the log said why.
"""
from __future__ import annotations

import gc
import logging
import time
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("orion-hub.gc_pause")

LONG_PAUSE_SEC = 0.5


def make_callback(clock: Callable[[], float] = time.perf_counter) -> Callable[[str, Dict[str, Any]], None]:
    started: Optional[float] = None

    def on_gc(phase: str, info: Dict[str, Any]) -> None:
        nonlocal started
        if phase == "start":
            started = clock()
            return
        if started is None:  # a collection that began before install(): its length is unknown
            return
        pause, started = clock() - started, None
        if pause >= LONG_PAUSE_SEC:
            logger.warning("hub_gc_pause sec=%.1f generation=%s collected=%s",
                           pause, info.get("generation"), info.get("collected"))

    return on_gc


def install() -> None:
    gc.callbacks.append(make_callback())
