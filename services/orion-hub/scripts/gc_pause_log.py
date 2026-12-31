"""Keep Hub's garbage collections short, and name a long one in the log.

A full collection stops every thread, so every Hub page waits for it. It walks every tracked object,
and Hub keeps two whole concept graphs in memory: on 2026-12-31 that was 16 pauses of 8 to 19 s in
94 minutes (13 GB heap), each freeing at most a few thousand objects (issue #5131).

So when a full collection takes a noticeable time, what survived it is set aside (``gc.freeze()``)
and later collections do not walk it again. Set-aside objects are still freed when their last
reference goes, which is how a replaced graph goes away. Only a reference cycle that was alive at
that moment and dies later is never freed.
"""
from __future__ import annotations

import gc
import logging
import time
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("orion-hub.gc_pause")

LONG_PAUSE_SEC = 0.5
# Low enough that no pause is felt, high enough that it is rare: each time may strand a few cycles.
SET_ASIDE_SEC = 0.25


def make_callback(clock: Callable[[], float] = time.perf_counter,
                  set_aside: Callable[[], None] = gc.freeze) -> Callable[[str, Dict[str, Any]], None]:
    started: Optional[float] = None

    def on_gc(phase: str, info: Dict[str, Any]) -> None:
        nonlocal started
        if phase == "start":
            started = clock()
            return
        if started is None:  # a collection that began before install(): its length is unknown
            return
        pause, started = clock() - started, None
        if info.get("generation") == 2 and pause >= SET_ASIDE_SEC:
            set_aside()
        if pause >= LONG_PAUSE_SEC:
            logger.warning("hub_gc_pause sec=%.1f generation=%s collected=%s",
                           pause, info.get("generation"), info.get("collected"))

    return on_gc


def install() -> None:
    gc.callbacks.append(make_callback())
