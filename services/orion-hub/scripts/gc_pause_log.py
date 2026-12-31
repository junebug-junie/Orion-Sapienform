"""Keep Hub's garbage collections short, and name a long one in the log.

A full collection stops every thread, so every Hub page waits for it. It walks every tracked object,
and Hub keeps two whole concept graphs in memory: on 2026-12-31 that was 16 pauses of 8 to 19 s in
94 minutes (13 GB heap), each freeing at most a few thousand objects (issue #5131).

So when a full collection takes a noticeable time, what survived it is set aside (``gc.freeze()``)
and later collections do not walk it again. Set-aside objects are still freed when their last
reference goes, which is how a replaced graph goes away. A reference cycle that was alive at that
moment and dies later is not, so once a night everything is let go and collected: one pause of about
12 s that frees what was stranded that day.
"""
from __future__ import annotations

import gc
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, Optional, Tuple

logger = logging.getLogger("orion-hub.gc_pause")

LONG_PAUSE_SEC = 0.5
# Low enough that no pause is felt, high enough that it is rare: each time may strand a few cycles.
SET_ASIDE_SEC = 0.25
LET_GO_HOUR_UTC = 10  # 3 or 4 in the morning in Denver
WATCH_SEC = 1.0


def _rss_mb() -> int:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * 4096 // 2**20
    except (OSError, ValueError, IndexError):
        return -1


class GcWatch:
    """``on_gc`` runs inside a collection, which can start in the middle of a log write. Taking a log
    lock there can hang Hub, so it only notes what happened. ``tick`` runs in a thread and logs it."""

    def __init__(
        self,
        clock: Callable[[], float] = time.perf_counter,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        set_aside: Callable[[], None] = gc.freeze,
    ) -> None:
        self._clock, self._now, self._set_aside = clock, now, set_aside
        self._started: Optional[float] = None
        self._notes: Deque[Tuple[float, Any, Any, Optional[float]]] = deque()
        self._times = 0
        self._last_let_go = now()

    def on_gc(self, phase: str, info: Dict[str, Any]) -> None:
        if phase == "start":
            self._started = self._clock()
            return
        if self._started is None:  # a collection that began before install(): its length is unknown
            return
        pause, self._started = self._clock() - self._started, None
        aside_sec: Optional[float] = None
        if info.get("generation") == 2 and pause >= SET_ASIDE_SEC:
            before = self._clock()
            self._set_aside()
            aside_sec = self._clock() - before
        if pause >= LONG_PAUSE_SEC or aside_sec is not None:
            self._notes.append((pause, info.get("generation"), info.get("collected"), aside_sec))

    def tick(self) -> None:
        while self._notes:
            pause, generation, collected, aside_sec = self._notes.popleft()
            if pause >= LONG_PAUSE_SEC:
                logger.warning("hub_gc_pause sec=%.1f generation=%s collected=%s", pause, generation, collected)
            if aside_sec is not None:
                self._times += 1
                logger.info("hub_gc_set_aside pause_sec=%.2f set_aside_sec=%.3f times=%d rss_mb=%d",
                            pause, aside_sec, self._times, _rss_mb())
        now = self._now()
        due = now.replace(hour=LET_GO_HOUR_UTC, minute=0, second=0, microsecond=0)
        if self._last_let_go < due <= now:
            self._last_let_go = now
            before_mb = _rss_mb()
            gc.unfreeze()
            freed = gc.collect()  # the one long pause of the day; its survivors are set aside again
            logger.info("hub_gc_let_go set_aside_times=%d freed=%d rss_mb_before=%d rss_mb=%d",
                        self._times, freed, before_mb, _rss_mb())
            self._times = 0

    def run(self) -> None:
        while True:
            time.sleep(WATCH_SEC)
            try:
                self.tick()
            except Exception:  # noqa: BLE001 -- one bad tick must not end the watch
                logger.exception("hub_gc_watch_tick_failed")


def install() -> GcWatch:
    watch = GcWatch()
    gc.callbacks.append(watch.on_gc)
    threading.Thread(target=watch.run, name="hub-gc-watch", daemon=True).start()
    logger.info("hub_gc_watch installed set_aside_from_sec=%.2f rss_mb=%d", SET_ASIDE_SEC, _rss_mb())
    return watch
