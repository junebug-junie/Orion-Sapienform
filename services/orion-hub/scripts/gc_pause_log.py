"""Keep Hub's garbage collections short, and name a long one in the log.

A full collection stops every thread, so every Hub page waits for it. It walks every tracked object,
and Hub keeps two whole concept graphs in memory: on 2026-12-31 that was 36 pauses of 7.6 to 19.3 s in
13 hours (13 GB heap), which freed 407,000 objects together (issue #5131).

So when a full collection takes a noticeable time, what survived it is set aside (``gc.freeze()``)
and later collections do not walk it again. Set-aside objects are still freed when their last
reference goes, which is how a replaced graph goes away. A reference cycle that was alive at that
moment and dies later is not, so once a night everything is let go and collected: one pause of about
14 s that frees what was stranded that day. Ordinary garbage is collected
just before and counted apart, so ``freed=`` on that line is what the set-aside had stranded.

Python starts a full collection when the objects added since the last one pass a quarter of what that
one walked. After a walk of the whole heap, that quarter is itself more than a second long. So a short
collection follows each set-aside: it walks almost nothing, and that is what the next quarter is of.

This runs in a thread inside Hub, so it starts again with Hub. A restart sets nothing aside twice:
the new process starts empty, sets the graphs it has just loaded aside before the first request, and ``gc.freeze()`` on what is already set aside does nothing.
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
# 4:30 or 5:30 in the morning in Denver, the quietest part of the day for chat: 4 or 5 turns in each
# hour from 11 to 14 UTC over 30 days (2026-12-31). 10 UTC had 15, and the AI Town copy starts then.
LET_GO_UTC = (11, 30)
# Memory after the let-go that grows this much, this many nights running, is a leak it does not free.
RISING_MB = 100
RISING_NIGHTS = 3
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
        self._last_let_go = now()  # or the start of Hub, until the first one
        self._after_mb: Optional[int] = None
        self._rising = 0
        self._stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, name="hub-gc-watch", daemon=True)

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
        aside = False
        while self._notes:
            pause, generation, collected, aside_sec = self._notes.popleft()
            if pause >= LONG_PAUSE_SEC:
                logger.warning("hub_gc_pause sec=%.1f generation=%s collected=%s", pause, generation, collected)
            if aside_sec is not None:
                aside = True
                self._times += 1
                # Not gc.get_freeze_count(): it walks everything set aside while all threads wait,
                # about a seventh of a full collection (1 to 3 s here). The let-go counts it once.
                logger.info("hub_gc_set_aside pause_sec=%.2f set_aside_sec=%.3f times=%d rss_mb=%d let_go_or_start=%s",
                            pause, aside_sec, self._times, _rss_mb(), self._last_let_go.strftime("%Y-%m-%dT%H:%M:%SZ"))
        if aside:
            gc.collect()  # short; see the top of this file. Not possible inside the collection itself.
        now = self._now()
        due = now.replace(hour=LET_GO_UTC[0], minute=LET_GO_UTC[1], second=0, microsecond=0)
        if self._last_let_go < due <= now:
            self._last_let_go = now
            self._let_go()

    def _let_go(self) -> None:
        before_mb, began = _rss_mb(), time.perf_counter()
        ordinary = gc.collect()  # what is not set aside, so short; keeps it out of ``freed``
        frozen = gc.get_freeze_count()
        gc.unfreeze()
        freed = gc.collect()  # the one long pause of the day; its survivors are set aside again
        sec, after_mb = time.perf_counter() - began, _rss_mb()
        grew = self._after_mb is not None and after_mb - self._after_mb >= RISING_MB
        self._rising = self._rising + 1 if grew else 0
        self._after_mb = after_mb
        logger.log(logging.WARNING if self._rising >= RISING_NIGHTS else logging.INFO,
                   "hub_gc_let_go sec=%.1f set_aside_times=%d frozen=%d freed=%d ordinary=%d rss_mb_before=%d rss_mb=%d rising_nights=%d",
                   sec, self._times, frozen, freed, ordinary, before_mb, after_mb, self._rising)
        self._times = 0

    def run(self) -> None:
        while not self._stopped.wait(WATCH_SEC):
            try:
                self.tick()
            except Exception:  # noqa: BLE001 -- one bad tick must not end the watch
                logger.exception("hub_gc_watch_tick_failed")

    def stop(self) -> None:
        """Hub's shutdown, and tests: a thread left behind would do the let-go inside the next test."""
        self._stopped.set()
        if self.on_gc in gc.callbacks:
            gc.callbacks.remove(self.on_gc)


def install() -> GcWatch:
    watch = GcWatch()
    gc.callbacks.append(watch.on_gc)
    # Both graphs are already in memory: they load on import. Without this the first full collection
    # walks them all, about a minute after Hub answers (8.0 s on 2026-12-31).
    began = time.perf_counter()
    gc.freeze()
    aside_sec = time.perf_counter() - began
    gc.collect()
    watch.thread.start()
    logger.info("hub_gc_watch installed set_aside_from_sec=%.2f set_aside_sec=%.3f rss_mb=%d", SET_ASIDE_SEC, aside_sec, _rss_mb())
    return watch
