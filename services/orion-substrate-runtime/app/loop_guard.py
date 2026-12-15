"""Keep a tick loop alive when one of its calls never returns (issue #5004).

A thread cannot be killed, so a hung tick is abandoned: the loop logs it, moves
on, and the next tick runs on a new thread. The abandoned tick can still wake up
later. Both ticks ask ``tick_abandoned()`` before they store anything (the dynamics
tick before each node), so an old reading does not land on top of a newer one.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import sys
import threading
import time
import traceback
from collections.abc import Awaitable, Callable

logger = logging.getLogger("orion.substrate.runtime")

RESTART_DELAY_SEC = 5.0
MAX_ABANDONED_THREADS = 3
# A loop with no real output for this many tick limits (plus its wait between
# ticks) counts as stalled.
STALLED_AFTER_LIMITS = 2.0
# Deep enough to reach our own code: SQLAlchemy and psycopg2 alone take 12.
_STACK_FRAMES = 40

_abandoned: contextvars.ContextVar[threading.Event | None] = contextvars.ContextVar(
    "substrate_tick_abandoned", default=None
)


def tick_abandoned() -> bool:
    """True inside a tick whose loop stopped waiting for it."""
    flag = _abandoned.get()
    return flag is not None and flag.is_set()


def _thread_stacks(hung: threading.Thread) -> str:
    """Where the hung thread is, then every other busy thread.

    The others matter when the hung one only waits for a lock: the call that
    really hung is then in the thread that holds it.
    """
    frames = sys._current_frames()
    parts: list[str] = []
    for thread in [hung, *(t for t in threading.enumerate() if t is not hung)]:
        frame = frames.get(thread.ident) if thread.ident is not None else None
        if frame is None or thread is threading.current_thread():
            continue
        if thread is not hung and frame.f_code.co_filename.endswith("concurrent/futures/thread.py"):
            continue  # an idle pool thread
        label = "hung" if thread is hung else "other"
        stack = "".join(traceback.format_stack(frame, limit=_STACK_FRAMES))
        parts.append(f"[{label}] {thread.name}\n{stack}")
    return "\n".join(parts)


class TickRunner:
    """Run one loop's sync ticks on a thread, each with a time limit.

    Uses its own daemon threads, not ``asyncio.to_thread``: a hung call would
    otherwise hold a slot of the pool every other tick shares, and block exit.

    Keep one per loop for the life of the process, so a restarted loop still
    knows which threads are stuck.
    """

    def __init__(self, name: str, timeout_sec: float, *, interval_sec: float = 0.0) -> None:
        self._name = name
        self._timeout = float(timeout_sec)
        self._stalled_after = STALLED_AFTER_LIMITS * self._timeout + float(interval_sec)
        self._stuck: list[threading.Thread] = []
        self._last_progress = time.monotonic()
        self._last_tick_sec: float | None = None

    def mark_progress(self) -> None:
        """Call when the tick produced its real output. Returning is not enough:
        both ticks catch and log their own errors."""
        self._last_progress = time.monotonic()

    def status(self) -> dict[str, object]:
        age = time.monotonic() - self._last_progress
        return {
            "stalled": age > self._stalled_after,
            # Counted from process start until the first output.
            "last_progress_age_sec": round(age, 1),
            "stalled_after_sec": self._stalled_after,
            "last_tick_sec": self._last_tick_sec,
            "stuck_threads": sum(t.is_alive() for t in self._stuck),
        }

    async def run(self, tick: Callable[[], None]) -> bool:
        """True when the tick finished in time. Re-raises what the tick raised."""
        self._stuck = [t for t in self._stuck if t.is_alive()]
        if len(self._stuck) >= MAX_ABANDONED_THREADS:
            # Every thread so far is still hung. Wait for one to come back rather
            # than add a thread per interval forever.
            logger.error("%s_tick_skipped stuck_threads=%d", self._name, len(self._stuck))
            return False

        loop = asyncio.get_running_loop()
        done: asyncio.Future[None] = loop.create_future()
        flag = threading.Event()

        def settle(error: BaseException | None) -> None:
            if done.done():
                return
            if error is None:
                done.set_result(None)
            else:
                done.set_exception(error)

        def body() -> None:
            _abandoned.set(flag)
            started = time.monotonic()
            error: BaseException | None = None
            try:
                tick()
            except BaseException as exc:  # noqa: BLE001 - handed to the loop below
                error = exc
            took = time.monotonic() - started
            if flag.is_set():
                logger.warning(
                    "%s_tick_returned_late tick_sec=%.1f error=%r", self._name, took, error
                )
                return
            self._last_tick_sec = round(took, 1)
            logger.info("%s_tick_returned tick_sec=%.1f", self._name, took)
            try:
                loop.call_soon_threadsafe(settle, error)
            except RuntimeError:
                pass  # the event loop closed while this tick ran

        context = contextvars.copy_context()
        thread = threading.Thread(
            target=context.run, args=(body,), name=f"{self._name}-tick", daemon=True
        )
        thread.start()
        try:
            await asyncio.wait_for(done, timeout=self._timeout)
            return True
        except asyncio.TimeoutError:
            if done.done() and not done.cancelled():
                raise  # the tick itself raised a TimeoutError
            flag.set()
            self._stuck.append(thread)
            logger.error(
                "%s_tick_timed_out timeout_sec=%.0f stuck_threads=%d stacks:\n%s",
                self._name,
                self._timeout,
                len(self._stuck),
                _thread_stacks(thread),
            )
            return False
        except asyncio.CancelledError:
            flag.set()
            self._stuck.append(thread)
            raise


async def keep_running(
    name: str, loop_fn: Callable[[], Awaitable[None]], stop: asyncio.Event
) -> None:
    """Start the loop again if it ends while the service is still running."""
    while not stop.is_set():
        child = asyncio.ensure_future(loop_fn())
        try:
            await asyncio.wait({child})
        except asyncio.CancelledError:
            # This task was cancelled (shutdown), not the loop inside it.
            child.cancel()
            await asyncio.gather(child, return_exceptions=True)
            raise
        if stop.is_set():
            return
        reason = "cancelled" if child.cancelled() else repr(child.exception())
        logger.error("%s_loop_exited reason=%s restarting", name, reason)
        try:
            await asyncio.wait_for(stop.wait(), timeout=RESTART_DELAY_SEC)
        except asyncio.TimeoutError:
            continue
