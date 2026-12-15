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
import threading
from collections.abc import Awaitable, Callable

logger = logging.getLogger("orion.substrate.runtime")

RESTART_DELAY_SEC = 5.0
MAX_ABANDONED_THREADS = 3

_abandoned: contextvars.ContextVar[threading.Event | None] = contextvars.ContextVar(
    "substrate_tick_abandoned", default=None
)


def tick_abandoned() -> bool:
    """True inside a tick whose loop stopped waiting for it."""
    flag = _abandoned.get()
    return flag is not None and flag.is_set()


class TickRunner:
    """Run one loop's sync ticks on a thread, each with a time limit.

    Uses its own daemon threads, not ``asyncio.to_thread``: a hung call would
    otherwise hold a slot of the pool every other tick shares, and block exit.
    """

    def __init__(self, name: str, timeout_sec: float) -> None:
        self._name = name
        self._timeout = float(timeout_sec)
        self._stuck: list[threading.Thread] = []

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
            error: BaseException | None = None
            try:
                tick()
            except BaseException as exc:  # noqa: BLE001 - handed to the loop below
                error = exc
            if flag.is_set():
                logger.warning("%s_tick_returned_late error=%r", self._name, error)
                return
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
                "%s_tick_timed_out timeout_sec=%.0f stuck_threads=%d",
                self._name,
                self._timeout,
                len(self._stuck),
            )
            return False
        except asyncio.CancelledError:
            flag.set()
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
