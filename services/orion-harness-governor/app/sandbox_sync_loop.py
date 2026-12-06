"""Refresh Orion's FCC sandbox (/mnt/orion-fcc/repo) to origin/main from the governor.

Issue #4358 and spec 2026-12-03 A1: the Hub used to run this sync on every browser connect. Orion is
root in this container and can write the sandbox's ``.git/config`` (``core.fsmonitor``,
``core.hooksPath``, a filter driver). Git in the Hub would then run Orion's command next to the
Hub's real Docker socket and host network. Here, in Orion's own container, the same git can only do
what Orion can already do. So the sync moved here, and the Hub's mount is read-only.

Same code as before (``orion.fcc.sandbox_sync.sync_fcc_sandbox``: rescue dirty work, reset to
origin/main, under the cross-container turn lock, so it never runs during a turn). It runs every
``HARNESS_FCC_SANDBOX_SYNC_INTERVAL_SEC`` (0 = off) and after a deploy
(``scripts/sync_fcc_sandbox_after_deploy.sh`` execs ``python3 -m orion.fcc.sandbox_sync`` here).
Its last verdict is ``GET /sandbox-sync`` on this service.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
from contextlib import suppress
from typing import Callable, Optional

logger = logging.getLogger("orion-harness-governor.sandbox_sync_loop")

INTERVAL_ENV = "HARNESS_FCC_SANDBOX_SYNC_INTERVAL_SEC"
DEFAULT_INTERVAL_SEC = 1800.0
FIRST_DELAY_SEC = 60.0


def interval_sec(environ: Optional[dict] = None) -> float:
    raw = (environ if environ is not None else os.environ).get(INTERVAL_ENV, "")
    try:
        value = float(raw) if str(raw).strip() else DEFAULT_INTERVAL_SEC
    except ValueError:
        logger.warning("sandbox_sync_bad_interval value=%r (using %s)", raw, DEFAULT_INTERVAL_SEC)
        return DEFAULT_INTERVAL_SEC
    return max(0.0, value)


def workspace(environ: Optional[dict] = None) -> str:
    env = environ if environ is not None else os.environ
    return str(env.get("HARNESS_FCC_WORKSPACE") or "/mnt/orion-fcc/repo")


async def run_sandbox_sync_loop(
    stop: asyncio.Event,
    *,
    every_sec: Optional[float] = None,
    first_delay_sec: float = FIRST_DELAY_SEC,
    sync: Optional[Callable[[str], str]] = None,
    ws: Optional[str] = None,
) -> None:
    """Sync once after ``first_delay_sec``, then every ``every_sec``, until ``stop`` is set."""
    if sync is None and "pytest" in sys.modules:
        # A test process must never reset the live sandbox (2026-08-14: a Hub test run stashed and
        # moved Orion's checkout). Tests that drive the loop pass their own ``sync``.
        logger.info("sandbox_sync_loop_skipped_test_process")
        return
    every = interval_sec() if every_sec is None else every_sec
    if every <= 0:
        logger.info("sandbox_sync_loop_off %s=0", INTERVAL_ENV)
        return
    if sync is None:
        from orion.fcc.sandbox_sync import sync_fcc_sandbox as sync
    target = ws or workspace()
    delay = first_delay_sec
    while not stop.is_set():
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=delay)
        if stop.is_set():
            return
        try:
            result = await asyncio.to_thread(sync, target)
            logger.info("sandbox_sync_loop workspace=%s result=%s", target, result)
        except Exception:  # noqa: BLE001 -- a failed sync must never stop the next one
            logger.exception("sandbox_sync_loop_error workspace=%s", target)
        delay = every
