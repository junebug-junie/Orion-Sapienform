"""Daily deterministic archive pass for unused scratch wiki pages (Swing 3).

Spec: docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md ("Swing 3 — idea 2 continued,
archive unused scratch pages"). Runs in the governor because the governor mounts /mnt/orion-fcc
writable (Hub is read-only; durable-runs does not mount wiki/).

No LLM, no GPU lease. Marks scratch pages with no Orion-turn `wiki <slug>` open for
``ORION_WIKI_ARCHIVE_DAYS`` (default 30) as ``archived`` in ``wiki/.status.jsonl``.
Ships off (``ORION_WIKI_ARCHIVE_ENABLED=false``) until Swing 1 has enough live opens.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
from contextlib import suppress
from typing import Callable, Optional

logger = logging.getLogger("orion-harness-governor.wiki_archive_loop")

ENABLED_ENV = "ORION_WIKI_ARCHIVE_ENABLED"
DAYS_ENV = "ORION_WIKI_ARCHIVE_DAYS"
INTERVAL_ENV = "ORION_WIKI_ARCHIVE_INTERVAL_SEC"
DEFAULT_INTERVAL_SEC = 86400.0
DEFAULT_DAYS = 30
FIRST_DELAY_SEC = 300.0


def enabled(environ: Optional[dict] = None) -> bool:
    from orion.dig.wiki import archive_enabled

    return archive_enabled(environ)


def interval_sec(environ: Optional[dict] = None) -> float:
    raw = (environ if environ is not None else os.environ).get(INTERVAL_ENV, "")
    try:
        value = float(raw) if str(raw).strip() else DEFAULT_INTERVAL_SEC
    except ValueError:
        logger.warning("wiki_archive_bad_interval value=%r (using %s)", raw, DEFAULT_INTERVAL_SEC)
        return DEFAULT_INTERVAL_SEC
    return max(0.0, value)


def days_window(environ: Optional[dict] = None) -> int:
    from orion.dig.wiki import archive_days

    return archive_days(environ)


async def run_wiki_archive_loop(
    stop: asyncio.Event,
    *,
    is_enabled: Optional[bool] = None,
    every_sec: Optional[float] = None,
    days: Optional[int] = None,
    first_delay_sec: float = FIRST_DELAY_SEC,
    runner: Optional[Callable[[int], dict]] = None,
) -> None:
    """Run one deterministic archive pass after ``first_delay_sec``, then every ``every_sec``."""
    if runner is None and "pytest" in sys.modules:
        logger.info("wiki_archive_loop_skipped_test_process")
        return
    if not (enabled() if is_enabled is None else is_enabled):
        logger.info("wiki_archive_loop_off %s=false", ENABLED_ENV)
        return
    every = interval_sec() if every_sec is None else every_sec
    if every <= 0:
        logger.info("wiki_archive_loop_off %s=0", INTERVAL_ENV)
        return
    window_days = days_window() if days is None else max(1, int(days))
    if runner is None:
        from orion.dig.wiki import archive_unused

        def _run_real(d: int) -> dict:
            return archive_unused(days=d)

        runner = _run_real
    delay = first_delay_sec
    while not stop.is_set():
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=delay)
        if stop.is_set():
            return
        try:
            result = await asyncio.to_thread(runner, window_days)
            logger.info(
                "wiki_archive_pass checked=%d archived=%d skipped_archived=%d days=%d",
                int(result.get("checked", 0)),
                int(result.get("archived", 0)),
                int(result.get("skipped_archived", 0)),
                window_days,
            )
        except Exception:  # noqa: BLE001 -- a failed pass must never stop the next day's pass
            logger.exception("wiki_archive_loop_error")
        delay = every
