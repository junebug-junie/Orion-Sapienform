"""Swing 3 daily scratch-wiki archive loop in the governor: app/wiki_archive_loop.py."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import wiki_archive_loop as loop  # noqa: E402


def test_env_parsing() -> None:
    assert loop.enabled({}) is False
    assert loop.enabled({loop.ENABLED_ENV: "false"}) is False
    assert loop.enabled({loop.ENABLED_ENV: "true"}) is True
    assert loop.enabled({loop.ENABLED_ENV: "1"}) is True
    assert loop.interval_sec({}) == loop.DEFAULT_INTERVAL_SEC
    assert loop.interval_sec({loop.INTERVAL_ENV: "0"}) == 0
    assert loop.interval_sec({loop.INTERVAL_ENV: "junk"}) == loop.DEFAULT_INTERVAL_SEC
    assert loop.days_window({}) == loop.DEFAULT_DAYS
    assert loop.days_window({loop.DAYS_ENV: "0"}) == 1
    assert loop.days_window({loop.DAYS_ENV: "14"}) == 14


def test_loop_skips_when_flag_is_off() -> None:
    called: list[int] = []

    async def main() -> None:
        await asyncio.wait_for(
            loop.run_wiki_archive_loop(
                asyncio.Event(),
                is_enabled=False,
                every_sec=0.01,
                first_delay_sec=0,
                runner=lambda d: called.append(d) or {"checked": 0, "archived": 0, "skipped_archived": 0},
            ),
            1,
        )

    asyncio.run(main())
    assert called == []


def test_loop_runs_archive_and_recovers_from_error() -> None:
    seen: list[int] = []

    async def main() -> None:
        stop = asyncio.Event()

        def runner(days: int) -> dict:
            seen.append(days)
            if len(seen) == 1:
                raise RuntimeError("transient disk error")
            stop.set()
            return {"checked": 2, "archived": 1, "skipped_archived": 0}

        await asyncio.wait_for(
            loop.run_wiki_archive_loop(
                stop,
                is_enabled=True,
                every_sec=0.01,
                days=30,
                first_delay_sec=0,
                runner=runner,
            ),
            5,
        )

    asyncio.run(main())
    assert seen == [30, 30]


def test_real_archive_never_runs_in_a_test_process(monkeypatch) -> None:
    import orion.dig.wiki as wiki_mod

    called: list[int] = []
    monkeypatch.setattr(wiki_mod, "archive_unused", lambda **kw: called.append(1) or {})

    async def main() -> None:
        await asyncio.wait_for(
            loop.run_wiki_archive_loop(asyncio.Event(), is_enabled=True, every_sec=0.01, first_delay_sec=0),
            1,
        )

    asyncio.run(main())
    assert called == []
