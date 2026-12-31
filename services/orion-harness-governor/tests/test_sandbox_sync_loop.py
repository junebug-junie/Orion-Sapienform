"""The sandbox git sync runs in the governor (issue #4358): app/sandbox_sync_loop.py."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import sandbox_sync_loop as loop  # noqa: E402


def test_interval_parsing() -> None:
    assert loop.interval_sec({}) == loop.DEFAULT_INTERVAL_SEC
    assert loop.interval_sec({loop.INTERVAL_ENV: "0"}) == 0
    assert loop.interval_sec({loop.INTERVAL_ENV: "-5"}) == 0
    assert loop.interval_sec({loop.INTERVAL_ENV: "junk"}) == loop.DEFAULT_INTERVAL_SEC
    assert loop.interval_sec({loop.INTERVAL_ENV: "90"}) == 90


def test_loop_syncs_then_repeats_and_stops() -> None:
    calls: list[str] = []

    async def main() -> None:
        stop = asyncio.Event()

        def sync(ws: str) -> str:
            calls.append(ws)
            if len(calls) == 3:
                stop.set()
            return "synced"

        await asyncio.wait_for(
            loop.run_sandbox_sync_loop(stop, every_sec=0.01, first_delay_sec=0, sync=sync, ws="/mnt/orion-fcc/repo"),
            5,
        )

    asyncio.run(main())
    assert calls == ["/mnt/orion-fcc/repo"] * 3


def test_a_failing_sync_does_not_stop_the_loop() -> None:
    calls: list[int] = []

    async def main() -> None:
        stop = asyncio.Event()

        def sync(_ws: str) -> str:
            calls.append(1)
            if len(calls) >= 2:
                stop.set()
            raise RuntimeError("git exploded")

        await asyncio.wait_for(loop.run_sandbox_sync_loop(stop, every_sec=0.01, first_delay_sec=0, sync=sync), 5)

    asyncio.run(main())
    assert len(calls) >= 2


def test_off_when_interval_is_zero() -> None:
    called: list[str] = []

    async def main() -> None:
        await asyncio.wait_for(
            loop.run_sandbox_sync_loop(asyncio.Event(), every_sec=0, sync=lambda ws: called.append(ws) or "x"), 1)

    asyncio.run(main())
    assert called == []


def test_real_sync_never_runs_in_a_test_process(monkeypatch) -> None:
    import orion.fcc.sandbox_sync as real

    called: list[str] = []
    monkeypatch.setattr(real, "sync_fcc_sandbox", lambda ws: called.append(ws) or "synced")

    async def main() -> None:
        await asyncio.wait_for(loop.run_sandbox_sync_loop(asyncio.Event(), every_sec=0.01, first_delay_sec=0), 1)

    asyncio.run(main())
    assert called == []


def test_stop_before_first_sync_runs_nothing() -> None:
    called: list[str] = []

    async def main() -> None:
        stop = asyncio.Event()
        stop.set()
        await loop.run_sandbox_sync_loop(stop, every_sec=10, first_delay_sec=10, sync=lambda ws: called.append(ws) or "x")

    asyncio.run(main())
    assert called == []
