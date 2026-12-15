"""A night Orion rests is not a failed job: nothing is tried, no attempt is spent, nobody is told it gave up."""
from __future__ import annotations

import asyncio

from app.daily_retry_gate import MAX_UNKNOWN_ATTEMPTS, DailyAttemptGate, DailyAttemptResult, run_gated_daily_tick


def test_the_job_waits_out_the_rest_and_runs_on_the_wake():
    gate, calls, told, done, resting = DailyAttemptGate(), [], [], [], [True]

    async def execute():
        calls.append(1)
        return DailyAttemptResult(completed=True)

    async def note(into, x):
        into.append(x)

    async def tick(now):
        return await run_gated_daily_tick(
            job_key="j", due=True, local_date="2026-12-15", now=now, gate=gate, execute=execute,
            on_completed=lambda d: note(done, d), on_gave_up=lambda g: note(told, g),
            resting=lambda: asyncio.sleep(0, resting[0]))

    async def go():
        assert {await tick(i * 3600.0) for i in range(MAX_UNKNOWN_ATTEMPTS + 2)} == {"resting"}
        assert calls == [] and told == [] and gate.attempts("j", "2026-12-15") == 0
        resting[0] = False
        assert await tick(1e6) == "completed"
        assert done == ["2026-12-15"]
    asyncio.run(go())
