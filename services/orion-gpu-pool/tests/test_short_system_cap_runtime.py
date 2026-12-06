"""Admit-time refuse for short system-cap windows (Orion r2 on PR #4454)."""
from __future__ import annotations

from orion.gpu_pool.short_system_cap import REFUSE_ARMED_NON_SMOKE, REFUSE_UNARMED
from orion.schemas.gpu_pool import GpuLeaseRequestV1
from tests.test_runtime import CFG, boot, make, run


def _hold(holder: str, rid: str) -> GpuLeaseRequestV1:
    return GpuLeaseRequestV1(
        verb="acquire", work_class="agent", holder=holder, request_id=rid,
        priority="system", kind="hold",
    )


def test_unarmed_below_floor_refuses_system_holds_at_admit():
    async def go():
        cfg = CFG.model_copy(update={
            "defaults": CFG.defaults.model_copy(update={"system_max_hold_sec": 90}),
        })
        rt, _ = make()
        rt.cfg = cfg
        rt.short_system_cap_armed = False
        await boot(rt)
        reply = await rt.acquire(_hold("durable-runs:sitting", "short-cap-1"))
        assert reply.status == "unavailable" and reply.reason == REFUSE_UNARMED

    run(go())


def test_armed_below_floor_allows_smoke_and_refuses_sitting():
    async def go():
        cfg = CFG.model_copy(update={
            "defaults": CFG.defaults.model_copy(update={"system_max_hold_sec": 90}),
        })
        rt, _ = make()
        rt.cfg = cfg
        rt.short_system_cap_armed = True
        await boot(rt)
        sitting = await rt.acquire(_hold("durable-runs:session-roundup", "short-cap-sit"))
        assert sitting.status == "unavailable" and sitting.reason == REFUSE_ARMED_NON_SMOKE
        smoke = await rt.acquire(_hold("verify-live:4418", "short-cap-smoke"))
        assert smoke.status in ("granted", "queued"), smoke

    run(go())
