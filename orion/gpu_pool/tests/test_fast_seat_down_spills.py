"""When the fast seat (gpu3, the 9B worker) is down, fast and metacog calls borrow the Strata agent
seat on gpu1. Raised on PR #4056: a rebuilt 9B image that fails to boot leaves the seat absent, and
test_scheduler.py only pinned the spill for a FULL seat (test_metacog_spills_up_to_agent_when_gpu3_is_full),
on a two-worker fixture. This uses the repo's real config/gpu_pool.yaml.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from orion.gpu_pool.config import load_pool_config
from orion.gpu_pool.scheduler import CardLive, Grant, LeaseView, RoleLive, schedule

T0 = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
CFG = load_pool_config()


def _roles(fast_healthy: bool):
    return {
        "chat": RoleLive("chat", True, 1, 65536, True),
        "agent": RoleLive("agent", True, 2, 131072, False),
        "agent-gpu2": RoleLive("agent-gpu2", True, 2, 131072, False),
        "agent-deep": RoleLive("agent-deep", False, 0, None, False),  # hecate off, as on 2026-11-30
        "fast": RoleLive("fast", fast_healthy, 10, 32768, False),
    }


@pytest.mark.parametrize("work_class", ["fast", "metacog"])
@pytest.mark.parametrize("priority", ["system", "interactive", "background", "perception"])
def test_fast_and_metacog_borrow_agent_when_the_fast_seat_is_down(work_class, priority):
    q = LeaseView(lease_id="q", work_class=work_class, priority=priority, status="queued", role=None,
                  created_at=T0)
    cards = {c: CardLive(c) for c in CFG.cards}
    up = schedule(CFG, _roles(True), cards, [q], T0)
    down = schedule(CFG, _roles(False), cards, [q], T0)
    assert {d.lease_id: d.role for d in up if isinstance(d, Grant)} == {"q": "fast"}
    assert {d.lease_id: d.role for d in down if isinstance(d, Grant)} == {"q": "agent"}
