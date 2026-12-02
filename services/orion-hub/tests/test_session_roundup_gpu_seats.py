"""Orion's PR review round-ups hold one agent-class GPU lease each, and up to HUB_SESSION_ROUNDUP_MAX_CONCURRENT run at
once. Juniper's rule (2026-12-01): a round-up never runs on circe gpu3 (role ``fast``, the fast/metacog card), and
uses circe gpu0 (role ``chat``) only while Juniper has lent gpu0. This pins both on the repo's real
config/gpu_pool.yaml and the pool's real scheduler, starting from the admission Hub actually submits.
"""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HUB_ROOT.parents[1]
for p in (str(REPO_ROOT), str(HUB_ROOT), str(HUB_ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

from orion.gpu_pool.config import load_pool_config  # noqa: E402
from orion.gpu_pool.scheduler import CardLive, Grant, LeaseView, RoleLive, schedule  # noqa: E402

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
CFG = load_pool_config()


def _roundup_admission(monkeypatch) -> dict:
    """The admission of a real round-up request, built by the loop itself (fake store and durable-runs)."""
    from scripts import session_roundup_loop as srl
    from session_thread_fakes import STORE_FUNCTIONS, Clock, FakeCommenter, FakeDurable, FakeStore

    async def go():
        clock = Clock(T0)
        store = FakeStore(clock)
        # Patched on THIS test's module object (another test may have re-imported ``scripts``).
        for name in STORE_FUNCTIONS:
            monkeypatch.setattr(srl, name, getattr(store, name))
        durable = FakeDurable()
        loop = srl.SessionRoundupLoop(enabled=True, pool_provider=lambda: object(), durable_client=durable,
                                      commenter=FakeCommenter(), clock=clock)
        await loop.intake(session_id="s", title="t", body="Please read.", pr_number=1, branch="feat/x")
        clock.to_next_hour()
        await loop.tick()
        return durable.submits[0]["json"]["admission"]

    return asyncio.run(go())


def _work_class(admission: dict) -> str:
    # Same lookup as services/orion-durable-runs/app/pool_hold.py hold_placement for an llm.route.* resource.
    assert str(admission["resource"]).startswith("llm.route.")
    return CFG.routes[admission["preferred_lane"]].work_class


def test_the_roundup_class_has_no_gpu3_role(monkeypatch):
    admission = _roundup_admission(monkeypatch)
    assert (admission["preferred_lane"], admission["resource"], admission["priority"]) == (
        "agent", "llm.route.agent", "system")
    roles = CFG.classes[_work_class(admission)].roles
    assert "fast" not in roles
    cards = {c for r in roles for c in CFG.roles[r].cards}
    assert "gpu3" not in cards
    # And no role the class can use sits on gpu3 under another name.
    assert all("gpu3" not in CFG.roles[r].cards for r in roles)


def _roles():
    return {
        "chat": RoleLive("chat", True, 4, 65536, True),
        "agent": RoleLive("agent", True, 2, 131072, False),
        "agent-gpu2": RoleLive("agent-gpu2", True, 2, 131072, False),
        "agent-deep": RoleLive("agent-deep", True, 2, 131072, False),
        "fast": RoleLive("fast", True, 10, 131072, False),   # healthy, idle, many slots: tempting
    }


def _cards(*, gpu0_lent: bool):
    cards = {c: CardLive(c) for c in CFG.cards}
    cards["gpu0"].lent = gpu0_lent
    if "gpu2" in cards:
        cards["gpu2"].swapped_in = {"agent-gpu2"}
    return cards


@pytest.mark.parametrize("gpu0_lent", [False, True])
def test_parallel_roundup_holds_never_land_on_gpu3_and_use_gpu0_only_when_lent(monkeypatch, gpu0_lent):
    work_class = _work_class(_roundup_admission(monkeypatch))
    # More round-up holds than seats: the scheduler has every reason to look further.
    holds = [LeaseView(lease_id=f"r{i}", work_class=work_class, priority="system", status="queued",
                       created_at=T0, kind="hold") for i in range(6)]
    granted = {d.lease_id: d.role for d in schedule(CFG, _roles(), _cards(gpu0_lent=gpu0_lent), holds, T0)
               if isinstance(d, Grant)}
    assert granted, "no round-up hold was placed at all"
    assert "fast" not in granted.values()
    assert all("gpu3" not in CFG.roles[r].cards for r in granted.values())
    assert ("chat" in granted.values()) is gpu0_lent
    # Each seat takes at most its hold cap, so parallel rounds spread over seats.
    for role in set(granted.values()):
        assert list(granted.values()).count(role) <= max(1, CFG.roles[role].max_holds or 1)
