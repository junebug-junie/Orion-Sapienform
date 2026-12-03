"""The gateway names the route it resolved on every pool lease (Orion's review of #4265, round 3, Q1).

The pool keeps the finalize judge of a background-held turn at its route's priority only when the
route the gateway names maps to class judge in the pool's own routes table. Without the route the pool
caps the judge like any other call, so this wire field is what the exemption hangs on.
"""
from __future__ import annotations

import contextlib
from pathlib import Path

import pytest

from orion.gpu_pool.client import LeaseUnavailable
from orion.gpu_pool.config import load_pool_config

from app import pool_placement

CFG = load_pool_config(Path(__file__).resolve().parents[3] / "config" / "gpu_pool.yaml")


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["judge", "agent", "metacog"])
async def test_every_pool_lease_names_its_route(fake_pool, route):
    lease = pool_placement.PoolLease(route=route, spec=CFG.routes[route], holder="cortex-exec",
                                     turn_correlation_id="turn-1", min_ctx_tokens=0, deadline_sec=5)
    with contextlib.suppress(LeaseUnavailable):
        await lease.acquire()
        await lease.release()
    assert fake_pool.calls and fake_pool.calls[0]["route"] == route
    assert fake_pool.calls[0]["work_class"] == CFG.routes[route].work_class
