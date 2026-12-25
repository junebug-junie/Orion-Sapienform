"""The acceptance pool stand-in sends what the real client sends (PR #4355, Orion Q1/Q2).

``pool_fixture.InProcessPool.gateway_gpu_lease`` stands in for ``orion.gpu_pool.client.gpu_lease`` inside the
gateway. It once built its own request and silently dropped ``route`` (main's durable-runs CI after
PR #4265), ``min_ctx_tokens`` and ``retryable``. These tests send the same kwargs through the real client
(over the real codec) and through the fixture's builder, and require the same wire payload.
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib
import sys
from datetime import datetime, timezone
from typing import Any

import pytest

from orion.core.bus.codec import OrionCodec
from orion.gpu_pool.client import LeaseUnavailable, gpu_lease, request_payload
from orion.schemas.gpu_pool import GpuLeaseGrantV1, GpuLeaseRefV1, GpuLeaseReplyV1

from orion.gpu_pool.config import DEFAULT_PATH, load_pool_config
from tests.acceptance_turn import ROOT, _package
from tests.pool_fixture import _BUILD_KWARGS, _GPU_LEASE_KWARGS, CFG, fixture_lease_request

HOLD = GpuLeaseRefV1(lease_id="h-1", generation=3, role="agent", holder="durable-runs:r")


class RecordingBus:
    """Grants every acquire/attach at once and records each wire payload (real codec)."""

    def __init__(self):
        self.codec = OrionCodec()
        self.payloads: list[dict[str, Any]] = []

    async def rpc_request(self, request_channel, envelope, *, reply_channel, timeout_sec=60.0, health_label=None):
        payload = dict(self.codec.decode(self.codec.encode(envelope)).envelope.payload)
        self.payloads.append(payload)
        if payload.get("verb") in ("acquire", "attach"):
            grant = GpuLeaseGrantV1(lease_id="l-1", generation=1, role="agent", cards=["gpu1"],
                                    url="http://agent:8015", served_by="w")
            reply = GpuLeaseReplyV1(status="granted", lease_id="l-1", grant=grant)
        else:
            reply = GpuLeaseReplyV1(status="ok", lease_id=payload.get("lease_id"))
        out = envelope.model_copy(update={"payload": reply.model_dump(mode="json")})
        return {"type": "message", "channel": reply_channel, "data": self.codec.encode(out)}

    @contextlib.asynccontextmanager
    async def subscribe(self, *channels, patterns=False):
        yield object()

    async def iter_messages(self, pubsub):
        await asyncio.Event().wait()
        yield  # pragma: no cover


def gateway_call_sites(monkeypatch) -> dict[str, dict[str, Any]]:
    """The kwargs the gateway's real ``PoolLease.acquire`` passes to gpu_lease, captured from the code itself
    (services/orion-llm-gateway/app/pool_placement.py), one entry per production call shape that the
    fixture stands in for (PR #4355, Orion round 2, Q3): a plain acquire on a route (the gpu2 judge leaving
    its hold) and an attach under a durable run's hold (every other call of a held turn). The run's own hold
    is not here: durable-runs asks for it with ``acquire_hold``, which reaches the in-process pool through
    the real client and codec, with no stand-in in between."""
    _package(monkeypatch, "parity_gateway", ROOT / "services/orion-llm-gateway/app")
    placement = importlib.import_module("parity_gateway.pool_placement")
    for name in [m for m in sys.modules if m.startswith("parity_gateway.")]:
        module = sys.modules.pop(name)
        monkeypatch.setitem(sys.modules, name, module)   # recorded as new, so teardown removes it again
    monkeypatch.setattr(placement.settings, "gpu_pool_config_path", str(DEFAULT_PATH))
    placement.reset_pool_config_cache()
    seen: list[dict[str, Any]] = []

    @contextlib.asynccontextmanager
    async def capture(_bus, **kw):
        seen.append(kw)
        raise LeaseUnavailable("captured")
        yield  # pragma: no cover

    monkeypatch.setattr(placement, "gpu_lease", capture)
    monkeypatch.setattr(placement, "_bus", object())
    placement.reset_pool_unreachable()
    routes = placement.pool_routes()

    async def call(route: str, hold: GpuLeaseRefV1 | None) -> dict[str, Any]:
        lease = placement.PoolLease(route=route, spec=routes[route], holder="cortex-exec", turn_correlation_id="c-1",
                                    min_ctx_tokens=8192, deadline_sec=30.0, hold=hold)
        before = len(seen)
        with pytest.raises(LeaseUnavailable):
            await lease.acquire()
        assert len(seen) == before + 1, f"PoolLease.acquire({route!r}) never reached gpu_lease"
        return seen[-1]

    async def both():
        return {"gateway-plain-acquire-judge": await call("judge", None),
                "gateway-attach-under-hold": await call("agent", HOLD)}

    return asyncio.run(both())


# gpu_lease shapes the fixture never stands in for, kept so every builder argument stays pinned by a case.
OTHER_SHAPES = {
    # The shape of services/orion-hub/scripts/retro_watch.py _default_seat: a hold through gpu_lease (kind="hold"),
    # with a request_id and turn_correlation_id (the class and holder here are placeholders).
    "hub-retro-watch-hold": dict(work_class="metacog", holder="hub-retro-watch", priority="system", kind="hold",
                                 deadline_sec=60.0, turn_correlation_id="want-1", request_id="retro_watch:want-1"),
    # No production gpu_lease caller sends retryable=True today (durable-runs' holds use acquire_hold).
    "retryable-background": dict(work_class="metacog", holder="x", priority="background", kind="request",
                                 deadline_sec=10.0, retryable=True),
    # The shape of orion/evals/leased_llm.py's hold in an open debug lane: the session it belongs to, and the proof.
    "operator-debug-lane-hold": dict(work_class="operator_agent", holder="operator:eval", priority="background",
                                     kind="hold", deadline_sec=60.0, request_id="operator:eval:1",
                                     debug=("session-1", "a" * 64)),
}


async def _real_and_fixture_payloads(kw: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The first wire payload the real client sends for ``kw`` (over the real codec), and the fixture's."""
    kw = {"request_id": "rid-1", **kw}
    bus = RecordingBus()
    async with gpu_lease(bus, **kw):
        pass
    real = bus.payloads[0]
    ours = request_payload(fixture_lease_request(datetime.now(timezone.utc), **kw))
    # The deadline is the only field allowed to differ: the client uses the wall clock, the fixture its fake one.
    real.pop("deadline_at"); ours.pop("deadline_at")
    return real, ours


def test_the_fixture_sends_what_the_real_client_sends_for_every_gateway_call_site(monkeypatch):
    sites = gateway_call_sites(monkeypatch)
    for name, kw in {**sites, **OTHER_SHAPES}.items():
        real, ours = asyncio.run(_real_and_fixture_payloads(kw))
        assert ours == real, name
    # The two gateway shapes are what the acceptance test leans on: the judge's plain acquire names its route;
    # an attach under the hold is an attach, and the client leaves the route it was given off the wire.
    plain, _ = asyncio.run(_real_and_fixture_payloads(sites["gateway-plain-acquire-judge"]))
    assert (plain["verb"], plain["work_class"], plain["route"]) == ("acquire", "judge", "judge")
    assert sites["gateway-attach-under-hold"]["route"] == "agent" and sites["gateway-attach-under-hold"]["hold"] == HOLD
    attach, _ = asyncio.run(_real_and_fixture_payloads(sites["gateway-attach-under-hold"]))
    assert attach["verb"] == "attach" and "route" not in attach
    debug, _ = asyncio.run(_real_and_fixture_payloads(OTHER_SHAPES["operator-debug-lane-hold"]))
    assert (debug["debug_session"], debug["debug_proof"]) == ("session-1", "a" * 64)


def test_the_fixture_drops_only_the_kwargs_it_handles_itself():
    # deadline_sec becomes deadline_at on the fake clock; heartbeat_sec is after the request. A new gpu_lease
    # kwarg that is not a builder argument fails here instead of being dropped by the fixture.
    assert _GPU_LEASE_KWARGS - _BUILD_KWARGS == {"deadline_sec", "heartbeat_sec"}


def test_every_builder_argument_is_exercised_by_a_parity_case(monkeypatch):
    shapes = {**gateway_call_sites(monkeypatch), **OTHER_SHAPES}
    covered = set().union(*shapes.values()) | {"request_id"}
    assert _BUILD_KWARGS - covered == set()


def test_a_kwarg_the_client_does_not_take_is_refused_not_dropped():
    with pytest.raises(TypeError, match="not_a_gpu_lease_kwarg"):
        fixture_lease_request(datetime.now(timezone.utc), work_class="judge", holder="x", not_a_gpu_lease_kwarg=1)


def test_the_fixture_pool_runs_on_the_production_routes_table():
    # PR #4355, Orion round 2, Q1: the in-process pool loads config/gpu_pool.yaml itself, so a judge route
    # missing there (or mapped to another class) fails the gpu2 acceptance cases instead of passing quietly.
    assert DEFAULT_PATH == ROOT / "config" / "gpu_pool.yaml"
    # The digest is taken at load time, so it also pins that cold() and nothing else touched the file's
    # content; the routes compare pins that nobody edited the loaded routes table afterwards (code review).
    production = load_pool_config()
    assert CFG.digest == production.digest
    assert dict(CFG.routes) == dict(production.routes)
    assert CFG.routes["judge"].work_class == "judge"
