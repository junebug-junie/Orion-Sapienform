"""The acceptance pool stand-in sends what the real client sends (PR #4355, Orion Q1/Q2).

``pool_fixture.InProcessPool.gateway_gpu_lease`` stands in for ``orion.gpu_pool.client.gpu_lease`` inside the
gateway. It once built its own request and silently dropped ``route`` (main's durable-runs CI after
PR #4265), ``min_ctx_tokens`` and ``retryable``. These tests send the same kwargs through the real client
(over the real codec) and through the fixture's builder, and require the same wire payload.
"""
from __future__ import annotations

import asyncio
import contextlib
from datetime import datetime, timezone
from typing import Any

import pytest

from orion.core.bus.codec import OrionCodec
from orion.gpu_pool.client import gpu_lease, request_payload
from orion.schemas.gpu_pool import GpuLeaseGrantV1, GpuLeaseRefV1, GpuLeaseReplyV1

from tests.pool_fixture import _BUILD_KWARGS, _GPU_LEASE_KWARGS, fixture_lease_request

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


CASES = {
    # What pool_placement.PoolLease.acquire sends (services/orion-llm-gateway/app/pool_placement.py).
    "gateway-judge-acquire": dict(work_class="judge", holder="cortex-exec", priority="system", kind="request",
                                  deadline_sec=30.0, min_ctx_tokens=8192, turn_correlation_id="c-1",
                                  route="judge"),
    "gateway-attach-under-hold": dict(work_class="agent", holder="cortex-exec", priority="system", kind="request",
                                      deadline_sec=30.0, min_ctx_tokens=65536, turn_correlation_id="c-1",
                                      hold=HOLD, route="agent"),
    "retryable-background": dict(work_class="metacog", holder="x", priority="background", kind="request",
                                 deadline_sec=10.0, retryable=True),
    "bare": dict(work_class="metacog", holder="x"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("kw", list(CASES.values()), ids=list(CASES))
async def test_the_fixture_sends_what_the_real_client_sends(kw):
    bus = RecordingBus()
    async with gpu_lease(bus, request_id="rid-1", **kw):
        pass
    real = bus.payloads[0]
    ours = request_payload(fixture_lease_request(datetime.now(timezone.utc), request_id="rid-1", **kw))
    # The deadline is the only field allowed to differ: the client uses the wall clock, the fixture its fake one.
    real.pop("deadline_at"); ours.pop("deadline_at")
    assert ours == real


def test_the_fixture_drops_only_the_kwargs_it_handles_itself():
    # deadline_sec becomes deadline_at on the fake clock; heartbeat_sec is after the request. A new gpu_lease
    # kwarg that is not a builder argument fails here instead of being dropped by the fixture.
    assert _GPU_LEASE_KWARGS - _BUILD_KWARGS == {"deadline_sec", "heartbeat_sec"}


def test_every_builder_argument_is_exercised_by_a_parity_case():
    covered = set().union(*CASES.values()) | {"request_id"}
    assert _BUILD_KWARGS - covered == set()


def test_a_kwarg_the_client_does_not_take_is_refused_not_dropped():
    with pytest.raises(TypeError, match="not_a_gpu_lease_kwarg"):
        fixture_lease_request(datetime.now(timezone.utc), work_class="judge", holder="x", not_a_gpu_lease_kwarg=1)
