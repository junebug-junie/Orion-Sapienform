"""The optional `route` field on a lease request (Orion's review of #4265, round 3, Q1).

The gateway now names the route it resolved, so the pool can check the judge's turn-cap exemption
against its own routes table. GpuLeaseRequestV1 is extra="forbid", so the rollout is consumer-first:
the field is left off the wire when unset (old callers send exactly what they sent before), and a
gateway that reaches a pool built before the field retries once without it instead of failing.
"""
from __future__ import annotations

import asyncio
import contextlib
from typing import Any

import pytest
from pydantic import ValidationError

from orion.core.bus.codec import OrionCodec
from orion.gpu_pool.client import gpu_lease, request_payload
from orion.schemas.gpu_pool import GpuLeaseGrantV1, GpuLeaseReplyV1, GpuLeaseRequestV1


def _grant(lease_id: str) -> GpuLeaseGrantV1:
    return GpuLeaseGrantV1(lease_id=lease_id, generation=1, role="agent", cards=["gpu1"],
                           url="http://agent:8015", served_by="circe-worker-agent")


_OLD_FIELDS = set(GpuLeaseRequestV1.model_fields) - {"route"}


class WireBus:
    """Records each lease RPC's wire payload (real codec) and answers like an old or a new pool."""

    def __init__(self, *, old_pool: bool):
        self.codec = OrionCodec()
        self.payloads: list[dict[str, Any]] = []
        self.old_pool = old_pool

    async def rpc_request(self, request_channel, envelope, *, reply_channel, timeout_sec=60.0, health_label=None):
        wire = self.codec.decode(self.codec.encode(envelope)).envelope
        payload = dict(wire.payload)
        self.payloads.append(payload)
        extra = sorted(set(payload) - _OLD_FIELDS) if self.old_pool else []
        if extra:
            # What services/orion-gpu-pool/app/main.py _on_lease answers on a validation error.
            reply = GpuLeaseReplyV1(status="unavailable",
                                    reason=f"invalid:1 validation error for GpuLeaseRequestV1\n{extra[0]}\n"
                                           "  Extra inputs are not permitted"[:300])
        elif payload.get("verb") == "acquire":
            reply = GpuLeaseReplyV1(status="granted", lease_id="l-1", grant=_grant("l-1"))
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


def test_route_is_left_off_the_wire_when_unset():
    req = GpuLeaseRequestV1(verb="acquire", work_class="judge", holder="cortex-exec")
    assert "route" not in request_payload(req)
    assert request_payload(req.model_copy(update={"route": "judge"}))["route"] == "judge"


@pytest.mark.asyncio
async def test_a_new_pool_receives_the_route():
    bus = WireBus(old_pool=False)
    async with gpu_lease(bus, work_class="judge", holder="cortex-exec", route="judge", deadline_sec=5):
        pass
    assert bus.payloads[0]["verb"] == "acquire" and bus.payloads[0]["route"] == "judge"
    assert "route" not in bus.payloads[1]   # the release never carries it


@pytest.mark.asyncio
async def test_a_gateway_deployed_before_the_pool_still_gets_its_lease():
    # Consumer-first: an old pool refuses the unknown field; the client asks once more without it.
    bus = WireBus(old_pool=True)
    async with gpu_lease(bus, work_class="judge", holder="cortex-exec", route="judge", deadline_sec=5) as lease:
        assert lease.lease_id == "l-1"
    first, second = bus.payloads[0], bus.payloads[1]
    assert first["route"] == "judge" and "route" not in second and second["verb"] == "acquire"


def test_only_an_unknown_route_field_triggers_the_retry():
    from orion.gpu_pool.client import _route_refused

    # The real old-pool message, from pydantic, for the route field.
    with pytest.raises(ValidationError) as exc:
        GpuLeaseRequestV1.model_validate({"verb": "acquire", "route": "judge", "bogus": 1})
    assert "Extra inputs" in str(exc.value)
    assert _route_refused("invalid:1 validation error for GpuLeaseRequestV1\nroute\n  Extra inputs are not permitted")
    # Another validation error whose printed input merely contains 'route' does not retry.
    assert not _route_refused("invalid:1 validation error\npriority\n  Input should be 'system' "
                              "[input_value={'route': 'judge'}]")
    assert not _route_refused("unknown_class:judge")


@pytest.mark.asyncio
async def test_a_caller_without_a_route_never_retries():
    bus = WireBus(old_pool=True)
    async with gpu_lease(bus, work_class="metacog", holder="x", deadline_sec=5):
        pass
    assert [p["verb"] for p in bus.payloads] == ["acquire", "release"]


@pytest.mark.asyncio
async def test_an_attach_under_a_hold_drops_the_route_on_purpose():
    # PR #4355 Q3: the gateway passes route even under a hold. An attach child sits in its hold's slot at the
    # hold's priority (#4217), so it has no turn cap for the route to exempt it from; the client leaves the
    # route off. Pinned so the drop is a decision, not an accident.
    from orion.schemas.gpu_pool import GpuLeaseRefV1

    bus = WireBus(old_pool=False)
    hold = GpuLeaseRefV1(lease_id="h-1", generation=1, role="agent", holder="durable-runs:r")
    from orion.gpu_pool.client import LeaseUnavailable

    with pytest.raises(LeaseUnavailable):   # WireBus grants acquire only; the payload is what this test reads
        async with gpu_lease(bus, work_class="judge", holder="cortex-exec", route="judge", hold=hold,
                             deadline_sec=5):
            pass
    assert bus.payloads[0]["verb"] == "attach" and bus.payloads[0]["hold_lease_id"] == "h-1"
    # PR #4355, Orion round 2, Q4: no payload at all carries the route, and the refused attach is the only
    # request -- a later client that retried it as a plain acquire (with or without the route) fails here.
    assert [p["verb"] for p in bus.payloads] == ["attach"]
    assert all("route" not in p for p in bus.payloads)


def test_the_premise_the_request_model_refuses_unknown_fields():
    # Why the retry exists: a pool's request model forbids extra fields, so an old pool refuses `route`.
    assert GpuLeaseRequestV1.model_config.get("extra") == "forbid"
    with pytest.raises(ValidationError):
        GpuLeaseRequestV1.model_validate({"verb": "acquire", "not_a_field": 1})
