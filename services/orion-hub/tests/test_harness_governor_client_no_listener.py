"""A request sent while the governor restarts waits for it, instead of reaching nobody.

Issue #5363: a message published while the governor was down reached no subscriber, and Hub waited
its whole RPC timeout (8300 s live) for a reply that could not come."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

HUB = Path(__file__).resolve().parents[1]
if str(HUB) not in sys.path:
    sys.path.insert(0, str(HUB))

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef  # noqa: E402
from scripts import harness_governor_client as client_mod  # noqa: E402


class _CountingBus:
    def __init__(self, heard: list[int]) -> None:
        self.heard = list(heard)
        self.sent = 0

    async def _publish_counting_listeners(self, channel, envelope):
        self.sent += 1
        return self.heard.pop(0) if self.heard else 1


def _envelope() -> BaseEnvelope:
    return BaseEnvelope(kind="harness.run.request.v1", source=ServiceRef(name="hub"), payload={})


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(client_mod, "NO_LISTENER_RETRY_SEC", 0.01)


@pytest.mark.asyncio
async def test_a_request_nobody_heard_is_sent_again_until_the_governor_is_back():
    bus = _CountingBus([0, 0, 1])
    client = client_mod.HarnessGovernorClient(bus)
    assert await client._publish_until_heard("orion:harness:run:request", _envelope(), "c1") is True
    assert bus.sent == 3


@pytest.mark.asyncio
async def test_a_governor_that_never_comes_back_ends_the_wait(monkeypatch):
    monkeypatch.setattr(client_mod, "NO_LISTENER_WAIT_SEC", 0.05)
    bus = _CountingBus([0] * 1000)
    client = client_mod.HarnessGovernorClient(bus)
    result = await asyncio.wait_for(client._publish_until_heard("ch", _envelope(), "c2"), 2)
    assert result is False


@pytest.mark.asyncio
async def test_a_request_heard_at_once_is_sent_once():
    bus = _CountingBus([1])
    client = client_mod.HarnessGovernorClient(bus)
    assert await client._publish_until_heard("ch", _envelope(), "c3") is True
    assert bus.sent == 1
