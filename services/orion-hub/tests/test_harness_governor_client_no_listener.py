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


CORR5 = "00000000-0000-4000-8000-000000000005"


class _FailingBus(_CountingBus):
    async def _publish_counting_listeners(self, channel, envelope):
        self.sent += 1
        raise RuntimeError("NOPERM this user has no permissions to run the 'pubsub' command")


@pytest.mark.asyncio
async def test_a_failed_listener_count_counts_as_heard_and_is_not_sent_again():
    bus = _FailingBus([])
    client = client_mod.HarnessGovernorClient(bus)
    assert await client._publish_until_heard("ch", _envelope(), "c4") is True
    assert bus.sent == 1


@pytest.mark.asyncio
async def test_a_turn_stopped_while_it_waits_for_a_governor_is_not_sent_again():
    # Review, PR #5364: the new governor must not run a turn Juniper stopped during the restart.
    bus = _CountingBus([0] * 1000)

    async def publish(channel, envelope):
        return None

    bus.publish = publish
    client = client_mod.HarnessGovernorClient(bus)
    waiting = asyncio.create_task(client._publish_until_heard("ch", _envelope(), CORR5))
    await asyncio.sleep(0.03)
    await client.cancel(correlation_id=CORR5, reason="user_stop")
    assert await asyncio.wait_for(waiting, 2) is False
    sent = bus.sent
    await asyncio.sleep(0.05)
    assert bus.sent == sent


@pytest.mark.asyncio
async def test_a_fenced_run_goes_where_an_older_governor_does_not_listen(monkeypatch):
    """A governor from before the fence would run it with everything of Juniper's. It is not on this channel: nobody hears it, and the
    turn ends."""
    from types import SimpleNamespace

    from orion.common_ground.fence import FENCED_RUN_REQUEST_CHANNEL
    from orion.schemas.harness_finalize import HarnessRunRequestV1
    from orion.schemas.listener import ListenerV1
    from test_turn_orchestrator_ws_frames import _thought

    fields = {name: HarnessRunRequestV1.model_fields[name].annotation() for name in ("permissions", "answer_contract")}
    sent = []

    async def nobody(self, envelope, *, request_channel, **_kw):
        sent.append(request_channel)
        raise asyncio.TimeoutError
    monkeypatch.setattr(client_mod.HarnessGovernorClient, "_run_via_worker", nobody)
    bus = _CountingBus([])
    bus._rpc_worker_task = SimpleNamespace(done=lambda: False)
    for listener in (ListenerV1(kind="unknown"), None):
        with pytest.raises(asyncio.TimeoutError):
            await client_mod.HarnessGovernorClient(bus).run(HarnessRunRequestV1(
                correlation_id=CORR5, listener=listener, user_message="hi", thought_event=_thought(), **fields))
    assert sent == [FENCED_RUN_REQUEST_CHANNEL, client_mod.settings.CHANNEL_HARNESS_RUN_REQUEST]


class _TwoChannels(_CountingBus):
    """Nobody hears the fenced channel. ``others``: who hears the ordinary one, asked each time."""

    def __init__(self, heard, others):
        super().__init__(heard)
        self.others = list(others)

    async def _listener_count(self, channel):
        assert channel == client_mod.settings.CHANNEL_HARNESS_RUN_REQUEST
        return self.others.pop(0) if self.others else 0


@pytest.mark.asyncio
@pytest.mark.parametrize("heard, others, sent, why", [
    ([0] * 1000, [1, 1], 2, "before the listener fence"),      # an older governor runs: waiting does not help
    ([0, 0, 1], [0, 1], 3, None),                              # one that starts opens its channels one after the other
    ([0] * 1000, [], None, "no governor listened"),
])
async def test_a_fenced_run_nobody_takes_ends_soon_and_says_why(monkeypatch, heard, others, sent, why):
    from orion.common_ground.fence import FENCED_RUN_REQUEST_CHANNEL, NobodyRunsFencedTurns

    monkeypatch.setattr(client_mod, "FENCED_NO_LISTENER_WAIT_SEC", 0.1)
    bus = _TwoChannels(heard, others)
    waits = asyncio.wait_for(client_mod.HarnessGovernorClient(bus)._publish_until_heard(FENCED_RUN_REQUEST_CHANNEL, _envelope(), "c6"), 2)
    if why is None:
        assert await waits is True
    else:
        with pytest.raises(NobodyRunsFencedTurns, match=why):
            await waits
    assert sent is None or bus.sent == sent
