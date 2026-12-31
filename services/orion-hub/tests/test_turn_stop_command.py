"""Stop: the per-connection registry of running turns in websocket_handler.py, and the
/api/chat/turn/cancel endpoint that uses it.

Keyed by connection_id, not session_id: session_id is persisted client-side in
localStorage and shared across every browser tab on the same origin, so keying
on it would let a stop click in one tab cancel another tab's turn. Each entry is
the connection's ConnectionLanes (scripts/turn_lanes.py). Stop with an id ends
that one turn; without an id it ends all of them, because a page from before
lanes cannot say which. test_turn_lanes.py drives the same thing through a socket.
"""
from __future__ import annotations

import asyncio
from typing import Any

import pytest


@pytest.fixture
def stop(monkeypatch: pytest.MonkeyPatch):
    """Registers "conn-1" with one running turn per given lane; returns (stop function, cancelled list, closed frames)."""
    import scripts.websocket_handler as wh
    from scripts.turn_lanes import ConnectionLanes

    cancelled: list[tuple[str, str, str]] = []
    closed: list[dict] = []
    ends: dict[str, asyncio.Event] = {}

    async def fake_cancel(*, bus: Any, correlation_id: str, kind: str, reason: str = "client_disconnect") -> None:
        cancelled.append((correlation_id, kind, reason))
        ends[correlation_id].set()

    monkeypatch.setattr(wh, "cancel_in_flight_turn", fake_cancel)
    wh._ACTIVE_TURNS_BY_CONNECTION.clear()

    async def run_lane(lane):
        async for message in lanes.messages(lane):
            corr = f"corr-{message.client_turn_id}"
            ends[corr] = asyncio.Event()
            message.correlation_id = corr
            if message.can_stop:
                lane.active_turn.update(correlation_id=corr, kind=message.data["mode"])
            await ends[corr].wait()

    async def send(frame):
        closed.append(frame)

    async def on_crash(lane, exc):
        raise exc

    lanes = ConnectionLanes(run_lane=run_lane, send=send, on_crash=on_crash, on_idle=lambda: None)
    wh._ACTIVE_TURNS_BY_CONNECTION["conn-1"] = lanes

    async def _stop(connection_id: str = "conn-1", **ids):
        return await wh.cancel_turns_for_connection(connection_id, bus=object(), **ids)

    yield lanes, _stop, cancelled, closed
    wh._ACTIVE_TURNS_BY_CONNECTION.clear()


async def _settle() -> None:
    for _ in range(10):
        await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("ids", [{"client_turn_id": "a"}, {"correlation_id": "corr-a"}])
async def test_stop_with_an_id_ends_that_turn_only(stop, ids) -> None:
    lanes, _stop, cancelled, closed = stop
    lanes.submit("chat", {"client_turn_id": "a", "mode": "orion"})
    lanes.submit("agent", {"client_turn_id": "b", "mode": "agent"})
    await _settle()

    stopped = await _stop(**ids)
    await _settle()

    assert [m.client_turn_id for m in stopped] == ["a"]
    assert cancelled == [("corr-a", "orion", "user_stop")]
    assert closed == [{"kind": "turn_closed", "client_turn_id": "a", "correlation_id": "corr-a", "stopped": True,
                       "unanswered": "stopped", "message_id": "corr-a"}]
    assert lanes.any_turn.get("correlation_id") == "corr-b"
    lanes.cancel()


@pytest.mark.asyncio
async def test_stop_without_an_id_ends_every_turn(stop) -> None:
    lanes, _stop, cancelled, _closed = stop
    lanes.submit("chat", {"client_turn_id": "a", "mode": "orion"})
    lanes.submit("agent", {"client_turn_id": "b", "mode": "agent"})
    await _settle()
    await _stop()
    assert sorted(cancelled) == [("corr-a", "orion", "user_stop"), ("corr-b", "agent", "user_stop")]
    lanes.cancel()


@pytest.mark.asyncio
async def test_a_message_still_waiting_is_taken_back_and_never_starts(stop) -> None:
    lanes, _stop, cancelled, closed = stop
    lanes.submit("chat", {"client_turn_id": "a", "mode": "orion"})
    lanes.submit("chat", {"client_turn_id": "b", "mode": "orion"})
    await _settle()

    stopped = await _stop(client_turn_id="b")
    assert [m.client_turn_id for m in stopped] == ["b"]
    assert cancelled == []
    assert closed == [{"kind": "turn_closed", "client_turn_id": "b", "correlation_id": None, "stopped": True,
                       "unanswered": "stopped", "message_id": None}]

    await _stop(client_turn_id="a")
    await _settle()
    assert lanes.idle and lanes.lanes["chat"].current is None
    assert [f["client_turn_id"] for f in closed] == ["b", "a"]
    lanes.cancel()


@pytest.mark.asyncio
async def test_a_running_turn_hub_cannot_end_is_not_reported_as_stopped(stop) -> None:
    lanes, _stop, cancelled, closed = stop
    lanes.submit("chat", {"client_turn_id": "quick", "mode": "quick"}, can_stop=False)
    await _settle()
    assert await _stop() == []
    assert cancelled == [] and closed == []
    lanes.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("connection_id", ["no-such-connection", "conn-1"])
async def test_stop_with_nothing_running_is_a_noop(stop, connection_id) -> None:
    _lanes, _stop, cancelled, closed = stop
    assert await _stop(connection_id) == []
    assert cancelled == [] and closed == []


@pytest.mark.asyncio
async def test_api_chat_turn_cancel_requires_connection_id() -> None:
    import scripts.api_routes as api_routes
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        await api_routes.api_chat_turn_cancel(api_routes.ChatTurnCancelRequest(connection_id="  "))
    assert exc_info.value.status_code == 422


@pytest.mark.asyncio
async def test_api_chat_turn_cancel_503_when_bus_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.api_routes as api_routes
    import scripts.main as hub_main
    from fastapi import HTTPException

    monkeypatch.setattr(hub_main, "bus", None)

    with pytest.raises(HTTPException) as exc_info:
        await api_routes.api_chat_turn_cancel(api_routes.ChatTurnCancelRequest(connection_id="conn-3"))
    assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_api_chat_turn_cancel_returns_cancelled_correlation_id(monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.api_routes as api_routes
    import scripts.main as hub_main
    import scripts.websocket_handler as wh
    from scripts.turn_lanes import LaneMessage

    class _FakeBus:
        enabled = True

    monkeypatch.setattr(hub_main, "bus", _FakeBus())
    monkeypatch.setattr(hub_main, "rpc_bus", None)

    asked: list[tuple] = []

    async def fake_cancel_turns(connection_id: str, *, bus: Any, correlation_id=None, client_turn_id=None, reason=""):
        asked.append((connection_id, correlation_id, client_turn_id))
        return [LaneMessage(data={}, client_turn_id="t1", correlation_id="corr-4")] if client_turn_id != "gone" else []

    monkeypatch.setattr(wh, "cancel_turns_for_connection", fake_cancel_turns)

    ask = api_routes.ChatTurnCancelRequest
    one = await api_routes.api_chat_turn_cancel(ask(connection_id="conn-4", client_turn_id="t1"))
    old_page = await api_routes.api_chat_turn_cancel(ask(connection_id="conn-4"))
    nothing = await api_routes.api_chat_turn_cancel(ask(connection_id="conn-4", client_turn_id="gone"))

    assert one == old_page == {"cancelled": True, "correlation_id": "corr-4", "stopped": 1, "stopped_ids": ["t1", "corr-4"]}
    assert nothing == {"cancelled": False, "correlation_id": None, "stopped": 0, "stopped_ids": []}
    assert asked == [("conn-4", None, "t1"), ("conn-4", None, None), ("conn-4", None, "gone")]
