from __future__ import annotations

from typing import Any

import pytest


@pytest.mark.asyncio
async def test_cancel_in_flight_turn_has_no_hub_claude_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """agent-claude was removed 2026-12-03: even an old "agent-claude" kind goes to the governor."""
    import scripts.turn_cancel as turn_cancel

    assert not hasattr(turn_cancel, "cancel_agent_claude_turn")
    published: list[str] = []

    async def fake_publish(bus: Any, *, correlation_id: str, reason: str = "client_disconnect") -> None:
        published.append(correlation_id)

    monkeypatch.setattr(turn_cancel, "publish_harness_run_cancel", fake_publish)
    await turn_cancel.cancel_in_flight_turn(
        bus=object(),
        correlation_id="corr-ac",
        kind="agent-claude",
        reason="client_disconnect",
    )
    assert published == ["corr-ac"]


@pytest.mark.asyncio
async def test_cancel_in_flight_turn_orion_publishes(monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.turn_cancel as turn_cancel

    published: list[tuple[str, str]] = []

    async def fake_publish(bus: Any, *, correlation_id: str, reason: str = "client_disconnect") -> None:
        published.append((correlation_id, reason))

    monkeypatch.setattr(turn_cancel, "publish_harness_run_cancel", fake_publish)
    await turn_cancel.cancel_in_flight_turn(
        bus=object(),
        correlation_id="corr-orion",
        kind="orion",
        reason="client_disconnect",
    )
    assert published == [("corr-orion", "client_disconnect")]


@pytest.mark.asyncio
async def test_cancel_marks_the_live_turn_stopped_before_the_governor_is_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.turn_cancel as turn_cancel
    from orion.hub import live_turns

    live_turns._reset_for_tests()
    seen: dict[str, Any] = {}

    async def fake_publish(bus: Any, *, correlation_id: str, reason: str = "client_disconnect") -> None:
        seen["lookup"] = live_turns.lookup(correlation_id)
        seen["stopped"] = live_turns.is_stopped(correlation_id)
        seen["reason"] = reason

    monkeypatch.setattr(turn_cancel, "publish_harness_run_cancel", fake_publish)
    with live_turns.opened("corr-stop", browser_turn_outside_docker=True) as turn:
        assert live_turns.claim_move(turn) is None
        await turn_cancel.cancel_in_flight_turn(
            bus=object(), correlation_id="corr-stop", kind="orion", reason="user_stop",
        )
        assert seen == {"lookup": None, "stopped": True, "reason": "user_stop"}
        # Already claimed: stop did not clear it.
        assert turn.move_in_flight is True
        live_turns.finish_move(turn, sent=True)
        assert turn.moves_sent == 1
    live_turns._reset_for_tests()
