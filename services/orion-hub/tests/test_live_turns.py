"""orion/hub/live_turns.py and its one writer, execute_unified_turn (issue #4932)."""
from __future__ import annotations

import asyncio
import time

import pytest

from orion.hub import live_turns
from orion.hub import turn_orchestrator as to


@pytest.fixture(autouse=True)
def _clean():
    live_turns._reset_for_tests()
    yield
    live_turns._reset_for_tests()


def test_listed_only_while_open():
    with live_turns.opened("c1", browser_turn_outside_docker=True):
        assert live_turns.lookup("c1").browser_turn_outside_docker is True
    assert live_turns.lookup("c1") is None


def test_no_id_lists_nothing():
    with live_turns.opened("", browser_turn_outside_docker=True) as turn:
        assert turn is None
    assert live_turns.lookup("") is None


def test_stale_entry_is_dropped():
    clock = [100.0]
    with live_turns.opened("c1", browser_turn_outside_docker=True, mono=lambda: clock[0]):
        clock[0] += live_turns.MAX_TURN_AGE_S + 1
        assert live_turns.lookup("c1", mono=lambda: clock[0]) is None


def test_a_replaced_entry_is_not_removed_by_the_older_turn():
    with live_turns.opened("c1", browser_turn_outside_docker=False):
        with live_turns.opened("c1", browser_turn_outside_docker=True):
            pass
        # inner closed: its own entry removed, the outer one had been replaced, so c1 is gone
        assert live_turns.lookup("c1") is None
    with live_turns.opened("c1", browser_turn_outside_docker=False) as outer:
        live_turns._TURNS["c1"] = live_turns.LiveTurn("c1", True, time.monotonic())
    assert live_turns.lookup("c1") is not None and live_turns.lookup("c1") is not outer


def _run_turn(monkeypatch, *, utterance_origin, payload, caller_outside_docker=True, turn_origin=None):
    seen = {}

    async def body(**kwargs):
        seen["turn"] = live_turns.lookup(kwargs["correlation_id"])
        seen["kwargs"] = kwargs
        return []

    monkeypatch.setattr(to, "_execute_unified_turn_body", body)
    asyncio.run(to.execute_unified_turn(correlation_id="corr-9", utterance_origin=utterance_origin, payload=payload,
                                        caller_outside_docker=caller_outside_docker, turn_origin=turn_origin))
    assert "caller_outside_docker" not in seen["kwargs"]  # never reaches the turn body

    return seen["turn"]


def test_browser_turn_outside_docker_turn_is_listed_as_hers_while_it_runs(monkeypatch):
    turn = _run_turn(monkeypatch, utterance_origin="juniper", payload={"surface_context": {"surface": "hub_desktop"}})
    assert turn is not None and turn.browser_turn_outside_docker is True
    assert live_turns.lookup("corr-9") is None


@pytest.mark.parametrize("origin,payload", [
    ("juniper", {}),                                                   # /api/chat: no browser surface
    ("juniper", {"surface_context": {"surface": "operator_review"}}),  # operator smoke
    ("orion", {"surface_context": {"surface": "hub_desktop"}}),       # Orion's own turn
    (None, {"surface_context": {"surface": "hub_desktop"}}),          # guest / unknown speaker
])
def test_other_turns_are_listed_but_not_as_hers(monkeypatch, origin, payload):
    turn = _run_turn(monkeypatch, utterance_origin=origin, payload=payload)
    assert turn is not None and turn.browser_turn_outside_docker is False


def test_a_browser_shaped_turn_from_a_docker_caller_is_not_hers(monkeypatch):
    """Orion's sandbox can post /api/chat with surface_context itself (review of issue #4932's PR)."""
    turn = _run_turn(monkeypatch, utterance_origin="juniper", payload={"surface_context": {"surface": "hub_desktop"}},
                     caller_outside_docker=False)
    assert turn is not None and turn.browser_turn_outside_docker is False


@pytest.mark.parametrize("payload", [{}, {"surface_context": {"surface": "hub_desktop"}}])
@pytest.mark.parametrize("origin", ["car_voice", "typed"])
def test_what_is_said_at_the_car_is_never_a_browser_turn(monkeypatch, payload, origin):
    """The car's own program could write a surface too. The turn origin is what Hub stamped on the checked socket."""
    turn = _run_turn(monkeypatch, utterance_origin="juniper", payload=payload, turn_origin=origin)
    assert (turn.browser_turn_outside_docker, turn.deeper_turn, turn.at_the_car) == (False, False, True)


def test_a_retro_game_turn_cannot_move_the_car(monkeypatch):
    turn = _run_turn(monkeypatch, utterance_origin="juniper", payload={"surface_context": {"surface": "retro"}})
    assert turn is not None and turn.browser_turn_outside_docker is False


def test_the_turn_records_its_origin_for_refusal_logs(monkeypatch):
    turn = _run_turn(monkeypatch, utterance_origin="orion", payload={})
    assert turn.origin == "orion"


def test_a_caller_that_does_not_say_is_not_hers(monkeypatch):
    seen = {}

    async def body(**kwargs):
        seen["turn"] = live_turns.lookup(kwargs["correlation_id"])
        return []

    monkeypatch.setattr(to, "_execute_unified_turn_body", body)
    asyncio.run(to.execute_unified_turn(correlation_id="corr-8", utterance_origin="juniper",
                                        payload={"surface_context": {"surface": "hub_desktop"}}))
    assert seen["turn"].browser_turn_outside_docker is False


def test_a_turn_that_raises_is_removed(monkeypatch):
    async def body(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(to, "_execute_unified_turn_body", body)
    with pytest.raises(RuntimeError):
        asyncio.run(to.execute_unified_turn(correlation_id="corr-x", utterance_origin="juniper",
                                            payload={"surface_context": {"surface": "hub_desktop"}}))
    assert live_turns.lookup("corr-x") is None


def test_stop_hides_the_turn_and_does_not_clear_a_move_already_claimed():
    with live_turns.opened("c1", browser_turn_outside_docker=True) as turn:
        assert live_turns.claim_move(turn) is None
        assert live_turns.stop("c1") is True
        assert live_turns.lookup("c1") is None and live_turns.is_stopped("c1") is True
        # The holder still finishes. Stop does not recall the move.
        live_turns.finish_move(turn, sent=True)
        assert turn.moves_sent == 1 and turn.move_in_flight is False
    # The entry is gone, and the stop is still remembered, so a late ask is not "never here".
    assert live_turns.lookup("c1") is None and live_turns.is_stopped("c1") is True


def test_a_stop_after_the_turn_ended_is_not_remembered():
    with live_turns.opened("c9", browser_turn_outside_docker=True):
        pass
    assert live_turns.stop("c9") is False
    assert live_turns.is_stopped("c9") is False


def test_old_stops_are_forgotten_even_if_nobody_asks_about_them():
    live_turns._STOPPED["old"] = 0.0
    live_turns._STOPPED["also-old"] = 0.0
    assert live_turns.is_stopped("never", mono=lambda: live_turns.MAX_TURN_AGE_S + 1) is False
    assert live_turns._STOPPED == {}
