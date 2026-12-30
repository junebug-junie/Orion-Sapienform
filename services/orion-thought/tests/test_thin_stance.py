"""The thin turn's stance (orion/hub/thin_turn.py): the same prompt as the unified turn's, on the same model, without Mind."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app import intent_head_start as hs
from app.bus_listener import build_stance_react_context, run_stance_react
from orion.cognition.thin_turn_hold import THIN_STANCE_WAIT_SEC
from test_intent_head_start import Turn
from test_stance_context_llm_route import _request
from test_stance_prompt_renders_coloring import _render


@pytest.mark.parametrize("route,mind_runs", [("thin_turn", 0), (None, 1), ("chat", 1), ("agent", 1)])
@pytest.mark.asyncio
async def test_only_the_thin_stance_goes_without_mind(monkeypatch, route, mind_runs):
    turn = _turn(monkeypatch)
    request = SimpleNamespace(correlation_id="c", session_id="s", turn_workflow="chat", llm_route=route,
                              stance_inputs={"user_message": "hi", "utterance_origin": "juniper"})
    await run_stance_react(request, bus=SimpleNamespace(redis=object()), cortex_client=object())
    await asyncio.gather(*hs._RECORD_TASKS)
    assert turn.mind == mind_runs and len(turn.stance) == 1


@pytest.mark.parametrize("route,starts", [("thin_turn", False), (None, True), ("chat", True)])
@pytest.mark.asyncio
async def test_only_the_thin_stance_goes_without_the_head_start(monkeypatch, route, starts):
    """With the head start on: a thin stance reads no picture and no Prime block, marks no turn and runs no Mind."""
    turn = Turn(monkeypatch, on=True, answer={"usable": False, "reason": "attention_test_open"})
    request = SimpleNamespace(correlation_id="c", session_id="s", turn_workflow="chat", llm_route=route,
                              stance_inputs={"user_message": "hi", "utterance_origin": "juniper"})
    await run_stance_react(request, bus=SimpleNamespace(redis=object()), cortex_client=object())
    await asyncio.gather(*hs._RECORD_TASKS)
    assert bool(turn.redis_reads) is bool(turn.http) is starts and turn.mind == int(starts)
    assert len(turn.stance) == 1 and turn.stance[0]["head_start"] is None


def _turn(monkeypatch):
    return Turn(monkeypatch, on=False)


def test_the_route_changes_the_lane_and_nothing_the_model_reads():
    """Check 0c: Orion decides from the same words on both routes, so a no at the short door is the same no."""
    unified, thin = build_stance_react_context(_request()), build_stance_react_context(_request(llm_route="thin_turn"))
    # The second one is the gateway's limit: a call Hub no longer waits for must not take the card from the full turn.
    assert {k: v for k, v in thin.items() if k not in unified or unified[k] != v} == {
        "llm_route": "thin_turn", "gateway_read_timeout_sec": THIN_STANCE_WAIT_SEC}
    assert "gateway_read_timeout_sec" not in build_stance_react_context(_request(llm_route="agent"))
    drop = {"user_message", "stance_inputs", "association"}
    assert _render(**{k: v for k, v in thin.items() if k in drop}) == _render(**{k: v for k, v in unified.items() if k in drop})
