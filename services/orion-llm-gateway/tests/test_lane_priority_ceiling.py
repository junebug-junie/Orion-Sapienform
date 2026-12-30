"""Lane routing never raises a call above the route its caller named (#4217, 2026-12-02).

Live 12-02 the gateway logged `llm_lane=background route_in=metacog_background route_chosen=metacog
rerouted=True`: the background lane's route was `metacog` (system), so the background exec lane's
metacognition drafts ran at system. Planned here against the repo's real config/gpu_pool.yaml with the
live lane-routing settings, for every route and every lane."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from orion.gpu_pool.config import load_pool_config

from app import llm_backend as lb
from app import pool_placement
from app.lane_routes import VALID_LLM_LANES
from app.llm_backend import plan_llm_chat
from app.models import ChatBody, ChatMessage

CFG = load_pool_config(Path(__file__).resolve().parents[3] / "config" / "gpu_pool.yaml")
P = list(CFG.priorities)


@pytest.fixture(autouse=True)
def _live_gateway(monkeypatch):
    monkeypatch.setattr(pool_placement, "pool_routes", lambda: dict(CFG.routes))
    monkeypatch.setattr(pool_placement, "pool_config", lambda: CFG)
    monkeypatch.setattr(lb.settings, "llm_lane_routing_enabled", True)   # live .env
    monkeypatch.setattr(lb.settings, "llm_lane_default", "chat")
    monkeypatch.setattr(lb.settings, "llm_route_default", "quick")


def _plan(route, **options):
    return plan_llm_chat(ChatBody(route=route, messages=[ChatMessage(role="user", content="x")],
                                  options=options, trace_id="c"))


@pytest.mark.parametrize("lane", ["background", "chat"])
@pytest.mark.parametrize("route", sorted(CFG.routes))
def test_background_and_chat_lanes_never_raise_a_named_route(route, lane):
    plan = _plan(route, llm_lane=lane)
    assert plan.error is None, plan.error
    assert P.index(plan.priority) >= P.index(CFG.routes[route].priority), (route, lane, plan.route)


@pytest.mark.parametrize("lane", ["agent", "spark"])
@pytest.mark.parametrize("route", sorted(CFG.routes))
def test_agent_and_spark_lanes_keep_their_class_and_log_a_raise(route, lane, caplog):
    # Not changed on purpose: moving these would also move the call to a smaller model (review 12-02).
    plan = _plan(route, llm_lane=lane)
    assert plan.error is None, plan.error
    raised = P.index(plan.priority) < P.index(CFG.routes[route].priority)
    assert raised == any("llm_gateway_lane_route_raised_priority" in r.message for r in caplog.records)


@pytest.mark.parametrize("route", ["metacog_background", "quick_background"])
def test_the_background_lane_stays_background(route):
    plan = _plan(route, llm_lane="background")
    assert plan.priority == "background" and plan.route == "metacog_background"


def test_the_background_lane_with_no_route_is_background():
    plan = _plan(None, llm_lane="background")
    assert (plan.route, plan.priority) == ("metacog_background", "background")


def test_orions_sight_keeps_perception_priority_through_cortex():
    """PR #5966: on the background lane the gateway moved this call to metacog_background, which
    the heat reflex sheds (25,430 refusals in a week before the perception route existed)."""
    options = json.loads((Path(__file__).resolve().parents[3] / "orion/cognition/tests/fixtures"
                          / "vision_council_cortex_request_options.json").read_text())
    plan = _plan(options["llm_route"], **options)
    assert (plan.route, plan.priority) == ("metacog_perception", "perception")
    moved = _plan(options["llm_route"], **{**options, "llm_lane": "background"})
    assert moved.route == "metacog_background"


def test_juniper_turn_routes_are_untouched():
    # chat lane keeps the caller's route; nothing interactive is demoted
    for route in ("chat", "harness", "metacog_turn", "quick_turn", "quick_embodied", "prime_consent", "thin_turn"):
        plan = _plan(route, llm_lane="chat")
        assert (plan.route, plan.priority) == (route, "interactive")
    # the agent lane still lands on agent for an agent call
    assert _plan("agent", llm_lane="agent").route == "agent"
