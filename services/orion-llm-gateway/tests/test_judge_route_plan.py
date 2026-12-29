"""The finalize 5b judge's wire shape off a gpu2-seat hold, planned by the gateway against the repo's
real config/gpu_pool.yaml with live lane-routing settings (2026-11-12).

orion/harness/tests/test_finalize_judge_placement.py pins the other half: the judge context is
route `judge`, lane `agent`, and no `gpu_lease`. This file does not import orion.harness (the
gateway's CI job installs only the gateway's requirements)."""
from __future__ import annotations

from pathlib import Path

import pytest

from orion.gpu_pool.config import load_pool_config
from orion.llm.routes import normalize_llm_route, override_routes_for

from app import llm_backend as lb
from app import pool_placement
from app.fast_thinking import GPU3_WORK_CLASSES, with_gpu3_route_defaults
from app.llm_backend import plan_llm_chat
from app.models import ChatBody, ChatMessage

CFG = load_pool_config(Path(__file__).resolve().parents[3] / "config" / "gpu_pool.yaml")
HOLD = {"lease_id": "h", "generation": 1, "role": "agent", "holder": "durable-runs:r"}


@pytest.fixture(autouse=True)
def _live_gateway(monkeypatch):
    monkeypatch.setattr(pool_placement, "pool_routes", lambda: dict(CFG.routes))
    monkeypatch.setattr(lb.settings, "llm_lane_routing_enabled", True)   # live .env
    monkeypatch.setattr(lb.settings, "llm_lane_default", "chat")
    monkeypatch.setattr(lb.settings, "llm_route_default", "quick")


def _plan(route: str, verb: str = "", **options):
    accepted = normalize_llm_route(route, allow_system=override_routes_for(verb))  # cortex-exec's override
    return plan_llm_chat(ChatBody(route=accepted, messages=[ChatMessage(role="user", content="x")],
                                  options=options, trace_id="c"))


def test_judge_off_the_hold_plans_on_class_judge_never_the_gpu2_seat():
    # Before the lane_routes fix this planned ('agent', 'agent'): a class that lists agent-gpu2.
    plan = _plan("judge", llm_lane="agent")
    assert plan.error is None
    assert (plan.route, plan.work_class) == ("judge", "judge")
    assert "agent-gpu2" not in CFG.classes[plan.work_class].roles


def test_the_understanding_grader_plans_on_its_own_class_at_system_priority():
    # The options orion-durable-runs' verb_payload sends for it: no hold, no turn. On a route the gateway does not know as
    # its own, an agent-lane call becomes class agent, and that class may land on gpu2 or hecate.
    for lane in ("chat", "agent"):
        plan = _plan("understanding_judge", llm_lane=lane)
        assert plan.error is None and (plan.route, plan.work_class) == ("understanding_judge", "understanding_judge")
    assert CFG.routes["understanding_judge"].priority == "system" and CFG.classes["understanding_judge"].roles == ["agent", "chat"]


def test_the_thread_keeper_reaches_only_the_card_with_the_model_that_passed_its_trial():
    plan = _plan("memory_distill", verb="chat_thread_keep", llm_lane="agent")
    assert plan.error is None and (plan.route, plan.work_class) == ("memory_distill", "memory_distill")
    assert CFG.classes["memory_distill"].roles == ["agent"] and CFG.routes["memory_distill"].priority == "system"
    # Why its verb names the lane: on lane background the same route is replaced by the smaller model's.
    assert _plan("memory_distill", verb="chat_thread_keep", llm_lane="background").route == "metacog_background"


def test_a_commission_plans_on_its_own_class_and_gets_what_metacog_gets():
    # The options orion-durable-runs' verb_payload sends. On a route the gateway does not know, a chat-lane call becomes `quick`, at system.
    plan = _plan("commission", llm_lane="chat")
    assert plan.error is None and (plan.route, plan.work_class) == ("commission", "commission")
    asked = {"temperature": 0.7, "max_tokens": 1200, "chat_template_kwargs": {"enable_thinking": False}}
    assert "commission" in GPU3_WORK_CLASSES
    assert with_gpu3_route_defaults(asked, "commission") == with_gpu3_route_defaults(asked, "metacog") == asked | {"top_p": 0.90, "presence_penalty": 0.20}


def test_judge_on_an_agent_hold_stays_attached_on_route_agent():
    plan = _plan("agent", llm_lane="agent", gpu_lease=HOLD)
    assert plan.route == "agent" and plan.body.options["gpu_lease"] == HOLD
