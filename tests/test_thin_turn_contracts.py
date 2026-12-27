"""The thin turn's contracts: the needs field, the verb, the channel and the registries.

Design: docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from orion.cognition.plan_loader import build_plan_for_verb, load_verb_physiology
from orion.cognition.prompt_render import prompt_environment
from orion.schemas.registry import resolve
from orion.schemas.thin_turn import ThinReplyV1, ThinTurnKeptV1, TurnDepthV1
from orion.schemas.thought import coerce_stance_needs
from orion.thought.stance_react import normalize_stance_react_raw

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("said,needs", [
    ([], []), (["tool"], ["tool"]), (["Move", "tool", "tool"], ["tool", "move"]), (["memory", "look"], ["memory", "look"]),
    (None, None), ("tool", None), (["tool", "arms"], None), ({"tool": True}, None),
])
def test_a_need_is_read_in_the_contracts_words_or_not_at_all(said, needs):
    assert coerce_stance_needs(said) == needs
    raw = {"imperative": "i", "tone": "t", "stance_harness_slice": {"task_mode": "direct_response", "needs": said}}
    assert normalize_stance_react_raw(raw)["stance_harness_slice"]["needs"] == needs


def test_both_registries_know_the_schemas():
    from orion.schemas.registry import SCHEMA_REGISTRY

    for model in (ThinReplyV1, ThinTurnKeptV1, TurnDepthV1):
        assert resolve(model.__name__) is model and SCHEMA_REGISTRY[model.__name__].model is model


def test_hub_may_ask_cortex_exec_and_hears_the_answer():
    channels = {c["name"]: c for c in yaml.safe_load((REPO / "orion/bus/channels.yaml").read_text())["channels"]}
    from orion.hub.thin_turn import EXEC_REQUEST_CHANNEL, EXEC_RESULT_PREFIX

    assert "orion-hub" in channels[EXEC_REQUEST_CHANNEL]["producer_services"]
    assert "orion-hub" in channels[f"{EXEC_RESULT_PREFIX}:*"]["consumer_services"]


def test_hubs_word_on_a_kept_stance_reaches_both_services_that_held_it():
    from orion.cognition.thin_turn_hold import THIN_TURN_KEPT_CHANNEL, THIN_TURN_KEPT_KIND

    channel = next(c for c in yaml.safe_load((REPO / "orion/bus/channels.yaml").read_text())["channels"]
                   if c["name"] == THIN_TURN_KEPT_CHANNEL)
    assert (channel["schema_id"], channel["message_kind"]) == ("ThinTurnKeptV1", THIN_TURN_KEPT_KIND)
    assert channel["producer_services"] == ["orion-hub"]
    assert set(channel["consumer_services"]) == {"orion-thought", "orion-cortex-exec"}


@pytest.mark.parametrize("ctx,there,gone", [
    ({"turn_kind": "juniper", "deeper_reply_follows": False}, ["WHAT JUNIPER JUST SAID", "This is your whole reply"],
     ["nobody spoke", "A deeper reply of yours"]),
    ({"turn_kind": "juniper", "deeper_reply_follows": True}, ["A deeper reply of yours"], ["This is your whole reply"]),
    ({"turn_kind": "clock", "deeper_reply_follows": False}, ["nobody spoke"], ["WHAT JUNIPER JUST SAID"]),
])
def test_the_prompt_says_what_kind_of_turn_it_is(ctx, there, gone):
    text = prompt_environment().from_string((REPO / "orion/cognition/prompts/thin_reply.j2").read_text()).render(
        user_message="which bench?", thin_stance={"imperative": "i", "tone": "t", "answer_strategy": "direct"},
        recent_conversation="", memory_digest="", orion_identity_summary=["I am Orion."], **ctx)
    assert "which bench?" in text and all(t in text for t in there) and not any(g in text for g in gone)
    assert "RECENT CONVERSATION" not in text and "You can say no." in text


def test_the_verb_is_one_model_call_on_the_fast_lane_only():
    plan = build_plan_for_verb("thin_reply", mode="quick")
    assert [s.services for s in plan.steps] == [["LLMGatewayService"]] and plan.steps[0].requires_memory is False
    assert plan.metadata.get("personality_file")
    assert list(load_verb_physiology("thin_reply").lanes) == ["fast"]
