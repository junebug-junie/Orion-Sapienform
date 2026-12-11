"""
Regression guardrails for brain-lane chat prompts + recall gating.

Rationale (2026-05): chat_quick.j2 expects `message_history` in the LIGHTWEIGHT
IDENTITY CONTEXT block. If exec never populates it, the model sees an empty
dialogue tail while `memory_digest` may still contain prior assistant text —
encouraging verbatim repetition when recall is on. Router recall gating used
`raw_user_text` only; empty raw text skipped user_message-derived guards.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from jinja2 import Environment

from app.executor import (
    _format_message_history_for_chat_prompt,
    call_step_services,
    memory_digest_for_prompt,
    town_speech_surface,
)
from app.recall_utils import delivery_safe_recall_decision, plan_ctx_latest_user_text
from orion.core.bus.bus_schemas import ChatResponsePayload, ServiceRef
from orion.schemas.cortex.schemas import ExecutionStep


REPO_ROOT = Path(__file__).resolve().parents[3]
CHAT_QUICK_TEMPLATE = REPO_ROOT / "orion" / "cognition" / "prompts" / "chat_quick.j2"
CHAT_GENERAL_TEMPLATE = REPO_ROOT / "orion" / "cognition" / "prompts" / "chat_general.j2"
CHAT_STANCE_TEMPLATE = REPO_ROOT / "orion" / "cognition" / "prompts" / "chat_stance_brief.j2"

# Keep in sync with LIGHTWEIGHT IDENTITY CONTEXT in chat_quick.j2 (non-optional lines only).
_CHAT_QUICK_REQUIRED_PLACEHOLDERS = (
    "user_message",
    "message_history",
    "memory_digest",
    "orion_identity_summary",
    "juniper_relationship_summary",
    "response_policy_summary",
)


def test_chat_quick_template_lists_message_history_placeholder() -> None:
    text = CHAT_QUICK_TEMPLATE.read_text(encoding="utf-8")
    for name in _CHAT_QUICK_REQUIRED_PLACEHOLDERS:
        needle = "{{ " + name + " }}"
        assert needle in text, f"missing {needle!r} in chat_quick.j2"
    assert "message_history" in text


def test_format_message_history_includes_latest_user_and_assistant() -> None:
    msgs = [
        {"role": "user", "content": "first ask"},
        {"role": "assistant", "content": "first reply about loops"},
        {"role": "user", "content": "recall seems broken — new ask"},
    ]
    out = _format_message_history_for_chat_prompt(msgs)
    assert "USER: recall seems broken" in out
    assert "ASSISTANT: first reply about loops" in out
    assert out.index("USER: recall") > out.index("ASSISTANT:")


def test_chat_quick_render_surfaces_transcript_not_only_user_line() -> None:
    """Empty message_history must never be the only dialogue anchor when turns exist."""
    tpl = Environment().from_string(CHAT_QUICK_TEMPLATE.read_text(encoding="utf-8"))
    msgs = [
        {"role": "user", "content": "bro you are stuck in a loop"},
        {"role": "assistant", "content": "You got me—loop's a thing."},
        {"role": "user", "content": "something is wrong with your recall."},
    ]
    hist = _format_message_history_for_chat_prompt(msgs)
    assert hist.strip()
    rendered = tpl.render(
        user_message="something is wrong with your recall.",
        message_history=hist,
        memory_digest="",
        orion_identity_summary=["stub"],
        juniper_relationship_summary=["stub"],
        response_policy_summary=["stub"],
        metadata={},
    )
    assert "something is wrong with your recall" in rendered
    assert "bro you are stuck in a loop" in rendered
    assert "You got me—loop" in rendered


_CHAT_QUICK_BASE_RENDER_ARGS = dict(
    user_message="hey",
    message_history="",
    memory_digest="",
    orion_identity_summary=["stub"],
    juniper_relationship_summary=["stub"],
    response_policy_summary=["stub"],
)


def test_chat_quick_frames_aitown_surface_as_currently_embodied_there() -> None:
    tpl = Environment().from_string(CHAT_QUICK_TEMPLATE.read_text(encoding="utf-8"))
    rendered = tpl.render(**_CHAT_QUICK_BASE_RENDER_ARGS, metadata={"surface": "aitown"})
    assert "You are embodied in ai-town right now" in rendered
    assert "You are not currently in ai-town" not in rendered
    assert "Do not shrink a substantive ask into a one-line nod" in rendered
    assert "not a one-line nod when they asked for real substance" in rendered
    # Hub-style "Compact" / "stay compact" are for non-aitown; town should not inherit that squeeze.
    assert "- Compact\n" not in rendered
    assert "but stay compact" not in rendered
    assert "answer with enough substance for what they just said" in rendered


def test_chat_quick_non_aitown_keeps_compact_style_target() -> None:
    tpl = Environment().from_string(CHAT_QUICK_TEMPLATE.read_text(encoding="utf-8"))
    rendered = tpl.render(**_CHAT_QUICK_BASE_RENDER_ARGS, metadata={})
    assert "- Compact\n" in rendered
    assert "but stay compact" in rendered
    assert "Do not shrink a substantive ask into a one-line nod" not in rendered


def test_chat_quick_aitown_omits_the_house_brief_and_the_general_digest() -> None:
    """Live 2026-12-10: 26 of 37 town openers narrated the walkway camera.

    The speech prompt asks for one concrete nearby thing. chat_quick was
    handing it the house situation brief (cabinet, walkway camera, Ogden)
    and the general memory digest. Hub chat still receives both.
    """
    tpl = Environment().from_string(CHAT_QUICK_TEMPLATE.read_text(encoding="utf-8"))
    house = {
        "compact_text": "Street (walkway camera): a vehicle passed. Your cabinet sensors: temp=36.",
    }
    digest = "Orion: the walkway camera just caught a vehicle."
    town_args = dict(_CHAT_QUICK_BASE_RENDER_ARGS)
    town_args.update(
        metadata={"surface": "aitown", "aitown_participant_continuity": "Sofia keeps the coffee on."},
        situation_prompt_fragment=house,
        world_context_capsule={"salient_topics": [{"title": "a headline"}]},
        memory_digest=digest,
        juniper_relationship_summary=["Juniper is home in Ogden."],
    )
    rendered = tpl.render(**town_args)
    assert "walkway camera" not in rendered
    assert "cabinet sensors" not in rendered
    assert "a headline" not in rendered
    assert "Juniper is home in Ogden" not in rendered
    assert digest not in rendered
    assert "Sofia keeps the coffee on." in rendered
    assert "The house, the cabinet, and the street outside" in rendered
    hub_args = dict(_CHAT_QUICK_BASE_RENDER_ARGS)
    hub_args.update(metadata={}, situation_prompt_fragment=house, memory_digest=digest)
    hub = tpl.render(**hub_args)
    assert "walkway camera" in hub
    assert digest in hub


def test_chat_general_aitown_omits_the_house_brief() -> None:
    tpl = Environment().from_string(CHAT_GENERAL_TEMPLATE.read_text(encoding="utf-8"))
    rendered = tpl.render(
        user_message="hey",
        message_history="",
        continuity_digest="Street (walkway camera): a vehicle.",
        belief_digest="cabinet fans",
        memory_digest="Ogden pre-dawn",
        orion_identity_summary=["stub"],
        juniper_relationship_summary=["Juniper is home."],
        response_policy_summary=["stub"],
        chat_stance_brief={"task_mode": "direct_response"},
        situation_prompt_fragment={"compact_text": "Your cabinet sensors: temp=36."},
        world_context_capsule={"salient_topics": [{"title": "a headline"}]},
        metadata={"surface": "aitown"},
    )
    assert "walkway camera" not in rendered
    assert "cabinet fans" not in rendered
    assert "Your cabinet sensors" not in rendered
    assert "a headline" not in rendered
    assert "Juniper is home." not in rendered
    assert "Ogden pre-dawn" not in rendered
    assert "The house, the cabinet, and the street outside" in rendered


def test_chat_stance_brief_aitown_omits_hub_recall_and_juniper() -> None:
    """Grounded town speech synthesizes stance before the speech line.

    chat_general.j2 hides the house fields, but the stance pass runs first
    and was still given the digest and the Juniper summary. That brief is
    then printed whole into the speech prompt.
    """
    tpl = Environment().from_string(CHAT_STANCE_TEMPLATE.read_text(encoding="utf-8"))
    fields = dict(
        user_message="Hey Sofia.",
        message_history="",
        continuity_digest="Street (walkway camera): a vehicle.",
        memory_digest="Ogden pre-dawn cabinet",
        orion_identity_summary=["stub"],
        juniper_relationship_summary=["Juniper is home in Ogden."],
        response_policy_summary=["stub"],
        chat_concept_summary="",
        chat_social_summary="",
        chat_social_bridge_summary="",
        chat_reflective_summary="",
        chat_reasoning_summary="",
    )
    town = tpl.render(**fields, metadata={"surface": "aitown"})
    assert "walkway camera" not in town
    assert "Ogden pre-dawn" not in town
    assert "Juniper is home in Ogden" not in town
    assert "known collaborator" not in town
    assert "The partner is the character in the user message" in town
    hub = tpl.render(**fields)
    assert "walkway camera" in hub
    assert "Juniper is home in Ogden" in hub
    assert "known collaborator" in hub


def _run_quick_step(ctx: dict):
    step = ExecutionStep(
        step_name="llm_chat_quick",
        verb_name="chat_quick",
        services=["LLMGatewayService"],
        order=1,
        prompt_template="Speak.",
    )
    situation = AsyncMock(return_value=({"presence": {}}, {"compact_text": "built-house"}))
    fetch = MagicMock(return_value=None)
    cache = MagicMock()
    cache.get.return_value = None
    chat = AsyncMock(return_value=ChatResponsePayload(content="ok"))
    with patch("app.executor.build_situation_for_ctx", situation), \
         patch("app.executor.fetch_latest_world_context_capsule", fetch), \
         patch("app.executor.get_world_context_capsule_cache", return_value=cache), \
         patch("app.executor.LLMGatewayClient.chat", new=chat):
        result = asyncio.run(call_step_services(
            bus=MagicMock(),
            source=ServiceRef(name="test"),
            step=step,
            ctx=ctx,
            correlation_id=str(uuid4()),
        ))
    text = "\n".join(str(m.content) for m in chat.await_args.kwargs["req"].messages)
    return result, situation, fetch, cache, text


def test_town_turn_does_not_build_the_house_situation() -> None:
    ctx = {
        "user_message": "hello",
        "metadata": {"surface": "aitown"},
        "memory_digest": "Street (walkway camera): a vehicle.",
        "situation_prompt_fragment": {"compact_text": "Your cabinet sensors: temp=36."},
    }
    result, situation, fetch, cache, text = _run_quick_step(ctx)
    assert result.status == "success"
    situation.assert_not_awaited()
    fetch.assert_not_called()
    cache.get.assert_not_called()
    assert ctx["capsule_filtered_reason"] == "aitown_surface"
    assert "situation_prompt_fragment" not in ctx
    assert "walkway" not in text
    assert "cabinet" not in text
    assert "RELEVANT MEMORY" not in text


def test_hub_turn_still_builds_the_house_situation() -> None:
    ctx = {
        "user_message": "hello",
        "metadata": {},
        "memory_digest": "Street (walkway camera): a vehicle.",
    }
    result, situation, _fetch, _cache, text = _run_quick_step(ctx)
    assert result.status == "success"
    situation.assert_awaited()
    assert "RELEVANT MEMORY" in text
    assert "walkway camera" in text


def test_town_speech_does_not_append_the_general_memory_digest() -> None:
    town = {"metadata": {"surface": "aitown"}, "verb": "chat_quick", "memory_digest": "walkway camera vehicle"}
    hub = {"metadata": {}, "memory_digest": "walkway camera vehicle"}
    forecast = {
        "metadata": {"surface": "aitown"},
        "verb": "town_forecast",
        "memory_digest": "walkway camera vehicle",
    }
    assert town_speech_surface(town) is True
    assert town_speech_surface(hub) is False
    assert memory_digest_for_prompt(town) == ""
    assert memory_digest_for_prompt(hub) == "walkway camera vehicle"
    assert memory_digest_for_prompt(forecast) == "walkway camera vehicle"


def test_chat_quick_frames_non_aitown_surface_as_outside_the_game() -> None:
    """Regression coverage (found live 2026-07-30): with no surface framing at
    all, ai-town dialogue in memory_digest bled into a hub turn verbatim --
    Orion answered Juniper by continuing an in-progress ai-town NPC exchange
    ("light folding") as if still mid-scene. Confirms hub-mode (surface unset
    or anything other than "aitown") now gets explicit instruction not to."""
    tpl = Environment().from_string(CHAT_QUICK_TEMPLATE.read_text(encoding="utf-8"))
    rendered = tpl.render(**_CHAT_QUICK_BASE_RENDER_ARGS, metadata={})
    assert "You are not currently in ai-town" in rendered
    assert "You are embodied in ai-town right now" not in rendered


def test_chat_quick_tells_model_to_look_for_the_aitown_marker() -> None:
    """Regression coverage (found live 2026-07-31): the CURRENT CONTEXT
    instruction alone told the model to treat "ai-town dialogue" as separate,
    but gave it no way to reliably tell which lines those were -- it had to
    guess from content. services/orion-recall's sql_adapter.py now prefixes
    ai-town-sourced memory_digest lines with a literal "[ai-town]" marker
    (see docs/superpowers/specs/2026-07-31-recall-aitown-source-tagging-design.md);
    this confirms the prompt actually tells the model to look for it."""
    tpl = Environment().from_string(CHAT_QUICK_TEMPLATE.read_text(encoding="utf-8"))
    rendered = tpl.render(**_CHAT_QUICK_BASE_RENDER_ARGS, metadata={})
    assert '"[ai-town]"' in rendered


def test_chat_quick_has_anti_repetition_instruction() -> None:
    tpl = Environment().from_string(CHAT_QUICK_TEMPLATE.read_text(encoding="utf-8"))
    rendered = tpl.render(**_CHAT_QUICK_BASE_RENDER_ARGS, metadata={})
    assert "Do not repeat a phrase, metaphor, or sentence structure" in rendered


def test_chat_quick_has_concrete_grounding_instruction() -> None:
    """Regression coverage (found live 2026-07-30/31): the anti-repetition fix
    alone stopped verbatim phrase reuse but not thematic drift into vague
    poetic abstraction (native ai-town NPCs spiraling into "light vs shadows"
    exchanges with no concrete referent). This instructs the model to name
    the actual thing it means instead of extending a metaphor."""
    tpl = Environment().from_string(CHAT_QUICK_TEMPLATE.read_text(encoding="utf-8"))
    rendered = tpl.render(**_CHAT_QUICK_BASE_RENDER_ARGS, metadata={})
    assert "Ground replies in something specific and concrete" in rendered


def test_chat_quick_anti_repetition_and_concrete_grounding_both_survive_together() -> None:
    """Both instructions target different failure modes (verbatim reuse vs.
    thematic drift into abstraction) and must both survive a single render --
    a future edit to one could accidentally clobber the other; separate tests
    for each wouldn't catch an adjacency/ordering regression between them."""
    tpl = Environment().from_string(CHAT_QUICK_TEMPLATE.read_text(encoding="utf-8"))
    rendered = tpl.render(**_CHAT_QUICK_BASE_RENDER_ARGS, metadata={})
    repetition_idx = rendered.index("Do not repeat a phrase, metaphor, or sentence structure")
    grounding_idx = rendered.index("Ground replies in something specific and concrete")
    assert repetition_idx < grounding_idx


def test_plan_ctx_latest_user_text_feeds_recall_gating_when_raw_missing() -> None:
    """Concrete-ops guard must see the real utterance when only user_message is set."""
    ctx = {
        "raw_user_text": "",
        "user_message": "Need runtime estimate for V100 on APC UPS battery backup and power draw.",
        "messages": [],
    }
    ut = plan_ctx_latest_user_text(ctx)
    assert "V100" in ut
    step = ExecutionStep(
        verb_name="chat_quick",
        step_name="llm_chat_quick",
        description="chat",
        order=0,
        services=["LLMGatewayService"],
        requires_memory=False,
    )
    decision = delivery_safe_recall_decision(
        {"enabled": True},
        [step],
        output_mode="direct_answer",
        verb_profile=None,
        user_text=ut,
    )
    assert decision["run_recall"] is False
    assert decision["reason"] == "concrete_ops_default_disabled"


def test_router_still_wires_plan_ctx_latest_user_text_for_recall_decision() -> None:
    """Brittle but cheap: if someone reverts router recall wiring, CI fails."""
    router_src = Path(__file__).resolve().parents[1] / "app" / "router.py"
    src = router_src.read_text(encoding="utf-8")
    assert "plan_ctx_latest_user_text" in src
    assert re.search(
        r"user_text\s*=\s*plan_ctx_latest_user_text\s*\(\s*ctx\s*\)",
        src,
    ), "router recall decision must pass plan_ctx_latest_user_text(ctx), not raw_user_text alone"


def test_chat_general_has_non_aitown_surface_framing_and_anti_repetition() -> None:
    """chat_general.j2 (the optional grounded/unified path) mirrors chat_quick.j2's
    surface-awareness and anti-repetition fixes for consistency, even though it's
    not the live path today -- so the same ai-town-content-bleed bug can't
    resurface if EMBODIMENT_SPEECH_UNIFIED_ENABLED is ever turned on."""
    text = CHAT_GENERAL_TEMPLATE.read_text(encoding="utf-8")
    assert 'metadata.get("surface") != "aitown"' in text
    assert "Do not repeat a phrase, metaphor, or sentence structure" in text
    assert "Ground replies in something specific and concrete" in text
    assert '"[ai-town]"' in text
