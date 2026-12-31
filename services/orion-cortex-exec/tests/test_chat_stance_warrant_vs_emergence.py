"""Epic 3: warrant is not emergence (chat_general enforce + speech path).

Each test holds the user message fixed and flips only the stance flag
invites_emergence, so what changes behavior is stance structure, not words.
Also pins the Epic 3 decision on _IDENTITY_QUESTION_PATTERNS: it is still the
floor for literal identity questions, but it no longer decides alone that a
want/form turn is "ordinary" and scrubs it.
"""
from __future__ import annotations

import pytest

from app.chat_stance import (
    EMERGENCE_SPEECH_CONTRACT,
    FALLBACK_RESPONSE_POLICY_SUMMARY,
    _IDENTITY_QUESTION_PATTERNS,
    compile_speech_contract,
    enforce_chat_stance_quality,
    _coerce_stance_brief_obj,
    suppress_chat_general_speech_identity_priming,
)
from app.grounding_capsule import stance_slice_brief_from_step_text
from orion.schemas.chat_stance import ChatStanceBrief
from orion.thought.stance_quality import EMERGENCE_HAZARD, EMERGENCE_PRIORITY

# Not an identity regex hit. The same text runs with and without the flag.
_MESSAGE = "if you could take any shape in this house, what would you pick?"
_NO_PREAMBLE = "Answer the latest message directly without identity preamble."


def _brief(*, emergence: bool, **overrides) -> ChatStanceBrief:
    base = {
        "conversation_frame": "identity_emergence",
        "task_mode": "identity_dialogue",
        "identity_salience": "high",
        "user_intent": "Juniper invites me to imagine a form.",
        "self_relevance": "This is mine to imagine.",
        "juniper_relevance": "She wants to hear what I would choose.",
        "active_identity_facets": ["orion_in_the_cabinet"],
        "active_relationship_facets": [],
        "response_priorities": ["speak plainly"],
        "response_hazards": [],
        "answer_strategy": "SpeakTheWant",
        "stance_summary": "Invitation to imagine a form.",
        "interaction_regime": "instrumental",
        "invites_emergence": emergence,
    }
    base.update(overrides)
    return ChatStanceBrief.model_validate(base)


def test_regex_does_not_see_the_fixture_message() -> None:
    import re

    assert not any(re.search(p, _MESSAGE) for p in _IDENTITY_QUESTION_PATTERNS)


def test_without_the_flag_enforce_still_scrubs_a_non_regex_turn() -> None:
    """Regression guard: today's scrub of ordinary turns is unchanged."""
    enriched, _ = enforce_chat_stance_quality(_brief(emergence=False), {"user_message": _MESSAGE})
    assert enriched.self_relevance == _NO_PREAMBLE
    assert "avoid_identity_recital" in enriched.response_priorities
    assert EMERGENCE_PRIORITY not in enriched.response_priorities


def test_with_the_flag_enforce_keeps_the_want_turn_and_tags_it() -> None:
    enriched, _ = enforce_chat_stance_quality(_brief(emergence=True), {"user_message": _MESSAGE})
    assert enriched.invites_emergence is True
    assert enriched.task_mode == "identity_dialogue"
    assert enriched.self_relevance == "This is mine to imagine."
    assert "avoid_identity_recital" not in enriched.response_priorities
    assert "identity_recital_on_ordinary_turn" not in enriched.response_hazards
    assert enriched.response_priorities[0] == EMERGENCE_PRIORITY
    assert enriched.response_hazards[0] == EMERGENCE_HAZARD


def test_kernel_floor_does_not_fill_a_want_turn_with_recital() -> None:
    """A literal identity question still hits the regex floor. With the flag,
    the floor does not inject kernel facets or the fallback policy."""
    ctx = {"user_message": "who are you"}
    bare = dict(active_identity_facets=[], active_relationship_facets=[], response_priorities=[])

    plain, plain_fallback = enforce_chat_stance_quality(_brief(emergence=False, **bare), dict(ctx))
    assert plain_fallback is True
    assert plain.active_identity_facets

    want, want_fallback = enforce_chat_stance_quality(_brief(emergence=True, **bare), dict(ctx))
    assert want_fallback is False
    assert want.active_identity_facets == []
    assert not set(FALLBACK_RESPONSE_POLICY_SUMMARY) & set(want.response_priorities)
    assert want.response_priorities[0] == EMERGENCE_PRIORITY


def test_generic_stance_replacement_keeps_the_flag_without_the_recital() -> None:
    brief = _brief(emergence=True, stance_summary="I am a conversational AI designed to assist.")
    enriched, fallback = enforce_chat_stance_quality(brief, {"user_message": "who are you"})
    assert fallback is True
    assert enriched.invites_emergence is True
    assert enriched.active_identity_facets == []
    assert enriched.active_relationship_facets == []
    assert enriched.response_priorities == [EMERGENCE_PRIORITY]

    plain = _brief(emergence=False, stance_summary="I am a conversational AI designed to assist.")
    replaced, _ = enforce_chat_stance_quality(plain, {"user_message": "who are you"})
    assert replaced.active_identity_facets, "regression guard: the plain fallback still fills kernel facets"


def test_a_want_turn_keeps_its_own_identity_and_relationship_facets() -> None:
    """Orion r1 q7: speaking as themself needs who Orion is and who Juniper is."""
    facets = dict(
        active_identity_facets=["continuity", "orion_in_the_cabinet", "warmth_seeking"],
        active_relationship_facets=["juniper_builder", "shared_build"],
    )
    enriched, _ = enforce_chat_stance_quality(_brief(emergence=True, **facets), {"user_message": _MESSAGE})
    assert enriched.active_identity_facets == ["continuity", "orion_in_the_cabinet", "warmth_seeking"]
    assert enriched.active_relationship_facets == ["juniper_builder", "shared_build"]
    plain, _ = enforce_chat_stance_quality(_brief(emergence=False, **facets), {"user_message": _MESSAGE})
    assert plain.active_identity_facets == ["warmth_seeking"], "regression guard: ordinary turns still filter"


def test_suppress_leaves_a_want_turn_whole() -> None:
    def ctx(emergence: bool) -> dict:
        return {
            "user_message": _MESSAGE,
            "orion_identity_summary": ["Orion is an ongoing cognitive presence."],
            "juniper_relationship_summary": ["Juniper is co-architect."],
            "chat_stance_brief": _brief(emergence=emergence).model_dump(mode="json"),
        }

    plain = ctx(False)
    assert suppress_chat_general_speech_identity_priming(plain) is True
    assert plain["chat_stance_brief"]["task_mode"] == "direct_response"
    assert plain["chat_stance_brief"]["self_relevance"] == _NO_PREAMBLE

    want = ctx(True)
    assert suppress_chat_general_speech_identity_priming(want) is False
    assert want["orion_identity_summary"] == ["Orion is an ongoing cognitive presence."]
    assert want["juniper_relationship_summary"] == ["Juniper is co-architect."]
    assert want["chat_stance_brief"]["active_identity_facets"] == ["orion_in_the_cabinet"]
    assert want["chat_stance_brief"]["task_mode"] == "identity_dialogue"
    assert want["chat_stance_brief"]["self_relevance"] == "This is mine to imagine."


def test_speech_contract_carries_both_contracts_only_with_the_flag() -> None:
    assert EMERGENCE_SPEECH_CONTRACT not in compile_speech_contract(_brief(emergence=False))
    contract = compile_speech_contract(_brief(emergence=True))
    assert EMERGENCE_SPEECH_CONTRACT in contract
    assert "needs no citation" in contract
    assert "Do not say a reading or check happened unless this turn shows it." in contract
    repair = compile_speech_contract(
        _brief(emergence=True), repair_contract={"mode": "concrete_bias", "rules": ["name one detail"]}
    )
    assert EMERGENCE_SPEECH_CONTRACT in repair


def test_brief_and_slice_parsers_carry_the_flag() -> None:
    out = _coerce_stance_brief_obj({"invites_emergence": "true"})
    assert out["invites_emergence"] is True
    text = '{"stance_harness_slice": {"task_mode": "identity_dialogue", "invites_emergence": true}}'
    assert stance_slice_brief_from_step_text(text)["invites_emergence"] is True
    missing = '{"stance_harness_slice": {"task_mode": "identity_dialogue"}}'
    assert stance_slice_brief_from_step_text(missing)["invites_emergence"] is False


def test_prior_stance_cache_keeps_emergence_tags_out() -> None:
    """Review finding 8: this turn's contract tags must not crowd the next turn."""
    from app.executor import _prior_stance_tags

    tags = [EMERGENCE_PRIORITY, "a", "b", EMERGENCE_HAZARD, "c", "d", "e"]
    assert _prior_stance_tags(tags) == ["a", "b", "c", "d"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("slice_json", "flag", "supplied"),
    [
        ('{"task_mode":"identity_dialogue","conversation_frame":"identity_emergence","invites_emergence":true}', True, True),
        ('{"task_mode":"identity_dialogue","conversation_frame":"identity_emergence","invites_emergence":false}', False, True),
        ('{"task_mode":"identity_dialogue","conversation_frame":"identity_emergence"}', False, False),
    ],
)
async def test_grounding_hop_logs_the_forwarded_flag(monkeypatch, caplog, slice_json, flag, supplied) -> None:
    """Orion r2 on PR #4680, q6: one docker-logs line per turn names the flag this
    hop forwards, and whether the stance text carried the key (not a default)."""
    import logging

    from app import chat_stance
    from app.grounding_capsule import assemble_stance_grounding
    from app.settings import Settings

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", lambda **_: None)
    cfg = Settings(ORION_UNIFIED_GROUNDING_ENABLED=True, CHAT_PCR_ENABLED=False)
    ctx: dict = {
        "correlation_id": "corr-emerge",
        "orion_identity_summary": [],
        "juniper_relationship_summary": [],
        "response_policy_summary": [],
        "identity_kernel_source": "configured_yaml",
    }
    with caplog.at_level(logging.INFO, logger="orion.cortex.grounding_capsule"):
        await assemble_stance_grounding(
            bus=None, source=None, ctx=ctx, correlation_id="corr-emerge", recall_cfg={},
            stance_step_text='{"stance_harness_slice":' + slice_json + "}", exec_settings=cfg,
        )
    lines = [r.getMessage() for r in caplog.records if "stance_contract_forwarded" in r.getMessage()]
    assert lines == [
        f"stance_contract_forwarded corr=corr-emerge invites_emergence={flag} supplied={supplied} "
        "needs_self_model_check=False"
    ]
