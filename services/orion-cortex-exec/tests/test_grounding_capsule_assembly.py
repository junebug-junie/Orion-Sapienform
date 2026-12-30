from __future__ import annotations

import logging
from pathlib import Path

import pytest

from app.grounding_capsule import (
    assemble_stance_grounding,
    build_grounding_capsule,
    context_provenance_for_ctx,
    stance_slice_brief_from_step_text,
)
from app.settings import Settings


def test_build_grounding_capsule_from_ctx() -> None:
    ctx = {
        "orion_identity_summary": ["I am Oríon."],
        "juniper_relationship_summary": ["Juniper is my collaborator."],
        "response_policy_summary": ["Speak plainly."],
        "continuity_digest": "We were mid-refactor.",
        "belief_digest": "Orion values continuity.",
        "memory_digest": "We were mid-refactor.\n\nOrion values continuity.",
        "identity_kernel_source": "configured_yaml",
    }
    capsule = build_grounding_capsule(ctx, pcr_ran=True)
    assert capsule.identity_summary == ["I am Oríon."]
    assert capsule.relationship_summary == ["Juniper is my collaborator."]
    assert capsule.response_policy_summary == ["Speak plainly."]
    assert capsule.memory_digest == "We were mid-refactor.\n\nOrion values continuity."
    assert capsule.provenance["identity_source"] == "configured_yaml"
    assert capsule.provenance["pcr_ran"] is True
    assert capsule.context_provenance["orion_identity_summary"] == "static_identity_config"
    assert capsule.context_provenance["belief_digest"] == "derived_summary"
    assert capsule.context_provenance["memory_digest"] == "memory_recall"


def test_context_provenance_for_ctx_only_includes_present_keys() -> None:
    ctx = {"attention_broadcast": {"selected_action_type": "watch"}, "user_message": "hi"}
    provenance = context_provenance_for_ctx(ctx)
    assert provenance == {
        "attention_broadcast": "live_runtime_projection",
        "user_message": "user_input",
    }


def test_context_provenance_for_ctx_omits_unregistered_keys() -> None:
    ctx = {"some_new_key_nobody_classified_yet": "value"}
    assert context_provenance_for_ctx(ctx) == {}


def test_context_provenance_for_ctx_excludes_empty_fallback_values() -> None:
    # ctx["biometrics"] = biometrics_result or {} degrades to an empty dict when
    # the live computation didn't run or failed -- must not be classified as
    # "live_runtime_projection" just because the key is present.
    ctx = {
        "attention_broadcast": {"selected_action_type": "watch"},
        "biometrics": {},
        "system_alert_tags": [],
        "belief_digest": None,
        "substrate_eventfulness_score": 0.0,
    }
    provenance = context_provenance_for_ctx(ctx)
    assert provenance == {
        "attention_broadcast": "live_runtime_projection",
        # a real live score of exactly 0.0 is genuine content, not absence:
        "substrate_eventfulness_score": "live_runtime_projection",
    }


def test_context_provenance_for_ctx_caches_on_ctx() -> None:
    ctx = {"attention_broadcast": {"selected_action_type": "watch"}}
    first = context_provenance_for_ctx(ctx)
    assert ctx["_context_provenance_cache"] is first
    ctx["attention_broadcast"] = {"selected_action_type": "speak"}  # mutate after caching
    second = context_provenance_for_ctx(ctx)
    assert second is first  # cache reused, not recomputed


def test_the_capsule_records_the_definition_the_ctx_hydrated() -> None:
    ctx = {
        "orion_identity_summary": ["I am Oríon."],
        "identity_kernel_source": "configured_yaml",
        "orion_self_definition": {
            "entry_id": "self-definition:abc",
            "content": "I am a mesh.",
            "version": 116,
        },
    }
    capsule = build_grounding_capsule(ctx, pcr_ran=False)
    assert capsule.provenance["self_definition"] == {"entry_id": "self-definition:abc", "version": 116}
    bare = build_grounding_capsule({"orion_identity_summary": ["I am Oríon."]}, pcr_ran=False)
    assert "self_definition" not in bare.provenance


def test_build_grounding_capsule_identity_only_when_pcr_missing() -> None:
    ctx = {
        "orion_identity_summary": ["I am Oríon."],
        "juniper_relationship_summary": [],
        "response_policy_summary": [],
        "identity_kernel_source": "configured_yaml",
    }
    capsule = build_grounding_capsule(ctx, pcr_ran=False)
    assert capsule.identity_summary == ["I am Oríon."]
    assert capsule.continuity_digest is None
    assert capsule.belief_digest is None
    assert capsule.memory_digest is None
    assert capsule.provenance["pcr_ran"] is False


def test_stance_slice_brief_from_step_text_extracts_mode_and_frame() -> None:
    text = (
        '{"imperative":"Stay present.","tone":"warm",'
        '"stance_harness_slice":{"task_mode":"reflective_dialogue",'
        '"conversation_frame":"reflective","interaction_regime":"relational",'
        '"answer_strategy":"companion"}}'
    )
    brief = stance_slice_brief_from_step_text(text)
    assert brief["task_mode"] == "reflective_dialogue"
    assert brief["conversation_frame"] == "reflective"
    assert brief["interaction_regime"] == "relational"
    assert brief["needs_self_model_check"] is False


def test_stance_slice_brief_from_step_text_keeps_self_model_flag() -> None:
    text = (
        '{"stance_harness_slice":{"task_mode":"identity_dialogue",'
        '"conversation_frame":"identity_emergence","interaction_regime":"relational",'
        '"needs_self_model_check":true,"answer_strategy":"check"}}'
    )
    brief = stance_slice_brief_from_step_text(text)
    assert brief["needs_self_model_check"] is True


def test_stance_slice_brief_from_step_text_tolerates_garbage() -> None:
    assert stance_slice_brief_from_step_text("not json") == {}
    assert stance_slice_brief_from_step_text("") == {}


@pytest.mark.asyncio
async def test_assemble_ships_identity_only_capsule_when_pcr_raises(monkeypatch) -> None:
    from app import grounding_capsule as gc
    from app.settings import Settings

    async def _boom(*_args, **_kwargs):
        raise RuntimeError("pcr down")

    monkeypatch.setattr(gc, "run_pcr_phase3", _boom)
    cfg = Settings(ORION_UNIFIED_GROUNDING_ENABLED=True, CHAT_PCR_ENABLED=True)
    ctx: dict = {
        "orion_identity_summary": ["I am Oríon."],
        "juniper_relationship_summary": ["Juniper is my collaborator."],
        "response_policy_summary": ["Speak plainly."],
        "identity_kernel_source": "configured_yaml",
    }
    capsule = await assemble_stance_grounding(
        bus=None,
        source=None,
        ctx=ctx,
        correlation_id="c-1",
        recall_cfg={},
        stance_step_text='{"stance_harness_slice":{"task_mode":"reflective_dialogue","conversation_frame":"reflective"}}',
        exec_settings=cfg,
    )
    assert capsule is not None
    assert capsule.identity_summary == ["I am Oríon."]
    assert capsule.provenance["pcr_ran"] is False
    assert capsule.memory_digest is None


@pytest.mark.asyncio
async def test_assemble_returns_none_when_flag_off(caplog) -> None:
    cfg = Settings(ORION_UNIFIED_GROUNDING_ENABLED=False)
    ctx: dict = {"orion_identity_summary": ["I am Oríon."]}
    with caplog.at_level(logging.INFO, logger="orion.cortex.grounding_capsule"):
        result = await assemble_stance_grounding(
            bus=None,
            source=None,
            ctx=ctx,
            correlation_id="c-1",
            recall_cfg={},
            stance_step_text="{}",
            exec_settings=cfg,
        )
    assert result is None
    # Flag off ⇒ short-circuit before any stance-brief / PCR side effect on ctx.
    assert "grounding_capsule" not in ctx
    assert "chat_stance_brief" not in ctx
    assert any(
        "ORION_UNIFIED_GROUNDING_ENABLED" in rec.message and "enabled=false" in rec.message
        for rec in caplog.records
    )


def test_cortex_exec_startup_names_the_grounding_flag() -> None:
    text = (Path(__file__).resolve().parents[1] / "app" / "main.py").read_text()
    assert "unified_grounding flag=ORION_UNIFIED_GROUNDING_ENABLED enabled=%s lane=%s" in text


@pytest.mark.asyncio
async def test_assemble_publishes_classification_from_stance_react_slice(monkeypatch) -> None:
    """Hub path: stance_react text becomes a classification publish with
    null anchors and the regime/mode the slice carried."""
    from app import chat_stance

    calls: list[dict] = []

    def _spy(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", _spy)
    cfg = Settings(ORION_UNIFIED_GROUNDING_ENABLED=True, CHAT_PCR_ENABLED=False)
    ctx: dict = {
        "correlation_id": "corr-ground",
        "orion_identity_summary": ["I am Oríon."],
        "juniper_relationship_summary": [],
        "response_policy_summary": [],
        "identity_kernel_source": "configured_yaml",
    }
    text = (
        '{"stance_harness_slice":{"task_mode":"reflective_dialogue",'
        '"conversation_frame":"reflective","interaction_regime":"Relational"}}'
    )
    capsule = await assemble_stance_grounding(
        bus=None,
        source=None,
        ctx=ctx,
        correlation_id="corr-ground",
        recall_cfg={},
        stance_step_text=text,
        exec_settings=cfg,
    )
    assert capsule is not None
    assert ctx["chat_stance_brief"]["interaction_regime"] == "Relational"
    assert ctx["chat_stance_brief"]["task_mode"] == "reflective_dialogue"
    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["ctx"] is ctx
    assert kwargs["anchors"] is None
    assert kwargs["degraded_producers"] is None
    assert kwargs["lineage"] is None
    assert kwargs["interaction_regime"] == "Relational"
    assert kwargs["task_mode"] == "reflective_dialogue"
    assert kwargs["raw_interaction_regime"] is None
    assert kwargs["raw_task_mode"] is None
    assert kwargs["classification_mutated"] is None


@pytest.mark.asyncio
async def test_assemble_skips_classification_when_slice_regime_and_mode_blank(monkeypatch) -> None:
    from app import chat_stance

    calls: list[dict] = []

    def _spy(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(chat_stance, "publish_chat_stance_belief_log_sync", _spy)
    cfg = Settings(ORION_UNIFIED_GROUNDING_ENABLED=True, CHAT_PCR_ENABLED=False)
    ctx: dict = {
        "correlation_id": "corr-blank",
        "orion_identity_summary": ["I am Oríon."],
        "juniper_relationship_summary": [],
        "response_policy_summary": [],
        "identity_kernel_source": "configured_yaml",
    }
    text = (
        '{"stance_harness_slice":{"task_mode":"","conversation_frame":"technical",'
        '"interaction_regime":""}}'
    )
    capsule = await assemble_stance_grounding(
        bus=None,
        source=None,
        ctx=ctx,
        correlation_id="corr-blank",
        recall_cfg={},
        stance_step_text=text,
        exec_settings=cfg,
    )
    assert capsule is not None
    assert calls == []


def test_a_context_that_leaves_the_track_record_out_reaches_the_motor_prompt_without_it(monkeypatch) -> None:
    """orion-thought marks a look-back turn. Then the live self-state is not read, and the prompt the harness makes says nothing of it."""
    from orion.harness.prefix import _format_grounding_self_block
    from orion.self_state import operational as op
    from orion.substrate.felt_state_reader import _hydrate_operational_self

    monkeypatch.setattr(op, "read_operational_payload", lambda: {"state": None, "reason": "absent"})
    for start, shown in (({}, True), ({op.OPERATIONAL_SELF_CTX_KEY: dict(op.LEFT_OUT)}, False)):
        ctx = {"orion_identity_summary": ["I am Oríon."], **start}
        _hydrate_operational_self(ctx, None)
        capsule = build_grounding_capsule(ctx, pcr_ran=False)
        assert ("HOW I AM RUNNING" in "\n".join(_format_grounding_self_block(capsule))) is shown
        assert capsule.provenance["operational_self"]["reason"] == ("absent" if shown else "left_out")
