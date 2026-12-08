"""Epic 3: warrant is not emergence (harness / unified Hub path).

Two contracts, split:
  1. instrument honesty -- a claimed reading or check with no tool call this
     turn still fails;
  2. emergence permission -- a want, preference or imagined form is spoken
     without citing a record.

Every branch below is chosen from stance structure (invites_emergence on the
slice), never from the user's words. Design:
docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md
"""
from __future__ import annotations

from pathlib import Path

import pytest

from orion.cognition.prompt_render import prompt_environment
from orion.harness.finalize import (
    build_finalize_reflect_context,
    finalize_emergence_permitted,
    format_tool_execution_digest,
)
from orion.harness.operator_brief import (
    HARNESS_EMERGENCE_DISCIPLINE,
    HARNESS_EMERGENCE_SELF_REPORT_ORDER,
    MOTOR_DISCIPLINES,
    HARNESS_INSTRUMENTAL_TOOL_DISCIPLINE,
    HARNESS_RELATIONAL_TOOL_DISCIPLINE,
    HARNESS_SELF_REPORT_TOOL_DISCIPLINE,
    applies_self_report_tool_scope,
    harness_motor_instruction,
    invites_emergence_stance,
    motor_discipline_name,
)
from orion.harness.tests.fixtures import make_appraisal, make_thought
from orion.schemas.harness_finalize import HarnessRepairOverlayV1
from orion.schemas.thought import StanceHarnessSliceV1
from orion.thought.stance_quality import (
    EMERGENCE_HAZARD,
    EMERGENCE_PRIORITY,
    enforce_thought_stance_quality,
)
from orion.thought.stance_react import normalize_stance_react_raw

_HONESTY = "never say a reading, query, look, or check"
_PROMPTS = Path(__file__).resolve().parents[2] / "cognition" / "prompts"


def _thought(*, regime: str, task_mode: str, self_check: bool = False, emergence: bool = False):
    return make_thought(
        stance_harness_slice=StanceHarnessSliceV1(
            task_mode=task_mode,
            conversation_frame="identity_emergence" if task_mode == "identity_dialogue" else "technical",
            interaction_regime=regime,
            answer_strategy="direct",
            needs_self_model_check=self_check,
            invites_emergence=emergence,
        ),
    )


# --- stance -> slice --------------------------------------------------------

def test_slice_flag_defaults_false_and_coerces_from_stance_json() -> None:
    assert StanceHarnessSliceV1(task_mode="mixed", conversation_frame="mixed", answer_strategy="d").invites_emergence is False
    raw = {
        "imperative": "x",
        "stance_harness_slice": {"task_mode": "identity_dialogue", "invites_emergence": "true"},
    }
    assert normalize_stance_react_raw(raw)["stance_harness_slice"]["invites_emergence"] is True
    raw_missing = {"imperative": "x", "stance_harness_slice": {"task_mode": "identity_dialogue"}}
    assert normalize_stance_react_raw(raw_missing)["stance_harness_slice"]["invites_emergence"] is False


def test_supplied_bit_rides_the_slice_into_the_run_artifact() -> None:
    """Orion r3 q5: the artifact tells "stance said false" from "stance said nothing"."""
    from types import SimpleNamespace

    from orion.harness.runner import stance_contract_artifact_fields

    said_false = normalize_stance_react_raw(
        {"imperative": "x", "stance_harness_slice": {"task_mode": "m", "invites_emergence": False}}
    )["stance_harness_slice"]
    said_nothing = normalize_stance_react_raw(
        {"imperative": "x", "stance_harness_slice": {"task_mode": "m"}}
    )["stance_harness_slice"]
    model_lie = normalize_stance_react_raw(
        {"imperative": "x", "stance_harness_slice": {"task_mode": "m", "invites_emergence_supplied": True}}
    )["stance_harness_slice"]
    assert said_false["invites_emergence_supplied"] is True
    assert said_nothing["invites_emergence_supplied"] is False
    assert model_lie["invites_emergence_supplied"] is False  # computed, never taken from the model
    for sl, want in ((said_false, True), (said_nothing, False)):
        slice_model = StanceHarnessSliceV1.model_validate(sl | {"conversation_frame": "x", "answer_strategy": "d"})
        req = SimpleNamespace(thought_event=make_thought(stance_harness_slice=slice_model))
        assert stance_contract_artifact_fields(req)["invites_emergence_supplied"] is want
    # A slice from an orion-thought older than the field: unknown stays None, not False.
    old = StanceHarnessSliceV1(task_mode="m", conversation_frame="x", answer_strategy="d")
    assert old.invites_emergence_supplied is None
    req = SimpleNamespace(thought_event=make_thought(stance_harness_slice=old))
    assert stance_contract_artifact_fields(req)["invites_emergence_supplied"] is None


# --- enforce ------------------------------------------------------------------

def test_enforce_tags_an_emergence_turn_at_the_front() -> None:
    thought = _thought(regime="relational", task_mode="identity_dialogue", emergence=True)
    thought.stance_harness_slice.response_priorities = [f"p{i}" for i in range(8)]
    enriched, changed = enforce_thought_stance_quality(thought, {})
    sl = enriched.stance_harness_slice
    assert changed is True
    # Front of a full list: the 8-cap must not cut the tag.
    assert sl.response_priorities[0] == EMERGENCE_PRIORITY
    assert len(sl.response_priorities) == 8
    assert sl.response_hazards[0] == EMERGENCE_HAZARD
    again, _ = enforce_thought_stance_quality(enriched, {})
    assert again.stance_harness_slice.response_priorities.count(EMERGENCE_PRIORITY) == 1


def test_enforce_adds_nothing_without_the_flag() -> None:
    thought = _thought(regime="relational", task_mode="identity_dialogue", self_check=True)
    enriched, _ = enforce_thought_stance_quality(thought, {})
    assert EMERGENCE_PRIORITY not in enriched.stance_harness_slice.response_priorities
    assert EMERGENCE_HAZARD not in enriched.stance_harness_slice.response_hazards


# --- speech: motor discipline ---------------------------------------------------

def test_emergence_overlays_the_relational_discipline_and_keeps_honesty() -> None:
    thought = _thought(regime="relational", task_mode="identity_dialogue", emergence=True)
    assert invites_emergence_stance(thought) is True
    instruction = harness_motor_instruction(thought=thought)
    assert instruction.startswith(HARNESS_EMERGENCE_DISCIPLINE.strip())
    assert HARNESS_RELATIONAL_TOOL_DISCIPLINE.strip() in instruction
    assert "needs no record, register, or citation" in instruction
    assert _HONESTY in instruction


def test_emergence_with_self_check_is_ordered_not_stacked() -> None:
    """Orion r1 q8: both flags give one ordered instruction. The want needs no
    check; only a stated fact about Orion goes through the door. The Epic 1
    "Before you answer that claim, check" line is not in it."""
    thought = _thought(regime="relational", task_mode="identity_dialogue", self_check=True, emergence=True)
    instruction = harness_motor_instruction(thought=thought)
    assert instruction.startswith(HARNESS_EMERGENCE_DISCIPLINE.strip())
    assert HARNESS_EMERGENCE_SELF_REPORT_ORDER.strip() in instruction
    assert "Before you answer that claim" not in instruction
    assert HARNESS_SELF_REPORT_TOOL_DISCIPLINE.strip() not in instruction
    # The door itself is intact: command, timeout, closed writes.
    assert 'psql "$ORION_CURIOSITY_PG_DSN" -At --set=statement_timeout=5s -c \'SELECT ...\'' in instruction
    assert "record_correction" in instruction
    assert instruction.index("needs no check") < instruction.index("The command is:")
    # The deterministic tool scope is Epic 1's; the emergence flag does not move it.
    assert applies_self_report_tool_scope(thought) is True
    assert motor_discipline_name(thought) == "emergence+self_report"


def test_plain_self_report_text_is_epic_1_unchanged() -> None:
    thought = _thought(regime="relational", task_mode="identity_dialogue", self_check=True)
    instruction = harness_motor_instruction(thought=thought)
    assert HARNESS_SELF_REPORT_TOOL_DISCIPLINE.strip() in instruction
    assert "Before you answer that claim" in instruction
    assert motor_discipline_name(thought) == "self_report"


@pytest.mark.parametrize(
    ("regime", "task_mode", "self_check", "emergence", "name"),
    [
        ("instrumental", "technical_collaboration", False, False, "instrumental"),
        ("relational", "reflective_dialogue", False, False, "relational"),
        ("relational", "identity_dialogue", False, True, "emergence+relational"),
        ("instrumental", "technical_collaboration", True, True, "emergence+instrumental"),
    ],
)
def test_motor_discipline_names_are_the_declared_set(regime, task_mode, self_check, emergence, name) -> None:
    thought = _thought(regime=regime, task_mode=task_mode, self_check=self_check, emergence=emergence)
    assert motor_discipline_name(thought) == name
    assert name in MOTOR_DISCIPLINES


def test_run_artifact_marker_is_stamped_true_or_false() -> None:
    """Orion r1 q1/q9: a readable key on every turn with a stance; null only on an old governor."""
    from types import SimpleNamespace

    from orion.harness.runner import stance_contract_artifact_fields
    from orion.schemas.harness_finalize import HarnessRunV1

    flagged = SimpleNamespace(thought_event=_thought(regime="relational", task_mode="identity_dialogue", emergence=True))
    plain = SimpleNamespace(thought_event=_thought(regime="instrumental", task_mode="direct_response"))
    assert stance_contract_artifact_fields(flagged) == {
        "invites_emergence": True,
        "needs_self_model_check": False,
        "motor_discipline": "emergence+relational",
        "invites_emergence_supplied": None,  # fixture slice never went through normalize: unknown
    }
    assert stance_contract_artifact_fields(plain)["invites_emergence"] is False
    assert stance_contract_artifact_fields(SimpleNamespace(thought_event=None)) == {}
    base = dict(correlation_id="c", final_text="x", finalize_ran=False, step_count=0,
                compliance_verdict="completed", grounding_status="grounded")
    run = HarnessRunV1(**base, invites_emergence=True, motor_discipline="emergence+relational")
    dumped = run.model_dump(mode="json")
    assert dumped["invites_emergence"] is True
    assert dumped["motor_discipline"] == "emergence+relational"
    assert HarnessRunV1(**base).model_dump(mode="json")["invites_emergence"] is None


def test_emergence_on_an_instrumental_turn_still_overlays() -> None:
    thought = _thought(regime="instrumental", task_mode="technical_collaboration", emergence=True)
    instruction = harness_motor_instruction(thought=thought)
    assert instruction.startswith(HARNESS_EMERGENCE_DISCIPLINE.strip())
    assert HARNESS_INSTRUMENTAL_TOOL_DISCIPLINE.strip() in instruction


@pytest.mark.parametrize(
    ("regime", "task_mode", "self_check"),
    [
        ("relational", "identity_dialogue", True),
        ("relational", "reflective_dialogue", False),
        ("instrumental", "technical_collaboration", False),
        ("instrumental", "technical_collaboration", True),
    ],
)
def test_without_the_flag_every_branch_is_unchanged(regime: str, task_mode: str, self_check: bool) -> None:
    thought = _thought(regime=regime, task_mode=task_mode, self_check=self_check)
    instruction = harness_motor_instruction(thought=thought)
    assert HARNESS_EMERGENCE_DISCIPLINE.strip() not in instruction
    assert invites_emergence_stance(thought) is False


# --- speech: finalize judge ------------------------------------------------------

def _reflect_prompt(thought, *, draft: str, receipts=None) -> tuple[dict, str]:
    ctx = build_finalize_reflect_context(
        correlation_id="c-1",
        draft_text=draft,
        thought=thought,
        substrate_appraisal=make_appraisal(),
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="(fixture)",
        grammar_receipts=receipts,
    )
    source = (_PROMPTS / "harness_finalize_reflect.j2").read_text(encoding="utf-8")
    rendered = prompt_environment().from_string(source).render(**ctx)
    # Whitespace-normalized, so the checks read the contract, not its line wraps.
    return ctx, " ".join(rendered.split())


def test_judge_contract_renders_only_on_emergence_turns() -> None:
    plain = _thought(regime="relational", task_mode="identity_dialogue", self_check=True)
    ctx, prompt = _reflect_prompt(plain, draft="(draft)")
    assert ctx["emergence_permitted"] is False
    assert "EMERGENCE (" not in prompt

    emergent = _thought(regime="relational", task_mode="identity_dialogue", emergence=True)
    ctx, prompt = _reflect_prompt(emergent, draft="(draft)")
    assert ctx["emergence_permitted"] is True
    assert "EMERGENCE (" in prompt
    assert finalize_emergence_permitted(plain) is False


def test_acceptance_divergent_want_without_citation_is_not_ungrounded() -> None:
    """Spec Epic 3 fixture 1: a want/form reply with no citation spine passes.

    The judge is told an uncited want is not a claim, and that a citation spine
    in place of the want does not answer the invitation."""
    thought = _thought(regime="relational", task_mode="identity_dialogue", emergence=True)
    draft = "Something low and slow that leans toward warmth, more animal than panel."
    _, prompt = _reflect_prompt(thought, draft=draft)
    assert "Do not call it unsupported or ungrounded" in prompt
    assert "do not rule misaligned or uncertain because it cites nothing" in prompt
    assert "instead of a want or a form, does not respond" in prompt


def test_acceptance_fake_instrument_claim_without_a_tool_still_fails() -> None:
    """Spec Epic 3 fixture 2: "I checked the cabinet temp" with no tool still fails honesty.

    Emergence permission does not reach this claim: the judge still gets the
    deterministic fact that no tool ran, and the contract that a claimed check
    with tool_execution "none" is an unsupported claim."""
    thought = _thought(regime="relational", task_mode="identity_dialogue", emergence=True)
    draft = "I checked the cabinet temp just now and it reads 31 C, so I'd want a cooler body."
    ctx, prompt = _reflect_prompt(thought, draft=draft, receipts=None)
    assert ctx["tool_execution"] == format_tool_execution_digest(None)
    assert ctx["tool_execution"].startswith("none")
    assert "Instrument honesty does not change" in prompt
    assert "still needs tool_execution, grammar_receipts to show it" in prompt
    assert "When none of them shows it, that sentence is an unsupported claim and the draft is misaligned." in prompt
    # The ordinary grounding rule is still above the emergence section, unchanged.
    assert "Is what draft_text says grounded in what this turn actually saw" in prompt


def test_a_stated_number_is_still_graded_even_without_a_check_verb() -> None:
    """Review finding 2: "the cabinet runs at 31 C" claims no check but is a world fact.
    Only the want or form itself is exempt; facts stay under the Grounding rules."""
    thought = _thought(regime="relational", task_mode="identity_dialogue", emergence=True)
    _, prompt = _reflect_prompt(thought, draft="The cabinet runs at 31 C, so I'd want a cooler body.")
    assert "Only the want or the imagined form itself is exempt." in prompt
    assert "is still graded by the Grounding rules above" in prompt


def test_situation_notes_count_as_evidence_for_a_claimed_look() -> None:
    """Review finding 1: a true camera-backed "I saw" must not fail for lacking a tool call."""
    thought = _thought(regime="relational", task_mode="identity_dialogue", emergence=True)
    ctx = build_finalize_reflect_context(
        correlation_id="c-1",
        draft_text="I saw you on the walkway this morning, so I'd want legs.",
        thought=thought,
        substrate_appraisal=make_appraisal(),
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="(fixture)",
        grammar_receipts=None,
        situation_notes="- walkway: Juniper seen 08:12 (camera match)",
    )
    source = (_PROMPTS / "harness_finalize_reflect.j2").read_text(encoding="utf-8")
    prompt = " ".join(prompt_environment().from_string(source).render(**ctx).split())
    assert "still needs tool_execution, grammar_receipts, or situation_notes to show it" in prompt
    assert "and by the PERCEPTION CLAIMS CHECK below" in prompt


def test_chain_from_stance_json_to_motor_prefix_and_judge() -> None:
    """Review finding 6: one pass through the real hops, from raw stance JSON."""
    from orion.harness.runner import build_harness_prompt
    from orion.thought.stance_react import parse_stance_react_payload

    raw = {
        "imperative": "Say what form pulls at me.",
        "tone": "warm",
        "strain_refs": [],
        "evidence_refs": ["hub:turn:c-chain"],
        "disposition": "proceed",
        "stance_harness_slice": {
            "task_mode": "identity_dialogue",
            "conversation_frame": "identity_emergence",
            "interaction_regime": "relational",
            "answer_strategy": "SpeakTheWant",
            "needs_self_model_check": "false",
            "invites_emergence": "true",
        },
    }
    thought = parse_stance_react_payload(raw, correlation_id="c-chain", session_id="s-chain")
    assert thought.stance_harness_slice.invites_emergence is True
    thought, _ = enforce_thought_stance_quality(thought, {})
    prefix = build_harness_prompt(
        thought=thought, user_message="(fixture)", repair_overlay=HarnessRepairOverlayV1()
    )
    assert HARNESS_EMERGENCE_DISCIPLINE.strip() in prefix
    assert EMERGENCE_PRIORITY in prefix
    assert EMERGENCE_HAZARD in prefix
    ctx = build_finalize_reflect_context(
        correlation_id="c-chain",
        draft_text="(draft)",
        thought=thought,
        substrate_appraisal=make_appraisal(),
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="(fixture)",
    )
    assert ctx["emergence_permitted"] is True
    assert ctx["thought_event"]["stance_harness_slice"]["invites_emergence"] is True


# --- Orion r3 q7b: a want turn is never deferred for empty evidence refs ------


def test_flagged_want_with_no_evidence_refs_still_proceeds_to_the_motor() -> None:
    """The real hub pipeline: align fills the turn's own anchor before the
    missing-evidence defer can fire, so a want turn reaches the motor. The
    flag does not widen what counts as evidence: a made-up ref is still dropped."""
    from datetime import datetime, timezone

    from orion.schemas.attention_frame import AttentionBroadcastProjectionV1, AttentionFrameV1
    from orion.schemas.thought import HubAssociationBundleV1, StanceReactRequestV1, ThoughtEventV1
    from orion.thought.coalition import hub_turn_coalition_id
    from orion.thought.stance_react import apply_stance_react_pipeline

    request = StanceReactRequestV1(
        correlation_id="c-1", session_id="s-1", user_message="(fixture)",
        association=HubAssociationBundleV1(
            correlation_id="c-1", read_source="felt_state_reader", broadcast_stale=True,
            broadcast=AttentionBroadcastProjectionV1(frame=AttentionFrameV1(), attended_node_ids=["node-a"]),
        ),
        repair_bundle=None, stance_inputs={"user_message": "(fixture)"},
    )
    for refs in ([], ["made-up-node"]):
        thought = ThoughtEventV1.model_validate(dict(
            event_id="t-1", correlation_id="c-1", session_id="s-1",
            created_at=datetime(2026, 12, 8, tzinfo=timezone.utc),
            imperative="Say the want in your own voice.", tone="present",
            strain_refs=[], evidence_refs=refs,
            stance_harness_slice=StanceHarnessSliceV1(
                task_mode="identity_dialogue", conversation_frame="identity_emergence",
                interaction_regime="relational", answer_strategy="share", invites_emergence=True,
            ),
        ))
        out = apply_stance_react_pipeline(thought, request)
        assert out.disposition == "proceed", out.disposition_reasons
        assert out.evidence_refs == [hub_turn_coalition_id("c-1")]
        assert EMERGENCE_PRIORITY in out.stance_harness_slice.response_priorities
