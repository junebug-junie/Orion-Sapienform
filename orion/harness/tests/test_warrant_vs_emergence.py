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
    HARNESS_INSTRUMENTAL_TOOL_DISCIPLINE,
    HARNESS_RELATIONAL_TOOL_DISCIPLINE,
    HARNESS_SELF_REPORT_TOOL_DISCIPLINE,
    applies_self_report_tool_scope,
    harness_motor_instruction,
    invites_emergence_stance,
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


def test_emergence_with_self_check_keeps_the_door_and_the_allowlist() -> None:
    """Both flags: the want needs no check, a fact about Orion still uses the door."""
    thought = _thought(regime="relational", task_mode="identity_dialogue", self_check=True, emergence=True)
    instruction = harness_motor_instruction(thought=thought)
    assert instruction.startswith(HARNESS_EMERGENCE_DISCIPLINE.strip())
    assert HARNESS_SELF_REPORT_TOOL_DISCIPLINE.strip() in instruction
    # The deterministic tool scope is Epic 1's; the emergence flag does not move it.
    assert applies_self_report_tool_scope(thought) is True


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
    assert 'When tool_execution is "none", that sentence is an unsupported claim and the draft is misaligned.' in prompt
    # The ordinary grounding rule is still above the emergence section, unchanged.
    assert "Is what draft_text says grounded in what this turn actually saw" in prompt
