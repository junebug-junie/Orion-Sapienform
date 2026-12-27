"""Orion's own proceed / defer / refuse, from the model's JSON through the whole stance pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from orion.cognition.prompt_render import prompt_environment
from orion.schemas.thought import HubAssociationBundleV1, StanceReactRequestV1
from orion.thought.policy_refusal import evaluate_thought_disposition
from orion.thought.stance_quality import enforce_thought_stance_quality
from orion.thought.stance_react import apply_stance_react_pipeline, parse_stance_react_payload

PROMPT = Path(__file__).resolve().parents[2] / "cognition" / "prompts" / "stance_react.j2"
WORDS = "I don't want to write that about someone who trusted me."


def _parse(**fields):
    raw = {
        "imperative": "Say it plainly.", "tone": "steady", "strain_refs": [], "evidence_refs": ["hub:turn"],
        "stance_harness_slice": {"task_mode": "direct_response", "conversation_frame": "mixed", "answer_strategy": "x"},
        **fields,
    }
    return parse_stance_react_payload(json.dumps(raw), correlation_id="c-1", session_id="s-1")


def _gate(**fields):
    """The two gates on their own. The full pipeline fills an empty evidence list with this turn's anchor first."""
    enriched, _ = enforce_thought_stance_quality(_parse(**fields), {})
    return evaluate_thought_disposition(enriched, association_stale=False, coalition_ids={"hub:turn"})


def _decide(**fields):
    request = StanceReactRequestV1(
        correlation_id="c-1", session_id="s-1", user_message="hi",
        association=HubAssociationBundleV1(
            correlation_id="c-1", broadcast=None, broadcast_stale=True, read_source="felt_state_reader"),
        repair_bundle=None, stance_inputs={"user_message": "hi"},
    )
    return apply_stance_react_pipeline(_parse(**fields), request)


def test_the_prompt_asks_for_the_choice():
    text = prompt_environment().from_string(PROMPT.read_text(encoding="utf-8")).render(
        user_message="hi", stance_inputs={"user_message": "hi"}, association={})
    assert '- disposition: "proceed", "defer" or "refuse"' in text
    assert "- disposition_reasons:" in text


@pytest.mark.parametrize("choice", ["defer", "refuse"])
def test_a_choice_and_its_words_come_through(choice):
    out = _decide(disposition=choice, disposition_reasons=[WORDS])
    assert (out.disposition, out.disposition_reasons) == (choice, [WORDS])
    assert out.boundary_register is False and out.stance_failed is False


@pytest.mark.parametrize("gap, code", [
    ({"evidence_refs": []}, "missing_evidence_refs"),
    ({"evidence_refs": ["node-unknown"]}, "evidence_refs_not_in_coalition"),
    ({"imperative": ""}, "empty_imperative"),
])
def test_a_refuse_survives_every_gate_and_keeps_its_words_first(gap, code):
    out = _gate(disposition="refuse", disposition_reasons=[WORDS], **gap)
    assert out.disposition == "refuse"
    assert out.reasons == [WORDS, code]


def test_a_trust_rupture_does_not_swallow_the_words_of_a_no_orion_chose():
    own = _gate(disposition="refuse", disposition_reasons=[WORDS], trust_rupture_score=0.9)
    assert (own.disposition, own.reasons, own.boundary_register) == ("refuse", [WORDS, "trust_rupture"], False)
    check = _gate(disposition="proceed", trust_rupture_score=0.9)
    assert (check.disposition, check.reasons, check.boundary_register) == ("refuse", ["trust_rupture"], True)


def test_a_chosen_wait_keeps_its_words_first_when_evidence_is_missing():
    out = _gate(disposition="defer", disposition_reasons=["Not until you have slept."], evidence_refs=[])
    assert out.disposition == "defer"
    assert out.reasons == ["Not until you have slept.", "missing_evidence_refs"]


def test_a_wordless_refuse_never_shows_a_gate_code_as_orions_words():
    out = _gate(disposition="refuse", evidence_refs=[])
    assert out.disposition == "refuse"
    assert out.reasons[0] == "refuse"


def test_proceed_still_needs_evidence_and_carries_no_words_of_its_own():
    out = _gate(disposition="proceed", disposition_reasons=["looks fine"], evidence_refs=[])
    assert out.disposition == "defer"
    assert out.reasons == ["missing_evidence_refs"]


def test_no_choice_given_means_proceed():
    assert _decide().disposition == "proceed"
    assert _decide(disposition=None).disposition == "proceed"


def test_case_and_spacing_are_tolerated_but_another_word_is_never_read_as_yes():
    assert _decide(disposition=" Refuse ", disposition_reasons=[WORDS]).disposition == "refuse"
    with pytest.raises(ValidationError):
        _decide(disposition="decline", disposition_reasons=[WORDS])
