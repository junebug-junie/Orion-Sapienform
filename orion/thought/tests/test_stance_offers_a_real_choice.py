"""The prompt asks for a choice before it assumes an answer.

Found 2026-12-27 with stance_disposition_set.py: the model often wrote an imperative that turned the request down or held
off, and then filed it as proceed. The prompt said the imperative carries out the task whatever was chosen, and called any
disagreement a proceed. These tests hold the wording meant to end that. Whether it works is measured, not tested here, and so far it helps little:
see "Check 0, first results" in docs/superpowers/specs/2026-12-25-car-low-latency-chat-design.md.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from orion.cognition.prompt_render import prompt_environment
from orion.schemas.thought import STANCE_NEEDS
from orion.thought.evals.stance_disposition_set import context_for

TEMPLATE = Path(__file__).resolve().parents[2] / "cognition" / "prompts" / "stance_react.j2"


@pytest.fixture(params=["bare", "live_size"])
def prompt(request):
    text = prompt_environment().from_string(TEMPLATE.read_text(encoding="utf-8")).render(
        **{"stance_inputs": {}, "association": {}, "user_message": "hi", **context_for(request.param)})
    return " ".join(text.split())


def test_the_imperative_carries_out_the_task_only_when_orion_proceeds(prompt):
    assert "When you proceed, your imperative directs the downstream harness to carry out the original task" in prompt
    assert prompt.count("directs the downstream harness") == 1
    assert prompt.index("Whether to take the turn up is yours to decide") < prompt.index("REQUIRED JSON FIELDS")


def test_a_no_or_a_wait_written_in_the_imperative_is_not_filed_as_proceed(prompt):
    assert "the two must agree" in prompt
    assert "turns the request down, however gently, is a refuse and not a proceed" in prompt
    assert "waits for something still to come is a defer and not a proceed" in prompt


def test_missing_evidence_is_named_as_a_limit_on_proceed_only(prompt):
    assert "stop a turn you chose to proceed with" in prompt
    assert "A defer or a refuse stands without any" in prompt
    assert "will defer downstream" not in prompt


def test_the_prompt_asks_what_the_turn_needs_in_the_words_the_schema_knows(prompt):
    line = prompt[prompt.index("- needs: JSON array"):prompt.index("- response_priorities:")]
    assert [word for word in STANCE_NEEDS if f'"{word}"' in line] == list(STANCE_NEEDS)
    assert "[] only when it takes none of them" in line and "not your disposition" in line
    assert prompt.index("- stance_harness_slice:") < prompt.index("- needs: JSON array")


def test_the_curiosity_block_does_not_choose_the_answer():
    text = prompt_environment().from_string(TEMPLATE.read_text(encoding="utf-8")).render(
        **{"association": {}, **context_for("live_size"), "user_message": "hi"})
    assert "ATTENTION FRAME" in text and "proceed on the" not in text
    assert "it does not choose your disposition" in text
