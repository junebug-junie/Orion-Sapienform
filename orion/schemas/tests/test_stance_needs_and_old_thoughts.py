"""The stance's needs are read in the contract's words, and a stored thought from the old short path still parses."""
from __future__ import annotations

import pytest

from orion.schemas.thought import ThoughtEventV1, coerce_stance_needs
from orion.thought.stance_react import normalize_stance_react_raw


@pytest.mark.parametrize("said,needs", [
    ([], []), (["tool"], ["tool"]), (["Move", "tool", "tool"], ["tool", "move"]), (["memory", "look"], ["memory", "look"]),
    (None, None), ("tool", None), (["tool", "arms"], None), ({"tool": True}, None),
])
def test_a_need_is_read_in_the_contracts_words_or_not_at_all(said, needs):
    assert coerce_stance_needs(said) == needs
    raw = {"imperative": "i", "tone": "t", "stance_harness_slice": {"task_mode": "direct_response", "needs": said}}
    assert normalize_stance_react_raw(raw)["stance_harness_slice"]["needs"] == needs


@pytest.mark.parametrize("recorded", [True, False])
def test_a_stored_thought_with_the_removed_key_still_parses(recorded):
    old = {"event_id": "t-1", "correlation_id": "c-1", "session_id": "s", "created_at": "2026-12-28T10:00:00+00:00",
           "imperative": "Answer the question.", "tone": "warm", "strain_refs": [], "evidence_refs": [],
           "stance_harness_slice": {"task_mode": "direct_response", "conversation_frame": "mixed", "answer_strategy": "direct"},
           "recorded_by_caller": recorded}
    thought = ThoughtEventV1.model_validate(old)
    assert thought.imperative == "Answer the question." and "recorded_by_caller" not in thought.model_dump()
