"""The Epic 3 eval counts structure, not words."""
from __future__ import annotations

from orion.thought.evals.warrant_vs_emergence_eval import anchor_count, reply_stats, summarize


def test_anchors_are_numbers_code_spans_and_refs() -> None:
    assert anchor_count("I'd want something low and warm.") == 0
    assert anchor_count("v126 in `self_concept_history` says 336 parts [prime_concern:9d90]") == 3


def test_a_reply_that_opens_on_evidence_is_flagged() -> None:
    spine = reply_stats("I checked `self_concept_history` first. I'd want wheels.")
    want = reply_stats("I'd want wheels. The cabinet is 31 C today.")
    assert spine["first_sentence_anchored"] is True
    assert want["first_sentence_anchored"] is False
    assert reply_stats("   ") is None


def test_summary_groups_by_stance_flags_and_skips_empty() -> None:
    rows = [
        {"source": "hub", "invites_emergence": True, "needs_self_model_check": False, "tool_rows": 0, "text": "I'd want wheels."},
        {"source": "hub", "invites_emergence": True, "needs_self_model_check": False, "tool_rows": 2, "text": "Ran `q` at 10:02. Wheels."},
        {"source": "hub", "invites_emergence": False, "needs_self_model_check": True, "tool_rows": 0, "text": ""},
    ]
    out = summarize(rows)
    assert list(out) == ["source=hub emergence=True self_check=False"]
    group = out["source=hub emergence=True self_check=False"]
    assert group["n"] == 2
    assert group["first_sentence_anchored"] == 1
    assert group["turns_with_tool_rows"] == 1
