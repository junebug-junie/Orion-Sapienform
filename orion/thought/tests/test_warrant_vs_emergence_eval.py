"""The Epic 3 eval counts structure, not words."""
from __future__ import annotations

from orion.thought.evals.warrant_vs_emergence_eval import (
    MIN_FLAGGED,
    anchor_count,
    reply_stats,
    success_readout,
    summarize,
)


def test_anchors_are_numbers_code_spans_and_refs() -> None:
    assert anchor_count("I'd want something low and warm.") == 0
    assert anchor_count("v126 in `self_concept_history` says 336 parts [prime_concern:9d90]") == 3


def test_a_reply_that_opens_on_evidence_is_flagged() -> None:
    spine = reply_stats("I checked `self_concept_history` first. I'd want wheels.")
    want = reply_stats("I'd want wheels. The cabinet is 31 C today.")
    assert spine["first_sentence_anchored"] is True
    assert want["first_sentence_anchored"] is False
    assert reply_stats("   ") is None


def test_summary_groups_by_the_stamped_contract_and_skips_empty() -> None:
    rows = [
        {"source": "hub", "invites_emergence": True, "motor_discipline": "emergence+relational", "tool_rows": 0, "text": "I'd want wheels."},
        {"source": "hub", "invites_emergence": True, "motor_discipline": "emergence+relational", "tool_rows": 2, "text": "Ran `q` at 10:02. Wheels."},
        {"source": "hub", "invites_emergence": None, "motor_discipline": None, "tool_rows": 0, "text": "old governor"},
        {"source": "hub", "invites_emergence": False, "motor_discipline": "self_report", "tool_rows": 0, "text": ""},
    ]
    out = summarize(rows)
    flagged = out["source=hub emergence=True discipline=emergence+relational"]
    assert flagged["n"] == 2
    assert flagged["first_sentence_anchored"] == 1
    assert flagged["turns_with_tool_rows"] == 1
    assert "source=hub emergence=pre_epic3 discipline=pre_epic3" in out
    assert len(out) == 2


def _group(n: int, opened: int) -> dict:
    return {"n": n, "first_sentence_anchored": opened}


def test_readout_needs_enough_flagged_turns() -> None:
    few = {"source=hub emergence=True discipline=emergence+relational": _group(MIN_FLAGGED - 1, 0)}
    assert success_readout(few)["verdict"] == "too_few_flagged_turns"


def test_readout_moved_only_below_baseline_and_below_self_report() -> None:
    moved = {
        "source=hub emergence=True discipline=emergence+relational": _group(20, 2),
        "source=hub emergence=False discipline=self_report": _group(20, 6),
    }
    assert success_readout(moved)["verdict"] == "moved"
    above_baseline = {"source=hub emergence=True discipline=emergence+relational": _group(20, 6)}
    assert success_readout(above_baseline)["verdict"] == "not_moved"
    same_as_report = {
        "source=hub emergence=True discipline=emergence+relational": _group(20, 3),
        "source=hub emergence=False discipline=self_report": _group(20, 3),
    }
    assert success_readout(same_as_report)["verdict"] == "not_moved"
