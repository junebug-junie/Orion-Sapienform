"""The eval row names the definition the turn hydrated, not the one current at score time."""

from __future__ import annotations

import pytest

from orion.evals.self_sense_runner import build_row
from orion.schemas.self_sense import SelfSenseEvalV1, not_scored_reason, scores_are_measurement

_COMMON = dict(
    run_id="20261202T120514Z-abc123",
    question_key="what_are_you",
    question="what are you?",
    http_text="I am a mesh.",
    trace_text=None,
    correlation_id="00000000-0000-4000-8000-000000000002",
)


def test_the_row_stamps_the_turns_entry_and_notes_a_mid_eval_move() -> None:
    row = build_row(
        **_COMMON,
        self_definition_version=115,
        self_definition_entry_id="self-definition:later",
        hydrated_definition_version="116",
    )
    assert row.self_definition_entry_id == "self-definition:later"
    assert row.self_definition_version == 115
    assert "self_definition_moved_mid_eval" in (row.notes or "")


def test_a_cached_older_version_is_not_a_mid_eval_move() -> None:
    row = build_row(
        **_COMMON,
        self_definition_version=116,
        self_definition_entry_id="self-definition:dispatch",
        hydrated_definition_version=115,
    )
    assert row.self_definition_entry_id == "self-definition:dispatch"
    assert "self_definition_moved_mid_eval" not in (row.notes or "")


def test_a_matching_version_stamps_the_entry_without_the_move_note() -> None:
    row = build_row(
        **_COMMON,
        self_definition_version=116,
        self_definition_entry_id="self-definition:same",
        hydrated_definition_version=116,
    )
    assert row.self_definition_entry_id == "self-definition:same"
    assert "self_definition_moved_mid_eval" not in (row.notes or "")


def test_a_missing_stamp_leaves_the_entry_unset() -> None:
    row = build_row(**_COMMON, self_definition_version=115)
    assert row.self_definition_entry_id is None
    assert "self_definition_entry_id" not in row.model_dump(mode="json")
    assert "self_definition_moved_mid_eval" not in (row.notes or "")


def test_an_old_eval_row_still_validates() -> None:
    old = {
        "entry_id": "self-sense:r:what_are_you",
        "run_id": "r",
        "question_key": "what_are_you",
        "question": "q",
        "answer_text": "a",
        "answer_source": "http",
        "self_label_score": 0,
        "grounded_record_score": 0,
        "self_definition_version": 115,
    }
    row = SelfSenseEvalV1.model_validate(old)
    assert row.self_definition_entry_id is None
    assert row.self_definition_version == 115


@pytest.mark.parametrize("status", ["read_failed", "cached_after_read_failure"])
def test_a_turn_that_could_not_read_the_definition_is_marked_not_a_measurement(status) -> None:
    row = build_row(**_COMMON, self_definition_version=115, self_definition_status=status,
                    self_definition_read_error="unreachable")
    assert row.answer_text == "I am a mesh."  # the words are kept, only the scores are marked
    assert f"self_definition_status={status}(unreachable)" in row.notes
    assert not scores_are_measurement(row.notes)


def test_an_old_or_healthy_definition_read_is_still_a_measurement() -> None:
    entry = {"self_definition_version": 115, "self_definition_entry_id": "self-definition:x"}
    old = build_row(**_COMMON, **entry, self_definition_status="old")
    assert "self_definition_status=old" in old.notes and scores_are_measurement(old.notes)
    healthy = build_row(**_COMMON, **entry)
    assert "self_definition_status" not in (healthy.notes or "") and scores_are_measurement(healthy.notes)


def test_an_answer_with_no_definition_entry_and_no_status_is_not_a_measurement() -> None:
    """An empty lane, or a governor that predates the status: nobody can say the definition was read
    (Orion's review of PR #5692, Q1 and Q5)."""
    row = build_row(**_COMMON, self_definition_version=115)
    assert "self_definition_status=not_recorded" in row.notes and not scores_are_measurement(row.notes)
    unanswered = build_row(**{**_COMMON, "http_text": ""}, self_definition_version=115)
    assert "not_recorded" not in unanswered.notes and not scores_are_measurement(unanswered.notes)


def test_a_raw_exception_in_the_reason_is_not_cut_at_its_semicolons() -> None:
    row = build_row(run_id="r", question_key="what_are_you", question="q", http_text="", trace_text=None,
                    correlation_id=None, self_definition_version=1,
                    empty_reason="skipped_insufficient_time: RuntimeError: upstream 503; retry later")
    assert not_scored_reason(row.notes) == (
        "question_not_asked=skipped_insufficient_time: RuntimeError: upstream 503, retry later")
