"""The eval row names the definition the turn hydrated, not the one current at score time."""

from __future__ import annotations

from orion.evals.self_sense_runner import build_row, hydrated_definition_from_artifact
from orion.schemas.self_sense import SelfSenseEvalV1

_COMMON = dict(
    run_id="20261202T120514Z-abc123",
    question_key="what_are_you",
    question="what are you?",
    http_text="I am a mesh.",
    trace_text=None,
    correlation_id="00000000-0000-4000-8000-000000000002",
)


def test_the_row_stamps_the_turns_entry_and_notes_a_mid_eval_move() -> None:
    artifact = {"self_definition_entry_id": "self-definition:later", "self_definition_hydrated_version": "116"}
    entry_id, version = hydrated_definition_from_artifact(artifact)
    row = build_row(
        **_COMMON,
        self_definition_version=115,
        self_definition_entry_id=entry_id,
        hydrated_definition_version=version,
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
    assert hydrated_definition_from_artifact(None) == (None, None)
    assert hydrated_definition_from_artifact({"final_text": "hi"}) == (None, None)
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
