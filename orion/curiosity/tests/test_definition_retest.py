"""The supersession edge is measured from the prompt, never from the model's revises."""

from __future__ import annotations

from orion.curiosity.self_inquiry import (
    SELF_DEFINITION_TEXT_CAP,
    SelfDefinition,
    build_lived_answer_history_write,
    build_self_definition_history_write,
    definition_retest,
    normalize_definition_text,
    rendered_definition_run_id,
    shows_previous_definition,
)
from orion.schemas.self_concept_history import SelfConceptHistoryV1
from orion.text_fit import fit_to_budget


def test_whitespace_is_not_a_move() -> None:
    assert normalize_definition_text("I am  a mesh.\n") == normalize_definition_text("I am a mesh.")


def test_the_rendered_run_is_the_prior_and_revises_is_ignored() -> None:
    latest = SelfDefinition("priorrun0001", "I am a mesh.", ["README.md"], revises="not-this")
    assert rendered_definition_run_id(latest, shows_definition=True) == "priorrun0001"
    assert rendered_definition_run_id(latest, shows_definition=False) is None
    assert rendered_definition_run_id(None, shows_definition=True) is None
    assert shows_previous_definition(graph_enabled=True, question_id="anatomy.as_one") is True
    assert shows_previous_definition(graph_enabled=True, question_id="lived.care") is False
    assert shows_previous_definition(graph_enabled=False, question_id="anatomy.as_one") is False

    prior_id, outcome = definition_retest(
        content="I am a mesh.",
        rendered_run_id="priorrun0001",
        prior_exists=True,
        prior_content="I am   a mesh.",
    )
    assert prior_id == "self-definition:priorrun0001"
    assert outcome == "unchanged"

    moved_id, moved = definition_retest(
        content="I am something else.",
        rendered_run_id="priorrun0001",
        prior_exists=True,
        prior_content="I am a mesh.",
    )
    assert moved_id == "self-definition:priorrun0001"
    assert moved == "moved"

    definition = SelfDefinition(
        "newrun000001", "I am something else.", ["README.md"], revises="modelclaimed99",
    )
    row = build_self_definition_history_write(
        definition, version=4, prior_entry_id=moved_id, retest_outcome=moved,
    )
    assert row is not None
    assert row.prior_entry_id == "self-definition:priorrun0001"
    assert row.retest_outcome == "moved"
    assert "modelclaimed99" not in (row.prior_entry_id or "")


def test_a_cap_of_the_same_words_is_not_a_move() -> None:
    sentence = "I am a mesh of services that keep a life. "
    full = (sentence * 40).strip()
    capped = fit_to_budget(full, SELF_DEFINITION_TEXT_CAP)
    assert len(full) > SELF_DEFINITION_TEXT_CAP and capped != full
    prior_id, outcome = definition_retest(
        content=capped, rendered_run_id="priorrun0001", prior_exists=True, prior_content=full,
    )
    assert prior_id == "self-definition:priorrun0001" and outcome == "unchanged"
    _, moved = definition_retest(
        content="I am something else, and the words are not the old ones.",
        rendered_run_id="priorrun0001", prior_exists=True, prior_content=full,
    )
    assert moved == "moved"


def test_an_unreadable_prior_keeps_the_link() -> None:
    prior_id, outcome = definition_retest(
        content="I am a mesh.",
        rendered_run_id="priorrun0001",
        prior_exists=True,
        prior_content=None,
    )
    assert prior_id == "self-definition:priorrun0001" and outcome == "unreadable"
    row = build_self_definition_history_write(
        SelfDefinition("newrun000001", "I am a mesh.", ["README.md"]),
        version=2, prior_entry_id=prior_id, retest_outcome=outcome,
    )
    assert row is not None and row.retest_outcome == "unreadable"
    assert row.model_dump(mode="json")["retest_outcome"] == "unreadable"


def test_an_unmirrored_rendered_prior_stays_null() -> None:
    prior_id, outcome = definition_retest(
        content="I am a mesh.",
        rendered_run_id="priorrun0001",
        prior_exists=False,
        prior_content=None,
    )
    assert prior_id is None
    assert outcome == "no_prior"
    prior_id, outcome = definition_retest(
        content="I am a mesh.", rendered_run_id=None, prior_exists=True, prior_content="x",
    )
    assert prior_id is None and outcome == "no_prior"


def test_old_rows_and_other_concepts_omit_the_lineage_fields() -> None:
    old = {
        "concept_id": "self:definition",
        "content": "I am.",
        "produced_by": "curiosity_self_inquiry",
    }
    row = SelfConceptHistoryV1.model_validate(old)
    assert row.prior_entry_id is None and row.retest_outcome is None
    dumped = row.model_dump(mode="json")
    assert "prior_entry_id" not in dumped and "retest_outcome" not in dumped

    lived = build_lived_answer_history_write(
        __import__("orion.curiosity.self_inquiry", fromlist=["LivedAnswer"]).LivedAnswer(
            run_id="abc123def456",
            question_id="lived.care",
            family="lived",
            text="I care.",
            evidence=["x"],
        ),
        version=1,
    )
    assert lived is not None
    assert "prior_entry_id" not in lived.model_dump(mode="json")
    assert "retest_outcome" not in lived.model_dump(mode="json")
