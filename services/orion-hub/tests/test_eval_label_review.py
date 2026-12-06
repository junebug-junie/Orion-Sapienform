"""Pure helpers for eval_label_review (no Postgres)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (str(REPO_ROOT), str(HUB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts import eval_label_review as elr  # noqa: E402


def test_validate_review_requires_all_indexes() -> None:
    assert elr.validate_review_body(
        verdict="reviewed",
        reviewed_indexes=[1, 2, 3],
        disagreed_indexes=[],
        reason="",
        item_indexes=[1, 2, 3, 4],
    ) == "reviewed_indexes_incomplete"


def test_validate_agree_all() -> None:
    assert elr.validate_review_body(
        verdict="reviewed",
        reviewed_indexes=[1, 2, 3],
        disagreed_indexes=[],
        reason="",
        item_indexes=[1, 2, 3],
    ) is None


def test_validate_definition_rejected_needs_reason() -> None:
    assert elr.validate_review_body(
        verdict="definition_rejected",
        reviewed_indexes=[],
        disagreed_indexes=[],
        reason="",
        item_indexes=[1],
    ) == "reason_required"
    assert elr.validate_review_body(
        verdict="definition_rejected",
        reviewed_indexes=[],
        disagreed_indexes=[],
        reason="x" * 65,
        item_indexes=[1],
    ) == "reason_too_long"


def test_answer_detail_has_no_reply_text() -> None:
    detail = elr.build_answer_detail(
        producer="voice_mirror",
        sample_sha256="a" * 64,
        habit="contrast_not",
        list_sha256="b" * 64,
        verdict="agreed",
        reviewed_indexes=[1, 2],
        disagreed=[],
        reason="",
        ask_id="ask-1",
        items_fetched_at=None,
    )
    elr.assert_no_reply_text(detail)
    with pytest.raises(ValueError, match="reply_text"):
        elr.assert_no_reply_text({**detail, "reply_text": "nope"})


def test_habit_definition_is_plain_words() -> None:
    text = elr.habit_definition("contrast_not")
    assert "X, not Y" in text or "not Y" in text
