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


def _quality(sample: str, *, spot_list: str | None = None, status: str = "pending") -> dict:
    from orion.personality.voice_habits import HABITS_BY_NAME, definition_sha

    return {
        "habits": {
            "contrast_not": {
                "sample": {"sample_sha256": sample},
                "labels": {
                    "spot_check_status": status,
                    "spot_list_sha256": spot_list,
                    "blind_attestation": {
                        "blind": True,
                        "transcript_sha256": "c" * 64,
                    },
                },
                "detector_fingerprint": HABITS_BY_NAME["contrast_not"].fingerprint,
                "definition_sha256": definition_sha(["contrast_not"]),
                "labeled_habits": ["contrast_not"],
                "tp": 40,
                "fp": 0,
                "fn": 0,
                "tn": 40,
                "precision": 1.0,
                "recall": 1.0,
            }
        }
    }


def test_resolve_overlay_freeze_rejects_wrong_sample() -> None:
    sample_a, sample_b, list_a = "a" * 64, "b" * 64, "1" * 64
    q = _quality(sample_a)
    assert (
        elr.resolve_overlay_freeze(
            quality=q,
            habit="contrast_not",
            answered_sample=sample_b,
            answered_list=list_a,
            open_sample=None,
            open_list=None,
        )
        is None
    )


def test_resolve_overlay_freeze_open_l2_blocks_l1() -> None:
    sample, list_l1, list_l2 = "a" * 64, "1" * 64, "2" * 64
    q = _quality(sample)
    assert (
        elr.resolve_overlay_freeze(
            quality=q,
            habit="contrast_not",
            answered_sample=sample,
            answered_list=list_l1,
            open_sample=sample,
            open_list=list_l2,
        )
        is None
    )


def test_resolve_overlay_freeze_fail_closed_without_sample_or_quality() -> None:
    list_sha = "1" * 64
    assert (
        elr.resolve_overlay_freeze(
            quality={},
            habit="contrast_not",
            answered_sample="a" * 64,
            answered_list=list_sha,
            open_sample=None,
            open_list=None,
        )
        is None
    )
    bare = {"habits": {"contrast_not": {"labels": {"spot_check_status": "pending"}}}}
    assert (
        elr.resolve_overlay_freeze(
            quality=bare,
            habit="contrast_not",
            answered_sample="a" * 64,
            answered_list=list_sha,
            open_sample=None,
            open_list=None,
        )
        is None
    )


def test_resolve_overlay_freeze_rejects_definition_rejected_commit() -> None:
    sample, list_sha = "a" * 64, "1" * 64
    q = _quality(sample, status="definition_rejected", spot_list=list_sha)
    assert (
        elr.resolve_overlay_freeze(
            quality=q,
            habit="contrast_not",
            answered_sample=sample,
            answered_list=list_sha,
            open_sample=None,
            open_list=None,
        )
        is None
    )


def test_merge_clears_habit_through_freeze_when_gates_pass() -> None:
    from orion.personality.voice_habits import cleared_habit_names

    sample, list_sha = "a" * 64, "1" * 64
    detail = elr.build_answer_detail(
        producer="voice_mirror",
        sample_sha256=sample,
        habit="contrast_not",
        list_sha256=list_sha,
        verdict="agreed",
        reviewed_indexes=list(range(1, 11)),
        disagreed=[],
        reason="",
        ask_id="ask-1",
        items_fetched_at=None,
    )
    q = _quality(sample)
    freeze = elr.resolve_overlay_freeze(
        quality=q,
        habit="contrast_not",
        answered_sample=sample,
        answered_list=list_sha,
        open_sample=None,
        open_list=None,
    )
    assert freeze == list_sha
    merged = elr.merge_quality_with_ask(q, detail, current_list_sha256=freeze)
    assert merged["habits"]["contrast_not"]["labels"]["spot_check_status"] == "agreed"
    assert "contrast_not" in cleared_habit_names(merged)


def test_overlay_path_with_answered_ask_and_expired_open_ignored(monkeypatch) -> None:
    """Live shape: answered ask + no open freeze → cleared via real overlay helpers."""
    import asyncio

    from scripts.curiosity_investigation import CuriosityInvestigation

    sample, list_sha = "a" * 64, "1" * 64
    q = _quality(sample)
    detail = elr.build_answer_detail(
        producer="voice_mirror",
        sample_sha256=sample,
        habit="contrast_not",
        list_sha256=list_sha,
        verdict="agreed",
        reviewed_indexes=list(range(1, 11)),
        disagreed=[],
        reason="",
        ask_id="ask-1",
        items_fetched_at=None,
    )

    class _Conn:
        async def fetch(self, sql, *args):
            if "status = 'open'" in sql or "a.status = 'open'" in sql:
                return []  # expired / none open
            return [
                {
                    "answer_detail": detail,
                    "list_sha256": list_sha,
                    "sample_sha256": sample,
                    "habit": "contrast_not",
                }
            ]

    class _Pool:
        def acquire(self):
            class _Ctx:
                async def __aenter__(self_inner):
                    return _Conn()

                async def __aexit__(self_inner, *a):
                    return False

            return _Ctx()

    loop = CuriosityInvestigation.__new__(CuriosityInvestigation)
    loop._pool_provider = lambda: _Pool()
    monkeypatch.setattr(
        "orion.personality.voice_habits.load_quality",
        lambda: q,
    )
    shown = asyncio.run(loop._cleared_habits_with_ask_overlay())
    assert "contrast_not" in shown


def test_newest_definition_rejected_blocks_older_agreed_clear(monkeypatch) -> None:
    """Orion round 3 Q1: rejection must not stay invisible behind agreed filter."""
    import asyncio

    from scripts.curiosity_investigation import CuriosityInvestigation

    sample, list_sha = "a" * 64, "1" * 64
    q = _quality(sample)
    rejected = elr.build_answer_detail(
        producer="voice_mirror",
        sample_sha256=sample,
        habit="contrast_not",
        list_sha256=list_sha,
        verdict="definition_rejected",
        reviewed_indexes=list(range(1, 11)),
        disagreed=[],
        reason="wrong habit",
        ask_id="ask-reject",
        items_fetched_at=None,
    )

    class _Conn:
        async def fetch(self, sql, *args):
            if "status = 'open'" in sql or "a.status = 'open'" in sql:
                return []
            # Newest answered row is the rejection (DISTINCT ON habit).
            return [
                {
                    "ask_id": "ask-reject",
                    "answer": "definition_rejected",
                    "answer_detail": rejected,
                    "list_sha256": list_sha,
                    "sample_sha256": sample,
                    "habit": "contrast_not",
                }
            ]

    class _Pool:
        def acquire(self):
            class _Ctx:
                async def __aenter__(self_inner):
                    return _Conn()

                async def __aexit__(self_inner, *a):
                    return False

            return _Ctx()

    loop = CuriosityInvestigation.__new__(CuriosityInvestigation)
    loop._pool_provider = lambda: _Pool()
    monkeypatch.setattr("orion.personality.voice_habits.load_quality", lambda: q)
    shown = asyncio.run(loop._cleared_habits_with_ask_overlay())
    assert "contrast_not" not in shown


def test_overlay_path_missing_quality_fails_closed(monkeypatch) -> None:
    import asyncio

    from scripts.curiosity_investigation import CuriosityInvestigation

    sample, list_sha = "a" * 64, "1" * 64
    detail = elr.build_answer_detail(
        producer="voice_mirror",
        sample_sha256=sample,
        habit="contrast_not",
        list_sha256=list_sha,
        verdict="agreed",
        reviewed_indexes=list(range(1, 11)),
        disagreed=[],
        reason="",
        ask_id="ask-1",
        items_fetched_at=None,
    )

    class _Conn:
        async def fetch(self, sql, *args):
            if "status = 'open'" in sql or "a.status = 'open'" in sql:
                return []
            return [
                {
                    "answer_detail": detail,
                    "list_sha256": list_sha,
                    "sample_sha256": sample,
                    "habit": "contrast_not",
                }
            ]

    class _Pool:
        def acquire(self):
            class _Ctx:
                async def __aenter__(self_inner):
                    return _Conn()

                async def __aexit__(self_inner, *a):
                    return False

            return _Ctx()

    loop = CuriosityInvestigation.__new__(CuriosityInvestigation)
    loop._pool_provider = lambda: _Pool()
    monkeypatch.setattr("orion.personality.voice_habits.load_quality", lambda: {})
    shown = asyncio.run(loop._cleared_habits_with_ask_overlay())
    assert shown == ()
