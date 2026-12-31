"""Code-review body-change Patch 3 (issue #4463): a written review brief becomes one body_change_review experience.

Design: docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md section 3, acceptance checks 5
and 8. A brief with no impact words is a code record and never reads as a noticed body change.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import get_args

from orion.integration.organs import load_organs
from orion.schemas.temporal_self import TemporalSourceKind
from orion.temporal_self import sources as S
from orion.temporal_self.arcs import event_available_at

T = datetime(2026, 12, 9, 4, 14, 55, tzinfo=timezone.utc)
REPO = Path(__file__).resolve().parents[3]


def _row(**kw):
    row = {"turn_id": "2cd540335cc5", "brief_id": "rb:4781:1919c71bcf", "pr_number": 4781,
           "thread_id": "e65b214e0661", "round_index": 3, "status": "written", "correlation_id": "corr-1",
           "occurred_at": T, "written_at": T + timedelta(minutes=4),
           "impact": "[pr_diff] design only, nothing runs yet.",
           "flags": {"unverifiable": True, "empty_shell_risk": True, "docs_only": True, "not_a_flag_we_read": True},
           "organ_ids": ["organ:aaaaaaaaaa"], "live_checks_n": 5}
    row.update(kw)
    return row


def test_a_brief_with_impact_is_labelled_with_its_words_and_cites_the_brief():
    e = S.body_change_review(_row())
    assert e.source_kind == "body_change_review" and e.source_table == "body_change_review_event"
    assert e.event_id == "body_change_review:rb:4781:1919c71bcf" and e.source_ref == "rb:4781:1919c71bcf"
    assert e.label == "Reviewed body change on PR #4781: [pr_diff] design only, nothing runs yet."
    assert e.verdict == "impact"
    assert e.related_refs == ["pr:4781", "session_thread:e65b214e0661", "rb:4781:1919c71bcf"]
    assert e.subject_ref == "pr:4781" and e.correlation_id == "corr-1"
    assert e.payload["flags"]["unverifiable"] is True and e.payload["flags"]["empty_shell_risk"] is True
    assert "not_a_flag_we_read" not in e.payload["flags"]
    assert e.payload["organ_ids"] == ["organ:aaaaaaaaaa"] and e.payload["has_impact"] is True
    # Available when the brief landed, not when the round-up answered.
    assert e.occurred_at == T and event_available_at(e) == T + timedelta(minutes=4)


def test_a_brief_with_no_impact_is_a_code_record_never_a_noticed_change():
    """Acceptance check 8: impact null + empty body map is not a noticed change.

    Issue #4884: the blank-impact label says which of the three it was.
    """
    for empty in (None, "", "   \n "):
        e = S.body_change_review(_row(impact=empty, organ_ids=[], flags={}))
        assert e.label == "Reviewed body change on PR #4781: no review fence"
        assert e.verdict == "code_record" and e.payload["has_impact"] is False
        assert e.payload["had_fence"] is False
        assert "notic" not in e.label.lower()
    refused = S.body_change_review(_row(
        impact=None, refusal_reason="every impact sentence carries a label", had_fence=True))
    assert refused.label == ("Reviewed body change on PR #4781: a refused claim "
                             "(reason: every impact sentence carries a label)")
    blank = S.body_change_review(_row(impact=None, had_fence=True))
    assert blank.label == "Reviewed body change on PR #4781: no impact line written"
    assert "notic" not in refused.label.lower() and "notic" not in blank.label.lower()


def test_a_late_mirror_write_is_available_when_the_row_turned_written():
    """Review finding: a retry passes the ledger's first written_at back, so the mirror can land later."""
    from orion.temporal_self.arcs import AVAILABLE_AT_KINDS

    late = T + timedelta(hours=2)
    e = S.body_change_review(_row(available_at=late))
    assert "body_change_review" in AVAILABLE_AT_KINDS
    assert e.ended_at == T + timedelta(minutes=4) and event_available_at(e) == late
    # Never before the ledger write.
    e = S.body_change_review(_row(available_at=T))
    assert event_available_at(e) == T + timedelta(minutes=4)


def test_long_impact_is_cut_at_120_chars():
    words = "x" * 400
    e = S.body_change_review(_row(impact=words))
    tail = e.label.removeprefix("Reviewed body change on PR #4781: ")
    assert len(tail) == S.BODY_CHANGE_REVIEW_IMPACT_CHARS and tail.endswith("…")


def test_pending_failed_and_idless_rows_are_not_experience():
    assert S.body_change_review(_row(status="pending")) is None
    assert S.body_change_review(_row(status="failed")) is None
    assert S.body_change_review(_row(brief_id=None)) is None
    assert S.body_change_review(_row(brief_id="4781")) is None
    assert S.body_change_review(_row(written_at=None)) is None
    assert S.body_change_review(_row(pr_number=None)) is None


def test_no_thread_id_drops_only_that_ref_and_occurred_falls_back_to_written():
    e = S.body_change_review(_row(thread_id=None, occurred_at=None))
    assert e.related_refs == ["pr:4781", "rb:4781:1919c71bcf"]
    assert e.occurred_at == T + timedelta(minutes=4)


def test_flags_and_organs_as_json_text_parse():
    e = S.body_change_review(_row(flags='{"unverifiable": true}', organ_ids='["organ:bbbbbbbbbb"]'))
    assert e.payload["flags"]["unverifiable"] is True and e.payload["organ_ids"] == ["organ:bbbbbbbbbb"]


def test_the_kind_is_registered_experience_only_and_owned_by_memory():
    assert "body_change_review" in get_args(TemporalSourceKind)
    assert S.ADAPTERS["body_change_review"] is S.body_change_review
    assert "body_change_review" not in S.EXPERIENCE_ONLY_KINDS
    assert "body_change_review_event" not in S.EXPERIENCE_ONLY_TABLES
    assert load_organs(REPO / "config" / "integration" / "organs.yaml").organ_of["body_change_review"] == "memory"
