"""Orion writes "[pr_diff path ...]" in the review fence. The brief keeps the paths in its claims and a bare label in
``impact``, the field the daily letter reads (878 of 878 stored briefs, 2026-12-25). Here, not beside the letter's tests:
only this package may read the ledger (tests/test_organ_names_partition.py)."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from orion.body_atlas.review_briefs import validate_and_build_brief
from orion.orion_day.whole_self import reviews_section
from orion.schemas.orion_day import BodyChangeReviewLetterV1, OrionDayMaterialV1


def test_the_paths_in_a_review_label_do_not_reach_the_letter():
    path = "orion/orion_day/whole_self.py"
    brief = validate_and_build_brief(
        pr_number=5938, thread_id="t", turn_id="turn-1", round_index=1, files=[path], body_map=[], mapped_head_sha="a" * 40,
        denylist=set(),
        fence={"impact": f"[pr_diff {path}] My letter tells my reviews. [review_answer] The strip was my doubt."})
    assert brief.impact and path not in brief.impact and brief.claims[0].refs == [path]
    start = datetime(2026, 12, 8, 7, tzinfo=timezone.utc)
    material = OrionDayMaterialV1(
        letter_date=date(2026, 12, 8), window_start=start, window_end=start + timedelta(days=1), gathered_at=start,
        body_change_reviews=[BodyChangeReviewLetterV1(brief_id=brief.brief_id, pr_number=5938, written_at=start,
                                                      impact=brief.impact)])
    text = reviews_section(None, material)
    assert "]: My letter tells my reviews. The strip was my doubt." in text and "[pr_diff" not in text and path not in text
