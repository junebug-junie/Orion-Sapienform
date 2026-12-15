"""Code-review body-change Patch 4: the day letter cites body-touching review briefs.

Acceptance check 6: two body-touching briefs are included and a tooling-only code record is not.
Acceptance check 8: a code record is not labeled as a noticed body change.
"""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone

from orion.orion_day.budget import material_ref_records
from orion.orion_day.day_input import render_day_input
from orion.orion_day.gather import BODY_CHANGE_REVIEWS_SQL, _review_item, gather_orion_day
from orion.orion_day.tests import fixtures as fx
from orion.orion_day.window import orion_day_window
from orion.schemas.orion_day import BodyChangeReviewLetterV1, OrionDayMaterialV1

DAY = date(2026, 12, 8)
WHEN = datetime(2026, 12, 8, 18, 0, tzinfo=timezone.utc)
IMPACT = "rb:4812:aaaaaaaaaa"
CODE = "rb:4813:bbbbbbbbbb"
TOOL = "rb:4814:cccccccccc"


def _row(brief: str, pr: int, **kw) -> dict:
    base = {"brief_id": brief, "pr_number": pr, "written_at": WHEN, "impact": None,
            "flags": {}, "organ_ids": [], "atlas_gap": False}
    base.update(kw)
    return base


def _gather(conn, **kw):
    return asyncio.run(gather_orion_day(conn, DAY, now=WHEN, **kw))


def test_two_body_touching_briefs_are_cited_and_the_tooling_record_is_not():
    conn = fx.FakeConn(reviews=[
        _row(IMPACT, 4812, impact="the grasp changed", organ_ids=["organ:aaaaaaaaaa"]),
        _row(CODE, 4813, atlas_gap=True),
        _row(TOOL, 4814),
    ])
    material = _gather(conn)
    assert [r.brief_id for r in material.body_change_reviews] == [IMPACT, CODE]
    assert material.body_change_reviews[1].code_record is True
    assert material.body_change_reviews[0].code_record is False
    view = render_day_input(material)
    assert "## Reviews of changes to my body" in view.digest_md
    assert IMPACT in view.digest_md and CODE in view.digest_md and "no review fence" in view.digest_md
    assert TOOL not in view.digest_md
    section = view.digest_md.split("## Reviews of changes to my body", 1)[1].split("\n## ", 1)[0]
    assert "noticed" not in section
    assert IMPACT in view.included_refs and CODE in view.included_refs
    assert material_ref_records(material)[IMPACT]["pr_number"] == 4812
    window = orion_day_window(DAY)
    assert (BODY_CHANGE_REVIEWS_SQL, (window.window_start, window.window_end,
                                      datetime.fromisoformat("2026-12-06T00:00:00+00:00"), 200)) in conn.calls


def test_the_flag_off_does_not_read_reviews():
    conn = fx.FakeConn(reviews=[_row(IMPACT, 4812, impact="the grasp changed", organ_ids=["organ:aaaaaaaaaa"])])
    material = _gather(conn, body_change_reviews=False)
    assert material.body_change_reviews == [] and "reviews" not in material.sources
    assert all(sql != BODY_CHANGE_REVIEWS_SQL for sql, _args in conn.calls)
    assert "## Reviews of changes to my body" not in render_day_input(material).digest_md


def test_a_missing_review_table_names_the_gap_and_omits_the_section():
    conn = fx.FakeConn(fail={"reviews"}, reviews=[_row(IMPACT, 4812, impact="the grasp changed")])
    material = _gather(conn)
    assert material.body_change_reviews == [] and material.sources["reviews"].status == "error"
    assert "## Reviews of changes to my body" not in render_day_input(material).digest_md


def test_the_thirteenth_brief_marks_the_read_truncated():
    rows = [_row(f"rb:{4800 + i}:{i:010x}", 4800 + i, impact="touched", organ_ids=["organ:aaaaaaaaaa"],
                 written_at=WHEN - timedelta(minutes=i)) for i in range(13)]
    material = _gather(fx.FakeConn(reviews=rows))
    assert len(material.body_change_reviews) == 12
    assert material.sources["reviews"].truncated is True
    assert material.body_change_reviews[0].brief_id == "rb:4800:0000000000"
    assert "12 of 13 briefs across 13 pull requests" in render_day_input(material).digest_md
    counted = [_row(f"rb:{4800 + i}:{i:010x}", 4800 + i, impact="touched", organ_ids=["organ:aaaaaaaaaa"],
                    written_at=WHEN - timedelta(minutes=i), passing_n=98, passing_prs=41) for i in range(13)]
    counted_view = render_day_input(_gather(fx.FakeConn(reviews=counted)))
    assert "12 of 98 briefs across 41 pull requests" in counted_view.digest_md
    assert "count(*) FROM passing" in BODY_CHANGE_REVIEWS_SQL
    assert "count(DISTINCT pr_number) FROM passing" in BODY_CHANGE_REVIEWS_SQL
    assert "OVER ()" not in BODY_CHANGE_REVIEWS_SQL


def test_a_long_line_seats_fewer_than_twelve_and_names_that_count():
    """The 2,000-character cap can seat fewer than 12. The cut line uses the lines that fit."""
    impact = "touched " + ("word " * 40)
    rows = [_row(f"rb:{4800 + i}:{i:010x}", 4800 + i, impact=impact, organ_ids=["organ:aaaaaaaaaa"],
                 written_at=WHEN - timedelta(minutes=i)) for i in range(13)]
    section = render_day_input(_gather(fx.FakeConn(reviews=rows))).digest_md
    body = section.split("## Reviews of changes to my body", 1)[1]
    seated = [ln for ln in body.splitlines() if ln.startswith("- [rb:")]
    assert 0 < len(seated) < 12
    assert f"{len(seated)} of 13 briefs across 13 pull requests" in body


def test_twelve_slots_name_twelve_pull_requests_before_a_second_round():
    rows = [_row(f"rb:4900:{i:010x}", 4900, impact="touched", organ_ids=["organ:aaaaaaaaaa"],
                 written_at=WHEN - timedelta(minutes=i)) for i in range(12)]
    rows.append(_row("rb:4901:bbbbbbbbbb", 4901, impact="older touch", organ_ids=["organ:aaaaaaaaaa"],
                     written_at=WHEN - timedelta(hours=5)))
    material = _gather(fx.FakeConn(reviews=rows))
    ids = [r.brief_id for r in material.body_change_reviews]
    assert len(ids) == 12
    assert ids[0] == "rb:4900:0000000000"
    assert "rb:4901:bbbbbbbbbb" in ids


def test_a_higher_round_leads_and_the_line_says_where_the_organs_came_from():
    rows = [
        _row("rb:4900:aaaaaaaaaa", 4900, impact="later write", organ_ids=["organ:aaaaaaaaaa"],
             written_at=WHEN, round_index=1, organ_map="write"),
        _row("rb:4900:bbbbbbbbbb", 4900, impact="higher round", organ_ids=["organ:bbbbbbbbbb"],
             written_at=WHEN - timedelta(hours=1), round_index=2, organ_map="prompt"),
    ]
    material = _gather(fx.FakeConn(reviews=rows))
    lines = [ln for ln in render_day_input(material).digest_md.splitlines() if ln.startswith("- [rb:")]
    assert lines[0].startswith("- [rb:4900:bbbbbbbbbb]")
    assert "Organs (from the map I was shown): organ:bbbbbbbbbb" in lines[0]
    assert "Organs (from changed files): organ:aaaaaaaaaa" in lines[1]


def test_a_dropped_impact_is_named_on_the_code_record_line():
    conn = fx.FakeConn(reviews=[
        _row(CODE, 4813, organ_ids=["organ:aaaaaaaaaa"],
             refusal_reason="every impact sentence carries a label"),
    ])
    material = _gather(conn)
    review = material.body_change_reviews[0]
    assert review.impact_refused is True
    assert review.refusal_reason == "every impact sentence carries a label"
    section = render_day_input(material).digest_md
    assert "a refused claim (reason: every impact sentence carries a label)" in section
    assert "noticed" not in section.split("## Reviews of changes to my body", 1)[1]


def test_python_keeps_a_row_only_when_the_sql_filter_would():
    """The letter states the SQL count. Python must keep the same rows that filter keeps."""
    window = orion_day_window(DAY)
    floor = datetime.fromisoformat("2026-12-06T00:00:00+00:00")
    kept = _row(IMPACT, 4812, impact="the grasp changed", organ_ids=["organ:aaaaaaaaaa"])
    organs_only = _row("rb:4815:dddddddddd", 4815, organ_ids=["organ:aaaaaaaaaa"])
    gap_only = _row("rb:4816:eeeeeeeeee", 4816, atlas_gap=True)
    tooling = _row(TOOL, 4814)
    bad_id = _row("brief:1", 1, impact="the grasp changed", organ_ids=["organ:aaaaaaaaaa"])
    bad_pr = _row("rb:4817:ffffffffff", "nope", impact="the grasp changed", organ_ids=["organ:aaaaaaaaaa"])
    early = _row("rb:4818:1111111111", 4818, impact="old words", organ_ids=["organ:aaaaaaaaaa"],
                 written_at=datetime(2026, 12, 1, tzinfo=timezone.utc))
    blank_time = _row("rb:4819:2222222222", 4819, impact="the grasp changed", organ_ids=["organ:aaaaaaaaaa"],
                      written_at=None)
    start, end = window.window_start, window.window_end
    survivors = [row for row in (kept, organs_only, gap_only, tooling, bad_id, bad_pr, early, blank_time)
                 if _review_item(row, start, end, floor) is not None]
    assert [row["brief_id"] for row in survivors] == [IMPACT, "rb:4815:dddddddddd", "rb:4816:eeeeeeeeee"]


def test_a_brief_from_before_the_cutoff_is_not_a_letter_line():
    window = orion_day_window(DAY)
    early = _row(IMPACT, 4812, impact="old words", organ_ids=["organ:aaaaaaaaaa"],
                 written_at=datetime(2026, 12, 1, tzinfo=timezone.utc))
    assert _review_item(early, window.window_start, window.window_end,
                        datetime.fromisoformat("2026-12-06T00:00:00+00:00")) is None


def test_a_day_that_holds_only_a_review_is_not_empty():
    material = OrionDayMaterialV1(
        letter_date=DAY,
        window_start=datetime(2026, 12, 8, 7, tzinfo=timezone.utc),
        window_end=datetime(2026, 12, 9, 7, tzinfo=timezone.utc),
        gathered_at=WHEN,
        body_change_reviews=[BodyChangeReviewLetterV1(
            brief_id=CODE, pr_number=4813, written_at=WHEN, code_record=True, organ_ids=["organ:aaaaaaaaaa"])],
    )
    assert material.is_empty() is False


def test_the_review_sql_uses_the_prompt_map_then_the_write_map():
    sql = " ".join(BODY_CHANGE_REVIEWS_SQL.split())
    assert "body_map" in sql and "write_body_map" in sql and "atlas_gap" in sql
    assert "refusal_reason" in sql and "organ_map" in sql
    assert "refused" + "_impact" not in sql
    assert "payload_json" not in sql.split("SELECT", 1)[1].split("FROM", 1)[0] or "payload_json->>" in sql
    assert "SELECT *" not in sql
