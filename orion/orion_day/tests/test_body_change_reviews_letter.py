"""Code-review body-change Patch 4: the day letter cites body-touching review briefs.

Acceptance check 6: two body-touching briefs are included and a tooling-only code record is not.
Acceptance check 8: a code record is not labeled as a noticed body change.
"""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone

from orion.orion_day.brief import brief_from_material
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


def test_two_body_touching_briefs_are_read_and_only_the_one_with_words_is_shown():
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
    # A brief with no words of Orion's is not a review: it is kept in the record and not shown to the writer.
    assert IMPACT in view.included_refs and "the grasp changed" in view.digest_md
    assert CODE not in view.digest_md and TOOL not in view.digest_md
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


def test_a_full_day_gives_every_pull_request_its_latest_round():
    rows = [_row(f"rb:4900:{i:010x}", 4900, impact="touched", organ_ids=["organ:aaaaaaaaaa"],
                 written_at=WHEN - timedelta(minutes=i)) for i in range(60)]
    rows.append(_row("rb:4901:bbbbbbbbbb", 4901, impact="older touch", organ_ids=["organ:aaaaaaaaaa"],
                     written_at=WHEN - timedelta(hours=5)))
    material = _gather(fx.FakeConn(reviews=rows))
    assert len(material.body_change_reviews) == 60 and material.sources["reviews"].truncated is True
    text = render_day_input(material).digest_md
    assert "- [pr:4901] (its title is not in this record). My review [rb:4901:bbbbbbbbbb]: older touch" in text
    assert text.count("- [pr:4900]") == 1


def test_the_higher_round_speaks_and_a_refused_claim_never_does():
    rows = [_row("rb:4900:aaaaaaaaaa", 4900, impact="later write", organ_ids=["organ:aaaaaaaaaa"], written_at=WHEN, round_index=1),
            _row("rb:4900:bbbbbbbbbb", 4900, impact="higher round", organ_ids=["organ:bbbbbbbbbb"],
                 written_at=WHEN - timedelta(hours=1), round_index=2),
            _row(CODE, 4813, organ_ids=["organ:aaaaaaaaaa"], refusal_reason="every impact sentence carries a label")]
    text = render_day_input(_gather(fx.FakeConn(reviews=rows))).digest_md
    assert "higher round" in text and "later write" not in text
    assert "4813" not in text and "carries a label" not in text
    assert "(My review words for 1 pull request are not here: a check refused them.)" in text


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


def test_a_busy_day_shortens_every_review_and_drops_none():
    """2026-12-24: 132 rounds on 49 pull requests, and the letter's writer was shown 9 of them and no total."""
    from orion.orion_day import whole_self as ws
    from orion.schemas.orion_day import BuiltDayV1, BuiltPrV1

    rows = [_row(f"rb:{5000 + i}:bbbbbbbbbb", 5000 + i, impact=f"[pr_diff] review {i} " + "word " * 120,
                 organ_ids=["organ:aaaaaaaaaa"], written_at=WHEN - timedelta(minutes=i)) for i in range(47)]
    material = _gather(fx.FakeConn(reviews=rows)).model_copy(update={
        "body_change_review_passing": 132, "body_change_review_prs": 49,
        "built": BuiltDayV1(prs=[BuiltPrV1(number=5000 + i, title=f"feat: change {i} " + "t" * 60, state="merged",
                                           opened_by="a Claude session", changed="c" * 400) for i in range(61)])})
    text = ws.reviews_section(material.built, material)
    assert text.count("My review [rb:") == 47 and "left out to fit" not in text and "[pr_diff]" not in text
    assert "I did 132 rounds of review on 49 pull requests this day." in text
    assert len(text) < ws.REVIEWS_MAX_CHARS + 800
    built = ws.built_section(material.built, material)
    assert "61 pull requests this day, 61 merged. 47 of them are above, with my review." in built
    assert built.count("- [pr:") == 14 and "[pr:5000]" not in built and "left out" not in built


def test_the_letter_is_asked_to_tell_the_reviews_only_when_there_are_some():
    from orion.orion_day.letter_turn import CITE_REVIEWS, REVIEWS_REMINDER, build_letter_prompt

    def prompt(material):
        return build_letter_prompt(brief_from_material(material))

    one = [_row("rb:4901:bbbbbbbbbb", 4901, impact="touched", organ_ids=["organ:aaaaaaaaaa"])]
    asked, not_asked = prompt(_gather(fx.FakeConn(reviews=one))), prompt(_gather(fx.FakeConn(reviews=[])))
    assert CITE_REVIEWS in asked and asked.endswith(REVIEWS_REMINDER)
    assert CITE_REVIEWS not in not_asked and REVIEWS_REMINDER not in not_asked
