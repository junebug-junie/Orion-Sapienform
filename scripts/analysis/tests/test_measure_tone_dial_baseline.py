"""Aggregation / separation logic of the tone dial baseline, on in-memory rows (no DB)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from measure_tone_dial_baseline import (  # noqa: E402
    MIN_SEPARATION_N,
    build_report,
    cliffs_delta,
    contrast_not_by_week,
    dial_stats,
    percentile,
    render_summary,
)

LISTY = "Sure! Here's an overview.\n\n## Plan\n\n- **one**\n- **two**\n- **three**"
PLAIN = "The cache was cold. It warmed up."


def test_percentile_interpolates():
    assert percentile([], 0.5) is None
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([5], 0.9) == 5


def test_cliffs_delta_extremes():
    assert cliffs_delta([3, 4], [1, 2]) == 1.0
    assert cliffs_delta([1, 2], [3, 4]) == -1.0
    assert cliffs_delta([1, 2], [1, 2]) == 0.0
    assert cliffs_delta([], [1]) is None


def test_dial_stats_flags_degenerate():
    assert dial_stats([0, 0, 0])["degenerate"] == "always_zero"
    assert dial_stats([2, 2])["degenerate"] == "constant"
    assert dial_stats([0] * 19 + [1])["degenerate"] == "near_always_zero"
    assert dial_stats([0, 1, 2])["degenerate"] is None
    assert dial_stats([])["degenerate"] == "no_data"


def test_outreach_is_kept_separate_and_empty_responses_skipped():
    history = [
        {"correlation_id": "c1", "prompt": "hi", "response": PLAIN},
        {"correlation_id": "c2", "prompt": "", "response": LISTY},
        {"correlation_id": "c3", "prompt": None, "response": LISTY},
        {"correlation_id": "c4", "prompt": "hi", "response": "```\ncode\n```"},
    ]
    r = build_report(history, [], window_days=7)
    assert r["counts"]["chat_replies"] == 1
    assert r["counts"]["outreach"] == 2
    assert r["counts"]["skipped_unmeasurable"] == 1
    assert r["groups"]["outreach"]["heading_count"]["median"] == 1
    assert r["groups"]["chat_replies"]["heading_count"]["median"] == 0


def _history(n_listy: int, n_plain: int):
    rows = [{"correlation_id": f"l{i}", "prompt": "q", "response": LISTY} for i in range(n_listy)]
    rows += [{"correlation_id": f"p{i}", "prompt": "q", "response": PLAIN} for i in range(n_plain)]
    return rows


def test_small_n_reports_insufficient_not_a_number():
    feedback = [
        {"target_correlation_id": "p0", "feedback_value": "up", "categories": ["good_tone"]},
        {"target_correlation_id": "l0", "feedback_value": "down", "categories": ["bad_tone"]},
        {"target_correlation_id": "missing", "feedback_value": "down", "categories": ["bad_tone"]},
    ]
    r = build_report(_history(1, 1), feedback, window_days=7)
    sep = r["separation"]["good_tone_vs_bad_tone"]
    assert sep["n_good"] == 1 and sep["n_bad"] == 1 and not sep["sufficient_n"]
    assert sep["dials"]["heading_count"]["cliffs_delta"] == "insufficient n"
    assert sep["dials"]["heading_count"]["good_median"] == 0
    assert sep["dials"]["heading_count"]["bad_median"] == 1
    assert r["counts"]["feedback_joined_in_window"] == 2
    assert "insufficient n" in render_summary(r)


def test_sufficient_n_separates_and_incorrect_tone_counts_as_bad():
    n = MIN_SEPARATION_N
    feedback = [{"target_correlation_id": f"p{i}", "feedback_value": "up", "categories": ["good_tone"]} for i in range(n)]
    feedback += [
        {"target_correlation_id": f"l{i}", "feedback_value": "down",
         "categories": ["incorrect_tone" if i % 2 else "bad_tone"]}
        for i in range(n)
    ]
    r = build_report(_history(n, n), feedback, window_days=7)
    sep = r["separation"]["good_tone_vs_bad_tone"]
    assert sep["sufficient_n"] and sep["n_bad"] == n
    # Good (plain) replies have fewer headings than bad (listy) ones -> delta -1.
    assert sep["dials"]["heading_count"]["cliffs_delta"] == -1.0
    assert r["separation"]["thumbs_up_vs_down"]["dials"]["bold_span_count"]["cliffs_delta"] == -1.0


def test_turn_rated_both_ways_is_contested_and_left_out():
    feedback = [
        {"target_correlation_id": "p0", "feedback_value": "up", "categories": ["good_tone"]},
        {"target_correlation_id": "p0", "feedback_value": "down", "categories": ["bad_tone"]},
    ]
    r = build_report(_history(1, 1), feedback, window_days=7)
    assert r["counts"]["feedback_joined_in_window"] == 1
    sep = r["separation"]["good_tone_vs_bad_tone"]
    assert sep["n_good"] == 0 and sep["n_bad"] == 0
    thumbs = r["separation"]["thumbs_up_vs_down"]
    assert thumbs["n_good"] == 0 and thumbs["n_bad"] == 0


def test_contrast_not_by_week_groups_by_iso_week_and_filters_short_replies():
    from datetime import datetime, timezone

    tic = "That reading is physiology, not hierarchy, and the queue is fine today."
    calm = "That reading is physiology. The queue is fine today and nothing is wrong."
    dash = "That reading is physiology — the queue is fine today and nothing is wrong."
    mon = datetime(2026, 11, 9, 1, tzinfo=timezone.utc)
    sun = datetime(2026, 11, 15, 23, tzinfo=timezone.utc)
    history = [
        {"prompt": "q", "response": tic, "created_at": mon, "served_model": "flash-next"},
        {"prompt": "q", "response": calm, "created_at": sun, "served_model": "qwen35b"},
        {"prompt": "", "response": dash, "created_at": sun},
        {"prompt": "q", "response": "ok, not now", "created_at": mon},  # <= 40 chars: skipped
        {"prompt": "q", "response": tic, "created_at": "2026-11-16T00:00:00+00:00"},
        {"prompt": "q", "response": tic, "created_at": None},  # no timestamp: skipped
    ]
    weekly = contrast_not_by_week(history)
    chat = weekly["chat_replies"]
    assert [r["week"] for r in chat] == ["2026-11-09", "2026-11-16"]
    assert chat[0]["iso_week"] == "2026-W46"
    assert chat[0]["n"] == 2 and chat[0]["share_with_contrast_not"] == 0.5
    assert chat[1]["n"] == 1 and chat[1]["share_with_contrast_not"] == 1.0
    assert weekly["outreach"][0]["share_with_dash"] == 1.0
    assert weekly["outreach"][0]["share_with_contrast_not"] == 0.0
    allw = weekly["all"][0]
    assert allw["n"] == 3
    assert allw["contrast_not_per_100_words"] > 0
    assert weekly["model:flash-next"][0]["share_with_contrast_not"] == 1.0
    assert weekly["model:qwen35b"][0]["share_with_contrast_not"] == 0.0
    assert weekly["model:(no finalize sighting)"][0]["n"] == 1  # the outreach row
    assert not any(r["partial"] for r in chat)  # no window given -> nothing marked


def test_contrast_not_by_week_marks_edge_weeks_partial():
    from datetime import date, datetime, timezone

    tic = "That reading is physiology, not hierarchy, and the queue is fine today."
    rows = [
        {"prompt": "q", "response": tic, "created_at": datetime(2026, 11, d, tzinfo=timezone.utc)}
        for d in (4, 10, 17)
    ]
    weekly = contrast_not_by_week(rows, window_start=date(2026, 11, 4), today=date(2026, 11, 18))
    assert [(r["week"], r["partial"]) for r in weekly["chat_replies"]] == [
        ("2026-11-02", True), ("2026-11-09", False), ("2026-11-16", True),
    ]
    # Sunday run: that week is complete.
    sunday = contrast_not_by_week(rows, today=date(2026, 11, 22))
    assert sunday["chat_replies"][-1]["partial"] is False


def test_build_report_carries_weekly_trend_into_summary():
    from datetime import datetime, timezone

    history = [{
        "correlation_id": "c1", "prompt": "q",
        "response": "That reading is physiology, not hierarchy, and the queue is fine.",
        "created_at": datetime(2026, 11, 9, tzinfo=timezone.utc),
    }]
    r = build_report(history, [], window_days=7)
    assert r["contrast_not_by_week"]["chat_replies"][0]["share_with_contrast_not"] == 1.0
    assert "contrast_not_by_week:chat_replies" in render_summary(r)
    assert "contrast=100.0%" in render_summary(r)


def test_voice_habits_by_week_filters_dedupes_and_splits_by_model():
    from measure_tone_dial_baseline import voice_habits_by_week

    long_contrast = "That is a choice, not a rule. " * 10  # > 200 chars
    long_plain = "The cache was cold after the restart today. " * 6
    rows = [
        # same turn twice (two log rows, newest first as SQL_HISTORY orders): the newest counts
        {"correlation_id": "a", "source": "hub_orion", "response": long_contrast,
         "created_at": "2026-11-03T10:00:01", "served_model": "flash"},
        {"correlation_id": "a", "source": "hub_orion", "response": long_plain,
         "created_at": "2026-11-03T10:00:00", "served_model": "flash"},
        {"correlation_id": "b", "source": "hub_orion", "response": long_plain,
         "created_at": "2026-11-04T10:00:00", "served_model": "qwen"},
        # not Orion's Hub reply, and too short: left out
        {"correlation_id": "c", "source": "retro_guest", "response": long_contrast,
         "created_at": "2026-11-04T10:00:00", "served_model": "flash"},
        {"correlation_id": "d", "source": "hub_orion", "response": "Short, not long.",
         "created_at": "2026-11-04T10:00:00", "served_model": "flash"},
        {"correlation_id": "e", "source": "hub_orion", "response": long_plain,
         "created_at": "2026-11-05T10:00:00", "served_model": None},
    ]
    rows.append({"correlation_id": "f", "source": "hub_orion", "response": long_contrast,
                 "created_at": "2026-11-05T10:00:00", "served_model": "<synthetic>"})
    weekly = voice_habits_by_week(rows)
    # all = real models only: a (flash) and b (qwen); e (no model) and f (synthetic) are reported apart
    assert [r["n"] for r in weekly["all"]] == [2]
    assert weekly["all"][0]["counts"] == {"contrast_not": 1}
    assert weekly["model:flash"][0]["n"] == 1 and weekly["model:flash"][0]["counts"] == {"contrast_not": 1}
    assert weekly["model:qwen"][0]["n"] == 1
    assert weekly["model:(no finalize sighting)"][0]["n"] == 1
    assert weekly["model:<synthetic>"][0]["n"] == 1
    assert list(weekly)[0] == "all"


def test_build_report_voice_habits_flag_adds_section():
    rows = [{"correlation_id": "a", "source": "hub_orion", "prompt": "hi", "served_model": "flash",
             "response": "That is a choice, not a rule. " * 10, "created_at": "2026-11-03T10:00:00"}]
    plain = build_report(rows, [], window_days=7)
    assert "voice_habits_by_week" not in plain
    with_voice = build_report(rows, [], window_days=7, voice_habits=True)
    assert with_voice["voice_habits_by_week"]["all"][0]["n"] == 1
    assert "voice_habits_by_week:all" in render_summary(with_voice)


def test_sql_history_checks_stage_before_reading_raw():
    """raw holds whole motor prompts; reading it for every stage row timed the query out."""
    from measure_tone_dial_baseline import SQL_HISTORY

    assert "CASE WHEN s.stage = 'finalize' THEN s.raw->>'fcc_served_model' IS NOT NULL ELSE false END" in SQL_HISTORY
    assert "h.source" in SQL_HISTORY
    assert "ORDER BY h.created_at DESC" in SQL_HISTORY


def test_feedback_join_uses_the_newest_copy_whatever_the_input_order():
    """Orion, #4319 round 2, Q8: the fold sorts by created_at itself, so a repeated
    correlation_id joins its newest copy even when rows arrive oldest first."""
    from datetime import datetime, timedelta, timezone

    from orion.personality.tone_dials import measure_tone_dials

    now = datetime.now(timezone.utc)
    old_text = "Short old reply here."
    new_text = "A newer and much longer reply, with several more words in it than the old one had."
    rows = [
        {"correlation_id": "dup", "prompt": "q", "response": old_text, "created_at": now - timedelta(days=2)},
        {"correlation_id": "dup", "prompt": "q", "response": new_text,
         "created_at": (now - timedelta(days=1)).replace(tzinfo=None)},  # naive, as chat_history_log
    ]
    feedback = [{"target_correlation_id": "dup", "feedback_value": "up", "categories": ["good_tone"]}]
    expected = measure_tone_dials(new_text).as_dict()
    for history in (rows, list(reversed(rows))):
        sep = build_report(history, feedback, window_days=7)["separation"]["good_tone_vs_bad_tone"]["dials"]
        assert {k: v["good_median"] for k, v in sep.items()} == expected


class _DeniedError(Exception):
    pgcode = "42501"


class _FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params):
        raise self.conn.error


class _FakeConn:
    def __init__(self, error):
        self.error = error
        self.rolled_back = False

    def cursor(self):
        return _FakeCursor(self)

    def rollback(self):
        self.rolled_back = True


def test_unreadable_feedback_table_degrades_and_says_so():
    # Orion, PR #4346 Q6: orion_readonly cannot SELECT chat_response_feedback; the run must
    # finish and name the gap instead of dying or reporting "no one rated".
    from measure_tone_dial_baseline import _fetch_optional

    conn = _FakeConn(_DeniedError("permission denied for table chat_response_feedback"))
    rows, readable = _fetch_optional(conn, "SELECT 1")
    assert rows == [] and readable is False and conn.rolled_back

    report = build_report([], [], window_days=7, feedback_readable=False)
    assert report["counts"]["feedback_readable"] is False
    assert "UNREADABLE as orion_readonly" in render_summary(report)


def test_other_db_errors_still_raise():
    import pytest
    from measure_tone_dial_baseline import _fetch_optional

    class Other(Exception):
        pgcode = "57014"

    with pytest.raises(Other):
        _fetch_optional(_FakeConn(Other("timeout")), "SELECT 1")
