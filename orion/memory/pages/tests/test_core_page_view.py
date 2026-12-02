"""Core-page view (issue #3588): sentence diffs, cites and flags per version. Made-up pages only."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from orion.memory.pages.page_view import (
    OP_ADDED, OP_RECITED, OP_REMOVED, OP_SAME, fixed_anchor_version, guard_summary, page_view, sentence_diff,
)

T0 = datetime(2026, 11, 15, 8, tzinfo=timezone.utc)
V1 = ("Juniper uses she/her [person_fact:f1]. Biscuit is her dog [episode_memory:m1]. "
      'She says "the garden is where I think best" [episode_memory:m4].')
V2 = ("Juniper uses she/her [person_fact:f1]. Biscuit is her dog [episode_memory:m7]. "
      "She rides to the lake on Sundays [episode_memory:m5].")


def test_sentence_diff_marks_same_recited_removed_and_added_in_reading_order():
    ops = sentence_diff(V1, V2)
    assert [o["op"] for o in ops] == [OP_SAME, OP_RECITED, OP_REMOVED, OP_ADDED]
    assert ops[1]["refs"] == ["episode_memory:m7"] and ops[1]["refs_before"] == ["episode_memory:m1"]
    assert "index" not in ops[2] and ops[3]["index"] == 2
    assert [o["op"] for o in sentence_diff(None, V1)] == [OP_ADDED] * 3


def test_the_view_and_the_guard_pick_the_same_anchor():
    # Orion's review of #4108 (Q4): one rule, one implementation; this pins the two callers together.
    from datetime import datetime, timezone

    from orion.memory.pages.guard import PageVersion, fixed_anchor

    t = datetime(2026, 11, 15, tzinfo=timezone.utc)
    for versions, reviews in (([1, 2, 3], [2, 1]), ([1, 2, 3], [9, 2]), ([4, 5], []), ([2, 3], [3]), ([], [])):
        history = [PageVersion(version=v, content="x", created_at=t) for v in versions]
        guard_v, guard_kind = fixed_anchor(history, reviews[0] if reviews else None)
        assert fixed_anchor_version(versions, reviews) == (guard_v.version if guard_v else None, guard_kind)


def test_fixed_anchor_matches_the_guard_newest_review_only_else_first():
    assert fixed_anchor_version([1, 2, 3], [2, 1]) == (2, "reviewed")
    # The guard reads only the newest review: a review of a missing version falls back to the first.
    assert fixed_anchor_version([1, 2, 3], [9, 2, 1]) == (1, "first_version")
    assert fixed_anchor_version([4, 5], []) == (4, "first_version")
    assert fixed_anchor_version([1, 2, 3], []) == (1, "first_version")
    assert fixed_anchor_version([], []) == (None, None)


def _rows():
    return [{"version": n, "content": c, "created_at": T0 + timedelta(days=n), "produced_by": "core_page_fold"}
            for n, c in ((2, V2), (1, V1), (3, V2))]


def test_page_view_lists_versions_oldest_first_with_both_diffs_and_flags():
    guard = {"version": 2, "flags": ["uncorrected_cite_loss"], "fixed_anchor_version": 1,
             "fixed_anchor_kind": "first_version",
             "detail": json.dumps({"shrink_run": 0, "previous": {"version": 1, "cites_dropped_uncorrected": ["x"],
                                                                 "claims_missing": [], "cites_recited": ["y"]},
                                   "fixed_anchor": {"version": 1, "claims_missing": [{"index": 2, "refs": ["episode_memory:m4"]}]}})}
    view = page_view("juniper", _rows(), guard_rows=[guard])
    assert [v["version"] for v in view["versions"]] == [1, 2, 3]
    assert view["fixed_anchor_version"] == 1 and view["fixed_anchor_kind"] == "first_version"
    v1, v2, v3 = view["versions"]
    assert v1["diff_prev"] is None and v1["diff_anchor"] is None and v1["quotes"] == ["the garden is where I think best"]
    assert v2["diff_prev_counts"] == {"same": 1, "recited": 1, "added": 1, "removed": 1}
    assert v3["diff_prev_counts"] == {"same": 3, "recited": 0, "added": 0, "removed": 0}
    assert v3["diff_anchor_counts"]["removed"] == 1
    assert v2["guard"]["flags"] == ["uncorrected_cite_loss"] and v2["guard"]["previous"]["cites_lost"] == 1
    assert v2["guard"]["missing_claim_refs"] == [["episode_memory:m4"]]
    assert v3["guard"] is None and v1["sentences"][1]["refs"] == ["episode_memory:m1"]


def test_a_review_moves_the_anchor_and_marks_the_version():
    view = page_view("juniper", _rows(), reviews=[{"version": 2, "reviewed_at": T0}])
    assert view["fixed_anchor_version"] == 2 and view["last_reviewed_at"].startswith("2026-11-15")
    assert [v["reviewed"] for v in view["versions"]] == [False, True, False]
    assert view["versions"][1]["diff_anchor"] is None and view["versions"][2]["diff_anchor_counts"]["same"] == 3


def test_the_anchor_page_is_viewable_but_not_reviewable():
    view = page_view("anchor", [{"version": 1, "content": "Orion is Orion. Juniper uses she/her.", "created_at": T0}])
    assert view["reviewable"] is False and view["versions"][0]["cites"] == 0
    assert len(view["versions"][0]["sentences"]) == 2


def test_guard_summary_tolerates_missing_and_dict_detail():
    assert guard_summary(None) is None
    assert guard_summary({"flags": None, "detail": {}})["flags"] == []



def test_a_window_edge_has_no_previous_diff_and_the_anchor_comes_from_outside_it():
    listed = [{"version": n, "content": f"Biscuit naps, day {n} [episode_memory:m{n}].", "created_at": T0 + timedelta(days=n),
               "produced_by": "core_page_fold"} for n in (41, 42, 43)]
    first = {"version": 1, "content": V1, "created_at": T0, "produced_by": "core_page_fold"}
    view = page_view("juniper", listed, anchor_rows=[first], fold_versions=[1, *range(41, 44)], truncated=True)
    assert [v["version"] for v in view["versions"]] == [41, 42, 43] and view["truncated"] is True
    assert view["versions"][0]["diff_prev"] is None and view["versions"][1]["diff_prev"] is not None
    assert view["fixed_anchor_version"] == 1 and view["versions"][0]["diff_anchor"] is not None


def test_only_fold_versions_can_be_the_anchor_and_older_versions_get_no_anchor_diff():
    rows = _rows() + [{"version": 4, "content": V1, "created_at": T0 + timedelta(days=4), "produced_by": "hand"}]
    assert page_view("juniper", rows, reviews=[{"version": 4, "reviewed_at": T0}])["fixed_anchor_version"] == 1
    view = page_view("juniper", _rows(), reviews=[{"version": 2, "reviewed_at": T0}])
    assert view["versions"][0]["diff_anchor"] is None and view["versions"][1]["is_anchor"] is True


def test_guard_summary_carries_anchor_moved():
    from orion.memory.pages.page_view import guard_summary

    assert guard_summary({"flags": [], "detail": {"anchor_moved": True}})["anchor_moved"] is True
    assert guard_summary({"flags": [], "detail": {}})["anchor_moved"] is False
    assert guard_summary({"flags": [], "detail": {"pins": {"fallback": True}}})["her_words_unchecked"] is True


def test_has_veto_uses_the_same_rule_as_the_review_route():
    # Code review of #4112 round 2: the mark, the live-page line and the 409 must agree.
    rows = [{"version": 1, "content": "Biscuit is her small brown dog who naps daily [episode_memory:m1].",
             "created_at": T0, "produced_by": "core_page_fold"},
            {"version": 2, "content": "Biscuit is her small brown dog who naps often [episode_memory:m2]. "
                                      'She said "the garden is where I think best of all" [episode_memory:m4].',
             "created_at": T0 + timedelta(days=1), "produced_by": "core_page_fold"}]
    claim = {"veto_id": "a", "version": 1, "sentence_index": 0, "claim": "Biscuit is her small brown dog who naps daily.",
             "refs": ["episode_memory:m1"], "quote": None, "created_at": T0}
    view = page_view("juniper", rows, vetoes=[claim])
    assert [v["has_veto"] for v in view["versions"]] == [True, True]      # v2 says it again in 75% of its words
    quote = {"veto_id": "b", "version": 2, "sentence_index": 1, "claim": "x", "refs": [], "quote": "the garden is where I think best",
             "created_at": T0}
    v2 = page_view("juniper", rows, vetoes=[quote])["versions"][1]
    assert v2["has_veto"] and v2["sentences"][1]["vetoed_quotes"][0]["veto_id"] == "b"   # inside a longer quote
