"""The rules behind /understanding/health and its alerts. Pure: no database."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.understanding_health import (
    PICTURE_LOST_ALERT, alerts_of, collapsed, grade_status, grading, kinds, lane_status, picture_change, refusals,
)
from orion.understanding.evidence import ALLOWED_KINDS

NOW = datetime(2026, 12, 24, 12, tzinfo=timezone.utc)
H = timedelta(hours=1)


def status(**changes):
    base = dict(now=NOW, version_at=NOW - 30 * H, unchanged_at=None, emptied_at=None, trigger_at=NOW - 7 * H, first_try=False, presence_off=False,
                first_run_at=NOW - 300 * H, finished=50, up_since=NOW - 300 * H)
    at = {**base, **changes}
    return lane_status(**{"picture_at": at["version_at"], **at})


@pytest.mark.parametrize("changes,expected", [
    ({}, "dark"),
    ({"version_at": NOW - 23 * H}, "ok"),
    ({"version_at": NOW - 23 * H, "presence_off": True}, "ok"),
    ({"unchanged_at": NOW - 2 * H}, "unchanged"),
    ({"unchanged_at": NOW - 26 * H}, "dark"),
    ({"emptied_at": NOW - 2 * H}, "emptied"),
    ({"emptied_at": NOW - 26 * H}, "dark"),
    ({"emptied_at": NOW - 26 * H, "unchanged_at": NOW - 2 * H}, "emptied"),  # nothing new since: still no picture
    ({"version_at": NOW - 30 * H, "emptied_at": NOW - 40 * H, "unchanged_at": NOW - 2 * H}, "unchanged"),
    # A version after the emptying is the picture, also when its grade was thrown out.
    ({"picture_at": NOW - 20 * H, "emptied_at": NOW - 25 * H, "unchanged_at": NOW - 2 * H}, "unchanged"),
    ({"version_at": NOW - 5 * H, "emptied_at": NOW - 2 * H}, "emptied"),  # the version is young, and nothing of it is left
    ({"version_at": NOW - 2 * H, "emptied_at": NOW - 5 * H}, "ok"),
    ({"trigger_at": NOW - H}, "waiting"),
    ({"first_try": True}, "waiting"),
    ({"first_try": True, "presence_off": True}, "presence_off"),
    ({"trigger_at": None}, "quiet"),
    ({"presence_off": True}, "presence_off"),
    ({"version_at": None}, "dark"),
    ({"version_at": None, "finished": 0, "first_run_at": NOW - 3 * H}, "starting"),
    ({"version_at": None, "finished": 0, "first_run_at": None, "up_since": NOW - H}, "starting"),
    ({"version_at": None, "finished": 0, "first_run_at": None}, "dark"),  # the poller has started nothing for days
    ({"version_at": None, "finished": 0}, "dark")])
def test_the_status_of_the_lane(changes, expected):
    assert status(**changes) == expected


def record(outcome="version", before=8, dropped=(), claims=None, **counts):
    empty = {c: {} for c in ("refused_claims_by_reason", "refused_carried_by_reason", "refused_drops_by_reason",
                             "refused_citations_by_kind", "seen_by_kind", "read_by_kind", "unreadable_by_kind", "too_old_by_kind",
                             "gathered_by_kind")}
    return {"id": "r", "outcome": outcome, "created_at": NOW, "claims_before": before, "claims": claims, "concern_restatements": 0,
            "dropped_claims": list(dropped), **empty, **counts}


def gone(reason, n, **more):
    return [{"claim_id": f"{reason}{i}", "reason": reason, **more} for i in range(n)]


def test_a_collapse_counts_every_reason_but_not_a_merge():
    merged = picture_change(record(claims=3, dropped=gone("superseded", 6, merged=True)))
    assert merged["lost"] == 0 and merged["claims_after"] == 3 and not collapsed(merged)
    # "superseded" in the model's own words is no merge, and a miss can empty the picture as well.
    lost = picture_change(record("nothing_changed", dropped=gone("contradicted", 3) + gone("not_returned", 2) + gone("superseded", 1)))
    assert (lost["lost"], lost["claims_after"], lost["lost_share"]) == (6, 2, 0.75) and collapsed(lost)
    assert lost["lost_by_reason"] == {"contradicted": 3, "not_returned": 2, "superseded": 1}
    assert not collapsed(picture_change(record("nothing_changed", before=1, dropped=gone("resolved", 1)))), "a last claim that ends"
    assert not collapsed(picture_change(record(before=0, claims=5)))


def test_every_reason_has_its_own_line_and_the_models_errors_are_apart():
    r = refusals([record(claims=1, refused_claims_by_reason={"too_long": 2, "evidence_expired": 3},
                         refused_carried_by_reason={"evidence_expired": 2}, refused_drops_by_reason={"no_reason": 1},
                         dropped=gone("not_returned", 2) + gone("superseded", 1, merged=True), concern_restatements=4)])
    assert r["refused_claims_by_reason"]["too_long"] == 2 and r["refused_claims_by_reason"]["bad_handle"] == 0
    assert r["refused_without_carried_by_reason"]["evidence_expired"] == 1
    assert r["refused_drops_by_reason"] == {"no_reason": 1, "bad_reason": 0, "no_event": 0}
    assert (r["dropped_by_reason"]["not_returned"], r["dropped_by_reason"]["superseded"], r["dropped_because_merged"]) == (2, 0, 1)
    assert r["concern_restatements"] == 4


def test_every_allowed_kind_has_a_state():
    r = record(seen_by_kind={"chat_turn": 5, "prime_thought": 2, "visual_run": 9, "chore": 2000},
               read_by_kind={"chat_turn": 5, "prime_thought": 2, "visual_run": 9, "chore": 1000}, unreadable_by_kind={"visual_run": 9, "chore": 250},
               gathered_by_kind={"chat_turn": 2, "prime_thought": 1})
    k = kinds([r], {"chat_turn": 1})
    assert set(k) == ALLOWED_KINDS
    assert [k[x]["state"] for x in ("chat_turn", "prime_thought", "chore", "visual_run", "dream_day")] == [
        "cited", "gathered_not_cited", "seen_not_gathered", "unreadable", "never_seen"]
    assert k["chore"]["unreadable_share"] == 0.25, "over the rows read, not the rows seen"


def version(age, graded_after=None, thrown_out=False, lag=None):
    at = NOW - age
    return {"version_id": "v", "created_at": at, "graded_at": at + graded_after if graded_after else None, "thrown_out": thrown_out,
            "lag_reason": lag, "said": {"supported": 3, "not_supported": 1} if graded_after else None,
            "unread": 0 if graded_after else None}


def check(tier, verdict, judge="strata"):
    return {"pair_tier": tier, "judge_verdict": verdict, "judge_model_id": judge, "same_kind": tier == "hard", "arc_adjacent": False, "hours": 30.0}


def test_the_grader_gate_cannot_pass_on_nothing():
    g = grading([], [], now=NOW)
    assert g["underpowered"] and g["wrong_pairs"]["easy"]["false_support_share"] is None
    good = [version(48 * H, H)] * 9
    pairs = [check("easy", "not_supported")] * 20 + [check("hard", "not_supported")] * 15 + [check("hard", "supported")] * 5
    g = grading(good, pairs, now=NOW)
    assert not g["underpowered"] and g["wrong_pairs"]["hard"]["false_support_share"] == 0.25 and g["read_hard_pairs"]
    assert g["real_claims"]["supported_share"] == 0.75
    # Pairs that could not be made do not count, and a grade that came after 24 h is a late one.
    assert grading(good, pairs[:19] + pairs[20:] + [check("easy", "no_unrelated_event")], now=NOW)["underpowered_because"] == ["fewer than 20 easy pairs"]
    late = grading(good + [version(72 * H, 30 * H)] * 2, pairs, now=NOW)
    assert late["graded_within_24h_share"] == 0.818 and late["underpowered"]


def test_a_version_judged_in_part_is_no_graded_version():
    good = [version(48 * H, H)] * 9
    pairs = [check(t, "not_supported") for t in ("easy", "hard") for _ in range(20)]
    one_of_nine = {**version(48 * H, H), "said": {"supported": 1}, "unread": 8}
    g = grading(good + [one_of_nine] * 2, pairs, now=NOW)
    assert (g["graded_within_24h"], g["of_due"], g["partly_judged"], g["claims_without_verdict"]) == (9, 11, 2, 16) and g["underpowered"]
    assert not grading(good + [{**one_of_nine, "said": {"supported": 4}, "unread": 1}], pairs, now=NOW)["underpowered"]


def test_thrown_out_versions_cannot_make_the_gate_green():
    pairs = [check("easy", "supported")] * 20 + [check("hard", "not_supported")] * 20
    g = grading([version(48 * H, H, thrown_out=True)] * 10, pairs, now=NOW)
    assert (g["graded_within_24h"], g["of_due"]) == (0, 10) and g["underpowered"]


def test_a_judge_with_too_few_pairs_cannot_make_the_gate_green():
    """A judge is thrown out by its own easy pairs, 20 at least. Pairs spread over many judges arm that for none of them."""
    good = [version(48 * H, H)] * 9
    hard = [check("hard", "not_supported")] * 20
    spread = grading(good, hard + [check("easy", "not_supported", j) for j in "abc" for _ in range(10)], now=NOW)
    assert spread["underpowered_because"] == ["too many easy pairs went to a judge with fewer than 20 of them"]
    assert spread["judges"]["a"] == {"easy_n": 10, "false_support_share": 0.0, "can_be_thrown_out": False}
    one_stray = [check("easy", "not_supported")] * 20 + [check("easy", "not_supported", "other")] * 2
    assert not grading(good, hard + one_stray, now=NOW)["underpowered"]


def test_why_versions_wait_for_their_grade():
    g = grading([version(2 * H), version(H / 2), version(3 * H, lag="no_seat"), version(30 * H, lag="heat_shed")], [], now=NOW)
    assert g["ungraded_by_reason"] == {"not_attempted": 1, "new": 1, "no_seat": 1, "heat_shed": 1} and g["never_checked"] == 1
    assert [grade_status(v, NOW) for v in (version(H), version(25 * H), version(H, H / 2), version(H, H / 2, True))] == [
        "not_checked_yet", "never_checked", "graded", "thrown_out"]


def test_the_alerts_name_the_problem_and_hold_no_claim_text():
    change = picture_change(record("version", claims=1, dropped=gone("not_returned", 7)))
    report = {"at": NOW.isoformat(), "status": "dark", "last_good_version_at": None, "last_errors": {},
              "runs": {"last_24h": 3, "outcomes": {"model_error": 3}}, "picture": {"collapses": [change]}, "label_lost_by_kind": {"dream_day": 2}}
    sent = alerts_of(report)
    assert [key for key, _, _ in sent] == ["understanding:dark:2026-12-24", "understanding:collapse:r", "understanding:label:dream_day:2026-12-24"]
    assert "7 of 8 claims" in sent[1][2] and "not_returned" in sent[1][2] and "model_error" in sent[0][2]
    assert alerts_of({**report, "status": "quiet", "picture": {"collapses": []}, "label_lost_by_kind": {}}) == []
    assert 0 < PICTURE_LOST_ALERT < 1
