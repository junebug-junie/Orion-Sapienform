from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.living_memory.report import never_read, order_change, path_test, report

NOW = datetime(2026, 12, 25, tzinfo=timezone.utc)
SINCE = NOW - timedelta(days=56)
A, B, C, D = (f"episode_memory:{x}" for x in "abcd")


def row(days_ago, offered, used, *, why=None, status="read", claimed=(), voided=0):
    return {"output_ref": f"chat_history_log:{days_ago}", "output_at": NOW - timedelta(days=days_ago), "status": status, "offered": offered,
            "used": used, "named": len(used) + voided, "decoys": [D], "decoys_claimed": list(claimed), "whys": [why] if why else None}


def test_order_counts_only_used_memories_that_both_orders_ranked():
    got = order_change([row(1, [A, B, C], [C], why={"today": [A, B, C], "with_marks": [C, A, B]}),
                        row(2, [A], [A], why={"today": [A], "with_marks": None}), row(3, [A], [A])])
    assert (got["used_and_ranked"], got["higher_with_marks"], got["mean_place_today"], got["mean_place_with_marks"]) == (1, 1, 3.0, 1.0)


def test_a_used_memory_that_marks_push_out_is_counted_as_lost_and_lower():
    got = order_change([row(1, [A, B, C, D], [A], why={"today": [B, C, D, A], "with_marks": [B, C, D, "episode_memory:e"]})])
    assert (got["used_and_ranked"], got["lower_with_marks"], got["lost_with_marks"], got["used_without_both_orders"]) == (1, 1, 1, 0)
    assert order_change([row(1, [A], [A])])["used_without_both_orders"] == 1


def test_paths_are_made_early_and_tested_late_on_pairs_that_were_offered():
    got = path_test([row(50, [A, B], [A, B]), row(5, [A, B, C], [A, B]), row(4, [A, C], [A])], SINCE, NOW)
    assert got == {"paths_made": 1, "pairs_with_a_path": 1, "used_together_again": 1, "pairs_without": 3, "used_together_anyway": 0}


def test_report_keeps_unreadable_apart_and_counts_old_uses():
    ages = {A: NOW - timedelta(days=90), B: NOW - timedelta(days=6)}
    got = report([row(5, [A, B], [A, B], claimed=[D]), row(4, [A], [], status="unreadable"), row(3, [], [])], ages, since=SINCE, now=NOW)
    assert (got["replies_read"], got["unreadable"], got["used"], got["old_used"], got["decoys_claimed"]) == (1, 1, 2, 1, 1)
    assert got["enough_old_marks"] is False and got["not_asked_memories_gone"] == 1 and got["older_than_30d_used"] == 1


def test_a_reply_nobody_looked_at_is_not_a_reply_that_used_nothing():
    turns = [{"output_ref": f"chat_history_log:{d}", "replied_at": NOW - timedelta(days=d)} for d in (1, 2, 40)]
    assert never_read(turns, [row(1, [A], [])], NOW) == {"replies_offered_a_memory": 3, "never_read": 2, "never_read_and_now_too_old": 1}


def test_an_order_a_voided_mark_had_lifted_is_not_compared():
    def why(near):
        return {"today": [B, A], "with_marks": [A, B], "rows": [{"id": A, "age": 0.1, "near": near}, {"id": B, "age": 0.5, "near": 0.5}, {"id": C}]}
    rows = [row(1, [A, B], [B], why=why(0.9)), row(2, [A, B], [B], why=why(0.1))]
    assert order_change(rows)["lower_with_marks"] == 2
    rows[0]["whys"][0]["at"] = rows[1]["whys"][0]["at"] = (NOW - timedelta(days=5)).isoformat()
    void = {"ref": A, "counted_from": NOW - timedelta(days=9), "counted_until": NOW - timedelta(days=3)}
    got = order_change(rows, [void])
    assert (got["used_and_ranked"], got["lower_with_marks"], got["recalls_left_out_voided_mark"], got["recalls_compared"]) == (1, 1, 1, 1)
    # Before the mark or after the void, whatever lifted the memory was another, true mark.
    for days in (10, 2):
        rows[0]["whys"][0]["at"] = (NOW - timedelta(days=days)).isoformat()
        assert order_change(rows, [void])["recalls_left_out_voided_mark"] == 0


def test_a_voided_mark_is_in_no_figure_and_is_counted_apart():
    got = report([row(1, [A, B], [A], voided=1)], {}, since=SINCE, now=NOW)
    assert (got["used"], got["voided"]) == (1, 1)


def test_a_memory_marked_again_and_again_is_named_and_both_error_rates_stand_together():
    rows = [row(1, [A, B], [A]), row(2, [A], [A]), row(3, [B], [B], claimed=[D])]
    hand = {"replies_read_by_hand": 20, "missed_rate": 0.2, "wrong_rate": 0.1, "decoy_rate_same_replies": 0.02, "verdict": "go", "per_reply": []}
    got = report(rows, {}, since=SINCE, now=NOW, hand=hand)
    assert got["most_marked"] == [(A, 2), (B, 1)] and got["decoy_rate"] == 0.333 and got["hand_read"]["wrong_rate"] == 0.1
    assert "no go" in report(rows, {}, since=SINCE, now=NOW)["hand_read"]


def test_too_few_or_too_many_left_out_recalls_decide_nothing():
    why = {"today": [A], "with_marks": [A], "rows": [{"id": A, "age": 0.1, "near": 0.9}], "at": NOW.isoformat()}
    void = {"ref": A, "counted_from": NOW - timedelta(days=9), "counted_until": NOW}
    clean = {**why, "rows": []}
    def of(clean_n, left_n):
        return order_change([row(1, [A], [A], why=clean)] * clean_n + [row(1, [A], [A], why=why)] * left_n, [void])
    assert of(100, 25)["can_decide"] is True and of(100, 25)["left_out_share"] == 0.2
    assert of(99, 0)["can_decide"] is False and of(100, 26)["can_decide"] is False
