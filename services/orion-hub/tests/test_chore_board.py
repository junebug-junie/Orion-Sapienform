"""The chore board's order. Orion's list leads. Nothing here starts a turn."""

from orion.chores.board import (
    DEV_BUDGET_SEC,
    ENCOURAGEMENT,
    ISSUE_WINDOW,
    assemble,
    clean_order,
    dump_order,
    dump_state,
    effective_order,
    merge_juniper_save,
    order_from_raw,
    parse_issues,
    state_from_raw,
    with_order,
)


def _issue(number: int, updated: str, title: str = "") -> dict:
    return {"number": number, "title": title or f"Issue {number}", "url": f"https://github.com/x/y/issues/{number}",
            "labels": [{"name": "bug"}], "updatedAt": updated}


def test_parse_keeps_a_window_of_real_issues_newest_first():
    payload = [_issue(n, f"2026-12-18T{n:05d}") for n in range(1, ISSUE_WINDOW + 5)]
    payload.append({"number": "nope"})
    payload.append("nope")
    got = parse_issues(payload)
    assert len(got) == ISSUE_WINDOW
    assert got[0]["number"] == ISSUE_WINDOW + 4
    assert got[0]["labels"] == ["bug"]
    assert got[-1]["number"] == 5
    assert parse_issues({"number": 1}) == []


def test_orion_order_leads_and_juniper_fills_the_rest():
    issues = parse_issues([
        _issue(1, "2026-12-18T00:00:00Z"),
        _issue(2, "2026-12-17T00:00:00Z"),
        _issue(3, "2026-12-16T00:00:00Z"),
        _issue(4, "2026-12-15T00:00:00Z"),
    ])
    order, overrode = effective_order(issues, juniper=[4, 3, 2, 1], orion=[2, 9])
    assert order == [2, 4, 3, 1]
    assert overrode == [2]
    assert 9 not in order
    # Orion's whole list leads. Issue 2 was last in neither list; it still sits ahead of hers.
    assert merge_juniper_save([4, 888, 10], [10, 4]) == [10, 4, 888]


def test_neither_rank_follows_recent_updates():
    issues = parse_issues([_issue(3, "2026-12-01T00:00:00Z"), _issue(1, "2026-12-18T00:00:00Z")])
    order, overrode = effective_order(issues, juniper=[], orion=[])
    assert order == [1, 3]
    assert overrode == []


def test_clean_order_drops_dupes_bools_and_junk():
    assert clean_order([3, 3, 0, -1, True, "4", "x", 4], limit=10) == [3, 4]
    assert clean_order("1,2") == []


def test_stored_state_round_trip_and_one_actor_does_not_wipe_the_other():
    raw = dump_state({"juniper_order": [1, 2], "orion_order": [2]})
    state = state_from_raw(raw)
    assert state == {"juniper_order": [1, 2], "orion_order": [2]}
    nxt = with_order(state, "juniper", [8, 1])
    assert nxt["juniper_order"] == [8, 1]
    assert nxt["orion_order"] == [2]
    assert state_from_raw("not json")["juniper_order"] == []
    assert state_from_raw(None)["orion_order"] == []
    assert order_from_raw(dump_order([8, 1, 1, True])) == [8, 1]
    assert order_from_raw(None) == []
    assert order_from_raw("not json") == []


def test_assemble_tells_the_truth_about_what_is_not_running():
    issues = parse_issues([_issue(7, "2026-12-18T00:00:00Z", "Fix the gate")])
    body = assemble(issues, juniper_order=[7], orion_order=[])
    assert body["first_in_line"] == 7
    assert body["prime_chose"] is None
    assert body["taken_today"] is False
    assert body["dev_budget_sec"] == DEV_BUDGET_SEC == 7200
    assert body["cards"][0]["column"] == "open"
    assert body["cards"][0]["orion_overrode"] is False
    assert "not required" in body["encouragement"]
    assert body["encouragement"] == ENCOURAGEMENT
    assert "not running yet" not in body["not_running"]
    assert "one open issue a day" in body["not_running"]
    assert "two hours" in body["not_running"]
    assert "one email" in body["not_running"]
    assert [col["id"] for col in body["columns"]] == ["open", "chosen", "working", "review", "blocked", "done"]
    done = next(col for col in body["columns"] if col["id"] == "done")
    assert done["detail"] == "A merged pull request shows up here."
    assert "not marked done" not in done["detail"]
    for col in body["columns"]:
        assert not col["detail"].startswith("Empty.")
        assert "not running yet" not in col["detail"]
    led = assemble(issues, juniper_order=[7], orion_order=[7])
    assert led["cards"][0]["orion_overrode"] is True
    assert led["prime_order"] == [7]
    assert led["my_order"] == [7]
    held = assemble(issues, juniper_order=[7, 9], orion_order=[8])
    assert held["outside_ranks"] == {"juniper": [9], "orion": [8]}
    assert held["outside_window"]
    assert "#8" in held["outside_window"] and "#9" in held["outside_window"]
    assert "outside this window" in held["outside_window"]
    assert 8 not in held["prime_order"] and 9 not in held["prime_order"]
