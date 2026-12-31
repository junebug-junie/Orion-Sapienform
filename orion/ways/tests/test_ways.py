"""Tests for orion.ways (shapes, records, spot selection, cooldowns, refusals)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from orion.ways import (
    ALL_SHAPES,
    WaysError,
    format_reminder_lines,
    is_hook_turn_allowed,
    is_refused_outcome_ref,
    select_reminders,
    shapes_from_dig_outcome,
    shapes_from_pursuit,
    way_skill_id,
)
from orion.ways.record import (
    add_about,
    append_way_event,
    approve_waiting_about,
    check_prediction_supports_mind,
    cleared_versions,
    extract_guard_texts,
    is_map_quiet,
    is_way_rested,
    place_way_bet,
    record_clear,
    set_map_quiet,
    waiting_about_ties,
    way_stats,
)

NOW = datetime(2026, 12, 28, 16, 0, tzinfo=timezone.utc)


def test_shapes_from_dig_and_pursuit():
    assert len(ALL_SHAPES) == 10
    assert shapes_from_dig_outcome("nothing") == ["found_nothing"]
    assert shapes_from_dig_outcome("could_not_look") == ["could_not_look"]
    assert shapes_from_dig_outcome("denied") == ["denied_to_look"]
    assert shapes_from_dig_outcome("found", is_digest=True) == ["reading_a_digest"]
    assert shapes_from_dig_outcome("found") == []

    p = SimpleNamespace(turns_in_row=4)
    m = [SimpleNamespace(at=NOW - timedelta(hours=13), moment_id="m1", verdict="waiting", wait_ref="record:pr:1")]
    steps = [
        SimpleNamespace(kind="try", at=NOW - timedelta(hours=2), step_id="s1", outcome="did_not"),
        SimpleNamespace(kind="try", at=NOW - timedelta(hours=1), step_id="s2", outcome="did_not"),
    ]
    sh = shapes_from_pursuit(p, m, steps, now=NOW, about_to_choose=True)
    assert set(sh) == {"missed_again", "back_after_rest", "back_after_a_wait", "about_to_choose", "four_in_a_row"}


def test_about_refuses_person_and_waits_on_marked_turn(tmp_path: Path):
    with pytest.raises(WaysError):
        add_about(tmp_path, "p1", ["person:juniper"], turn_id="t1")

    add_about(tmp_path, "p1", ["pr:6010"], turn_id="t1", marked_turn=True)
    assert len(waiting_about_ties(tmp_path)) == 1
    pages = {"p1": {"slug": "p1", "title": "PR 6010", "kind": "page", "links": []}}
    ways, chosen_pages = select_reminders(tmp_path, pages_by_slug=pages, clean_slugs={"p1"}, refs=["pr:6010"], now=NOW)
    assert ways == [] and chosen_pages == []

    placed = approve_waiting_about(tmp_path, turn_id="t2")
    assert len(placed) == 1 and waiting_about_ties(tmp_path) == []
    ways, chosen_pages = select_reminders(tmp_path, pages_by_slug=pages, clean_slugs={"p1"}, refs=["pr:6010"], now=NOW)
    assert [p["slug"] for p in chosen_pages] == ["p1"]


def test_seat_selection_cooldown_and_how_i_am_exclusion(tmp_path: Path):
    pages = {
        "w-good": {"slug": "w-good", "title": "When X, try A", "kind": "way", "topic": "thing", "shapes": ["found_nothing"]},
        "w-new": {"slug": "w-new", "title": "When X, try B", "kind": "way", "topic": "thing", "shapes": ["found_nothing"]},
        "w-human": {"slug": "w-human", "title": "Be gentle", "kind": "way", "topic": "how-i-am", "shapes": ["found_nothing"]},
        "w-rested": {"slug": "w-rested", "title": "Old way", "kind": "way", "topic": "thing", "shapes": ["found_nothing"]},
    }
    # w-good has 3 settled wins -> qualifies for seat 1.
    for i in range(3):
        append_way_event(tmp_path, "went", "w-good", turn_id=f"t{i}", spot="found_nothing", outcome="worked")
    append_way_event(tmp_path, "rested", "w-rested", turn_id="t0")
    assert is_way_rested(tmp_path, "w-rested")

    clean = set(pages)
    ways, _ = select_reminders(tmp_path, pages_by_slug=pages, clean_slugs=clean, shapes=["found_nothing"], now=NOW)
    assert [w["slug"] for w in ways] == ["w-good", "w-new"]
    assert all(line.startswith("On your map: [[") for line in format_reminder_lines(ways, []))

    # Skip w-new in found_nothing -> 14-day cooldown excludes it.
    append_way_event(tmp_path, "skipped", "w-new", turn_id="t10", spot="found_nothing", because="not here")
    ways2, _ = select_reminders(tmp_path, pages_by_slug=pages, clean_slugs=clean, shapes=["found_nothing"], now=NOW)
    assert [w["slug"] for w in ways2] == ["w-good"]

    # Two offers nobody closed (a killed process) do NOT trigger the cooldown; two that a finished turn left unanswered DO.
    append_way_event(tmp_path, "offered", "w-good", turn_id="t20", spot="found_nothing")
    append_way_event(tmp_path, "offered", "w-good", turn_id="t21", spot="found_nothing")
    ways3, _ = select_reminders(tmp_path, pages_by_slug=pages, clean_slugs=clean, shapes=["found_nothing"], now=NOW)
    assert [w["slug"] for w in ways3] == ["w-good"]

    append_way_event(tmp_path, "unanswered", "w-good", turn_id="t22", spot="found_nothing")
    append_way_event(tmp_path, "unanswered", "w-good", turn_id="t23", spot="found_nothing")
    ways4, _ = select_reminders(tmp_path, pages_by_slug=pages, clean_slugs=clean, shapes=["found_nothing"], now=NOW)
    assert ways4 == []

    # Quiet mode stops all reminders.
    set_map_quiet(tmp_path, True)
    assert is_map_quiet(tmp_path)
    assert select_reminders(tmp_path, pages_by_slug=pages, clean_slugs=clean, shapes=["found_nothing"],
                            now=NOW + timedelta(days=30)) == ([], [])


def test_outcome_refusals_hook_allowlist_and_prediction_gate(tmp_path: Path):
    for bad in ("chat_message:123", "person:juniper", "silence:1", "pr_merge:6010", "pr_review:6010", "merge:6010"):
        assert is_refused_outcome_ref(bad) is not None
    assert is_refused_outcome_ref("pytest:249-passed") is None

    assert is_hook_turn_allowed("chat")
    assert is_hook_turn_allowed("session_roundup:pr-6010")
    assert is_hook_turn_allowed("pursuit:pursuit_0123456789ab")
    assert not is_hook_turn_allowed("world_pulse:1")
    # The tags and the durable names of the same turns, from the schemas that own them.
    from orion.schemas import consult_turn_run, intention, orion_pr_fix_run, orion_pursuit, session_roundup_run
    for name in (
        orion_pursuit.PURSUIT_TURN_TAG, orion_pursuit.PURSUIT_TURN_MARKED_TAG, orion_pursuit.PURSUIT_TURN_WORKFLOW,
        intention.INTENTION_CARRY_TAG, intention.INTENTION_CARRY_WORKFLOW,
        consult_turn_run.CONSULT_ORION_TURN_TAG, consult_turn_run.CONSULT_ORION_TURN_WORKFLOW,
        session_roundup_run.SESSION_ROUNDUP_TAG, session_roundup_run.SESSION_ROUNDUP_WORKFLOW,
        orion_pr_fix_run.ORION_PR_FIX_TAG, orion_pr_fix_run.ORION_PR_FIX_WORKFLOW,
    ):
        assert is_hook_turn_allowed(name) and is_hook_turn_allowed(f"{name}:x1"), name
    assert not is_hook_turn_allowed("field_notes:pr-6010")
    assert not is_hook_turn_allowed("eval:something")

    assert way_skill_id("ask-for-the-row").startswith("way_")
    assert len(way_skill_id("ask-for-the-row")) == 16

    # Prediction service without mind support refuses place_way_bet (Check 14).
    with pytest.raises(WaysError):
        check_prediction_supports_mind(http_call=lambda _m, _u, _b=None: {"action_bets": {"supported_bodies": ["retro"]}})

    posted = []
    def fake_http(method, url, body=None):
        if method == "GET":
            return {"action_bets": {"supported_bodies": ["retro", "mind"]}}
        posted.append((url, body))
        return {"bet_id": body["bet_id"], "p": 0.8}

    res = place_way_bet(slug="ask-for-the-row", spot="reading_a_digest", surface="dig",
                        expect="raw row differs", turn_id="t1", from_juniper=True, prompted=True, http_call=fake_http)
    assert res["p"] == 0.8 and posted[0][1]["body"] == "mind" and posted[0][1]["prior"] == {"successes": 3.0, "failures": 0.0}

    # Unset ORION_WIKI_CLEARS_FILE refuses writes (never defaults inside Orion's writable wiki/).
    with pytest.raises(WaysError):
        record_clear(tmp_path, "ask-for-the-row", 2, environ={})
    clears_env = {"ORION_WIKI_CLEARS_FILE": str(tmp_path / "hub-clears" / "clears.jsonl")}
    record_clear(tmp_path, "ask-for-the-row", 2, environ=clears_env)
    assert ("ask-for-the-row", 2) in cleared_versions(tmp_path, environ=clears_env)

    append_way_event(tmp_path, "used", "ask-for-the-row", turn_id="t1", bet_id="b1", expect="secret check", prompted=True)
    append_way_event(tmp_path, "went", "ask-for-the-row", turn_id="t1", bet_id="b1", outcome="worked", settled_by="code")
    st = way_stats(tmp_path, "ask-for-the-row")
    assert st["used"] == 1 and st["worked"] == 1 and st["prompted_used"] == 1 and st["code_settled"] == 1
    assert any("secret check" in txt for _fn, txt in extract_guard_texts(tmp_path))


def test_clears_status_reports_unreadable_when_parent_mount_missing(tmp_path: Path) -> None:
    from orion.ways.record import clears_status

    assert clears_status(tmp_path, {}) == ("unconfigured", "")
    missing = tmp_path / "unmounted-dir" / "clears.jsonl"
    assert clears_status(tmp_path, {"ORION_WIKI_CLEARS_FILE": str(missing)}) == ("unreadable", str(missing))
    present_dir = tmp_path / "mounted-dir"
    present_dir.mkdir()
    assert clears_status(tmp_path, {"ORION_WIKI_CLEARS_FILE": str(present_dir / "clears.jsonl")}) == (
        "ok",
        str(present_dir / "clears.jsonl"),
    )


def test_a_review_turn_hides_only_the_ways_tied_to_nothing_but_pull_requests(tmp_path: Path):
    def way(slug, at, shapes=()):
        return {"slug": slug, "title": slug, "kind": "way", "topic": "thing", "links": [], "at": at, "shapes": list(shapes)}
    pages = {w["slug"]: w for w in (
        way("w-pr", ["pr:6010"]), way("w-file", ["pr:6010", "file:orion/ways/spot.py"]), way("w-shape", ["pr:6010"], ["found_nothing"]))}

    def shown(review):
        ways, _ = select_reminders(tmp_path, pages_by_slug=pages, clean_slugs=set(pages), refs=["pr:6010"], now=NOW,
                                   max_ways=5, review_turn=review)
        return {w["slug"] for w in ways}

    assert shown(False) == {"w-pr", "w-file", "w-shape"}
    assert shown(True) == {"w-file", "w-shape"}


def test_a_use_with_no_outcome_is_counted_as_expired_after_14_days(tmp_path: Path):
    append_way_event(tmp_path, "used", "w", turn_id="t1", bet_id="b1")
    append_way_event(tmp_path, "used", "w", turn_id="t2", bet_id="b2")
    append_way_event(tmp_path, "went", "w", turn_id="t2", bet_id="b2", outcome="worked")
    today = datetime.now(timezone.utc)
    assert way_stats(tmp_path, "w", now=today + timedelta(days=13))["expired"] == 0
    assert way_stats(tmp_path, "w", now=today + timedelta(days=15))["expired"] == 1


def test_open_offers_counts_turns_not_rows(tmp_path: Path):
    """Two hooks of one turn can both write the offer, and one closing row closes both. An unprompted use had no offer."""
    for turn in ("t1", "t1", "killed"):
        append_way_event(tmp_path, "offered", "w", turn_id=turn, spot="s")
    append_way_event(tmp_path, "silent_in_review", "w", turn_id="t1", spot="s")
    append_way_event(tmp_path, "used", "w", turn_id="t3", bet_id="b1")
    st = way_stats(tmp_path, "w")
    assert (st["offered"], st["silent_in_review"], st["open_offers"]) == (3, 1, 1)
