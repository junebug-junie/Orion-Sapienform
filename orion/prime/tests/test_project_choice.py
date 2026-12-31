"""Acceptance checks 3 to 5, and the one shared slot (issue #5273, issue #4913)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.prime.project_choice import (
    CHOICE_PREFIX, ChoiceClockV1, ChoiceOffer, advance, backstop_due, note_turn_closed, quiet_after,
    trigger_on,
)
from orion.prime.project_concerns import open_missing_project_concerns
from orion.prime.state import PrimeStateV1, close_concern

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
DAY = timedelta(days=1)


def _row(pid, *, opened_at=None):
    row = {"project_id": pid, "title": pid, "why": "because", "status": "active"}
    if opened_at is not None:
        row["opened_at"] = opened_at
    return row


def _offer(n=1, born=None):
    return ChoiceOffer(n=n, idea_n=1, born=born or NOW, text="one idea is on the shelf")


def test_a_free_slot_and_one_idea_open_exactly_one_choice_concern():
    state, added = open_missing_project_concerns(PrimeStateV1(), [], NOW, choice=_offer())
    assert len(added) == 1
    [held] = state.concerns
    assert held.event_ref == f"{CHOICE_PREFIX}1"
    assert "idea" in held.text
    again, more = open_missing_project_concerns(state, [], NOW, choice=_offer())
    assert more == [] and len(again.concerns) == 1


def test_no_free_slot_and_an_empty_shelf_open_no_choice_concern():
    assert trigger_on(3, 1, quiet_until=None, now=NOW) is False
    assert trigger_on(0, 0, quiet_until=None, now=NOW) is False
    assert trigger_on(2, 1, quiet_until=None, now=NOW) is True
    state, added = open_missing_project_concerns(PrimeStateV1(), [], NOW, choice=None)
    assert added == [] and state.concerns == []


def test_a_second_live_project_does_not_take_another_slot():
    first, added = open_missing_project_concerns(
        PrimeStateV1(), [_row("proj_aaaaaaaaaaaa"), _row("proj_bbbbbbbbbbbb")], NOW)
    assert len(added) == 1
    assert len(first.concerns) == 1
    assert len(first.waiting) == 0
    # Left alone: the hold counts, so the other project gets the slot next.
    ended = close_concern(first, first.concerns[0], end="dropped", now=NOW, note="left alone")
    ended = ended.model_copy(update={"concerns": []})
    later = NOW + timedelta(minutes=1)
    second, more = open_missing_project_concerns(
        ended, [_row("proj_aaaaaaaaaaaa"), _row("proj_bbbbbbbbbbbb")], later)
    assert len(more) == 1
    assert second.concerns[0].event_ref != first.concerns[0].event_ref


def test_choose_nothing_stays_quiet_for_seven_days_and_a_new_idea_ends_it():
    at = NOW
    assert quiet_after(at, newest_idea_at=None, active_then=1, active_now=1) == at + 7 * DAY
    assert quiet_after(at, newest_idea_at=at + DAY, active_then=1, active_now=1) is None
    assert quiet_after(at, newest_idea_at=None, active_then=2, active_now=1) is None
    clock = ChoiceClockV1(nothing_at=at, active_at_nothing=1, quiet_until=at + 7 * DAY)
    mid, due = advance(clock, at + 3 * DAY, active_n=1, idea_n=1, newest_idea_at=at - DAY)
    assert mid.quiet_until == at + 7 * DAY and due is False
    freed, _due = advance(clock, at + DAY, active_n=1, idea_n=2, newest_idea_at=at + timedelta(hours=1))
    assert freed.quiet_until is None


def test_the_backstop_fires_after_seven_days_and_not_before():
    clock = ChoiceClockV1()
    early, due = advance(clock, NOW, active_n=1, idea_n=1, newest_idea_at=NOW)
    assert due is False and early.trigger_since == NOW
    later, due = advance(early, NOW + 6 * DAY, active_n=1, idea_n=1, newest_idea_at=NOW)
    assert due is False
    fired, due = advance(later, NOW + 7 * DAY, active_n=1, idea_n=1, newest_idea_at=NOW)
    assert due is True and backstop_due(fired, NOW + 7 * DAY)
    stopped = note_turn_closed(fired, started_by="backstop", changed=False, at=NOW + 7 * DAY, active_n=1)
    stopped = note_turn_closed(stopped, started_by="backstop", changed=False, at=NOW + 14 * DAY, active_n=1)
    stopped = note_turn_closed(stopped, started_by="backstop", changed=False, at=NOW + 21 * DAY, active_n=1)
    assert stopped.backstop_stopped is True
    assert backstop_due(stopped.model_copy(update={"trigger_since": NOW, "turn_open": False}), NOW + 30 * DAY) is False


def test_the_clock_counts_a_backstop_from_the_note_not_from_who_the_turn_named():
    from orion.prime.project_choice import changed_mark, close_from_note

    clock = ChoiceClockV1(turn_open=True, idle_backstops=2)
    idle = close_from_note(
        clock, note="no choice row; changed=0", thought_id="backstop", active_n=1, at=NOW)
    assert idle.turn_open is False
    assert idle.idle_backstops == 3 and idle.backstop_stopped is True
    assert idle.quiet_until == NOW + 7 * DAY
    moved = close_from_note(
        clock, note=f"choice recorded; {changed_mark(True)}", thought_id="backstop", active_n=1, at=NOW)
    assert moved.idle_backstops == 0 and moved.backstop_stopped is False and moved.turn_open is False
    prime = close_from_note(clock, note="changed=0", thought_id="thought-1", active_n=1, at=NOW)
    assert prime.idle_backstops == 2 and prime.quiet_until == NOW + 7 * DAY


def test_the_prompt_says_to_pass_pick_nothing():
    from orion.prime.intention_sources.project_choice import adapt

    src = adapt("project_choice:1",
                {"ideas": [], "projects": [], "endings": [], "last_shown_full": []}, why="because")
    assert "--pick nothing" in src.prompt
    assert "choose nothing --why" not in src.prompt


def test_delivery_detail_names_whether_the_row_landed():
    from orion.prime.intention_sources.project_choice import delivery_detail

    assert delivery_detail(stored=True, changed=True) == "choice recorded; changed=1"
    assert delivery_detail(stored=False, changed=False) == "no choice row; changed=0"

