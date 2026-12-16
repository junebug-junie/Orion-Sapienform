"""Prime opens one concern per active project that does not already have one held or waiting."""
from __future__ import annotations

from datetime import datetime, timezone

from orion.prime.intention import PrimeIntentionDoneV1, PrimeIntentionsStateV1
from orion.prime.project_concerns import (
    concern_id_for, event_ref_for, open_missing_project_concerns, project_ids_attempted_today,
)
from orion.prime.state import MAX_CONCERNS, PrimeConcernV1, PrimeStateV1, close_concern

NOW = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
PID = "proj_aaaaaaaaaaaa"


def _row(pid=PID, *, title="Ridge map", why="the next ridge is unmapped", status="active"):
    return {"project_id": pid, "title": title, "why": why, "status": status}


def _held(pid, **kw):
    opened = NOW
    return PrimeConcernV1(
        concern_id=kw.pop("concern_id", concern_id_for(pid, set())),
        text=kw.pop("text", "old"),
        event_ref=event_ref_for(pid),
        opened_at=opened, last_evidence_at=opened, **kw)


def test_an_active_project_with_no_concern_opens_one_from_its_title_and_why():
    state, added = open_missing_project_concerns(PrimeStateV1(), [_row()], NOW)
    assert added and len(state.concerns) == 1
    [c] = state.concerns
    assert c.event_ref == f"project:{PID}" and c.concern_id == added[0]
    assert c.text == "Ridge map: the next ridge is unmapped"
    assert any("Ridge map" in line.text for line in state.pending_changes)
    again, more = open_missing_project_concerns(state, [_row()], NOW)
    assert more == [] and len(again.concerns) == 1
    assert len(again.pending_changes) == len(state.pending_changes)


def test_a_held_or_waiting_concern_on_the_same_project_is_not_opened_again():
    held = PrimeStateV1(concerns=[_held(PID)])
    state, added = open_missing_project_concerns(held, [_row()], NOW)
    assert added == [] and len(state.concerns) == 1

    waiting = PrimeStateV1(waiting=[_held(PID, concern_id="0123456789abcdef")])
    state, added = open_missing_project_concerns(waiting, [_row()], NOW)
    assert added == [] and len(state.waiting) == 1 and state.concerns == []


def test_paused_and_closed_rows_are_skipped_and_a_fourth_active_row_is_not_considered():
    rows = [
        _row(status="paused"),
        _row(status="closed"),
        _row("proj_bbbbbbbbbbbb"),
        _row("proj_cccccccccccc"),
        _row("proj_dddddddddddd"),
        _row("proj_eeeeeeeeeeee"),
    ]
    state, added = open_missing_project_concerns(PrimeStateV1(), rows, NOW)
    refs = {c.event_ref for c in state.concerns}
    assert len(added) == 3
    assert refs == {"project:proj_bbbbbbbbbbbb", "project:proj_cccccccccccc", "project:proj_dddddddddddd"}
    assert "project:proj_eeeeeeeeeeee" not in refs


def test_a_full_concern_list_waits_instead_of_growing_past_the_cap():
    full = PrimeStateV1(concerns=[
        PrimeConcernV1(concern_id=f"{i:016x}", text=f"held {i}", opened_at=NOW, last_evidence_at=NOW)
        for i in range(MAX_CONCERNS)
    ])
    state, added = open_missing_project_concerns(full, [_row()], NOW)
    assert len(state.concerns) == MAX_CONCERNS
    assert len(added) == 1 and state.waiting[0].event_ref == f"project:{PID}"
    assert state.waiting[0].concern_id == added[0]


def test_a_project_whose_concern_already_ended_can_open_another():
    old_id = concern_id_for(PID, set())
    old = _held(PID, concern_id=old_id)
    ended = close_concern(PrimeStateV1(concerns=[old]), old, end="faded", now=NOW, note="faded")
    ended = ended.model_copy(update={"concerns": []})
    state, added = open_missing_project_concerns(ended, [_row()], NOW)
    assert added and added[0] != old_id
    assert state.concerns[0].event_ref == f"project:{PID}"


def test_an_open_intention_for_the_project_blocks_a_new_concern():
    """Carry settles the concern before the step row; without this block the next tick would reopen."""
    empty = PrimeStateV1()  # concern already settled / dropped
    blocked, added = open_missing_project_concerns(
        empty, [_row()], NOW, open_event_refs={f"project:{PID}"})
    assert added == [] and blocked.concerns == []
    free, added = open_missing_project_concerns(empty, [_row()], NOW, open_event_refs=set())
    assert added and free.concerns[0].event_ref == f"project:{PID}"


def test_a_step_closed_today_utc_does_not_reopen_the_concern():
    """Until issue #4524: one completed step per project per UTC calendar day."""
    today = datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)
    closed_today = {**_row(), "last_step_closed_at": datetime(2026, 12, 6, 1, 0, tzinfo=timezone.utc)}
    state, added = open_missing_project_concerns(PrimeStateV1(), [closed_today], today)
    assert added == [] and state.concerns == []
    # The previous concern already ended. A step closed today still blocks the next one.
    old = _held(PID)
    ended = close_concern(PrimeStateV1(concerns=[old]), old, end="faded", now=today, note="faded")
    ended = ended.model_copy(update={"concerns": []})
    again, more = open_missing_project_concerns(ended, [closed_today], today)
    assert more == [] and again.concerns == []
    yesterday = {**_row(), "last_step_closed_at": "2026-12-05T23:30:00+00:00"}
    nxt, opened = open_missing_project_concerns(PrimeStateV1(), [yesterday], today)
    assert opened and nxt.concerns[0].event_ref == f"project:{PID}"
    # 00:30 UTC the next day is a new calendar day, even if Denver is still the 6th.
    next_morning = datetime(2026, 12, 7, 0, 30, tzinfo=timezone.utc)
    late = {**_row(), "last_step_closed_at": datetime(2026, 12, 6, 23, 0, tzinfo=timezone.utc)}
    day2, added2 = open_missing_project_concerns(PrimeStateV1(), [late], next_morning)
    assert added2 and day2.concerns[0].event_ref == f"project:{PID}"


def test_a_failed_intention_today_blocks_reopen_without_a_step_row():
    """An empty harness reply writes no step. The settled intention still caps the UTC day."""
    today = datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)
    cid = concern_id_for(PID, set())
    done = PrimeIntentionDoneV1(
        concern_id=cid, source="project_step", outcome="not_carried",
        taken_at=today, closed_at=today, act_id="act-1",
    )
    intentions = PrimeIntentionsStateV1(done=[done])
    attempted = project_ids_attempted_today(intentions, [_row()], today)
    assert attempted == {PID}
    state, added = open_missing_project_concerns(
        PrimeStateV1(), [_row()], today, attempted_today=attempted)
    assert added == [] and state.concerns == []
    # A later concern id for the same project (the first id already ended) still matches.
    later = concern_id_for(PID, {cid})
    again = project_ids_attempted_today(
        PrimeIntentionsStateV1(done=[done.model_copy(update={"concern_id": later})]),
        [_row()], today)
    assert again == {PID}
    # Yesterday's failure, and a different source closed today, do not block.
    yesterday = today.replace(day=5)
    old = project_ids_attempted_today(
        PrimeIntentionsStateV1(done=[done.model_copy(update={"closed_at": yesterday})]),
        [_row()], today)
    assert old == set()
    other = project_ids_attempted_today(
        PrimeIntentionsStateV1(done=[done.model_copy(update={"source": "turn_promise"})]),
        [_row()], today)
    assert other == set()
    free, opened = open_missing_project_concerns(PrimeStateV1(), [_row()], today, attempted_today=old)
    assert opened and free.concerns[0].event_ref == f"project:{PID}"
