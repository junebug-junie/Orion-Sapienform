"""Prime opens one concern per active project that does not already have one held or waiting."""
from __future__ import annotations

from datetime import datetime, timezone

from orion.prime.project_concerns import concern_id_for, event_ref_for, open_missing_project_concerns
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
    assert any("Ridge map" in line for line in state.pending_changes)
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
