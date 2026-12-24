"""Prime opens one concern for the project family. A second live project does not take another slot."""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

from orion.prime.intention import PrimeIntentionDoneV1, PrimeIntentionsStateV1, take_on_refusal
from orion.prime.project_concerns import (
    concern_id_for, concern_ids_for, concern_text, end_reused_id_concerns, event_ref_for, finished_ids,
    open_missing_project_concerns, project_half, project_ids_attempted_today,
)
from orion.prime.state import CONCERN_TEXT_CAP, MAX_CONCERNS, PrimeConcernV1, PrimeStateV1, close_concern

NOW = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
PID = "proj_aaaaaaaaaaaa"


def _row(pid=PID, *, title="Ridge map", why="the next ridge is unmapped", status="active"):
    return {"project_id": pid, "title": title, "why": why, "status": status}


def _held(pid, **kw):
    opened = NOW
    return PrimeConcernV1(
        concern_id=kw.pop("concern_id", concern_id_for(pid, NOW, set())),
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


def test_only_a_standing_stop_is_said_and_a_long_project_cannot_cut_it_off():
    for quiet in (None, "", "on_purpose", "drifted"):
        assert concern_text(PID, "Ridge map", "w", quiet) == "Ridge map: w"
    note = "my review of 2026-12-01 said stop; my own judgement, not checked"
    at = datetime(2026, 12, 1, 23, 0, tzinfo=timezone.utc)
    assert concern_text(PID, "Ridge map", "", "stop", at) == f"Ridge map ({note})"
    assert "my review of an unread date said stop" in concern_text(PID, "Ridge map", "", "stop")
    for title in ("t" * 200, "t" * 900):
        text = concern_text(PID, title, "w" * 2000, "stop", at)
        assert f"({note})" in text and len(text) <= CONCERN_TEXT_CAP
    # The longest project the opener can be given still opens, with its line of news.
    row = {**_row(title="t" * 200, why="w" * 2000), "last_verdict": "stop", "last_verdict_at": at}
    state, added = open_missing_project_concerns(PrimeStateV1(), [row], NOW)
    assert len(added) == 1 and note in state.concerns[0].text and state.pending_changes


def test_a_held_or_waiting_concern_on_the_same_project_is_not_opened_again():
    held = PrimeStateV1(concerns=[_held(PID)])
    state, added = open_missing_project_concerns(held, [_row()], NOW)
    assert added == [] and len(state.concerns) == 1

    waiting = PrimeStateV1(waiting=[_held(PID, concern_id="0123456789abcdef")])
    state, added = open_missing_project_concerns(waiting, [_row()], NOW)
    assert added == [] and len(state.waiting) == 1 and state.concerns == []


def test_paused_and_closed_rows_are_skipped_and_a_fourth_active_row_is_not_considered():
    """Three active projects are considered. Only one is seated (issue #4913). The fourth is not a candidate."""
    rows = [
        _row(status="paused"),
        _row(status="closed"),
        _row("proj_bbbbbbbbbbbb"),
        _row("proj_cccccccccccc"),
        _row("proj_dddddddddddd"),
        _row("proj_eeeeeeeeeeee"),
    ]
    state, added = open_missing_project_concerns(PrimeStateV1(), rows, NOW)
    refs = {c.event_ref for c in (*state.concerns, *state.waiting)}
    assert len(added) == 1
    assert refs == {"project:proj_bbbbbbbbbbbb"}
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
    old_id = concern_id_for(PID, NOW, set())
    old = _held(PID, concern_id=old_id)
    ended = close_concern(PrimeStateV1(concerns=[old]), old, end="faded", now=NOW, note="faded")
    ended = ended.model_copy(update={"concerns": []})
    assert open_missing_project_concerns(ended, [_row()], NOW)[1] == []  # not on the day it ended: a no would mean nothing
    state, added = open_missing_project_concerns(ended, [_row()], NOW + timedelta(days=1))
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
    cid = concern_id_for(PID, NOW, set())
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
    later = concern_id_for(PID, today, {cid})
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


# --- issue #5263: an id that was already carried out never comes back ---------------------------------------


def _old_id(n: int) -> str:
    """The fixed list before the fix: sha256("project:<id>"), then "#1", "#2"..."""
    ref = event_ref_for(PID)
    return hashlib.sha256((ref if n == 0 else f"{ref}#{n}").encode()).hexdigest()[:16]


def _done(cid, at):
    return PrimeIntentionDoneV1(concern_id=cid, source="project_step", outcome="carried", taken_at=at, closed_at=at,
                                act_id=f"act-{cid}")


def test_an_id_names_its_project_and_the_moment_it_opened():
    a = concern_id_for(PID, NOW, set())
    assert len(a) == 16 and a[:8] == project_half(PID) == _old_id(0)[:8]
    later = concern_id_for(PID, NOW + timedelta(seconds=1), set())
    assert later != a and later[:8] == a[:8]
    assert concern_id_for(PID, NOW, {a}) not in (a, later)
    assert concern_id_for("proj_bbbbbbbbbbbb", NOW, set())[:8] != a[:8]


def test_a_step_can_be_taken_on_after_more_than_20_other_concerns_ended():
    """The concern record keeps 20 ends. The first step's id falls out of it and must not be handed out again."""
    state, [first] = open_missing_project_concerns(PrimeStateV1(), [_row()], NOW)
    done = PrimeIntentionsStateV1(done=[_done(first, NOW)])
    state = close_concern(state, state.concerns[0], end="settled", now=NOW, note="carried")
    state = state.model_copy(update={"concerns": []})
    for i in range(25):
        other = PrimeConcernV1(concern_id=f"{i:016x}", text="x", opened_at=NOW, last_evidence_at=NOW)
        state = close_concern(state, other, end="faded", now=NOW, note="faded")
    state = state.model_copy(update={"concern_record": [
        r.model_copy(update={"published": True}) for r in state.concern_record][-20:]})
    assert first not in {r.concern_id for r in state.concern_record}
    # The same opening moment is the hardest case: only the finished ids keep the old one out.
    state, [again] = open_missing_project_concerns(state, [_row()], NOW, used_ids=set(finished_ids(done)))
    assert again != first
    assert take_on_refusal(again, state, done, NOW, enabled=True) is None


def test_the_live_stuck_concern_is_replaced_on_the_same_tick_and_can_be_taken_on():
    """Live 2026-12-16: the held concern had an id carried on 12-11, and the next id on the old list was carried on
    12-13. Both are finished, so the old list could not free the project."""
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    stuck_id, next_id = _old_id(0), _old_id(1)
    intentions = PrimeIntentionsStateV1(done=[_done(stuck_id, now - timedelta(days=5)),
                                              _done(next_id, now - timedelta(days=3))])
    stuck = PrimeConcernV1(concern_id=stuck_id, text="Ridge map", event_ref=event_ref_for(PID),
                           opened_at=now - timedelta(hours=12), last_evidence_at=now - timedelta(hours=12))
    for lists in ({"concerns": [stuck]}, {"waiting": [stuck]}):
        state = PrimeStateV1(**lists)
        finished = finished_ids(intentions)
        state, ended = end_reused_id_concerns(state, now, finished=finished)
        assert ended == [stuck_id] and state.concerns == [] and state.waiting == []
        assert state.concern_record[-1].end == "displaced" and "already carried out" in state.concern_record[-1].note
        attempted = project_ids_attempted_today(intentions, [_row()], now)
        assert attempted == set()  # ending it uses up no attempt
        state, [fresh] = open_missing_project_concerns(state, [_row()], now, attempted_today=attempted,
                                                       used_ids=set(finished))
        assert fresh not in finished and [c.concern_id for c in state.concerns] == [fresh]
        assert take_on_refusal(fresh, state, intentions, now, enabled=True) is None


def test_only_a_concern_opened_after_its_ids_run_closed_is_ended():
    cid = concern_id_for(PID, NOW, set())
    held = PrimeStateV1(concerns=[_held(PID, concern_id=cid)])
    # Its own run just closed: the concern is older than the close, so it ends the normal way.
    assert end_reused_id_concerns(held, NOW, finished={cid: NOW + timedelta(hours=1)})[1] == []
    assert end_reused_id_concerns(held, NOW, finished={})[1] == []
    earlier = {cid: NOW - timedelta(days=1)}
    assert end_reused_id_concerns(held, NOW, finished=earlier, open_ids={cid})[1] == []
    promise = held.concerns[0].model_copy(update={"event_ref": "turn:abc"})
    assert end_reused_id_concerns(PrimeStateV1(concerns=[promise]), NOW, finished=earlier)[1] == []


def test_an_attempt_under_an_old_id_still_counts_for_the_day():
    today = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    assert _old_id(7) in concern_ids_for(PID)
    for cid in (_old_id(7), concern_id_for(PID, today, set())):
        st = PrimeIntentionsStateV1(done=[_done(cid, today)])
        assert project_ids_attempted_today(st, [_row(), _row("proj_bbbbbbbbbbbb")], today) == {PID}
