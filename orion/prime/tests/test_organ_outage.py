"""An organ that stopped working becomes one Prime concern, once (orion/prime/organ_outage.py)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest

from orion.physiology.needs import concern_origin
from orion.prime import organ_outage as oo
from orion.prime.choice import ShownConcern, option_text
from orion.prime.decide import Rule, PrimeDecideStateV1, HeldV1, sweep
from orion.prime.intention import PrimeIntentionsStateV1, adapter_for, can_take_on, make_act
from orion.prime.intention_sources import own_choice
from orion.prime.slots import WAITING_MAX, queue
from orion.prime.state import CONCERN_TEXT_CAP, MAX_CONCERNS, PrimeConcernV1, PrimeStateV1, close_concern, wants_to_think
from orion.prime.thought import _concern_names
from orion.prime.wants import need_of, want_id_of
from orion.schemas.chat_thread import ThreadOutageV1

NOW = datetime(2026, 12, 29, 20, tzinfo=timezone.utc)
ID = UUID("11111111-2222-3333-4444-555555555555")


def outage(hours=1.0, *, closed=None, reason="not_kept", **detail):
    return ThreadOutageV1(outage_id=ID, reason=reason, started_at=NOW - timedelta(hours=hours), closed_at=closed, detail={"messages": 3, **detail})


def report(still=None, *closed):
    return oo.OutageReport(checked_at=NOW, open=still, recently_closed=list(closed))


BROKEN = report(outage())
OVER = report(None, outage(closed=NOW, ended="works_again"))
CID = oo.concern_id(outage())


def full(n=MAX_CONCERNS):
    held = [PrimeConcernV1(concern_id=f"c{i}", text=f"thing {i}", opened_at=NOW - timedelta(hours=20), last_evidence_at=NOW - timedelta(hours=20)) for i in range(n)]
    return PrimeStateV1(concerns=held, last_thought_at=NOW - timedelta(hours=1))


def codes(state):
    return [c.code for c in state.pending_changes]


def wakes(state):
    return wants_to_think(state, NOW, refractory=timedelta(minutes=5))


def test_with_a_free_slot_it_is_held_and_wakes_prime():
    state, told = oo.apply_outage(full(0), BROKEN, NOW, {})
    [c] = state.concerns
    assert (c.concern_id, c.event_ref) == (CID, f"outage:chat_threads:{ID}") and told == {CID: NOW}
    assert codes(state) == ["organ_outage"] and state.pending_changes[0].text == c.text and wakes(state)


def test_with_every_slot_full_it_waits_pushes_nothing_out_and_still_wakes_prime():
    before = full()
    state, _ = oo.apply_outage(before, BROKEN, NOW, {})
    assert state.concerns == before.concerns and [w.concern_id for w in state.waiting] == [CID]
    assert codes(state) == ["organ_outage"] and wakes(state)


def test_ten_ticks_are_one_concern_and_one_change():
    state, told = full(), {}
    for i in range(10):
        state, told = oo.apply_outage(state, BROKEN, NOW + timedelta(minutes=5 * i), told)
    assert len(state.waiting) == 1 and codes(state) == ["organ_outage"]


def test_it_does_not_come_back_once_it_is_gone():
    held, told = oo.apply_outage(full(0), BROKEN, NOW, {})
    later = NOW + timedelta(hours=3)
    dropped = close_concern(held, held.concerns[0], end="dropped", now=later, note="dropped unresolved: not now").model_copy(update={"concerns": [], "pending_changes": []})
    # Prime's own record is short. Sixty more endings later it no longer knows this one.
    forgotten = dropped.model_copy(update={"concern_record": []})
    for state in (dropped, forgotten):
        after, _ = oo.apply_outage(state, BROKEN, later, told)
        assert after == state


def test_the_two_hour_rule_lets_it_go_and_it_stays_gone():
    state, told = oo.apply_outage(full(0), BROKEN, NOW, {})
    later = NOW + timedelta(hours=2)
    shown = PrimeDecideStateV1(held={CID: HeldV1(name="x", opened_at=NOW, shown_at=NOW + timedelta(hours=1))})
    state, _, gone = sweep(state, shown, PrimeIntentionsStateV1(), Rule.of(2), later)
    assert [c.concern_id for c in gone] == [CID] and not state.concerns
    after, _ = oo.apply_outage(state, BROKEN, later, told)
    assert after == state


def test_one_that_fell_off_a_full_waiting_list_does_not_come_back():
    state, told = oo.apply_outage(full(), BROKEN, NOW, {})
    for i in range(WAITING_MAX):
        state = queue(state, PrimeConcernV1(concern_id=f"w{i}", text="other", opened_at=NOW, last_evidence_at=NOW), now=NOW)
    assert CID not in {w.concern_id for w in state.waiting}
    after, _ = oo.apply_outage(state, BROKEN, NOW, told)
    assert after == state


def test_told_just_before_a_restart_and_not_recorded_is_not_told_again():
    state, _ = oo.apply_outage(full(), BROKEN, NOW, {})
    after, told = oo.apply_outage(state, BROKEN, NOW, {})
    assert after == state and CID in told


@pytest.mark.parametrize("hours, opens", [(3, True), (48, True), (49, False)])
def test_an_old_outage_is_no_news(hours, opens):
    state, _ = oo.apply_outage(full(0), report(outage(hours)), NOW, {})
    assert bool(state.concerns) is opens and bool(state.pending_changes) is opens


@pytest.mark.parametrize("start", [full(0), full()], ids=["held", "waiting"])
def test_when_it_is_over_it_closes_as_settled_once(start):
    state, told = oo.apply_outage(start, BROKEN, NOW, {})
    for _ in range(3):
        state, told = oo.apply_outage(state, OVER, NOW, told)
    assert state.concerns == start.concerns and not state.waiting
    [rec] = state.concern_record
    assert (rec.concern_id, rec.end) == (CID, "settled") and rec.note.startswith("settled: ")
    assert codes(state) == ["organ_outage", "organ_recovered"] and "work again" in state.pending_changes[-1].text


def test_the_end_of_one_that_was_let_go_is_not_news():
    state = full()
    assert oo.apply_outage(state, OVER, NOW, {CID: NOW})[0] == state


@pytest.mark.parametrize("ended, words", [("switched_off", "were switched off"), ("became_other", "another problem with conversation threads"), ("not_seen", "seen nothing go right"), (None, "seen nothing go right")])
def test_works_again_is_said_only_when_it_does(ended, words):
    state, told = oo.apply_outage(full(0), BROKEN, NOW, {})
    state, _ = oo.apply_outage(state, report(None, outage(closed=NOW, ended=ended)), NOW, told)
    assert words in state.pending_changes[-1].text and "work again" not in state.pending_changes[-1].text


def test_a_failed_read_changes_nothing():
    state, told = oo.apply_outage(full(0), BROKEN, NOW, {})
    assert oo.apply_outage(state, None, NOW, told) == (state, told)


@pytest.mark.parametrize("reason", ["no_receipt", "block_unread", "not_kept", "too_hot"])
def test_the_words_fit_and_are_in_nobodys_voice(reason):
    text = oo.concern_text(outage(reason=reason, messages=12345))
    assert len(text) <= CONCERN_TEXT_CAP and not {"I", "my", "me", "My"} & set(text.replace(".", " ").split())


def test_every_reader_of_a_ref_takes_this_one():
    """It goes to the general take-on, and none of the readers that look inside a ref takes it for a want, a need or another kind."""
    c = oo.apply_outage(full(0), BROKEN, NOW, {})[0].concerns[0]
    assert adapter_for(c.event_ref) is own_choice and can_take_on(c)
    assert want_id_of(c.event_ref) is None and need_of(c.event_ref) is None
    assert make_act(CID, source=own_choice.SOURCE, horizon_sec=60.0, event_ref=c.event_ref).goal_ref is None
    assert concern_origin(c) == "event:outage"
    assert option_text(ShownConcern(c.concern_id, c.text, c.event_ref, None)).startswith("Conversation threads have stopped")
    names, short = _concern_names([c])
    assert names[c.event_ref] == CID and short[f"chat_threads:{ID}"] == CID
    order = own_choice.adapt(c.event_ref, {"concern_text": c.text}, why="to see what is wrong", now=NOW)
    assert c.text in order.prompt and "the quoted words are all I have to go on" in order.prompt
