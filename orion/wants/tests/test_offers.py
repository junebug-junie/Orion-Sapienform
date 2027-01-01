"""When a held want is offered to Prime (orion/wants/offers.py). Pure."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from orion.wants import offers as wo
from orion.wants.story import HeldWant

T = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
H, D = timedelta(hours=1), timedelta(hours=24)
A, B = "want_aaaaaaaaaaaa", "want_bbbbbbbbbbbb"
WANT = HeldWant(want_id=A, node_ref="orion_want:wantev_aaaaaaaaaaaa", words="a garden with a pond", about=("place:garden",), held_at=T)


def touch(ref, at, want_id=A, label="a conversation: the pond froze", kind="conversation"):
    return {**wo.Touch(want_id, ref, "place:garden", kind, label, at).row(), "written_at": at}


def due(want=WANT, touches=(), marks=(), offers=(), chat=None, now=T + H):
    return wo.due_offer(want, touches=touches, marks=marks, offers=offers, juniper_chat_at=chat, now=now)


def plan(wait_for, at=T + H):
    return replace(WANT, plan_event_id="wantev_bbbbbbbbbbbb", wait_for=wait_for, plan_at=at)


def test_the_ids_are_the_contracts():
    import hashlib

    want = hashlib.sha256(f"{A}|episode:e1".encode()).hexdigest()[:12]
    assert wo.touch_id_for(A, "episode:e1") == f"wanttouch_{want}"
    assert wo.offer_ref(A, "wantoffer_0123456789ab") == f"want:{A}:wantoffer_0123456789ab" and wo.goal_ref(A) == f"want:{A}"


def test_nothing_new_is_no_offer_and_a_touch_is_one():
    assert due() is None
    offer = due(touches=[touch("episode:e1", T + H)])
    assert offer.reason == "touch" and offer.touch_ids == (wo.touch_id_for(A, "episode:e1"),)
    assert offer.label == "a garden with a pond | touched by a conversation: the pond froze"
    assert due(touches=[touch("episode:e1", T - H)]) is None  # from an earlier hold
    assert due(touches=[touch("episode:e1", T + H, want_id=B)]) is None


def test_one_offer_a_day_and_the_later_touches_are_read_together():
    touches = [touch("episode:e1", T + H)]
    first = due(touches=touches)
    made = [first.row(T + 2 * H)]
    assert due(touches=touches, offers=made, now=T + 10 * D) is None  # already read: never news again
    touches += [touch("episode:e2", T + 3 * H), touch("episode:e3", T + 4 * H)]
    assert due(touches=touches, offers=made, now=T + 2 * H + D - timedelta(seconds=1)) is None
    second = due(touches=touches, offers=made, now=T + 2 * H + D)
    assert set(second.touch_ids) == {t["touch_id"] for t in touches[1:]} and second.offer_id != first.offer_id
    assert second.label.endswith("(and 1 more)")


def test_an_offer_of_one_want_does_not_hold_back_another():
    other = replace(WANT, want_id=B)
    made = [due(touches=[touch("episode:e1", T + H)]).row(T + H)]
    assert due(other, touches=[touch("episode:e1", T + H, want_id=B)], offers=made) is not None


def test_a_deferred_bid_is_the_same_offer_again_when_more_touches_come():
    first = due(touches=[touch("episode:e1", T + H)])
    again = due(touches=[touch("episode:e1", T + H), touch("episode:e2", T + 2 * H)], now=T + 3 * H)
    assert again.offer_id == first.offer_id and len(again.touch_ids) == 2


def test_a_touch_marked_not_about_the_want_causes_no_offer_and_the_newest_mark_counts():
    t = touch("episode:e1", T + H)
    no = {"mark_id": "m1", "touch_id": t["touch_id"], "about_this": False, "at": T + H, "stored_at": T + H}
    assert due(touches=[t], marks=[no]) is None
    assert due(touches=[t], marks=[no, {**no, "mark_id": "m2", "about_this": True, "stored_at": T + 2 * H}]) is not None


OWN = [("act", "act:act_1"), ("cite", "prime_thought:act_1"), ("cite", "reading_turn:1"), ("dream", "episode:d"), ("reverie", "episode:r"),
       ("curiosity", "episode:c"), ("link", "episode:e9"), ("diary", "orion_want:e"), ("diary", "finding_bet:1"), ("diary", "a_new_kind:1")]


@pytest.mark.parametrize("kind,own", OWN)
def test_what_orion_made_never_starts_an_offer(kind, own):
    """Prime answers an offer with a thought and an act. If those counted, one want would come back every day, for ever."""
    assert due(touches=[touch(own, T + H, kind=kind)], now=T + 9 * D) is None
    assert due(plan("next_touch"), touches=[touch(own, T + 2 * H, kind=kind)], now=T + 6 * D) is None
    waited = due(plan("next_touch"), touches=[touch(own, T + 2 * H, kind=kind)], now=T + 9 * D)
    assert "a week passed without" in waited.label  # the week brought it back, not Orion's own output
    offer = due(touches=[touch(own, T + H, kind=kind), touch("episode:e1", T + 2 * H)], now=T + 3 * H)
    assert len(offer.touch_ids) == 2 and "the pond froze" in offer.label  # read with the next offer


def test_a_plan_comes_due_and_holds_other_touches_back_until_then():
    old, new = touch("episode:e1", T + H), touch("episode:e2", T + 3 * H)
    for wait in ("next_touch", "juniper_chat", "at:2026-12-21T09:00:00+00:00"):
        assert due(plan(wait, at=T + 2 * H), touches=[old], now=T + 4 * H) is None, wait
    got = due(plan("next_touch", at=T + 2 * H), touches=[old, new], now=T + 4 * H)
    assert got.reason == "plan" and len(got.touch_ids) == 2
    chat = due(plan("juniper_chat"), touches=[old], chat=T + 2 * H, now=T + 4 * H)
    assert chat.reason == "plan" and chat.label.startswith("a garden with a pond | your plan came due: Juniper's next chat turn; touched by ")
    timed = plan("at:2026-12-21T09:00:00+00:00")
    assert due(timed, now=datetime(2026, 12, 21, 8, 59, tzinfo=timezone.utc)) is None
    assert due(timed, now=datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)).label.endswith("your plan came due: 2026-12-21 09:00Z")


def offered(reason, at):
    return {"offer_id": f"o{at}", "want_id": A, "reason": reason, "touch_ids": [], "offered_at": at}


@pytest.mark.parametrize("wait_for", ["juniper_chat", f"at:{(T + 3 * H).isoformat()}"])
def test_a_plan_with_a_moment_does_not_wait_out_the_day(wait_for):
    now, chat = T + 3 * H, T + 2.5 * H
    assert due(plan(wait_for), offers=[offered("touch", T + H)], chat=chat, now=now).reason == "plan"
    two = [offered("plan", T + i * timedelta(minutes=10)) for i in range(2)]
    assert due(plan(wait_for), offers=two, chat=chat, now=now) is not None
    three = [*two, offered("plan", T + H)]
    assert due(plan(wait_for), offers=three, chat=chat, now=now) is None  # wait, offer, wait does not loop
    assert due(plan(wait_for), offers=three, chat=chat, now=T + H + D) is not None  # late, never lost


def test_a_plan_whose_moment_never_comes_is_brought_back_after_a_week_and_says_so():
    for wait_for, words in (("juniper_chat", "Juniper's next chat turn"), ("next_touch", "")):
        armed = plan(wait_for)
        assert due(armed, now=T + H + 7 * D - timedelta(seconds=1)) is None
        offer = due(armed, now=T + H + 7 * D)
        assert offer.reason == "plan" and f"your plan came due: a week passed without {words}" in offer.label
    assert "a week" not in due(plan("juniper_chat"), chat=T + 8 * D, now=T + 9 * D).label  # it came, only late
    far = plan(f"at:{(T + 30 * D).isoformat()}")
    assert due(far, now=T + 20 * D) is None  # a clock time is never early


def test_a_plan_for_the_next_touch_still_waits_out_the_day():
    later = [touch("episode:e1", T + 2 * H)]
    assert due(plan("next_touch"), touches=later, offers=[offered("touch", T + H)], now=T + 3 * H) is None
    assert due(plan("next_touch"), touches=later, offers=[offered("touch", T + H)], now=T + H + D).reason == "plan"


def test_the_label_fits_and_keeps_both_the_words_and_the_cause():
    want = replace(WANT, words="w " * 400, wait_for="next_touch", plan_event_id="wantev_b", plan_at=T)
    label = due(want, touches=[touch("episode:e1", T + H, label="x " * 300)]).label
    assert len(label) <= 200 and label.startswith("w w w") and "your plan came due: the next touch; touched by x x" in label


def test_a_status_repeated_unchanged_is_one_fact_and_an_old_one_is_no_news():
    def row(eid, at, base_at=None):
        return {"event_id": eid, "occurred_at": at, "base_at": base_at}

    fresh = [row("s:broken", T + H, T + H), row("s:broken:at:1", T + 13 * H, T + H), row("s:broken:at:2", T + 25 * H, T + H)]
    assert [r["event_id"] for r in wo.fresh_facts(fresh, T)] == ["s:broken"]
    assert wo.fresh_facts([row("s:old:at:1", T + H, T - 90 * H)], T) == []       # the change itself is older than the rows read
    assert wo.fresh_facts([row("s:old:at:1", T - H), row("s:old:at:2", T + H)], T) == []


def test_back_to_back_camera_sessions_are_one_visit():
    def s(name, minutes):
        return {"event_id": name, "occurred_at": T + timedelta(minutes=minutes)}

    rows = [s("before", -10), s("same", 40), s("new", 200), s("new2", 259), s("later", 319)]
    assert [r["event_id"] for r in wo.fresh_visits(rows, T)] == ["new", "later"]
    # A session stored late turns out to be the start of a visit that is already a touch.
    assert [r["event_id"] for r in wo.fresh_visits(rows, T, known={"new2"})] == ["later"]


@pytest.mark.parametrize("kind,ref", [("conversation", "episode:e"), ("camera", "office_session:s"), ("diary", "faculty_status_changed:pump:1")])
def test_what_came_from_outside_starts_one(kind, ref):
    assert due(touches=[touch(ref, T + H, kind=kind)]).reason == "touch"


def test_every_diary_kind_is_outside_or_orions_own_by_a_choice_somebody_made():
    """A new kind fails here until somebody says which it is."""
    from typing import get_args

    from orion.schemas.temporal_self import TemporalSourceKind

    own = set("""curiosity_run reverie_chain visual_run dream_cycle field_dominance_run attention_loop_raised attention_loop_verdict
      dream_hypothesis expectation_verdict action_outcome visual_deferral gpu_wait metacog_observation consolidation_window_close
      attention_row arousal_transition retro_look reading_turn prime_thought experiment_result dream_day reverie_question intention_close
      day_letter personality_choice goal_episode project_step rhythm_measure finding_bet replica_thought embodied_action
      body_change_review orion_want rest_transition exploration_finding chore letter_chore feeling_transition integration_measure
      choice_sitting expectation_result embodied_roam understanding_version camera_answer pursuit_moment way_moment wonder_sitting look_back_day
      autopilot_turn feeling_noticed mind_change someone_moment with_you_ask feeling_rollup_lane_failed""".split())
    # Not Orion's making, but they start no offer: their words hold people's names, and an offer's label goes to Prime.
    own |= {"name_told", "name_correction", "who_told"}
    assert not own & wo.OUTSIDE_KINDS and own | wo.OUTSIDE_KINDS == set(get_args(TemporalSourceKind))


def test_a_link_to_an_old_record_is_read_with_the_next_offer():
    old = {**touch("episode:old", T - 90 * H, kind="link"), "written_at": T + H}
    assert due(touches=[old], now=T + 2 * H) is None
    assert len(due(touches=[old, touch("episode:e1", T + 2 * H)], now=T + 3 * H).touch_ids) == 2


def test_an_act_begun_or_a_want_still_open_leaves_it_held_and_touchable():
    from orion.wants.story import held_wants

    def e(n, action, at, **kw):
        return {"event_id": f"wantev_{n}", "want_id": A, "action": action, "words": "w", "because": "b", "status": "active", "at": at,
                "stored_at": at, "supersedes_event_id": f"wantev_{n - 1}" if n else None, **kw}

    rows = [e(0, "spoke", T), e(1, "held", T, about=["place:garden"]), e(2, "trying", T + H, expect="ice"), e(3, "still_open", T + 2 * H)]
    for upto in (3, 4):
        [want] = held_wants(rows[:upto])
        assert due(want, touches=[touch("episode:e1", T + 3 * H)], now=T + 4 * H).reason == "touch"
