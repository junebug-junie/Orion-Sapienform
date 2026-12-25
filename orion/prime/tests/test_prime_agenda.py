"""The rules of the work agenda (orion/prime/agenda.py, issue #5158). Each test fails if its rule is taken out."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.exploration.direction import direction_for, look_names
from orion.exploration.findings import source_keys
from orion.prime import agenda as ag
from orion.prime import hunger as hg
from orion.prime import presence
from orion.prime.state import PrimeStateV1
from orion.prime.wake import AGENDA_CODES, change, split_wake, wake_fields, wake_note
from orion.schemas.agenda import (CLOSED_ITEMS_MAX, DIRECTIONS_MAX, LOOKS_OPEN_MAX, OPEN_ITEMS_MAX, REFUSALS_MAX, SUPPORTS_MAX, THREADS_MAX,
                                  AgendaAnswerV1, AgendaFindingV1, CommissionedLookReportV1, CommissionedLookV1, PrimeAgendaV1)

T0 = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)
H = timedelta(hours=1)
HELD = {"want:charger"}


def finding(fid, things=("want:charger",), **kw):
    base = dict(finding_id=fid, kind="connection", things=list(things), evidence_refs=[f"rec:{fid}"], upstream=f"rec:{fid}",
                source_keys=[f"rec:{fid}"], linked_refs=[], hub_things=[], chain_id=f"chain-{fid}", started_by_prime=False, names_prime_act=None,
                measure=1.0, found_at=T0, label=f"finding {fid}", start_ref="want:charger", domain="memory")
    if kw.get("kind") == "deviation":
        base |= dict(names_prime_act=False, region_id="region:dock", region_status="changed", surprise_kind="kl", surprise_nats=3.0,
                     independent=True, acts_checked=4)
    return AgendaFindingV1(**{**base, **kw})


def admit(*found, a=None, held=HELD, now=T0):
    return ag.admit(a or ag.new_agenda(now), found, held=held, now=now)


def item(a, fid):
    return next(i for i in a.items if i.finding_id == fid)


def thread(a, fid):
    return next(t for t in a.threads if t.thread_id == item(a, fid).thread_id)


def say(a, action, t=None, *, now=T0, shown=True, **kw):
    ans = AgendaAnswerV1(action=action, at=now, by=kw.pop("by", "prime"), thread_id=t.thread_id if t else None, **kw)
    seen = dict(shown_threads=[x.thread_id for x in a.threads], shown_items=[i.item_id for i in a.items]) if shown is True else shown
    return ag.answer(a, [ans], now=now, **seen)


# --- joining the agenda


def test_only_what_the_rule_names_joins_and_the_rest_waits_for_a_new_one_that_touches_it():
    a = admit(finding("off", ["project:x"]), finding("dev", ["region:dock"], kind="deviation"),
              finding("con", ["m:1", "m:2"], kind="contradiction"), finding("asked", ["m:3"], request_id="r1"), finding("held"),
              finding("by_link", ["m:4"], linked_refs=["want:charger"]))
    assert {i.finding_id for i in a.items} == {"dev", "con", "asked", "held", "by_link"}
    later = T0 + H
    off = finding("off", ["project:x"])
    same = ag.admit(a, [off], held=HELD | {"project:x"}, now=later)
    assert "off" not in {i.finding_id for i in same.items}  # nothing new touches it
    a = ag.admit(a, [off, finding("new", ["project:x", "want:charger"], found_at=later)], held=HELD, now=later)
    assert {"off", "new"} <= {i.finding_id for i in a.items}


def test_a_finding_joins_through_another_open_one_whatever_their_order():
    a = admit(finding("first", ["project:x"]), finding("second", ["project:x", "want:charger"], found_at=T0 + H), now=T0 + H)
    assert {i.finding_id for i in a.items} == {"first", "second"}


def test_the_same_page_read_again_changes_nothing_and_an_answered_one_does_not_come_back():
    page = [finding("a")]
    a = admit(*page)
    again = ag.admit(a, page, held=HELD, now=T0 + H)
    assert again.seq == a.seq and again.items == a.items
    a, _ = say(a, "set_aside", thread(a, "a"), reason="known")
    for hours in (1, 47, 71):
        a = ag.refresh(a, regions={}, held=HELD, now=T0 + hours * H)
        new = finding(f"n{hours}", found_at=T0 + hours * H)
        a = ag.admit(a, [*page, new], held=HELD, now=T0 + hours * H)
        assert all(i.outcome == "set_aside" for i in a.items if i.finding_id == "a")
        assert a.items_opened == 1 + (1, 47, 71).index(hours) + 1


def test_a_finding_stored_late_is_still_new():
    a = admit(finding("x", found_at=T0 + H), now=T0 + H)
    a = ag.admit(a, [finding("x", found_at=T0 + H), finding("late", found_at=T0 + H / 2), finding("tie", found_at=T0 + H)], held=HELD, now=T0 + 2 * H)
    assert {i.finding_id for i in a.items} == {"x", "late", "tie"}


def test_what_was_found_before_a_long_pause_is_not_lost():
    a = admit(finding("a"))
    a = ag.admit(a, [finding("b", found_at=T0 + H)], held=HELD, now=T0 + 200 * H)
    assert item(a, "b").state == "open"


def test_a_cap_never_makes_an_old_finding_new(monkeypatch):
    page = [finding(f"f{n}", [f"t:{n}"], kind="contradiction", found_at=T0 + n * timedelta(minutes=1)) for n in range(OPEN_ITEMS_MAX + CLOSED_ITEMS_MAX + 40)]
    a = admit(*page, now=T0 + 12 * H)
    assert a.dropped["closed_items"] == 40
    again = ag.admit(a, page, held=HELD, now=T0 + 13 * H)
    assert (again.seq, again.items_opened) == (a.seq, len(page))
    monkeypatch.setattr(ag, "LOOKED_AT_MAX", 10)
    short = ag.refresh(a, regions={}, held=HELD, now=T0 + 13 * H)
    assert len(short.joined) == 10 and short.dropped["looked_at"] == len(page) - 10
    assert ag.admit(short, page, held=HELD, now=T0 + 14 * H).items_opened == len(page)


# --- threads


def test_a_hub_is_never_a_reason_to_join():
    hub = dict(hub_things=["referent:juniper"])
    a = admit(finding("a", ["referent:juniper", "m:1"], **hub, kind="contradiction"),
              finding("b", ["referent:juniper", "m:2"], **hub, kind="contradiction"), held={"referent:juniper"})
    assert thread(a, "a").thread_id != thread(a, "b").thread_id and "referent:juniper" not in thread(a, "a").core_refs
    assert admit(finding("c", ["referent:juniper"], **hub), held={"referent:juniper"}).items == []


def test_threads_do_not_chain_through_a_later_findings_things():
    a = admit(finding("a", ["t:1"], kind="contradiction"), finding("b", ["t:1", "t:2"], found_at=T0 + H), finding("c", ["t:2", "t:3"], found_at=T0 + 2 * H))
    assert thread(a, "a").thread_id == thread(a, "b").thread_id != thread(a, "c").thread_id
    assert thread(a, "a").core_refs == ["t:1"]


def test_several_threads_fit_the_most_shared_refs_wins_then_the_oldest():
    a = admit(finding("one", ["t:1"], kind="contradiction"), finding("two", ["t:2", "t:3"], kind="contradiction", found_at=T0 + H))
    more = ag.admit(a, [finding("x", ["t:1", "t:2", "t:3"], found_at=T0 + 2 * H)], held=(), now=T0)
    assert thread(more, "x").thread_id == thread(a, "two").thread_id
    tie = ag.admit(a, [finding("y", ["t:1", "t:2"], found_at=T0 + 2 * H)], held=(), now=T0)
    assert thread(tie, "y").thread_id == thread(a, "one").thread_id


def test_a_full_thread_takes_no_more():
    a = admit(*[finding(f"f{n}", ["t:1", "want:charger"]) for n in range(SUPPORTS_MAX + 1)])
    assert sorted(len(t.supports) for t in a.threads) == [1, SUPPORTS_MAX]
    PrimeAgendaV1.model_validate_json(a.model_dump_json())


# --- support


def test_two_findings_with_one_source_are_one_support_and_two_sources_ripen():
    one = admit(finding("a", source_keys=["chat:1", "s:9"]), finding("b", source_keys=["chat:2", "s:9"]))
    assert thread(one, "a").support_count == 1 and thread(one, "a").state == "forming"
    up = admit(finding("a", upstream="u:1"), finding("b", upstream="u:1"))
    assert thread(up, "a").support_count == 1
    two = admit(finding("a"), finding("b"))
    assert (thread(two, "a").support_count, thread(two, "a").state, thread(two, "a").ripe_reason) == (2, "ripe", "thread:support")
    linked = admit(finding("a", source_keys=["s:1"]), finding("b", source_keys=["s:2"]), finding("c", source_keys=["s:1", "s:2"]))
    assert thread(linked, "a").support_count == 1


@pytest.mark.parametrize("kw, why", [
    (dict(started_by_prime=True), "started_by_prime"), (dict(kind="deviation", names_prime_act=True), "names_prime_act"),
    (dict(kind="deviation", independent=False), "not_independent"), (dict(kind="deviation", independent=None), "grading_unknown"),
    (dict(kind="deviation", acts_checked=0), "nothing_checked"), (dict(kind="deviation", acts_checked=None), "grading_unknown"),
    (dict(kind="deviation", names_prime_act=None), "grading_unknown"), (dict(kind="deviation"), None), ({}, None)])
def test_what_adds_no_support(kw, why):
    a = admit(finding("a"), finding("b", ["want:charger"], **kw))
    assert thread(a, "b").supports[1].no_support == why
    assert thread(a, "b").state == ("forming" if why else "ripe")


def test_a_grading_record_that_was_missing_counts_once_it_is_there():
    a = admit(finding("a"), finding("b", kind="deviation", names_prime_act=None))
    assert thread(a, "b").state == "forming"
    a = ag.admit(a, [finding("a"), finding("b", kind="deviation")], held=HELD, now=T0 + H)
    assert thread(a, "b").ripe_reason == "thread:support"


def test_one_constant_decides_whether_a_change_with_nothing_to_check_may_wake_prime(monkeypatch):
    assert ag.UNCHECKED_MAY_WAKE_PRIME is False
    unchecked = finding("b", kind="deviation", acts_checked=0)
    assert ag.hunger_grading(True, 0) == ag.hunger_grading(True, None) == {"independent": False, "independent_unchecked": True}
    assert ag.hunger_grading(True, 3) == {"independent": True} and ag.hunger_grading(False, 0) == {"independent": False}
    assert ag.hunger_grading(None, 0) == {"independent": None}
    monkeypatch.setattr(ag, "UNCHECKED_MAY_WAKE_PRIME", True)
    assert ag.no_support(unchecked) is None and ag.hunger_grading(True, 0) == {"independent": True}


def test_source_keys_hold_everything_that_fed_the_evidence():
    fed = [("chat:b", "turn:1"), ("mem:z", "chat:b"), ("other:1", "other:2")]
    assert set(source_keys(["mem:z"], fed, "up:1", cap=50)) == {"mem:z", "chat:b", "turn:1", "up:1"}
    # The one name differs with what each finding's work has read, so a name alone would miss that both rest on turn:1.
    assert set(source_keys(["mem:z"], fed, "u:1", cap=50)) & set(source_keys(["aaa:1"], [("aaa:1", "turn:1")], "u:2", cap=50)) == {"turn:1"}
    assert source_keys(["mem:z"], fed, "up:1", cap=2) == ["up:1", "mem:z"]


# --- ripe, and ripe again


def test_a_contradiction_ripens_only_when_a_side_bears_on_something_held():
    c = dict(kind="contradiction")
    assert thread(admit(finding("c", ["m:1", "m:2"], **c)), "c").state == "forming"
    a = admit(finding("c", ["m:1", "m:2"], linked_refs=["want:charger"], **c))
    t = thread(a, "c")
    assert (t.ripe_reason, t.contradiction, t.support_count) == ("thread:contradiction", "c", 1)
    assert thread(admit(finding("c", ["want:charger"], started_by_prime=True, **c)), "c").state == "forming"
    later = ag.refresh(admit(finding("c", ["m:1", "m:2"], **c)), regions={}, held={"m:2"}, now=T0 + H)
    assert thread(later, "c").state == "ripe"  # Orion came to hold it afterwards
    quiet = admit(finding("c", ["m:1", "m:2"], **c))
    kept, _ = say(quiet, "keep", quiet.threads[0], by="juniper")
    assert thread(ag.refresh(kept, regions={}, held={"m:2"}, now=T0 + H), "c").state == "ripe"


def test_a_thread_taken_up_is_ripe_again_only_on_something_new():
    a = admit(finding("a"), finding("b"))
    t = thread(a, "a")
    a = ag.take_up(a, [t.thread_id], shown_at=T0, now=T0 + H)
    assert thread(a, "a").state == "taken_up" and thread(a, "a").ripe_at is None
    assert ag.ripe_threads(ag.refresh(a, regions={}, held=HELD, now=T0 + 2 * H)) == []
    same = ag.admit(a, [finding("c", source_keys=["rec:a"], found_at=T0 + 2 * H)], held=HELD, now=T0 + 2 * H)
    assert thread(same, "c").state == "taken_up"  # the same source again
    new = ag.admit(a, [finding("d", found_at=T0 + 2 * H)], held=HELD, now=T0 + 2 * H)
    assert thread(new, "d").ripe_reason == "thread:support"
    # One that shows two seen supports were one, and then a source of its own: the number is 2 as before, and it is still new.
    one = ag.admit(a, [finding("m", source_keys=["rec:a", "rec:b"], found_at=T0 + 2 * H)], held=HELD, now=T0 + 2 * H)
    assert (thread(one, "a").support_count, thread(one, "a").state) == (1, "taken_up")
    assert thread(ag.admit(one, [finding("d", found_at=T0 + 3 * H)], held=HELD, now=T0 + 3 * H), "a").state == "ripe"
    against = ag.admit(a, [finding("e", kind="contradiction", source_keys=["rec:a"], found_at=T0 + 2 * H)], held=HELD, now=T0 + 2 * H)
    assert thread(against, "e").ripe_reason == "thread:contradiction"


def test_a_contradiction_prime_has_seen_wakes_them_once():
    c = dict(kind="contradiction", source_keys=["s:1"])
    a = admit(finding("c", **c))
    a = ag.refresh(ag.take_up(a, [a.threads[0].thread_id], shown_at=T0, now=T0), regions={}, held=HELD, now=T0 + H)
    assert a.threads[0].state == "taken_up" and a.threads[0].contradiction == "c"
    a = ag.admit(a, [finding("d", found_at=T0 + H, **c)], held=HELD, now=T0 + H)
    assert (a.threads[0].ripe_reason, a.threads[0].contradiction) == ("thread:contradiction", "d")


def test_what_joined_while_prime_was_thinking_is_not_taken_up():
    a = admit(finding("a"), finding("b"))
    a = ag.admit(a, [finding("c", found_at=T0 + H)], held=HELD, now=T0 + H)
    a = ag.take_up(a, [thread(a, "a").thread_id], shown_at=T0 + H / 2, now=T0 + 2 * H)
    assert thread(a, "a").state == "ripe"


def test_the_longest_wait_goes_first():
    a = admit(finding("a", ["m:1"], kind="contradiction"), held={"m:1"})
    a = ag.admit(a, [finding("b", ["m:2"], kind="contradiction", found_at=T0 + H)], held={"m:2"}, now=T0 + H)
    assert [t.core_refs for t in ag.ripe_threads(a)] == [["m:1"], ["m:2"]]


# --- waking


def test_eight_agenda_thoughts_in_any_24_hours_on_a_list_of_their_own():
    a, state = admit(finding("a"), finding("b")), PrimeStateV1()
    for n in range(8):
        assert ag.pick_agenda_wake(state, a, T0 + n * H, wakes=True, body="idle") is not None
        state = hg.note_thought(state, T0 + n * H, None, agenda=True)
    assert state.needs.thoughts_at == [] and not hg.budget_spent(state.needs, T0 + 8 * H, 1)
    assert ag.pick_agenda_wake(state, a, T0 + 8 * H, wakes=True, body="idle") is None and ag.ripe_threads(a)  # the ninth waits
    assert ag.pick_agenda_wake(state, a, T0 + 24 * H, wakes=True, body="idle") is not None
    assert len(hg.prune(state, T0 + 25 * H).agenda_thoughts_at) == 6
    assert hg.note_thought(state, T0, None).agenda_thoughts_at == state.agenda_thoughts_at


@pytest.mark.parametrize("kw", [dict(wakes=False, body="idle"), dict(wakes=True, body="strained"), dict(wakes=True, body="unknown")])
def test_a_setting_or_the_body_holds_an_agenda_wake(kw):
    assert ag.pick_agenda_wake(PrimeStateV1(), admit(finding("a"), finding("b")), T0, **kw) is None


def test_the_agenda_is_the_last_road_and_every_other_ripe_thread_is_listed():
    a = admit(finding("a"), finding("b"), finding("c", ["m:1"], kind="contradiction"), held={*HELD, "m:1"})
    threads = ag.ripe_threads(a)
    assert {t.ripe_reason for t in threads} == {"thread:support", "thread:contradiction"} <= AGENDA_CODES
    f = wake_fields([], threads=threads)
    assert (f["wake_road"], f["wake_reason"], f["wake_ref"]) == ("agenda", threads[0].ripe_reason, f"thread:{threads[0].thread_id}")
    assert [x["ref"] for x in f["wake_also"]] == [f"thread:{threads[1].thread_id}"]
    assert split_wake("woke: two findings" + wake_note(f)) == ("woke: two findings", f)
    waiting = change("x", code="act_settled", ref="act:1", at=T0)
    need = SimpleNamespace(name="surprise", ref="experience:1", key="surprise:1")
    assert wake_fields([waiting], threads=threads)["wake_road"] == "change"
    assert wake_fields([waiting], woke_need=need, threads=threads)["wake_road"] == "hunger"
    assert len(wake_fields([waiting], woke_need=need, threads=threads)["wake_also"]) == 3


def test_a_ripe_thread_raises_gathering_until_none_is_left():
    s = presence.first(T0, 15.0)
    up = presence.step(s, T0 + H, off=False, thought=None, body="idle", ripe=["thread:a"])
    assert (up.activation, up.reason, up.cause_ref) == ("gathering", "thread_ripe", "thread:a")
    assert presence.step(s, T0 + H, off=False, thought=None, body="strained", ripe=["thread:a"]).activation == "low_activity"
    held = presence.step(up, T0 + 2 * H, off=False, thought=None, body="strained", ripe=["thread:a"])
    assert held.reason == "body_holds_down"
    assert presence.step(held, T0 + 3 * H, off=False, thought=None, body="idle", ripe=["thread:a"]).reason == "body_clear"
    down = presence.step(up, T0 + 2 * H, off=False, thought=None, body="idle")
    assert (down.activation, down.reason) == ("low_activity", "threads_settled")
    ended = presence.step(presence.step(up, T0 + 2 * H, off=False, thought="prime_thought:1", body="idle", ripe=["thread:a"]),
                          T0 + 3 * H, off=False, thought=None, body="idle", ripe=["thread:b"])
    assert (ended.reason, ended.cause_ref) == ("thought_ended", "thread:b")
    assert presence.step(ended, T0 + 4 * H, off=False, thought=None, body="idle").reason == "threads_settled"


# --- expiry


def test_an_item_expires_at_72_hours_with_its_reason_and_its_thread_closes():
    a = admit(finding("a"), finding("b"))
    assert item(ag.refresh(a, regions={}, held=(), now=T0 + 72 * H - timedelta(seconds=1)), "a").state == "open"
    a = ag.refresh(a, regions={}, held=(), now=T0 + 72 * H)
    assert (item(a, "a").state, item(a, "a").outcome, item(a, "a").reason) == ("expired", "expired", "no answer in 72 h")
    assert a.threads[0].state == "closed" and a.threads[0].support_count == 0 and not ag.ripe_threads(a)
    assert ag.refresh(a, regions={}, held=(), now=T0 + 119 * H).items and not ag.refresh(a, regions={}, held=(), now=T0 + 121 * H).items


@pytest.mark.parametrize("regions, state", [({"region:dock": "changed"}, "open"), ({"region:dock": "unread"}, "open"), (None, "open"),
                                            ({"region:dock": "stable"}, "expired"), ({}, "expired")])
def test_a_region_that_is_still_changed_or_could_not_be_read_does_not_expire(regions, state):
    a = admit(finding("d", ["region:dock"], kind="deviation"))
    assert item(ag.refresh(a, regions=regions, held=(), now=T0 + 100 * H), "d").state == state


def test_clocks_stop_while_presence_is_off():
    a = admit(finding("a"))
    late = admit(finding("a"), now=T0 - 80 * H)
    back = ag.stop_agenda_clocks(a, T0 + 10 * H, T0 + 110 * H)
    assert item(back, "a").due_at == T0 + 172 * H and item(back, "a").rev == 2
    assert item(ag.refresh(back, regions={}, held=(), now=T0 + 171 * H), "a").state == "open"
    assert item(ag.stop_agenda_clocks(late, T0, T0 + 5 * H), "a").due_at == T0 - 8 * H  # over before the pause: it stays over
    a, _ = say(a, "keep", a.threads[0])
    assert ag.stop_agenda_clocks(a, T0 + 10 * H, T0 + 110 * H).threads[0].due_at == T0 + 172 * H
    # An answer of Juniper's while Prime is OFF: it ends nothing by time, and a keep starts its own 72 h then.
    two = ag.admit(a, [finding("z", ["z:1"], kind="contradiction", found_at=T0 + H)], held=(), now=T0 + H)
    off, _ = say(two, "keep", thread(two, "z"), by="juniper", now=T0 + 80 * H)
    assert thread(off, "a").state != "closed"
    back = ag.stop_agenda_clocks(off, T0 + 10 * H, T0 + 90 * H)
    assert (thread(back, "a").due_at, thread(back, "z").due_at) == (T0 + 152 * H, T0 + 162 * H)
    b, _ = ag.commission(a, LOOK, T0)
    assert ag.stop_agenda_clocks(b, T0 + 10 * H, T0 + 110 * H).looks[0].due_at == T0 + 172 * H


# --- answers


def test_keep_holds_the_thread_open_and_set_aside_takes_the_support_away():
    a = admit(finding("a"), finding("b"))
    kept, refused = say(a, "keep", thread(a, "a"))
    assert not refused and {i.outcome for i in kept.items} == {"kept"} and kept.threads[0].state == "ripe"
    kept = ag.refresh(kept, regions={}, held=(), now=T0 + 71 * H)
    assert kept.threads[0].state != "closed"
    joined = ag.admit(kept, [finding("c", found_at=T0 + 71 * H)], held=(), now=T0 + 71 * H)  # only the kept thread holds its thing
    assert thread(joined, "c").thread_id == kept.threads[0].thread_id
    assert ag.refresh(kept, regions={}, held=(), now=T0 + 73 * H).threads[0].state == "closed"
    aside, _ = say(a, "set_aside", thread(a, "a"), item_ids=[item(a, "a").item_id], reason="this is the dock", avoid_refs=["want:charger"],
                   prefer_refs=["referent:dock"])
    t = thread(aside, "b")
    assert (t.state, t.support_count) == ("forming", 1) and item(aside, "a").prime_answer == "set_aside" and item(aside, "b").state == "open"
    d = aside.directions[-1]
    assert (d.avoid_refs, d.prefer_refs, d.finding_ids) == (["want:charger"], ["referent:dock"], ["a"]) and "want:charger" in d.applies_to
    assert item(aside, "a").rev == 2


def test_accept_is_only_for_a_region_that_changed():
    a = admit(finding("d", ["region:dock"], kind="deviation"), finding("e", ["region:dock"]))
    ok, refused = say(a, "accept", thread(a, "d"))
    assert not refused and item(ok, "d").outcome == "accepted" and item(ok, "e").state == "open"
    assert thread(ok, "d").supports[0].no_support == "accepted"
    b = admit(finding("a"))
    assert say(b, "accept", b.threads[0])[1]


def test_a_split_pair_is_joined_again_only_on_new_evidence():
    a = admit(finding("a", ["want:charger", "m:1"]), finding("b"))
    whole = thread(a, "a")
    cut, refused = say(a, "split", whole, item_ids=[item(a, "b").item_id], reason="two matters")
    one, two = thread(cut, "a"), thread(cut, "b")
    assert not refused and one.thread_id != two.thread_id and one.support_count == two.support_count == 1
    assert one.state == two.state == "forming" and two.core_refs == ["want:charger"]
    _, refused = say(cut, "join", one, with_thread_id=two.thread_id)
    assert "neither has new evidence" in refused[0].why
    _, refused = say(cut, "join", two, with_thread_id=one.thread_id)
    assert refused
    again = ag.admit(cut, [finding("c", found_at=T0 + H, source_keys=["rec:a"], evidence_refs=["rec:a"], upstream="rec:a")], held=HELD, now=T0 + H)
    assert say(again, "join", thread(again, "a"), with_thread_id=thread(again, "b").thread_id)[1]  # a finding, but on the same evidence
    new = ag.admit(cut, [finding("d", found_at=T0 + H)], held=HELD, now=T0 + H)
    done, refused = say(new, "join", thread(new, "a"), with_thread_id=thread(new, "b").thread_id)
    assert not refused and len({i.thread_id for i in done.items}) == 1 and not thread(done, "a").no_join


def test_a_split_outlives_a_join_with_a_third_thread():
    same = dict(source_keys=["rec:a"], evidence_refs=["rec:a"], upstream="rec:a")  # what "a" rests on too: the cut is between two threads
    a = admit(finding("a"), finding("b"), finding("z", ["z:1"], kind="contradiction", **same))
    a, _ = say(a, "split", thread(a, "a"), item_ids=[item(a, "b").item_id])
    a, refused = say(a, "join", thread(a, "z"), with_thread_id=thread(a, "b").thread_id)
    assert not refused and [c.thread_id for c in thread(a, "a").no_join] == [thread(a, "z").thread_id]
    assert {c.thread_id for c in thread(a, "z").no_join} == {thread(a, "a").thread_id}


def test_joining_two_single_supports_ripens_unless_prime_has_seen_both():
    a = admit(finding("a", ["m:1"], kind="deviation"), finding("b", ["m:2"], kind="deviation"))
    pair = dict(with_thread_id=thread(a, "b").thread_id)
    joined, _ = say(a, "join", thread(a, "a"), **pair)
    assert thread(joined, "a").ripe_reason == "thread:support" and set(thread(joined, "a").core_refs) == {"m:1", "m:2"}
    seen = ag.take_up(a, [t.thread_id for t in a.threads], shown_at=T0, now=T0)
    assert thread(say(seen, "join", thread(seen, "a"), **pair)[0], "a").state == "taken_up"


def test_answers_touch_only_what_the_frame_showed_and_a_refused_one_is_kept():
    a = admit(finding("a"), finding("b"))
    t, (one, two) = a.threads[0], [i.item_id for i in a.items]
    same, refused = say(a, "keep", t, shown=dict(shown_threads=[], shown_items=[one, two]))
    assert refused[0].why == "a thread it was not shown" and same.items == a.items and same.refused[-1] == refused[0]
    _, refused = say(a, "set_aside", t, reason="x", item_ids=[two], shown=dict(shown_threads=[t.thread_id], shown_items=[one]))
    assert refused[0].why == "an item it was not shown"
    part, refused = say(a, "set_aside", t, reason="x", shown=dict(shown_threads=[t.thread_id], shown_items=[one]))
    assert not refused and [i.state for i in part.items] == ["answered", "open"]
    open_to_all, refused = say(a, "keep", t, by="juniper", shown=dict(shown_threads=None, shown_items=None))
    assert not refused and open_to_all.items[0].prime_answer is None and open_to_all.items[0].direction.by == "juniper"


def test_a_join_answers_only_the_items_it_was_shown():
    a = admit(finding("a", ["m:1"], kind="contradiction"), finding("b", ["m:2"], kind="contradiction"), finding("new", ["m:2"], kind="contradiction"))
    seen = dict(shown_threads=[t.thread_id for t in a.threads], shown_items=[item(a, "a").item_id, item(a, "b").item_id])
    done, refused = say(a, "join", thread(a, "a"), with_thread_id=thread(a, "b").thread_id, shown=seen)
    assert not refused and item(done, "new").thread_id == item(done, "a").thread_id and item(done, "new").prime_answer is None
    assert item(done, "b").prime_answer == "join"


def test_a_split_leaves_something_live_on_the_side_that_stays():
    a = admit(finding("a"), finding("b"))
    a, _ = say(a, "set_aside", a.threads[0], item_ids=[item(a, "a").item_id], reason="x")
    assert "each side" in say(a, "split", a.threads[0], item_ids=[item(a, "b").item_id])[1][0].why


def test_answers_that_make_no_sense_change_nothing():
    a = admit(finding("a"), finding("b"))
    t, ids = a.threads[0], [i.item_id for i in a.items]
    for action, kw in (("set_aside", {}), ("stop", {}), ("narrow", {}), ("split", dict(item_ids=ids)), ("split", {}), ("join", {}),
                       ("join", dict(with_thread_id=t.thread_id)), ("keep", dict(prefer_refs=["x:1"], avoid_refs=["x:1"])), ("keep", dict(item_ids=["no"]))):
        after, refused = say(a, action, t, **kw)
        assert len(refused) == 1 and after.items == a.items and after.threads == a.threads and after.directions == [], (action, kw)
    gone, _ = say(a, "set_aside", t, reason="done")
    assert say(gone, "keep", t)[1][0].why == "that thread is not open any more"
    assert say(a, "keep")[1][0].why == "it names no thread"


def test_work_that_closed_unanswered_stays_unanswered():
    a = admit(finding("a"))
    a = ag.admit(a, [finding("a", chain_closed=True)], held=HELD, now=T0 + H)
    assert item(a, "a").prime_answer == "none_before_close" and item(a, "a").rev == 2
    a, _ = say(a, "keep", a.threads[0])
    assert item(a, "a").prime_answer == "none_before_close" and item(a, "a").direction.action == "keep"


def test_a_stop_names_the_work_and_never_the_start():
    a = admit(finding("a"))
    a, refused = say(a, "stop", a.threads[0], reason="enough")
    assert not refused and a.directions[-1].applies_to == ["work_chain:chain-a"] and item(a, "a").state == "open"


# --- looks Prime asks for

LOOK = CommissionedLookV1(request_id="r1", start_ref="referent:dock", domain="memory", why="where is the dock", asked_at=T0, thought_id="t1")


def test_a_commissioned_look_from_the_question_to_its_end():
    a, why = ag.commission(ag.new_agenda(T0), LOOK, T0)
    assert why is None and a.items[0].owner == "orion-explorer" and a.looks[0].due_at == T0 + 72 * H
    assert ag.commission(a, LOOK, T0)[1] and ag.commission(a, LOOK.model_copy(update={"request_id": "r2"}), T0)[1]
    assert ag.commission(ag.new_agenda(T0), LOOK.model_copy(update={"prefer_refs": ["x:1"], "avoid_refs": ["x:1"]}), T0)[1]
    assert ag.commission(ag.new_agenda(T0), LOOK.model_copy(update={"thread_id": "gone"}), T0)[1] == "that thread is not open any more"
    a = ag.hear_looks(a, [CommissionedLookReportV1(request_id="r1", state="admitted", work_id="w", chain_id="c9", at=T0)], T0)
    a, refused = say(a, "stop", reason="enough", applies_to=["prime_request:r1"])
    assert not refused and a.directions[-1].applies_to == ["work_chain:c9", "prime_request:r1"]
    done = CommissionedLookReportV1(request_id="r1", state="done", at=T0 + H)
    ended = ag.hear_looks(a, [done], T0 + H)
    assert (ended.items[0].state, ended.items[0].outcome, ended.items[0].prime_answer) == ("closed", "done", "stop")
    assert ag.hear_looks(ended, [done], T0 + 2 * H).seq == ended.seq
    quiet, _ = ag.commission(ag.new_agenda(T0), LOOK, T0)
    assert ag.hear_looks(quiet, [done], T0 + H).items[0].prime_answer == "none_before_close"
    lost = ag.refresh(quiet, regions={}, held=(), now=T0 + 72 * H)
    assert (lost.looks[0].state, lost.items[0].reason) == ("expired", "no end heard in 72 h")


def test_a_look_for_a_thread_goes_by_what_was_said_about_that_thread_before_it():
    """The usual case is one thought: it answers the thread and asks for a look there (tests/test_prime_closed_loop_postgres.py)."""
    a = admit(finding("a"), finding("z", ["m:9"], kind="contradiction"))
    a, _ = say(a, "keep", thread(a, "a"), avoid_refs=["m:2"])
    a, _ = say(a, "stop", thread(a, "a"), reason="enough for today")
    a, _ = say(a, "keep", thread(a, "z"), avoid_refs=["m:3"])
    named = lambda t: ag.commission(a, LOOK.model_copy(update={"thread_id": t}), T0)[0]  # noqa: E731
    told = direction_for(named(thread(a, "a").thread_id), look_names(LOOK.start_ref, request_id="r1"))
    assert set(told.avoid) == {"m:2"} and told.stop is None
    assert not direction_for(named(None), look_names(LOOK.start_ref, request_id="r1")).avoid


@pytest.mark.parametrize("action", ["narrow", "widen", "stop"])
def test_a_steer_of_a_thread_is_also_about_the_look_prime_asked_for_there(action):
    a = admit(finding("a"), finding("z", ["m:9"], kind="contradiction"))
    for rid, t in (("mine", thread(a, "a")), ("other", thread(a, "z"))):
        a, why = ag.commission(a, CommissionedLookV1(request_id=rid, start_ref=f"s:{rid}", domain="memory", why="w", asked_at=T0, thought_id="th",
                                                     thread_id=t.thread_id), T0)
        assert why is None
    a, refused = say(a, action, thread(a, "a"), reason="enough", avoid_refs=["m:2"])
    assert not refused and "prime_request:mine" in a.directions[-1].applies_to and "prime_request:other" not in a.directions[-1].applies_to
    request = next(i for i in a.items if i.request_id == "mine")
    assert request.prime_answer == action and request.state == "open"
    assert "prime_request:mine" not in say(a, "keep", thread(a, "a"))[0].items[0].direction.applies_to


def test_only_so_many_looks_at_once():
    a = ag.new_agenda(T0)
    for n in range(LOOKS_OPEN_MAX):
        a, why = ag.commission(a, LOOK.model_copy(update={"request_id": f"r{n}", "start_ref": f"m:{n}"}), T0)
        assert why is None
    assert ag.commission(a, LOOK.model_copy(update={"request_id": "new"}), T0)[1] == f"{LOOKS_OPEN_MAX} looks have not ended yet"


# --- caps


def test_caps_count_what_they_drop_and_the_saved_value_always_loads():
    a = admit(*[finding(f"f{n}", [f"t:{n}"], kind="contradiction") for n in range(OPEN_ITEMS_MAX + 7)])
    assert sum(i.state == "open" for i in a.items) == OPEN_ITEMS_MAX and a.dropped == {"open_items": 7}
    assert sum(i.outcome == "no_room" for i in a.items) == 7
    for day in range(1, 8):
        now = T0 + day * timedelta(hours=10)
        a = ag.admit(a, [finding(f"d{day}-{n}", [f"d:{day}-{n}"], kind="contradiction", found_at=now) for n in range(90)], held=(), now=now)
        PrimeAgendaV1.model_validate_json(a.model_dump_json())
    assert a.dropped["threads"] > 0 and a.dropped["closed_items"] > 0
    assert len(a.threads) <= THREADS_MAX and sum(i.state != "open" for i in a.items) <= CLOSED_ITEMS_MAX
    b = admit(finding("a"))
    for n in range(DIRECTIONS_MAX + 3):
        b, refused = say(b, "narrow", b.threads[0], domains=["memory"])
        assert not refused
    for n in range(REFUSALS_MAX + 2):
        b, refused = say(b, "narrow", b.threads[0])
    assert (b.dropped["directions"], b.dropped["refused"]) == (3, 2)
    PrimeAgendaV1.model_validate_json(b.model_dump_json())


def test_a_cap_never_takes_a_ripe_threads_findings_first():
    a = admit(finding("a"), finding("b"))
    a = ag.admit(a, [finding(f"f{n}", [f"t:{n}"], kind="contradiction", found_at=T0 + H) for n in range(OPEN_ITEMS_MAX)], held=(), now=T0 + H)
    assert item(a, "a").state == item(a, "b").state == "open"


def test_seq_moves_only_when_something_changed():
    a = admit(finding("a"))
    b = ag.refresh(a, regions={}, held=HELD, now=T0 + H)
    assert b.seq == a.seq and b.as_of == T0 + H
    assert say(b, "keep", b.threads[0])[0].seq == a.seq + 1


# --- saved state


def test_old_and_new_saved_state_load_and_an_old_one_saves_as_before():
    old = PrimeStateV1().model_dump(mode="json")
    assert "agenda_thoughts_at" not in old and PrimeStateV1.model_validate(old).agenda_thoughts_at == []
    new = hg.note_thought(PrimeStateV1(), T0, None, agenda=True)
    assert PrimeStateV1.model_validate_json(new.model_dump_json()) == new and new.agenda_thoughts_at == [T0]


def test_a_reader_built_before_a_field_still_reads_the_agenda():
    a = admit(finding("a"), finding("b")).model_dump(mode="json")
    a["later"] = a["items"][0]["later"] = a["threads"][0]["supports"][0]["later"] = 1
    assert len(PrimeAgendaV1.model_validate(a).items) == 2


def test_the_groups_say_which_findings_count_as_one_source():
    a = admit(finding("a"), finding("b", source_keys=["rec:a"], upstream="rec:a"), finding("c"), finding("d", started_by_prime=True))
    groups = [{s.finding_id for s in g} for g in ag.support_groups(thread(a, "a").supports)]
    assert sorted(map(sorted, groups)) == [["a", "b"], ["c"]]
    assert ag.support_count(thread(a, "a").supports) == len(groups)


def test_what_a_reverie_on_a_thread_leads_to_is_no_new_support_for_that_thread():
    a = admit(finding("a"))
    mine = f"thread:{thread(a, 'a').thread_id}"
    b = ag.admit(a, [finding("echo", linked_refs=[mine], found_at=T0 + H), finding("other", linked_refs=["thread:another"], found_at=T0 + H)],
                 held=HELD, now=T0 + H)
    t = thread(b, "a")
    assert {s.finding_id: s.no_support for s in t.supports} == {"a": None, "echo": "own_echo", "other": None}
    assert t.support_count == 2
    # Prime reads whose echo it is, on the finding itself and in the count.
    from orion.prime.processes import _thread_line, ProcessInputs, Shown
    said = _thread_line(t, {i.item_id: i for i in b.items}, T0 + H, Shown(), ProcessInputs(agenda=b), (300, 300, 300))
    assert "not counted: 1 from this thread itself" in said[0]
    assert [("own echo, not a second source" in line, "echo" in line) for line in said[1:]].count((True, True)) == 1
    # Graded late, it is still an echo.
    late = finding("late", kind="deviation", linked_refs=[mine], names_prime_act=None, independent=None, found_at=T0 + 2 * H)
    c = ag.admit(b, [late], held=HELD, now=T0 + 2 * H)
    assert thread(c, "late").supports[-1].no_support == "grading_unknown"
    c = ag.admit(c, [late.model_copy(update={"names_prime_act": False, "independent": True})], held=HELD, now=T0 + 3 * H)
    assert thread(c, "late").supports[-1].no_support == "own_echo"
