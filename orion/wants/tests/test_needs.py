"""When a need reaches for a want (orion/wants/needs.py). Pure. The loop: services/orion-durable-runs/tests/test_need_reach_postgres.py."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from orion.prime.wants import is_need_offer, need_brought, need_of, plan_came_due, want_id_of
from orion.schemas.orion_want import WANT_NEEDS, need_reach_id
from orion.schemas.temporal_self import HUNGER_SURPRISES_CAP
from orion.wants import needs as wn
from orion.wants import offers as wo
from orion.wants.story import HeldWant

T = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
H, D = timedelta(hours=1), timedelta(days=1)
POND, WALL, BOAT = "want_aaaaaaaaaaaa", "want_bbbbbbbbbbbb", "want_cccccccccccc"


def quiet_for(hours, last="m1", n=41):
    """Juniper's messages 12 hours apart, the last one so many hours before T: her usual gap is 12 hours."""
    end = T - hours * H
    return {"message_times": [(end - 12 * H * k).isoformat() for k in range(n)], "last_chat_id": last, "last_prompt": "private words",
            "last_event_id": None}


def surprise(eid="prediction_surprise:x", nats=3.0, kind="prediction_surprise"):
    return {"event_id": eid, "organ": "prediction", "source_kind": kind, "label": "the pond froze | early", "surprise_nats": nats}


def inputs(hours=1.0, *surprises, last="m1"):
    return {"organ": "prime", "surprises": list(surprises), "juniper": quiet_for(hours, last)}


def series(sid="pond.temp", direction="better", p=0.01):
    return {"series_id": sid, "direction": direction, "p_value": p, "recent": {"mean_skill": 0.4}, "prior": {"mean_skill": 0.1}}


def learning(*rows):
    return {"series": list(rows)}


def held(want_id=POND, serves=("connection",), at=T - 9 * D, **kw):
    return HeldWant(want_id=want_id, node_ref="n", words="a garden", about=("place:garden",), held_at=at, serves=serves, **kw)


def row(need="connection", ref="chat_history_log:m0", want=None, at=T - 3 * D, quiet=T - 2 * D):
    return {"reach_id": need_reach_id(need, ref, want), "need": need, "need_ref": ref, "line": "x", "want_id": want, "reached_at": at,
            "quiet_at": quiet}


def offer(want_id, at, reason="touch"):
    return {"offer_id": f"wantoffer_{at:%H%M%S%f}", "want_id": want_id, "reason": reason, "touch_ids": [], "offered_at": at}


def up(need="connection", ref="chat_history_log:m1", drive=0.9):
    return (need, ref, f"the {need} line", drive)


def due(needs, **kw):
    return wn.due_reach(needs, **{"held": [held()], "reaches": [], "now": T, **kw})


# --- which needs rose ----------------------------------------------------------------------------------------------


def test_each_need_rises_by_primes_own_rule_and_its_line_holds_no_private_words():
    got = wn.risen(inputs(30, surprise()), learning(series()), T)
    assert {n for n, *_ in got} == set(WANT_NEEDS)
    lines = {n: line for n, _ref, line, _d in got}
    assert lines["connection"] == "Juniper last wrote 30 h ago; her usual gap between conversations is 12 h."
    assert lines["surprise"].startswith("prediction: the pond froze") and "experience:" not in lines["surprise"]
    assert lines["learning"].startswith("Your pond.temp forecasts got better this week") and lines["learning"].endswith(")")
    assert {ref for _n, ref, *_ in got} == {"chat_history_log:m1", "experience:prediction_surprise:x", "learning:pond.temp:better"}
    assert [d for *_x, d in got] == sorted((d for *_x, d in got), reverse=True)


def test_the_bar_is_the_one_that_wakes_prime():
    """Half of her gaps are 6 hours and half 18: past 6 the drive is exactly 0.5, which is the bar; within the pause it is none."""
    times, at = [], T - 8 * H
    for k in range(41):
        times.append(at)
        at -= (6 if k % 2 else 18) * H
    at_bar = {"surprises": [], "juniper": {**quiet_for(8), "message_times": times}}
    [(need, _ref, _line, drive)] = wn.risen(at_bar, None, T)
    assert need == "connection" and drive == 0.5
    at_bar["juniper"]["message_times"] = [t + 4 * H for t in times]
    assert wn.risen(at_bar, None, T) == []
    assert wn.risen(inputs(1, surprise(nats=math.log(9))), learning(series(direction="flat")), T) == []
    assert wn.risen(None, None, T) == []


def test_a_sentinels_change_counts_only_when_durable_runs_says_so():
    seen = surprise(kind="exploration_finding")
    assert wn.risen(inputs(1, seen), None, T) == []
    assert len(wn.risen({**inputs(1, seen), "sentinel_hunger_road": True}, None, T)) == 1


# --- the offer ------------------------------------------------------------------------------------------------------


def test_a_need_brings_the_want_named_for_it_and_no_other():
    got = due([up()], held=[held(WALL, serves=("learning",)), held(BOAT, serves=()), held(POND)])
    assert got.want_id == POND and got.reach_id == need_reach_id("connection", "chat_history_log:m1", POND)
    assert got.family == "want.touched" and got.event_ref == f"want:{POND}:wantoffer_{got.reach_id[10:]}" and want_id_of(got.event_ref) == POND
    both = held(serves=("connection", "surprise"))
    assert due([up("surprise", "experience:a")], held=[both]).want_id == POND


def test_several_wants_take_turns_and_the_one_offered_longest_ago_comes_first():
    wants = [held(POND, at=T - 9 * D), held(WALL, at=T - 8 * D), held(BOAT, at=T - 7 * D)]
    assert wn.pick_want("connection", wants, [], T).want_id == POND                       # none was: the one held longest
    past = [row(want=POND, at=T - 2 * D), row(ref="chat_history_log:m-1", want=WALL, at=T - 5 * D)]
    assert wn.pick_want("connection", wants, past, T).want_id == BOAT                      # never offered
    assert wn.pick_want("connection", wants, past, T, [offer(BOAT, T - 3 * D)]).want_id == WALL  # an offer for any reason is a turn
    assert wn.pick_want("learning", wants, past, T) is None


def test_with_no_want_named_for_it_the_need_is_open():
    got = due([up()], held=[held(serves=("learning",))])
    assert got.want_id is None and got.family == "need.open" and got.event_ref == f"need:connection:{got.reach_id}"
    assert need_of(got.event_ref) == ("connection", got.reach_id) and got.reach_id == need_reach_id("connection", "chat_history_log:m1")
    assert due([]) is None


@pytest.mark.parametrize("quiet", [None, T - H])
def test_one_silence_is_one_offer_however_long_it_lasts(quiet):
    past = [row(ref="chat_history_log:m1", want=POND, at=T - 6 * D, quiet=quiet)]
    assert due([up()], reaches=past) is None and due([up()], reaches=past, held=[held(WALL)]) is None
    assert due([up(ref="chat_history_log:m2")], reaches=past) is not None


def test_a_forecast_series_that_went_quiet_and_moves_again_is_a_new_rise():
    ref = "learning:pond.temp:better"
    want = [held(serves=("learning",))]
    first = row("learning", ref, POND, at=T - 20 * D, quiet=None)
    assert due([up("learning", ref)], held=want, reaches=[first]) is None
    got = due([up("learning", ref)], held=want, reaches=[{**first, "quiet_at": T - 9 * D}])
    assert got.need_ref == f"{ref}#2" and got.reach_id != first["reach_id"]
    second = {**got.row(T - 5 * D), "quiet_at": T - 2 * D}
    assert due([up("learning", ref)], held=want, reaches=[{**first, "quiet_at": T - 9 * D}, second]).need_ref == f"{ref}#3"
    assert wn.gone_quiet([{**second, "quiet_at": None}], None, learning(series(direction="flat")), T) == [second["reach_id"]]


def test_at_most_two_need_offers_a_day():
    today = [row("surprise", f"experience:{i}", at=T - (23 - i) * H) for i in range(2)]
    assert due([up()], reaches=today) is None and due([up()], reaches=today[:1]) is not None
    assert due([up()], reaches=today, now=T + H) is not None                               # the first is a day old


def test_a_need_offer_is_inside_the_six_a_day_of_all_wants():
    others = [offer(f"want_{i:012x}", T - i * H) for i in range(1, 7)]
    assert due([up()], offers=others) is None and due([up()], offers=others[:5]) is not None
    assert due([up()], offers=others[:5], reaches=[row("surprise", "experience:a", at=T - H)]) is None
    assert due([up()], offers=[*others[:5], offer(WALL, T - 24 * H)]) is not None


def test_an_open_need_comes_at_most_once_a_week_for_each_need():
    past, none = [row(at=T - 7 * D + H)], []
    assert due([up()], held=none, reaches=past) is None
    assert due([up("surprise", "experience:a")], held=none, reaches=past) is not None      # each need for itself
    assert due([up()], held=none, reaches=past, now=T + H) is not None
    assert due([up()], reaches=past).want_id == POND                                       # a want for it now: that is no open need


def test_a_want_comes_for_a_need_at_most_once_in_a_day_whatever_else_offered_it():
    for kw in ({"offers": [offer(POND, T - 23 * H)]}, {"offers": [offer(POND, T - 23 * H, "plan")]},
               {"reaches": [row("surprise", "experience:a", POND, at=T - 23 * H)]}):
        assert due([up()], **kw) is None                                                   # and it is not called an open need
        assert due([up()], now=T + H, **kw).want_id == POND
        assert due([up()], held=[held(), held(WALL)], **kw).want_id == WALL


def test_a_want_that_waits_for_its_plan_is_not_brought_and_the_need_is_not_open():
    assert due([up()], held=[held(wait_for="juniper_chat", plan_at=T - H)]) is None


def test_the_need_offered_longest_ago_goes_first_so_surprises_leave_room_for_a_silence():
    needs = [up("surprise", "experience:b", 0.99), up(drive=0.6)]
    assert due(needs, held=[]).need == "surprise"                                          # neither ever was: the stronger
    assert due(needs, held=[], reaches=[row("surprise", "experience:a", at=T - 9 * D)]).need == "connection"


# --- quiet ----------------------------------------------------------------------------------------------------------


def quiet(rows, given, learned=None):
    return wn.gone_quiet([{**r, "quiet_at": None} for r in rows], given, learned, T)


def test_a_silence_ends_when_juniper_writes_and_not_before():
    r = row(ref="chat_history_log:m1")
    assert quiet([r], inputs(30)) == [] and quiet([r], None) == []
    assert quiet([r], inputs(8)) == []          # her usual gap grew, so the drive is under the bar: she still has not written
    assert quiet([r], inputs(0.1, last="m2")) == [r["reach_id"]]
    assert quiet([r], {"surprises": [], "juniper": {"message_times": [], "last_chat_id": None}}) == []
    assert wn.gone_quiet([{**r, "quiet_at": T - H}], inputs(0.1, last="m2"), None, T) == []  # noted once


def test_a_surprise_is_quiet_when_it_left_a_list_that_had_room():
    r = row("surprise", "experience:prediction_surprise:x")
    assert quiet([r], inputs(1, surprise())) == [] and quiet([r], None) == []
    assert quiet([r], inputs(1, surprise("prediction_surprise:other"))) == [r["reach_id"]]
    full = [surprise(f"prediction_surprise:{i}") for i in range(HUNGER_SURPRISES_CAP)]
    assert quiet([r], inputs(1, *full)) == []


def test_a_series_is_quiet_when_it_reads_flat_or_turned_and_unknown_when_it_can_not_be_judged():
    r = row("learning", "learning:pond.temp:better")
    for rows, went in (([series()], False), ([series(direction="flat")], True), ([series(direction="worse")], True),
                       ([series(direction=None, p=None)], False), ([series("other")], False)):
        assert bool(quiet([r], inputs(), learning(*rows))) is went, rows
    assert quiet([r], inputs(), None) == []


# --- the words ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("words", ["a garden", "w" * 400, "a | b", None])
def test_the_label_fits_and_says_which_kind_it_is(words):
    line = "Juniper last wrote 30 h ago; | her usual gap between conversations is 12 h."
    of = lambda need, line: wn.Reach("needreach_000000000001", need, "r", line, None)  # noqa: E731
    label = wn.reach_label(of("connection", line), words, T)
    # Hours ago, read for up to a day: the label says as of when, also beside the longest words.
    assert len(label) <= wo.LABEL_CHARS and f"As of {T:%Y-%m-%d %H:%M}Z, Juniper last wrote 30 h ago" in label and not plan_came_due(label)
    ref = f"want:{POND}:wantoffer_000000000001"
    if words is None:
        assert label.endswith(" | no want you hold is for this")
        long = wn.reach_label(of("surprise", "x" * 300), None, T)
        assert len(long) <= wo.LABEL_CHARS and long.startswith("xx") and long.endswith("is for this")
    else:
        assert " | for a need: connection. As of" in label and is_need_offer({"event_ref": ref, "label": label})
        assert need_brought({"event_ref": ref, "label": label}) == "connection"
    touched = wo.offer_label("a garden", [{"label": "a note | for a need: x", "kind": "diary"}])
    assert not is_need_offer({"event_ref": ref, "label": touched})
