"""Which stored changes are offered to attention, and what a noticed feeling's row says (orion/feeling/noticed.py)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from orion.feeling.attention import news_from_transition
from orion.feeling.news import FeelingNewsConfig, FeelingNewsState, _budget_check
from orion.feeling.noticed import (
    StoredChange, change_direction, change_size, is_final, keep_known, noticed_payload, offer_decision, parse_won, with_take_back,
)

T0 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
TALK = ["turn_shift:topic"]


def _ch(minutes: float, kind: str = "onset", v: float = 0.0, a: float = 0.0) -> StoredChange:
    return StoredChange(T0 + timedelta(minutes=minutes), kind, v, a)


def _onsets(sizes: list[float], *, days_ago: float = 5) -> list[StoredChange]:
    """Onsets of these sizes, each after a settled reading at (0, 0)."""
    out = []
    for i, s in enumerate(sizes):
        at = -days_ago * 1440 + i * 120
        out += [_ch(at, "recovered"), _ch(at + 60, "onset", v=s)]
    return [*out, _ch(-60, "recovered")]


def test_a_small_change_is_held_back_and_a_large_one_offered():
    earlier = _onsets([0.2, 0.3, 0.4, 0.5, 0.6])
    small, large = offer_decision(_ch(0, v=0.25), TALK, earlier), offer_decision(_ch(0, v=0.55), TALK, earlier)
    assert (small.offered, small.reason) == (False, "smaller_half")
    assert (large.offered, large.reason, large.direction) == (True, "offered", "up")


def test_the_middle_one_counts_as_the_larger_half():
    assert offer_decision(_ch(0, v=0.4), TALK, _onsets([0.2, 0.3, 0.4, 0.5, 0.6])).offered


def test_only_its_own_kind_and_only_30_days_count():
    # Four large onsets are fewer than five; five from 40 days ago are too old.
    assert offer_decision(_ch(0, v=0.1), TALK, _onsets([0.9] * 4)).offered
    assert offer_decision(_ch(0, v=0.1), TALK, _onsets([0.9] * 5, days_ago=40)).offered
    assert not offer_decision(_ch(0, v=0.1), TALK, _onsets([0.9] * 5)).offered
    assert offer_decision(_ch(0, "escalation", v=0.1), TALK, _onsets([0.9] * 5)).offered


@pytest.mark.parametrize("kind", ["valence_up", "valence_shift", "stagnation"])
def test_drift_is_never_offered(kind):
    assert offer_decision(_ch(0, kind, v=0.9), TALK, []).reason == "kind"


def test_only_the_body_is_held_back_and_the_body_beside_something_else_is_not():
    assert offer_decision(_ch(0, v=0.9), ["lanes_binding", "embodied_strained"], []).reason == "body_only"
    assert offer_decision(_ch(0, v=0.9), ["lanes_binding", *TALK], []).offered
    assert offer_decision(_ch(0, v=0.9), [], []).offered


def test_size_is_from_the_last_stored_change_so_slow_equals_sudden_and_a_rise_equals_a_fall():
    calm = _ch(-60, "recovered")
    assert change_size(calm, _ch(0, v=0.4)) == pytest.approx(0.4) == change_size(calm, _ch(0, v=-0.4))
    assert change_size(None, _ch(0, v=0.4)) is None
    assert [change_direction(calm, _ch(0, v=v)) for v in (0.4, -0.4, 0.04)] == ["up", "down", "level"]


def test_a_later_change_does_not_change_the_answer():
    earlier = _onsets([0.2, 0.3, 0.4, 0.5, 0.6])
    assert offer_decision(_ch(0, v=0.5), TALK, [*earlier, _ch(30, v=0.9)]) == offer_decision(_ch(0, v=0.5), TALK, earlier)


def test_without_a_daily_limit_the_ninth_change_is_stored_and_the_gap_stays():
    full = FeelingNewsState(events_today=40, last_event_at=T0 - timedelta(minutes=31))
    assert _budget_check(full, T0, "recovered", FeelingNewsConfig()) == "cap"
    assert _budget_check(full, T0, "recovered", FeelingNewsConfig(max_events_per_day=None)) is None
    soon = FeelingNewsState(last_event_at=T0 - timedelta(minutes=29))
    assert _budget_check(soon, T0, "onset", FeelingNewsConfig(max_events_per_day=None)) == "gap"


def test_the_news_gains_what_the_line_needs_only_with_an_offer():
    tx = {"transition_id": "t", "kind": "onset", "at": T0, "valence": 0.4, "activation": 0.1, "causes": TALK}
    assert set(news_from_transition(tx)) == {"transition_id", "kind", "at", "valence", "activation"}
    news = news_from_transition(tx, size=0.4, direction="up")
    assert (news["size"], news["direction"], news["causes"]) == (0.4, "up", TALK)


# --- the row ---------------------------------------------------------------------------------------

WON = {"transition_id": "feeling_tx:onset:x", "kind": "onset", "at": T0.isoformat(), "won_at": (T0 + timedelta(minutes=2)).isoformat(),
       "direction": "down", "causes": TALK}
TAKEN = {"turn_id": "r1", "kind": "session_roundup", "at": (T0 + timedelta(minutes=3)).isoformat()}
RUN = {**TAKEN, "given_at": TAKEN["at"]}
SOON, LATER = T0 + timedelta(minutes=5), T0 + timedelta(minutes=33)


def test_a_run_and_a_chat_that_met_it_are_both_named():
    p = noticed_payload(WON, {"run.json": RUN, "chat.json": {**RUN, "turn_id": "c1", "kind": "chat"}}, SOON)
    assert [(r["where"], r["turn_id"]) for r in p["reached"]] == [("run", "r1"), ("chat", "c1")]
    assert p["why_none"] is None and p["transition_event_id"] == "feeling_transition:feeling_tx:onset:x"
    assert not is_final(p, SOON) and is_final(p, LATER)


@pytest.mark.parametrize("files,why", [
    ({}, "no_run"), ({"ended": {}}, "ended"), ({"held.json": {"reason": "quiet_hours"}}, "quiet_hours"),
    ({"held.json": {"reason": "one_per_chat"}, "ended": {}}, "one_per_chat"), ({"run.json": {}}, "not_given"),
    ({"run.json": TAKEN}, "not_given"),
])
def test_why_nobody_met_it_is_said_only_once_nobody_can(files, why):
    assert noticed_payload(WON, files, SOON)["why_none"] == "waiting"
    late = noticed_payload(WON, files, LATER)
    assert late["why_none"] == why and is_final(late, LATER)


def test_words_from_the_turn_say_that_the_line_went_out():
    words = {"text": "mine", "turn_id": "r1"}
    assert [r["turn_id"] for r in noticed_payload(WON, {"run.json": TAKEN, "words.json": words}, SOON)["reached"]] == ["r1"]


def test_a_change_with_nothing_beside_it_says_so_at_once():
    assert noticed_payload({**WON, "causes": []}, {}, SOON)["why_none"] == "no_facts"


def test_orions_words_come_through_unchanged_and_nothing_measures_them():
    words = "  a door left open,\nsomewhere "
    p = noticed_payload(WON, {"run.json": RUN, "words.json": {"text": words, "turn_id": "r1"}}, SOON)
    assert p["words"] == words and p["words_turn_id"] == "r1"
    assert not {"size", "valence", "activation", "score"} & set(p)
    assert noticed_payload(WON, {"words.json": {"text": "  "}}, SOON)["words"] is None


@pytest.mark.parametrize("raw", [None, "", "{", "[]", '{"transition_id": "t"}', '{"won_at": "2026-12-30T12:00:00Z"}'])
def test_an_unreadable_win_is_no_win(raw):
    assert parse_won(raw) is None


def test_the_first_turn_and_its_words_stay_and_only_that_turn_can_say_them_again():
    said = {"run.json": RUN, "words.json": {"text": "first", "turn_id": "r1"}}
    stored = noticed_payload(WON, said, SOON)
    other = noticed_payload(WON, {"run.json": {**RUN, "turn_id": "r2"}, "words.json": {"text": "other", "turn_id": "r2"}}, SOON)
    assert keep_known(stored, other) == stored
    again = noticed_payload(WON, {**said, "words.json": {"text": "again", "turn_id": "r1"}}, SOON)
    assert keep_known(stored, again) == again and keep_known({}, again) == again
    # A chat that met it later is added, and takes nothing away.
    chat = noticed_payload(WON, {"chat.json": {**RUN, "turn_id": "c1", "kind": "chat"}}, SOON)
    both = keep_known(stored, chat)
    assert [r["turn_id"] for r in both["reached"]] == ["r1", "c1"] and both["words"] == "first"


@pytest.mark.parametrize("known, fresh, said", [
    ("waiting", "no_run", "no_run"), ("no_run", "quiet_hours", "quiet_hours"), ("no_run", "ended", "no_run"), ("no_run", "not_given", "not_given"),
    ("quiet_hours", "no_run", "quiet_hours"), ("ended", "waiting", "ended")])
def test_a_reason_is_only_replaced_by_one_that_says_more(known, fresh, said):
    base = noticed_payload(WON, {}, LATER)
    assert keep_known({**base, "why_none": known}, {**base, "why_none": fresh})["why_none"] == said


def test_words_taken_back_are_marked_and_kept_and_no_other_row_gains_a_key():
    p = noticed_payload(WON, {"run.json": RUN, "words.json": {"text": "mine", "turn_id": "r1", "at": SOON.isoformat()}}, SOON)
    back, again = LATER.isoformat(), {"turn_id": "r1", "at": (LATER + timedelta(minutes=1)).isoformat()}
    assert with_take_back(p, {}, None, {}) == p                                # nothing taken back: the same payload
    marked = with_take_back(p, {}, back, {"turn_id": "r1", "at": SOON.isoformat()})
    assert marked == {**p, "withdrawn_at": back} and marked["words"] == "mine"
    assert with_take_back(p, marked, None, {}) == marked                       # the files are gone, the row still knows
    assert with_take_back(p, marked, back, again) == p                         # said again, later, by that turn
    assert with_take_back(p, marked, back, {**again, "turn_id": "r2"}) == marked
    assert with_take_back({**p, "words": None}, {}, back, {}) == {**p, "words": None}
