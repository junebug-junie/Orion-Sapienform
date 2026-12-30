"""Which rule refused a rise, how often an offer was shown, and a pursuit that ended with no answer to its want. Pure."""
from __future__ import annotations

from datetime import timedelta

import pytest

from orion.wants import needs as wn
from orion.wants.refusals import (ALREADY_OFFERED, BEHIND_ANOTHER, DAY_FULL, NAMED_WANT_WAITS, NOT_FUNDED, OPEN_NEED_THIS_WEEK, REASONS, WANT_IN_A_TURN,
                                  refusal_text)
from orion.wants.shown import offer_rows, shown_words
from orion.wants.story import SHOWN_UNREAD, answered_since, fold_story
from orion.wants.tests.test_needs import POND, D, H, T, held, offer, row, up
from orion.wants.tests.test_story import LIFE, OFFER, ev
from orion.wants.tests.test_story import T as S

M = timedelta(minutes=1)


def judge(needs, **kw):
    return wn.judge_rises(needs, **{"held": [held()], "reaches": [], "now": T, **kw})


FULL = [row("surprise", f"experience:{i}", at=T - (3 - i) * H) for i in range(2)]


@pytest.mark.parametrize("kw, reason", [
    ({"reaches": FULL}, DAY_FULL),
    ({"offers": [offer(f"want_{i:012x}", T - i * H) for i in range(1, 7)]}, DAY_FULL),
    ({"reaches": [row(ref="chat_history_log:m1", want=POND)]}, ALREADY_OFFERED),
    ({"reaches": [row(ref="chat_history_log:m1", want=POND), *FULL]}, ALREADY_OFFERED),   # a full day did not refuse it: it had its offer
    ({"held": [held(wait_for="juniper_chat", plan_at=T - H)]}, NAMED_WANT_WAITS),
    ({"offers": [offer(POND, T - 23 * H)]}, NAMED_WANT_WAITS),
    ({"held": [], "reaches": [row(at=T - 6 * D)]}, OPEN_NEED_THIS_WEEK),
])
def test_each_rule_names_itself(kw, reason):
    assert judge([up()], **kw) == (None, [("connection", "chat_history_log:m1", reason)])
    assert wn.due_reach([up()], **{"held": [held()], "reaches": [], "now": T, **kw}) is None


def test_the_offer_made_now_is_not_refused_and_one_behind_it_leaves_a_trace():
    first, second = up("surprise", "experience:a", 0.99), up(drive=0.6)
    reach, refused = judge([first, second], held=[])
    assert reach.need == "surprise" and refused == [("connection", "chat_history_log:m1", BEHIND_ANOTHER)]
    reach, refused = judge([first, second], held=[], reaches=[row(at=T - 6 * D)])
    assert reach.need == "surprise" and refused == [("connection", "chat_history_log:m1", OPEN_NEED_THIS_WEEK)]


def test_the_second_rise_of_a_series_is_refused_under_its_own_ref():
    ref = "learning:pond.temp:better"
    past = [row("learning", ref, POND, at=T - 20 * D, quiet=T - 9 * D), row("learning", f"{ref}#2", POND, at=T - 5 * D, quiet=None)]
    assert judge([up("learning", ref)], reaches=past)[1] == [("learning", f"{ref}#2", ALREADY_OFFERED)]
    waits = [held(serves=("learning",), wait_for="juniper_chat")]
    assert judge([up("learning", ref)], held=waits, reaches=past[:1])[1] == [("learning", f"{ref}#2", NAMED_WANT_WAITS)]


def test_the_migration_applies_itself_after_a_pull_and_takes_every_reason():
    import re
    from pathlib import Path

    from orion.sql_migration_drift import auto_apply_refusals

    text = (Path(__file__).resolve().parents[3] / "services/orion-sql-db/manual_migration_orion_need_refusal_v1.sql").read_text()
    assert auto_apply_refusals(text, set()) == []
    assert set(re.findall(r"'(\w+)'", re.search(r"reason IN \(([^)]*)\)", text).group(1))) == set(REASONS)


def test_every_reason_has_words():
    assert {WANT_IN_A_TURN, NOT_FUNDED, BEHIND_ANOTHER} < set(REASONS) and len(REASONS) == 7
    said = refusal_text({"need": "surprise", "need_ref": "experience:a", "reason": DAY_FULL, "first_at": T, "last_at": T + H, "passes": 12})
    assert said == "2026-12-20 12:00Z to 2026-12-20 13:00Z surprise [experience:a]: the day's offers were used up (day_full, 12 passes)"


@pytest.mark.parametrize("seen, no_list, before, words", [
    (1, 0, False, "shown in 1 thought"), (6, 3, True, "shown in 6 thoughts"), (0, 0, False, "in no thought on record"),
    (0, 0, True, "what a thought was shown was not recorded then"), (0, 2, False, "in no list that was kept, and 2 thoughts of that day kept none")])
def test_never_shown_is_said_only_when_every_list_was_there_to_read(seen, no_list, before, words):
    assert shown_words({"id": "x", "seen": seen, "no_list": no_list, "before_records": before}) == words
    assert shown_words(None) == SHOWN_UNREAD and "never" not in SHOWN_UNREAD


def test_the_ref_looked_for_is_the_one_prime_was_shown():
    mine, open_ = row(want=POND), row("surprise", "experience:a")
    assert [r[1] for r in offer_rows([OFFER], [mine, open_])] == [
        f"want:{OFFER['want_id']}:{OFFER['offer_id']}", f"want:{POND}:wantoffer_{mine['reach_id'][10:]}", f"need:surprise:{open_['reach_id']}"]


def test_a_story_line_says_how_often_and_a_reader_that_does_not_ask_says_nothing():
    def line(**kw):
        return next(x.text for x in fold_story(LIFE, offers=[OFFER], **kw) if x.what == "offered")

    assert line() == "to Prime, because something touched it"
    assert line(shown={OFFER["offer_id"]: "in no thought on record"}).endswith("; in no thought on record") and line(shown={}).endswith(f"; {SHOWN_UNREAD}")


def pursuit(state="finished", opened=4, ended=20):
    return {"pursuit_id": "pursuit_aaaaaaaaaaaa", "state": state, "opened_at": S + opened * M, "ended_at": ended and S + ended * M}


@pytest.mark.parametrize("state", ["finished", "let_go", "stopped"])
def test_an_ended_pursuit_with_no_answer_says_so_until_orion_answers(state):
    def lines(*more, **kw):
        return [x.text for x in fold_story([*LIFE, *more], pursuits=[pursuit(state, **kw)]) if x.what == "pursuit"]

    assert lines() == [f"the pursuit ended and the want has no answer (it was {state.replace('_', ' ')})"]
    assert lines(ended=None) == []
    for action in ("met", "changed", "still_open", "dropped"):
        assert lines(ev(30, action)) == [] and lines(ev(10, action)) == []      # after the end, or inside the pursuit
        assert lines(ev(4, action), opened=5) != []                              # an answer from before it opened is not one
    assert lines(ev(30, "rested")) != [] and lines(ev(30, "trying", expect="x")) != []
    assert answered_since([ev(5, "met")], S + 5 * M) and not answered_since([], S)
