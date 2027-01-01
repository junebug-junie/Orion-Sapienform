"""A picture run's questions about what came back (WAY_ROUND_ANSWERS_ENABLED): off is the same prompt, on asks and reads the answers."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.expecting.misses import answer_rows, waiting
from orion.expecting.score import WAKE_LINE
from orion.mind_answer import FULL_HOUSE
from orion.schemas.mind_answer import MindAnswerV1
from orion.schemas.understanding import UnderstandingCitationV1, UnderstandingClaimV1
from orion.understanding import back
from orion.understanding.gather import GatheredEvent
from orion.understanding.prompt import build_prompt, parse_reply

NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
HELD, OLD = "The kite is still on the roof.", "The pond stays open all winter."


def result(name, weight=-0.9, *, root="uc_1", days=0.1):
    return dict(expectation_id=name, family="f", root_claim_ids=[root], item_text="the kite comes down", word="much more", usual=0.5, usual_n=28, stated=0.8,
                why="It was windy.", result="did_not_happen", weight=weight, settled_at=NOW - timedelta(days=days), event_id=None)


CLAIM = UnderstandingClaimV1(claim_id="uc_1", claim_text=HELD, citations=[UnderstandingCitationV1(
    event_id="ev-1", source_kind="chat_turn", occurred_at=NOW - timedelta(hours=3), label="the kite")])
EVENTS = [GatheredEvent("ev-2", "chat_turn", "hub", NOW - timedelta(hours=1), "a word about the garden")]


def misses(*rows, answers=()):
    return waiting({"uc_1": "uc_1"}, rows or [result("exp_m")], answers, line=WAKE_LINE, now=NOW)


def left(*rows, answers=(), root="uc_old"):
    return back.left_misses({root: OLD}, rows or [result("exp_l", root=root)], answers, line=WAKE_LINE, now=NOW)


def ask(**more):
    return build_prompt(EVENTS, as_of=NOW, previous=[CLAIM], standing={"ev-1": "the kite"}, **more)


def reply(*answers, **more):
    return json.dumps({"keep": ["P1"], "answers": list(answers), **more})


def rows(shown, *answers, **more):
    parsed = parse_reply(reply(*answers, **more), shown)
    native = answer_rows("run", list(shown.misses.values()), parsed.answers, rewritten={}, dropped={d.claim_id: d.reason for d in parsed.drops},
                         wake_line=WAKE_LINE, at=NOW)
    got = back.back_rows("run", misses=shown.misses, left=shown.left, said=parsed.back, native=native, at=NOW)
    for r in got:
        MindAnswerV1.model_validate({k: v for k, v in r.items() if k != "ask"})
    return parsed, {r["source_ref"].partition(":")[2]: r for r in got}


@pytest.mark.parametrize("asked", [(), misses()])
@pytest.mark.parametrize("own", [(), ("I like quiet.",)])
def test_off_the_prompt_is_the_same_whatever_was_found(asked, own):
    plain = ask(misses=asked, self_lines=own)
    assert ask(misses=asked, self_lines=own, left=left(), told_back=["x"]).prompt == plain.prompt and not plain.left
    for word in ("not_sure", "pursue", back.LEFT_TITLE, back.TOLD_TITLE):
        assert word not in plain.prompt
    if not asked:
        assert ask(self_lines=own, asks_back=True).prompt == plain.prompt, "on, and nothing came back"


def test_a_claim_that_left_is_asked_about_under_its_old_words():
    shown = ask(left=left(), asks_back=True)
    assert list(shown.left) == ["L1"] and f'L1 I used to say: "{OLD}"' in shown.prompt and '"miss": "L1"' in shown.prompt and "It did not happen." in shown.prompt
    parsed, got = rows(shown, {"miss": "L1", "why": "It froze.", "answer": "let go"})
    assert not parsed.drops and not parsed.answers and not parsed.unread, "nothing is dropped or rewritten for it"
    assert [c.text for c in parsed.candidates] == [HELD]
    assert (got["exp_l"]["answer"], got["exp_l"]["about_ref"], got["exp_l"]["reason"]) == ("let_go", "understanding_claim:uc_old", "It froze.")
    _, silent = rows(shown)
    assert (silent["exp_l"]["answer"], silent["exp_l"]["shown_count"]) == ("not_answered", 1)


def test_the_two_showings_and_the_seven_days_hold_for_a_claim_that_left():
    row = {"expectation_id": "exp_l", "root_claim_id": "uc_old", "shown_count": 1, "answer": "not_answered"}
    again, = left(answers=[row])
    assert again.miss.shown_count == 2
    assert left(answers=[{**row, "shown_count": 2}]) == [] and left(answers=[{**row, "answer": "not_sure"}]) == []
    assert left(result("exp_l", root="uc_old", days=7.5)) == [] and left(result("exp_l", -0.3, root="uc_old")) == []
    assert back.LeftMiss.read(json.loads(json.dumps(again.plain()))) == again
    many = left(*(result(f"exp_{i}", root="uc_old") for i in range(5)))
    assert len(ask(left=many, asks_back=True).left) == back.LEFT_SHOWN_MAX


def test_not_sure_is_a_full_answer_and_the_claim_stands():
    shown = ask(misses=misses(), asks_back=True)
    assert "one of six words" in shown.prompt and "one of five words" not in shown.prompt
    parsed, got = rows(shown, {"miss": "M1", "why": "I have to look.", "answer": "not sure"})
    assert not parsed.unread and [c.text for c in parsed.candidates] == [HELD]
    assert (got["exp_m"]["answer"], got["exp_m"]["reason"]) == ("not_sure", "I have to look.")
    off = parse_reply(reply({"miss": "M1", "why": "x", "answer": "not sure"}), ask(misses=misses()))
    assert off.unread == 1 and not off.back, "off, it is no word"


def test_the_older_words_are_read_as_before_and_stored_in_both_shapes():
    shown = ask(misses=misses(), left=left(), asks_back=True)
    parsed, got = rows(shown, {"miss": "M1", "why": "The wind dropped.", "answer": "bad_luck"}, {"miss": "L1", "why": "x", "answer": "bad_luck"})
    assert parsed.answers == {("exp_m", "uc_1"): ("bad_luck", "The wind dropped.")} and parsed.unread == 1, "bad luck is no word for a claim that left"
    assert (got["exp_m"]["answer"], got["exp_l"]["answer"]) == ("keep", "not_answered")
    parsed, got = rows(shown, {"miss": "M1", "why": "It is down.", "answer": "dropped"})
    assert [d.claim_id for d in parsed.drops] == ["uc_1"] and got["exp_m"]["answer"] == "let_go"


@pytest.mark.parametrize("said, want", [
    ({"what": "find out why", "next": "now"}, ("find out why", "now", None)),
    ({"what": "find out why", "next": "in 12 hours"}, ("find out why", "at", 12)),
    ({"what": "find out why", "next": "in 900 hours"}, ("find out why", "at", back.PURSUE_HOURS_MAX)),
    ({"what": "find out why", "next": "when Juniper writes"}, ("find out why", "wait", None)),
    ({"what": "find out why", "next": "some day"}, ("find out why", None, None)),
    ("find out why", ("find out why", None, None)),
    ({"what": "", "next": "now"}, None), (None, None), (True, None), ("null", None), ({"next": "now"}, None)])
def test_an_answer_can_say_what_to_go_after(said, want):
    shown = ask(misses=misses(), asks_back=True)
    _, got = rows(shown, {"miss": "M1", "why": "x", "answer": "bad_luck", "pursue": said})
    assert got["exp_m"]["ask"] == (None if want is None else {"what": want[0], "next": want[1], "hours": want[2]})


def test_the_prompt_with_orions_own_words_asks_the_same():
    asked = dict(misses=misses(), left=left(), told_back=["one line"], asks_back=True)
    plain, own = ask(**asked), ask(**asked, self_lines=["I like quiet."])
    cut = lambda p: p.prompt[p.prompt.index("Guesses that went wrong:"):]  # noqa: E731
    assert plain.left == own.left and plain.misses == own.misses and cut(plain) == cut(own)


def test_a_first_picture_asks_nothing_back():
    first = build_prompt(EVENTS, as_of=NOW, left=left(), asks_back=True)
    assert not first.left and first.prompt == build_prompt(EVENTS, as_of=NOW).prompt


def test_a_refused_pursuit_is_told_and_a_full_house_says_how_to_make_room():
    full, other = back.told_lines([{"words": OLD, "pursue_refused": FULL_HOUSE}, {"words": OLD, "pursue_refused": "it was refused: x"}])
    assert FULL_HOUSE in full and "let one go" in full and "let one go" not in other
