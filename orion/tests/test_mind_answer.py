"""mind_answer: the ids, the two showings, and how the older answer tables are read as the same shape."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from orion import mind_answer as ma
from orion.schemas.mind_answer import MIND_ANSWER_KIND, MindAnswerV1
from orion.schemas.registry import SCHEMA_REGISTRY, resolve

AT = datetime(2026, 12, 31, 9, tzinfo=timezone.utc)
ROW = {"answer_id": "ma_1", "source_ref": "curiosity_finding_bet:run-1", "about_ref": "prior:p-1", "run_id": "run-2", "shown_count": 1,
       "answer": "not_sure", "answered_at": AT}


def test_it_is_in_both_registries():
    assert resolve("MindAnswerV1") is MindAnswerV1 and SCHEMA_REGISTRY["MindAnswerV1"].kind == MIND_ANSWER_KIND


def test_not_sure_is_an_answer_and_a_third_showing_is_not_one():
    assert MindAnswerV1(**ROW).reason == ""
    for bad in ({"shown_count": 3}, {"shown_count": 0}, {"answer": "changed"}, {"source_ref": "a bet"}, {"arm": "x"}):
        with pytest.raises(ValidationError):
            MindAnswerV1(**{**ROW, **bad})


def test_a_pursue_says_what_became_of_it():
    assert MindAnswerV1(**ROW, pursue=True, pursuit_id="pursuit_1") and MindAnswerV1(**ROW, pursue=True, pursue_refused=ma.FULL_HOUSE)
    for bad in ({"pursue": True}, {"pursuit_id": "pursuit_1"}, {"pursue": True, "pursuit_id": "pursuit_1", "pursue_refused": "x"}):
        with pytest.raises(ValidationError):
            MindAnswerV1(**ROW, **bad)


def test_one_bet_about_two_beliefs_is_two_answers_and_a_repeat_is_one():
    a = ma.answer_id_for("curiosity_finding_bet:r", "prior:a", "run")
    assert a == ma.answer_id_for("curiosity_finding_bet:r", "prior:a", "run") != ma.answer_id_for("curiosity_finding_bet:r", "prior:b", "run")


def test_two_showings_and_then_it_stops_and_an_answer_stops_it_at_once():
    s, a = "curiosity_finding_bet:r", "prior:a"
    row = lambda n, word: {"source_ref": s, "about_ref": a, "shown_count": n, "answer": word}  # noqa: E731
    assert ma.next_showing({}, s, a) == 1
    assert ma.next_showing(ma.showings([row(1, "not_answered")]), s, a) == 2
    assert ma.next_showing(ma.showings([row(2, "not_answered"), row(1, "not_answered")]), s, a) is None
    for word in ma.WORDS:
        assert ma.next_showing(ma.showings([row(1, word)]), s, a) is None


def test_a_word_is_read_however_it_is_spelled_and_never_guessed():
    assert [ma.read_word(w) for w in ("let go", "Let-Go", "NOT SURE", "keep", "changed", "", None, "maybe")] == [
        "let_go", "let_go", "not_sure", "keep", None, None, None, None]


def test_the_older_tables_read_as_the_same_shape_and_an_answer_in_both_counts_once():
    native = {"expectation_id": "me_1", "root_claim_id": "uc_1", "run_id": "run-1", "shown_count": 1, "answer": "bad_luck", "reason": "rain",
              "answered_at": AT}
    read = ma.from_miss_answer(native)
    assert (read["answer"], read["source_ref"], read["about_ref"]) == ("keep", "mind_expectation:me_1", "understanding_claim:uc_1")
    MindAnswerV1(**read)
    own = {**read, "pursue": True, "pursuit_id": "pursuit_1"}
    assert ma.together([own], [read]) == [own]
    want = {"event_id": "wantev_1", "want_id": "want_1", "action": "rested", "because": "later", "turn_corr": "", "at": AT}
    assert MindAnswerV1(**ma.from_want_event(want)).answer == "let_go"
    assert all(ma.from_want_event({**want, "action": a}) is None for a in ("spoke", "trying", "met"))
    assert len(ma.together([own], [read], [ma.from_want_event(want), None])) == 2
