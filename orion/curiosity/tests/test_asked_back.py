"""What came back to a belief is asked about, on both curiosity lines and every arm alike (orion/curiosity/asked_back.py)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.curiosity import asked_back as ab
from orion.curiosity import returned_bets as rb
from orion.curiosity.kickoff_prompt import build_kickoff_prompt
from orion.curiosity.self_inquiry_prompt import build_self_inquiry_prompt
from orion.curiosity.study_material import StudyMaterial
from orion.curiosity.worldview import Prior, WorldviewSnapshot, select_priors
from orion.mind_answer import FULL_HOUSE, NOT_OPENED, showings
from orion.schemas.mind_answer import MindAnswerV1
from orion.world_pulse_read.resonance_strain import StrainNote

NOW = datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc)
RUN = "ab12cd34"
BET, STRAIN = ("curiosity_finding_bet:run-b", "prior:p.bet"), ("reading_resonance:res-1", "prior:p.read")


def row(pid, tested=1):
    return {"prior_id": pid, "claim": f"claim {pid}", "confidence": 0.9, "status": "supported", "times_tested": tested, "formed_from": "",
            "last_tested_at": int((NOW - timedelta(days=20)).timestamp() * 1000)}


ROWS = [row("p.bet"), row("p.read"), *({**row(f"f{i}"), "confidence": 0.5} for i in range(9))]


def back():
    strained = {"p.read": StrainNote("p.read", NOW - timedelta(days=2), "res-1", "a quote", "https://example.org/a")}
    bets = rb.belief_bets([{"run_id": "run-b", "prior_ids": ["p.bet"], "observable": "SELECT count(*) FROM weather", "expected_op": ">", "expected_a": 5.0,
                            "expected_b": None, "stated_p": 0.85, "clamped": [], "status": "not_happened", "observed": 2.0,
                            "settled_at": NOW - timedelta(days=1), "per_prior": None, "returned_run_id": None}], NOW)
    return strained, bets


def view(seen=(), **arm):
    strained, bets = ab.still_open(*back(), showings(seen))
    offered, stale, _ = select_priors(ROWS, sample=5, stale_after=0, coverage_slots=1, strained=strained, bets=bets, **arm)
    return WorldviewSnapshot(live_priors=offered, stale_priors=stale, live_total=len(ROWS))


def prompts(v):
    return (build_kickoff_prompt(StudyMaterial(generated_at=NOW), view=v, run_id=RUN), build_self_inquiry_prompt(view=v, run_id=RUN))


def seen(pair, n, word="not_answered", run="other"):
    return {"source_ref": pair[0], "about_ref": pair[1], "shown_count": n, "answer": word, "run_id": run}


def test_off_both_prompts_have_the_notes_and_no_word_of_a_question():
    for text in prompts(view()):
        assert "A bet that named this belief missed" in text and "Reading challenges this belief" in text
        assert "WHAT CAME BACK" not in text and "answer_q1" not in text and "Q1 (" not in text and ab.questions_in(text) == {}


def test_on_only_the_question_and_where_to_answer_it_are_added():
    off, on = prompts(view()), prompts(ab.with_questions(view()))
    for before, after in zip(off, on):
        added = [line for line in after.split("\n") if line not in before.split("\n")]
        assert [line for line in before.split("\n") if line not in after.split("\n")] == []
        assert sum(line.startswith("      Q") for line in added) == 2 and any("t.answer_q2" in line for line in added)
        assert set(ab.questions_in(after).values()) == {BET, STRAIN}
        assert "in at most two runs" in after and "orion.dig pursue next" in after


def test_on_with_nothing_that_came_back_the_prompts_are_the_same():
    plain = WorldviewSnapshot(live_priors=[Prior("p", "a claim", 0.5, "open", 1)], stale_priors=[], live_total=1)
    assert prompts(ab.with_questions(plain)) == prompts(plain)


@pytest.mark.parametrize("arm", [{}, {"expected_nats_for": lambda p: 0.1}, {"head_ids": ["f3", "f4"]}])
def test_the_limit_is_the_same_on_every_arm(arm):
    asked = lambda *rows: set(ab.questions_in(prompts(ab.with_questions(view(rows, **arm)))[0]).values())  # noqa: E731
    assert asked() == {BET, STRAIN} == asked(seen(BET, 1), seen(STRAIN, 1))
    assert asked(seen(BET, 2)) == {STRAIN} and asked(seen(STRAIN, 1, "not_sure")) == {BET}
    done = view((seen(BET, 1, "keep"), seen(STRAIN, 2)), **arm)
    assert not any(p.lost_bet_note or p.strain_note for p in done.live_priors), "it does not come to the top any more"
    assert any(p.bets == "0 held, 1 missed" for p in select_priors(ROWS, sample=20, stale_after=0, bets=ab.still_open(*back(), showings([seen(BET, 2)]))[1])[0])


def test_an_id_with_a_space_names_no_record_and_is_not_asked():
    v = WorldviewSnapshot(live_priors=[Prior("two words", "a claim", 0.5, "open", 1, lost_bet_note="x", lost_bet_run_id="run-b")], stale_priors=[], live_total=1)
    assert ab.with_questions(v) is v


@pytest.mark.parametrize("raw, want", [
    ("keep | it still fits", ("keep", "it still fits", False)), ("let go | gone | pursue", ("let_go", "gone", True)),
    ("Not-sure", ("not_sure", "", False)), ("not_sure | pursue", ("not_sure", "", True)), (None, ("not_answered", "", False)),
    ("I think it holds", ("not_answered", "I think it holds", False)), (["keep"], ("not_answered", "['keep']", False))])
def test_an_answer_is_one_of_the_four_words_or_no_answer(raw, want):
    assert ab.read_answer(raw) == want


def test_one_row_for_each_question_with_what_became_of_a_pursue():
    asked = {"Q1": BET, "Q2": STRAIN}
    rows = lambda props, **kw: ab.answer_rows(RUN, asked, props, showings([seen(BET, 1)]), **{"opened": {}, "open_now": 2, "at": NOW, **kw})  # noqa: E731
    silent = rows(None)
    assert [(r["answer"], r["shown_count"], r["pursue"]) for r in silent] == [("not_answered", 2, False), ("not_answered", 1, False)]
    marked = {"q1": "keep | x | pursue"}
    assert rows(marked)[0]["pursue_refused"] == NOT_OPENED and rows(marked, open_now=5)[0]["pursue_refused"] == FULL_HOUSE
    assert rows(marked, open_now=None)[0]["pursue_refused"] == NOT_OPENED
    opened = rows({"q1": "keep | x"}, opened={"prior:p.bet": "pursuit_1"})
    assert (opened[0]["pursue"], opened[0]["pursuit_id"], opened[1]["pursue"]) == (True, "pursuit_1", False), "its own row says that it opened"
    for r in (*silent, *opened, *rows(marked)):
        MindAnswerV1.model_validate(r)
