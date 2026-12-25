"""What an investigation may be told and what code accepts back (orion/exploration/investigation.py)."""
from __future__ import annotations

import json

import pytest

from orion.exploration.investigation import Unusable, build_prompt, read_answer, read_look
from orion.schemas.exploration_commission import InvestigationPageV1


def page(n_opened: int = 2, options: int = 2, unread: bool = False) -> InvestigationPageV1:
    records = [{"ref": f"turn:{i}", "status": "opened", "words": f"record number {i}"} for i in range(1, n_opened + 1)]
    if unread:
        records.append({"ref": "turn:gone", "status": "unavailable", "reason": "the row is not there"})
    return InvestigationPageV1.model_validate({
        "work_id": "w1", "state": "running", "records": records,
        "findings": [{"finding_id": "f1", "label": "A dream and a chat share a source", "evidence_refs": ["turn:1"]}],
        "options": [{"ref": f"dream:{i}", "words": f"option number {i}"} for i in range(1, options + 1)]})


def look(**kw) -> str:
    return json.dumps({"claim": "They share one source.", "would_be_false_if": "the source is older than both", "open": ["O1"], **kw})


def end(**kw) -> str:
    return json.dumps({"verdict": "connected", "claim": "Both came from [R1].", "for": ["R1"], "against": [], "still_open": [], **kw})


def answer(text: str, p=None, after: int = 1):
    return read_answer(text, p or page(), false_if="the source is older than both", looked_after_claim=after)


def test_the_model_sees_words_and_numbers_and_never_a_ref():
    text = build_prompt(page(unread=True), question="Do they belong together?", claim="They share one source.", false_if="it is older", last=False)
    assert "R1: record number 1" in text and "O2: option number 2" in text and "IT WOULD BE FALSE IF: it is older" in text
    assert "R3: could not be read (the row is not there)" in text       # never "nothing there"
    assert "turn:" not in text and "dream:" not in text
    last = build_prompt(page(), question="q", claim="c", false_if="f", last=True, problem="it was not one JSON object")
    assert "O1" not in last and '"verdict"' in last and last.endswith("it was not one JSON object. Answer again.")


def test_a_look_opens_only_what_was_offered():
    assert read_look(look(open=[1, "O2", "[O1]"]), page()) == (
        "They share one source.", "the source is older than both", ["dream:1", "dream:2"])
    assert read_look(look(open=None), page())[2] == []
    for bad, why in ((look(open=["O3"]), "O3, which was not offered"), (look(open=["R1"]), "not one of O1"), (look(claim=" "), "claim is missing"),
                     (look(would_be_false_if=None), "would_be_false_if is missing"), ("no json here", "not one JSON object")):
        with pytest.raises(Unusable, match=why):
            read_look(bad, page())
    assert len(read_look(look(open=["O1", "O2"]), page(n_opened=11))[2]) == 1      # 12 records at most


def test_what_would_make_it_false_speaks_in_words_too():
    _, false_if, _ = read_look(look(would_be_false_if="[R1] is older, or O2 says no"), page())
    assert false_if == "“record number 1” is older, or “option number 2” says no"
    with pytest.raises(Unusable, match="cites R9"):
        read_look(look(would_be_false_if="R9 says no"), page())
    with pytest.raises(Unusable, match="O1, which was offered"):
        read_look(look(claim="O1 joins them"), page())


def test_an_answer_gives_refs_back_and_the_text_names_records_by_their_words():
    got = answer(end(against=["R2"], question_for_curiosity="null"))
    assert (got.refs_for, got.refs_against, got.opened, got.curiosity_question) == (["turn:1"], ["turn:2"], 2, None)
    assert got.claim == "Both came from “record number 1”."
    assert got.would_be_false_if == "the source is older than both"


@pytest.mark.parametrize("kw,why", [
    ({"for": ["R9"]}, "for cites R9, which was not opened"),
    ({"against": ["R3"]}, "against cites R3, which was not opened"),        # named, and could not be read
    ({"claim": "As R7 shows, they are one."}, "the text cites R7"),
    ({"claim": "As r7 shows, they are one."}, "the text cites R7"),
    ({"claim": "They are one, and O1 confirms it."}, "O1, which was offered and not opened"),
    ({"still_open": ["what O2 says"]}, "O2, which was offered"),
    ({"question_for_curiosity": "Does R9 matter?"}, "the text cites R9"),
    ({"for": []}, "connected needs a record that speaks for it"),
    ({"against": ["R1"]}, "for and against at once"),
    ({"verdict": "yes"}, "verdict is not"),
    ({"verdict": "not_connected", "for": []}, "not_connected needs a record"),
    ({"verdict": "unclear"}, "unclear says what is still open"),
    ({"for": ["turn:1"]}, "not one of R1"),
])
def test_code_refuses_what_the_records_do_not_carry(kw, why):
    with pytest.raises(Unusable, match=why):
        answer(end(**kw), page(unread=True))


def test_connected_needs_a_record_opened_to_break_the_claim_and_not_connected_does_not():
    with pytest.raises(Unusable, match="opened to break the claim"):
        answer(end(), after=0)
    ask = dict(question="q", claim="c", false_if="f", last=True)
    assert '"connected" can not be the answer' in build_prompt(page(), **ask, tested=False) and "can not be the answer" not in build_prompt(page(), **ask)
    assert answer(end(verdict="not_connected"), after=0).verdict == "not_connected"
    assert answer(end(verdict="unclear", still_open="who wrote it"), after=0).still_open == ["who wrote it"]
