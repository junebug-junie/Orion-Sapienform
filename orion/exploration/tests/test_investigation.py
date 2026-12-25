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


def test_a_records_own_words_are_never_read_as_a_cite():
    """"R33" in an option's words is the name of a rule, and "R1" in a record's words is the name of a model."""
    p = page()
    p.options[0].words, p.options[1].words, p.records[1].words = "Lane rule R33 refused it", "room O2 fell and DeepSeek R1 was slow", "DeepSeek R1 was slow"
    claim, false_if, _ = read_look(look(claim="They share R2.", would_be_false_if="O1 or O2 or R2 says no"), p)
    assert claim == "They share “DeepSeek R1 was slow”."
    assert false_if == "“Lane rule R33 refused it” or “room O2 fell and DeepSeek R1 was slow” or “DeepSeek R1 was slow” says no"
    # The model is shown that claim again and copies it. The quote stays, and a number beside it is still checked.
    assert read_look(look(claim=claim, would_be_false_if=false_if), p)[:2] == (claim, false_if)
    with pytest.raises(Unusable, match="cites R7"):
        read_look(look(claim=claim + " As R7 shows."), p)
    with pytest.raises(Unusable, match="cites R33"):
        read_look(look(claim="They share “Lane rule R33”."), p)     # not a quote code made


TEMPLATES = ["one sentence: what these findings would mean together, as you see it now", "One sentence: what these findings would mean...",
             "at most 3 sentences: what the records show", "At most 3 sentences: what the records show. They show nothing."]


@pytest.mark.parametrize("said", ["...", "N/A", "none", "-", "R1", *TEMPLATES])
def test_a_placeholder_or_the_template_is_no_claim(said):
    why = "repeats the template" if said in TEMPLATES else "has no sentence in it"
    for call in (lambda: read_look(look(claim=said), page()), lambda: read_look(look(would_be_false_if=said), page()), lambda: answer(end(claim=said))):
        with pytest.raises(Unusable, match=why):
            call()


def test_unclear_needs_something_open_in_words_and_an_honest_unclear_is_an_answer():
    for open_ in (["..."], ["N/A", "what is still not known, one short sentence each, at most 4"]):
        with pytest.raises(Unusable, match="unclear says what is still open"):
            answer(end(verdict="unclear", still_open=open_))
    got = answer(end(verdict="unclear", claim="It is unclear.", still_open=["...", "who wrote it"], question_for_curiosity="one question worth a longer look of its own, or null"))
    assert (got.verdict, got.claim, got.still_open, got.curiosity_question) == ("unclear", "It is unclear.", ["who wrote it"], None)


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
