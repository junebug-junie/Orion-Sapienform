from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.expecting.ids import expectation_id
from orion.expecting.prompt import (
    GuessReplyError, better, choose, direction_of, guess_prompt, read_guesses, rows_to_place,
)
from orion.schemas.expecting import ExpectationMenuItemV1
from orion.schemas.understanding import UnderstandingCitationV1, UnderstandingClaimV1

NOW = datetime(2026, 12, 25, 18, 0, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)


def item(i, usual=0.5, kind="clock"):
    return ExpectationMenuItemV1(key=f"thing:{i}", family="thing", text=f"thing {i} happens within 3 hours", usual=usual, usual_n=28, usual_kind=kind,
                                 opened_at=NOW, deadline=NOW + 3 * HOUR)


def claim(i, **kw):
    cite = UnderstandingCitationV1(event_id="e", source_kind="prime_thought", occurred_at=NOW, label="a kite")
    return UnderstandingClaimV1(claim_id=f"uc_{i}", claim_text=f"Kite number {i} is still up there.", citations=[cite], **kw)


ITEMS, CLAIMS = [item(1), item(2), item(3), item(4)], [claim(1, expects="It comes down.", expect_by=NOW + HOUR, ends_when="It is down."), claim(2)]
ROOTS = {"uc_1": "root_1", "uc_2": "root_2"}


def reply(*rows):
    return json.dumps({"guesses": [{"thing": t, "why": w, "claims": c, "word": word} for t, w, c, word in rows]})


def test_the_two_prompts_differ_only_by_the_picture():
    with_picture, without = (guess_prompt(ITEMS, at=NOW, last_message=None, claims=c) for c in (CLAIMS, None))
    head, tail = without.split("Things that may happen:")
    assert with_picture.startswith(head) and with_picture.endswith(tail) and "Kite" not in without
    assert "P1 Kite number 1 is still up there.\n   Expects: It comes down. (within 1 h, by 2026-12-25 19:00 UTC) Ends when: It is down.\nP2" in with_picture
    assert "X1 thing 1 happens within 3 hours (usual: 50 in 100)" in without
    assert '"why"' in without and without.index('"why": "') < without.index('"claims": []') < without.index('"word": "'), "the reason comes first"


@pytest.mark.parametrize("last, kind, here", [(5, "clock", True), (45, "clock", False), (None, "clock", False), (None, "just_wrote", True)])
def test_a_message_a_few_minutes_ago_is_said_to_mean_she_is_talking_now(last, kind, here):
    for claims in (CLAIMS, None):
        text = guess_prompt([item(1, kind=kind)], at=NOW, last_message=NOW - timedelta(minutes=last) if last else None, claims=claims)
        assert ("where Juniper lives. She is here now" in text or "ago. She is here now and already talking" in text) is here


@pytest.mark.parametrize("why, way", [
    ("She asked for it, so more likely.", 1), ("It is late, so less likely", -1), ("Usually less likely, but she said so, so more likely.", 1),
    ("Nothing says it is more likely", 1), ("It is not more likely than usual.", 0), ("No reason, so as likely as usual.", 0), ("She is out.", 0),
    ("One would say more likely, but it is as likely as usual", 0), ("It isn't any less likely", 0)])
def test_the_direction_a_reason_ends_on(why, way):
    assert direction_of(why) == way


def test_a_reply_is_read_for_every_thing_and_a_contradiction_is_marked():
    got = read_guesses(reply(("X1", "She asked, so more likely", ["P1", "P9"], "much less"), ("[x2]", "", "P2", "Much_More"), ("X9", "", [], "more"),
                             ("X3", "", [], "maybe"), ("X2", "", [], "less")), ITEMS, CLAIMS)
    first, second, third, fourth = got.by_key.values()
    assert (first.contradicts, first.claim_ids, second.word, second.claim_ids) == (True, ("uc_1",), "much more", ("uc_2",))
    assert third.word == fourth.word == "as usual" and got.unread == 2 and got.contradicting == 1
    again = read_guesses(reply(("X1", "so more likely", [], "more"), ("X2", "", [], "less")), ITEMS, CLAIMS)
    mended = better(got, again)
    assert (mended.by_key["thing:1"].word, mended.by_key["thing:2"].word) == ("more", "much more"), "only what contradicted itself is taken from the second reply"
    settled = better(got, got).settled().by_key["thing:1"]
    assert settled.word == "as usual" and settled.why and settled.contradicts


def test_a_reply_that_left_every_word_out_is_read_from_its_reasons():
    rows = [{"thing": "X1", "why": "She is here, so more likely", "claims": ["P1"]}, {"thing": "X2", "why": "It is late, so much less likely.", "word": ""},
            {"thing": "X3", "why": "Nothing is different, so as likely as usual", "word": None}, {"thing": "X4", "why": "It is a kite."}]
    got = read_guesses(json.dumps({"guesses": rows}), ITEMS, CLAIMS)
    assert [g.word for g in got.by_key.values()] == ["more", "much less", "as usual", "as usual"]
    assert (got.from_reason, got.unread, got.contradicting) == (3, 1, 0), "a reason with no direction is still unread"
    assert [g.unread for g in got.by_key.values()] == [False, False, False, True], "said nothing differs, and said nothing, are told apart"
    assert got.by_key["thing:1"].claim_ids == ("uc_1",)
    wrong = read_guesses(reply(("X1", "so more likely", [], "maybe"), ("X2", "", [], "less")), ITEMS)
    assert (wrong.by_key["thing:1"].word, wrong.from_reason, wrong.unread) == ("as usual", 0, 3), "a word nobody offered is not replaced"
    both = read_guesses(json.dumps({"guesses": [{"thing": "X1", "why": "so more likely"}, {"thing": "X1", "why": "so less likely", "word": "less"}]}), ITEMS)
    assert (both.by_key["thing:1"].word, both.from_reason) == ("less", 0), "a word that was said wins"
    assert better(read_guesses(reply(("X1", "so more likely", [], "less")), ITEMS), got).from_reason == 1, "counted when it came with the second reply"


@pytest.mark.parametrize("why", ["so no more or less likely", "so neither more nor less likely", "She is more likely to be asleep, so this is unlikely",
                                 "It was more likely this morning, but nothing suggests it now", "so not more likely", ""])
def test_a_reason_that_does_not_end_as_asked_is_not_made_into_a_guess(why):
    got = read_guesses(json.dumps({"guesses": [{"thing": "X1", "why": why}, {"thing": "X2", "word": "more"}]}), ITEMS)
    assert (got.by_key["thing:1"].word, got.from_reason, got.unread) == ("as usual", 0, 3)


@pytest.mark.parametrize("text", ["", "no idea", "{}", '{"guesses": []}', '{"guesses": [{"thing": "X7", "word": "more"}]}', '{"guesses": "more"}'])
def test_a_reply_nobody_can_read_is_never_as_usual(text):
    with pytest.raises(GuessReplyError):
        read_guesses(text, ITEMS)


def test_at_most_three_are_placed_the_strongest_first_and_a_claim_in_one_open_guess():
    got = read_guesses(reply(("X1", "", ["P1"], "more"), ("X2", "", ["P1"], "much less"), ("X3", "", [], "as usual"), ("X4", "", ["P2"], "less")), ITEMS, CLAIMS)
    assert choose(got, ITEMS, ROOTS, ()) == ["thing:2", "thing:4"], "the first thing rests on the claim of the stronger second"
    assert choose(got, ITEMS, ROOTS, {"root_1"}) == ["thing:4"]
    every = read_guesses(reply(*((f"X{i}", "", [], "more") for i in range(1, 5))), ITEMS)
    assert choose(every, ITEMS, {}, ()) == ["thing:1", "thing:2", "thing:3"]


def test_what_is_placed_and_its_comparison():
    said = read_guesses(reply(("X1", "She said so.", ["P1"], "much more")), ITEMS, CLAIMS)
    plain = read_guesses(reply(("X1", "", [], "as usual")), ITEMS)
    kw = dict(run_id="run", version_id="v", roots=ROOTS, at=NOW)
    rows = rows_to_place(["thing:1"], ITEMS, said, plain, **kw)
    assert [(r.with_picture, r.word, round(r.stated, 3), r.claim_ids, r.root_claim_ids) for r in rows] == [
        (True, "much more", 0.8, ["uc_1"], ["root_1"]), (False, "as usual", 0.5, [], [])]
    assert [r.expectation_id for r in rows] == [expectation_id("run", "thing:1", p) for p in (True, False)]
    assert rows == rows_to_place(["thing:1"], ITEMS, said, plain, **kw), "a second try places the same rows"
    silent = read_guesses(reply(("X2", "", [], "more")), ITEMS)
    assert [r.with_picture for r in rows_to_place(["thing:1"], ITEMS, said, silent, **kw)] == [True], "silence is not stored as a comparison"
