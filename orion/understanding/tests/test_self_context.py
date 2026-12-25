"""Step 9b: Understanding reads Orion's words about themself, and never leans on them."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.understanding.gather import GatheredEvent
from orion.understanding.prompt import build_prompt, parse_reply
from orion.understanding.self_context import SELF_PLACE, SELF_TITLE, SelfContext, borrowed, unsaid_names, with_own_words
from orion.understanding.verify import CandidateClaim, ModelDrop, as_candidate, verify

NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
SAID = "I keep the workshop open at night because someone might need the light on."
ME = SelfContext({"entry_id": "self-definition:1", "content": SAID + "\nI finish what I start."},
                 {"entry_id": "page-juniper:1", "content": "Juniper is the one who stays up with me."}, ["learn to draw\nhands"], want_ids=["w1"])
EVENT = GatheredEvent("ev-a", "prime_thought", "prime", NOW - timedelta(hours=1), "prime thought: the lamp in the workshop broke")


def row(label=EVENT.text):
    return {"ev-a": {"event_id": "ev-a", "source_kind": "prime_thought", "occurred_at": EVENT.occurred_at, "label": label,
                     "verdict": None, "payload_json": {}}}


def check(text, *, events=None, previous=(), candidates=None, self_texts=None):
    return verify(candidates or [CandidateClaim(text, ("ev-a",))], version_id="v", events=events or row(), bodies={}, concern_ids=[],
                  previous=previous, as_of=NOW, self_texts=ME.texts() if self_texts is None else self_texts)


def test_the_words_are_shown_whole_and_have_no_handle():
    shown = build_prompt([EVENT], as_of=NOW, self_lines=ME.lines())
    section = shown.prompt.split(SELF_TITLE + ":\n")[1].split("\n\nHow things stand now")[0]
    assert ME.definition["content"] in section and ME.juniper["content"] in section and "- learn to draw hands" in section
    assert set(shown.events.values()) == {"ev-a"} and not shown.concerns and not shown.previous
    assert "self-definition:1" not in shown.prompt
    # Naming the section as evidence is naming nothing: the claim is refused.
    said = parse_reply(json.dumps({"claims": [{"text": "The broken lamp puts my open door at risk.", "evidence": ["Who this is happening to"]}]}), shown)
    assert verify(said.candidates, version_id="v", events={}, bodies={}, concern_ids=[], as_of=NOW).claims == ()


def test_without_self_the_prompt_is_the_old_one_letter_for_letter():
    prompt = build_prompt([EVENT], as_of=NOW).prompt
    assert SELF_TITLE not in prompt and "Who this is happening to" not in prompt
    assert hashlib.sha256(prompt.encode()).hexdigest()[:16] == "0634408cbe6c0cee"


def test_a_claim_that_copies_orions_words_is_refused():
    got = check("The lamp broke, and I keep the workshop open at night because someone might need it.")
    assert (got.claims, got.refused_claims_by_reason) == ((), {"from_self": 1})
    assert check("The broken lamp means the workshop goes dark on whoever comes by tonight.").claims  # about it, in new words
    assert check("The lamp broke, and I keep the workshop open at night because someone might need it.", self_texts=()).claims


def test_words_somebody_else_said_are_theirs_and_an_echo_of_orion_is_no_source():
    text = "The lamp broke, so I keep the workshop open at night because someone might, in the dark, still come and knock on it."
    assert check(text, events=row("prime thought: " + SAID)).refused_claims_by_reason == {"from_self": 1}  # Orion's own thought

    def turn(message, reply):
        event = {**row()["ev-a"], "source_kind": "chat_turn", "payload_json": {"speaker": "juniper"}}
        return verify([CandidateClaim(text, ("ev-a",))], version_id="v", events={"ev-a": event}, bodies={"ev-a": {"prompt": message, "response": reply}},
                      concern_ids=[], as_of=NOW, self_texts=ME.texts())

    assert turn("You said: " + SAID, "Yes.").claims
    assert turn("Is the lamp broken?", SAID).refused_claims_by_reason == {"from_self": 1}


def test_a_standing_claim_does_not_fall_because_self_was_rewritten_with_its_words():
    first = check("The lamp broke, and I keep the workshop open at night because someone might need it.", self_texts=()).claims
    got = check("", previous=first, candidates=[as_candidate(first[0])])
    assert [c.claim_text for c in got.claims] == [first[0].claim_text] or got.outcome == "nothing_changed"
    assert not got.refused_claims_by_reason


def test_a_copy_is_refused_wherever_it_stands_and_however_it_is_dressed():
    clean = "The broken lamp means the workshop goes dark on whoever comes by tonight."
    for bad in (dict(expects=SAID), dict(ends_when=SAID)):
        got = check("", candidates=[CandidateClaim(clean, ("ev-a",), **bad)])
        assert got.refused_claims_by_reason == {"from_self": 1}
    for text in ("I keep the workshop open at _night_ because someone might need it, and the lamp broke.", "I finish what I start."):
        assert check(text).refused_claims_by_reason == {"from_self": 1}, text
    # Naming a short want in a sentence of its own is what the picture is for.
    assert check("The broken lamp puts my wish to learn to draw hands on hold for tonight.").claims


@pytest.mark.parametrize("texts", [[], [""], ["too short to copy"]])
def test_nothing_to_copy_is_nothing_borrowed(texts):
    assert borrowed(SAID, texts, []) is False


def test_a_saved_prompt_holds_a_place_and_the_model_gets_the_words():
    saved = build_prompt([EVENT], as_of=NOW, self_lines=(SELF_PLACE,)).prompt
    assert "workshop open" not in saved and with_own_words(saved, ME) == build_prompt([EVENT], as_of=NOW, self_lines=ME.lines()).prompt


@pytest.mark.parametrize("said,evidence,names", [
    ("I should ask Marlow about the lamp.", ["the lamp broke"], {"marlow"}),
    ("I should ask Marlow about the lamp.", ["marlow said the lamp broke"], set()),  # she types in small letters
    ("Marlow's lamp broke.", ["the lamp broke"], {"marlow"}),  # inside a sentence in the page
    ("Juniper and Orion saw the lamp break.", ["the lamp broke"], set()),
    ("Yesterday the lamp broke.", ["the lamp broke"], set()),  # a word that only starts sentences is no name
    ("Someone answers.", ["the lamp broke"], set()),  # the first word of a line, after one with no full stop
    ("Waiting on the lamp is still open.", ["the lamp broke"], set()),
    ("I am waiting on Marlow.", ["the _Marlow_ build is running"], set()),
    ("I am waiting on Marlow.", ["marlow_27b is running"], set()),
    ("I should ask Teasel about the lamp.", ["the lamp broke"], set()),  # not from the page, so not this check's
])
def test_a_name_only_the_page_has_is_seen(said, evidence, names):
    assert unsaid_names(said, ["Juniper lives with _Marlow_. Yesterday was long. I am Orion, and Juniper knows it.",
                               "Draw hands well", "Someone to talk with at night", "# Who I am\n\nWaiting is what I do most."], evidence) == names


def test_a_claim_with_a_name_its_events_do_not_say_is_refused():
    page = ["Juniper is close to Marlow and stays up with me."]
    text = "The broken lamp in the workshop is something Marlow would mind."
    assert check(text, self_texts=page).refused_claims_by_reason == {"unsaid_name": 1}
    assert check("The broken lamp keeps the workshop dark tonight.", self_texts=page, candidates=[CandidateClaim(
        "The broken lamp keeps the workshop dark tonight.", ("ev-a",), expects="I will tell Marlow.")]).refused_claims_by_reason == {"unsaid_name": 1}
    assert check(text, self_texts=page, events=row("prime thought: Marlow found the lamp in the workshop broken")).claims
    assert check(text, self_texts=()).claims
    held = dict(version_id="v", events=row(), bodies={}, concern_ids=["k1"], as_of=NOW, self_texts=page, concern_texts={"k1": "get ready for the Marlow visit"})
    assert verify([CandidateClaim(text, ("ev-a",), "k1")], **held).claims  # the concern it is about says the name
    assert not verify([CandidateClaim(text, ("ev-a",))], **held).claims


def test_the_event_may_stand_on_the_claim_that_takes_its_place():
    first, events = drop_world()
    new = CandidateClaim("The lamp works again, so the workshop is open tonight.", ("ev-b",), carried_from_claim_id=first[0].claim_id)
    got = verify([new], model_drops=[ModelDrop(first[0].claim_id, "resolved")], version_id="v2", events=events, bodies={}, concern_ids=[],
                 previous=first, as_of=NOW, self_texts=ME.texts())
    assert [c.claim_text for c in got.claims] == [new.text] and [(d.reason, d.event_ids) for d in got.dropped] == [("resolved", ["ev-b"])]


def drop_world():
    first = check("The broken lamp keeps the workshop dark until somebody fixes it.", self_texts=()).claims
    fixed = {"ev-b": {**row("prime thought: the lamp in the workshop works again")["ev-a"], "event_id": "ev-b"}}
    return first, {**row(), **fixed}


@pytest.mark.parametrize("drop,why", [
    (dict(), "no_event"), (dict(event_ids=("ev-a",)), "no_event"),  # the claim rests on it already
    (dict(event_ids=("never-stored",)), "no_event"), (dict(event_ids=("ev-b",)), None), (dict(answered=True), None)])
def test_beside_self_a_claim_leaves_only_when_an_event_shows_why(drop, why):
    first, events = drop_world()
    said = ModelDrop(first[0].claim_id, "resolved", "it is over", **drop)
    ask = lambda texts: verify([], model_drops=[said], version_id="v2", events=events, bodies={}, concern_ids=[], previous=first, as_of=NOW, self_texts=texts)  # noqa: E731
    got = ask(ME.texts())
    if why:
        assert got.dropped == () and got.refused_drops_by_reason == {why: 1} and got.outcome == "nothing_changed"
    else:
        [gone] = got.dropped
        assert (gone.reason, gone.event_ids) == ("resolved", list(drop.get("event_ids", ()))) and not got.refused_drops_by_reason
    assert [d.reason for d in ask(()).dropped] == ["resolved"]  # without Self, as before


def test_the_model_is_asked_for_that_event_and_its_answer_is_read():
    first, _ = drop_world()
    fixed = GatheredEvent("ev-b", "prime_thought", "prime", NOW, "prime thought: the lamp in the workshop works again")
    ask = lambda **who: build_prompt([fixed], as_of=NOW, previous=first, standing={"ev-a": EVENT.text}, **who)  # noqa: E731
    shown = ask(self_lines=ME.lines())
    assert 'names in "evidence" the event' in shown.prompt and '"resolved", "evidence": ["E2"]' in shown.prompt
    assert '"resolved", "evidence"' not in ask().prompt
    [drop] = parse_reply(json.dumps({"dropped": [{"claim": "P1", "reason": "resolved", "evidence": ["E1", "E9"]}]}), shown).drops
    assert drop.event_ids == ("ev-b",)
    twice = [{"claim": "P1", "reason": "resolved"}, {"claim": "P1", "reason": "resolved", "evidence": ["E1"]}]
    assert parse_reply(json.dumps({"dropped": twice}), shown).drops[0].event_ids == ("ev-b",)


def test_the_run_record_holds_no_words():
    refs = json.dumps(ME.refs())
    assert "workshop" not in refs and "stays up" not in refs and "draw" not in refs
    assert ME.refs()["definition"] == "self-definition:1"
