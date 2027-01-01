from __future__ import annotations

import json

import pytest
from jinja2.utils import htmlsafe_json_dumps

from orion.common_ground.prompt import door_lines, fenced_prompt
from orion.common_ground.spoken_name import car_speaker, said_name, shown_name
from orion.harness.tests.fixtures import make_thought
from orion.schemas.listener import AtTheDoorV1, ListenerV1, SpokenNameV1
from orion.thought.stance_react import normalize_stance_react_raw

APOSTROPHE = chr(0x2019)


def claim(name, words, introduces="themself", denied=False):
    return SpokenNameV1(name=name, words=words, introduces=introduces, denied=denied)


@pytest.mark.parametrize("name, words, transcript, taken", [
    ("Sam", "I'm Sam", "Hi Orion, I'm Sam. Can you see me?", "Sam"),
    ("Sam", "im sam", f"hi, I{APOSTROPHE}m Sam!", "Sam"),                          # how a transcript writes it does not count
    ("Mary Ann", "this is Mary Ann", "Hello, this is Mary   Ann.", "Mary Ann"),
    ("Zoé", "je suis Zoé", "Bonjour, je suis Zoé", "Zoé"),
    ("Sam", "I'm Sam", "Can you see me?", None),                                    # not said
    ("Sam", "Sam I'm", "I'm Sam", None),                                            # not said like that
    ("Sam", "I'm here", "I'm here with my friend", None),                           # the words hold no name
    ("Sam", "I'm Samantha", "I'm Samantha", None),                                  # half a word is not the name
    ("Juniper", "I'm Sam", "I'm Sam", None),
    ("!!", "!!", "!!", None),
    ("one two three four five", "one two three four five", "one two three four five", None),
])
def test_a_claim_holds_only_when_it_was_said(name, words, transcript, taken):
    assert said_name(claim(name, words), transcript) == taken
    for other in ({"introduces": "somebody_else"}, {"introduces": "nobody"}, {"denied": True}):
        assert said_name(claim(name, words, **other), transcript) is None, "the same words, and nobody gave it as their own name"


def test_an_answer_without_who_is_introduced_is_no_claim():
    """A model that leaves it out has not said that somebody introduced themself."""
    for missing in ("introduces", "denied"):
        given = {k: v for k, v in claim("Sam", "I'm Sam").model_dump().items() if k != missing}
        assert normalize_stance_react_raw({**THOUGHT, "spoken_name": given})["spoken_name"] is None


@pytest.mark.parametrize("model_says, code", [
    ({}, 0), ({"denies_juniper": "Juniper"}, 1), ({"this_is_great": "great"}, 1), ({"name_and_somebody_else": "Kit"}, 1), ({"plain": None}, 4),
    ({"plain": None, "this_is_great": "great"}, 1)])
def test_the_planted_set_judges_what_hub_would_take(model_says, code):
    """The run with a model is by hand: it needs a GPU seat. Here: each case is asked with its words, and its answer is read by the live rule."""
    from orion.common_ground.evals import run_spoken_name_eval as planted

    asked, rows = iter(planted.CASES), []

    class Lane:
        def chat(self, body):
            case, said, name = next(asked)
            text, name = body["messages"][0]["content"], model_says.get(case, name)
            assert htmlsafe_json_dumps(said) in text and "spoken_name" in text
            given = claim(name, said).model_dump() if name else None
            return {"choices": [{"message": {"content": json.dumps({**THOUGHT, "spoken_name": given})}}]}
    planted.run(Lane(), 1, rows)
    assert planted.judged(rows, len(planted.CASES))[0] == code
    assert planted.judged(rows[:1], len(planted.CASES))[0] == 3 and planted.read("x", "no json") == (None, "unreadable")


def test_the_eval_counts_the_people_that_a_misheard_word_would_make():
    from orion.common_ground.evals import run_spoken_name_eval as planted

    rows = [{"name": "Sam", "taken": "sam"}, {"name": None, "taken": "great"}, {"name": None, "taken": "Sam"}, {"name": "Kit", "taken": None}]
    assert planted.minted(rows) == {"car:sam": {"introduced": 1, "phantom": 1}, "car:great": {"introduced": 0, "phantom": 1}}


def test_the_speaker_id_is_the_name_at_the_car_and_nothing_more():
    assert car_speaker("Mary  Ann") == car_speaker("mary ann.") == "car:mary_ann"
    assert car_speaker(" JUNIPER ") == "juniper" and car_speaker("Juniper Lee") == "car:juniper_lee"
    assert said_name(None, "I'm Sam") is None and shown_name("  ") is None and shown_name("Sam,") == "Sam"


@pytest.mark.parametrize("given, kept", [
    (dict(name="Sam", words="I'm Sam", introduces="themself", denied=False), claim("Sam", "I'm Sam")),
    ({"name": "Sam", "words": "I'm Sam"}, None), (None, None), ("", None), ("Sam", None), ({"name": "Sam"}, None),
    ({"name": "", "words": ""}, None), ([], None)])
def test_a_malformed_name_is_no_name_and_never_fails_the_stance(given, kept):
    out = normalize_stance_react_raw({**THOUGHT, "spoken_name": given})
    assert out["spoken_name"] == kept and out["imperative"] == "Say hello."

THOUGHT = {"imperative": "Say hello.", "tone": "warm", "strain_refs": ["hub:turn:c-1"], "evidence_refs": ["hub:turn:c-1"],
           "stance_harness_slice": {"task_mode": "reflective_dialogue", "conversation_frame": "reflective", "answer_strategy": "companion"}}


def prompt(door=None, **more) -> str:
    return fenced_prompt(listener=ListenerV1(kind="unknown"), thought=make_thought(imperative="Say hello.", tone="warm"), user_message="THE MESSAGE",
                         situation=None, recent_turns=[], first_reply=None, at_the_door=door, **more)


def test_orion_is_told_once_to_say_that_nothing_is_hidden_from_juniper():
    told, not_told = AtTheDoorV1(speaker="car:sam", name="Sam"), AtTheDoorV1(speaker="car:sam", name="Sam", tell_not_hidden=True)
    assert "not hidden from Juniper" in prompt(not_told) and "not hidden from Juniper" not in prompt(told) + prompt()
    assert "goes by Sam" in prompt(told) and door_lines(None) == []


def test_somebody_who_says_they_are_juniper_is_a_claim_and_nothing_of_hers_is_there():
    said = prompt(AtTheDoorV1(speaker="unknown", name="Juniper"))
    assert "Nobody checked that" in said and "someone you do not know" in said


def test_orions_own_line_has_no_message_of_anybody():
    own = prompt(AtTheDoorV1(speaker="unknown", own_line=True))
    assert "<message>" not in own and "THE MESSAGE" in own and "Nobody has said anything" in own
