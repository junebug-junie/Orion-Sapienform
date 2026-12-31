from __future__ import annotations

import pytest

from orion.common_ground.prompt import door_lines, fenced_prompt
from orion.common_ground.spoken_name import car_speaker, said_name, shown_name
from orion.harness.tests.fixtures import make_thought
from orion.schemas.listener import AtTheDoorV1, ListenerV1, SpokenNameV1
from orion.thought.stance_react import normalize_stance_react_raw

APOSTROPHE = chr(0x2019)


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
    assert said_name(SpokenNameV1(name=name, words=words), transcript) == taken


def test_the_speaker_id_is_the_name_at_the_car_and_nothing_more():
    assert car_speaker("Mary  Ann") == car_speaker("mary ann.") == "car:mary_ann"
    assert car_speaker(" JUNIPER ") == "juniper" and car_speaker("Juniper Lee") == "car:juniper_lee"
    assert said_name(None, "I'm Sam") is None and shown_name("  ") is None and shown_name("Sam,") == "Sam"


@pytest.mark.parametrize("given, kept", [
    ({"name": "Sam", "words": "I'm Sam"}, SpokenNameV1(name="Sam", words="I'm Sam")), (None, None), ("", None), ("Sam", None), ({"name": "Sam"}, None),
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
    said = prompt(AtTheDoorV1(speaker="juniper", name="Juniper"))
    assert "Nobody checked that" in said and "someone you do not know" in said


def test_orions_own_line_has_no_message_of_anybody():
    own = prompt(AtTheDoorV1(speaker="unknown", own_line=True))
    assert "<message>" not in own and "THE MESSAGE" in own and "Nobody has said anything" in own
