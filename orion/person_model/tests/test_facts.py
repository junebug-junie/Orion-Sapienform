"""Person questions and facts (orion/person_model/facts.py, categories.yaml)."""

from __future__ import annotations

from orion.person_model import facts as pf
from orion.schemas.person_model import PersonRefV1


def test_first_question_about_someone_is_who_they_are_to_you() -> None:
    assert pf.next_question(name="Sam", role="other", done=()) == ("relationship", "How do you know Sam? For example: a family friend, a neighbor, a classmate of your kid.")


def test_questions_follow_the_yaml_order_and_skip_done_ones() -> None:
    asked = []
    done: set = set()
    while (nxt := pf.next_question(name="Sam", role="other", done=done)) is not None:
        asked.append(nxt[0])
        done.add(nxt[0])
    assert asked[:5] == ["relationship", "pronouns", "age", "gender", "preferences"]
    assert "goals" not in asked          # about_other is null
    assert "sexuality" not in asked and "animal_kind" not in asked
    assert asked[-1] == "anything_else"


def test_the_interlocutor_gets_you_questions_and_self_gets_none() -> None:
    assert pf.next_question(name="Alex", role="interlocutor", done=()) == (
        "gender", "What is your gender, in your own words?")
    assert pf.next_question(name="Orion", role="self", done=()) is None


def _asked(role: str) -> list:
    asked: list = []
    while (nxt := pf.next_question(name="Biscuit", role=role, done=asked)) is not None:
        asked.append(nxt[0])
    return asked


def test_sexuality_is_only_for_the_interlocutor() -> None:
    """Juniper, 2026-12-17: off every card and out of every question but the interlocutor's own."""
    assert "sexuality" in _asked("interlocutor") and "sexuality" in pf.categories_for("interlocutor")
    for role in ("other", "animal", "self"):
        assert "sexuality" not in _asked(role) and "sexuality" not in pf.categories_for(role), role


def test_orions_own_card_keeps_gender_and_goals() -> None:
    """Orion's review of PR #5326: the rule about other people must not empty Orion's own card."""
    assert {"gender", "goals"} <= set(pf.categories_for("self")) and _asked("self") == []


def test_an_animal_gets_its_own_questions() -> None:
    assert pf.next_question(name="Biscuit", role="animal", done=()) == (
        "animal_kind", "What kind of animal is Biscuit? For example: a dog, a cat, and the breed if you know it.")
    assert _asked("animal") == ["animal_kind", "relationship", "pronouns", "age", "preferences", "routines",
                                "anything_else"]
    assert not {"gender", "sexuality", "goals"} & set(pf.categories_for("animal"))
    assert "animal_kind" not in pf.categories_for("other") + pf.categories_for("interlocutor")


def test_no_question_guesses_a_pronoun_for_someone_else() -> None:
    for c in pf.load_categories():
        for template in filter(None, (c.about_other, c.about_animal)):
            text = template.format(name="Sam").lower().split()
            assert not {"she", "he", "her", "his", "him", "they", "them", "their"} & set(t.strip("?,.") for t in text), c.key


def test_sensitive_categories_are_marked() -> None:
    sensitive = {c.key for c in pf.load_categories() if c.sensitive}
    assert {"gender", "sexuality"} <= sensitive


def test_ask_ref_round_trips_and_rejects_unknown_categories() -> None:
    ref = pf.ask_ref("person-1", "gender")
    assert pf.parse_ask_ref(ref) == ("person-1", "gender")
    assert pf.parse_ask_ref("person-1|shoe_size") is None
    assert pf.parse_ask_ref("garbage") is None


def test_answers_are_kept_verbatim_only_whitespace_collapsed() -> None:
    assert pf.answer_value("  my   neighbor's kid ") == "my neighbor's kid"
    assert pf.answer_value("   ") is None


_ORION_REF = "chat_response:868ed31f-caf6-4706-a757-8e0fa6a3d120"


def test_stated_pronouns_include_orion_and_skip_anyone_with_none() -> None:
    people = [
        PersonRefV1(node_id="r-you", display_name="Alex", role="interlocutor", pronouns="she/her",
                    pronouns_evidence=[{"source_kind": "chat_prompt", "source_ref": "chat_prompt:juniper",
                                        "quote": "she/her"}]),
        PersonRefV1(node_id="r-self", display_name="Orion", role="self", pronouns="they/them",
                    pronouns_evidence=[{"source_kind": "chat_response", "source_ref": _ORION_REF,
                                        "quote": "Pronouns — they/them"}]),
        PersonRefV1(node_id="r-x", display_name="Sam"),
    ]
    facts = {f["person_id"]: f for f in pf.stated_pronoun_facts(people)}
    assert set(facts) == {"r-you", "r-self"}
    self_fact = facts["r-self"]
    assert self_fact["value_text"] == "they/them"
    assert self_fact["voice"] == "authored_profile"
    assert self_fact["source_ref"] == _ORION_REF
    assert "AGENTS.md" not in self_fact["source_ref"]
    assert not self_fact["source_ref"].startswith("chat_prompt:")
    assert self_fact["source_ref"] != "config/person_model/people.yaml"


def test_orions_real_file_emits_one_pronoun_fact_from_the_chat_response() -> None:
    """Acceptance check 1: against today's people.yaml, not a hand-built row."""
    from orion.person_model.person import load_people

    people = load_people()
    self_row = next(p for p in people if p.role == "self")
    facts = [f for f in pf.stated_pronoun_facts(people) if f["person_id"] == self_row.node_id]
    assert len(facts) == 1
    fact = facts[0]
    assert fact["voice"] == "authored_profile"
    assert fact["value_text"] == "they/them"
    assert fact["source_ref"] == _ORION_REF
    assert "AGENTS.md" not in fact["source_ref"]
    assert not fact["source_ref"].startswith("chat_prompt:")
    assert "people.yaml" not in fact["source_ref"]
