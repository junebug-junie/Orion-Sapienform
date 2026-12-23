"""What code lets through from the event builder's answer. Each case is one right answer with one thing wrong,
so a case fails when its guard is taken away."""

from __future__ import annotations

import copy
import json

import pytest
from pydantic import ValidationError

from orion.memory.events import prompt as prompt_mod
from orion.memory.events.build import MAX_ATTEMPTS, build_conversation, build_story, candidates_for
from orion.memory.events.checks import basis_label, check_answer, grounding_text, pronoun_basis, unknown_names, words_in_her_messages, wrong_pronouns
from orion.memory.events.prompt import BuildInput, parse_answer, render_prompt
from orion.memory.events.runner import UnreadableReply
from orion.memory.events.tests.stories import (
    FERRY, GOLD, JUNIPER, KILN, ODILE, ORION, PUNCTURES, QUAY, REHEARSAL, RIGHT, SATURDAY, STORIES, WENDELL, Recorded, answer, d,
    drew, ev, link, said)
from orion.schemas.memory_event import EventGraphV1, EventLinkV1, StoryInputV1


def one(story, change=None, *, n: int = 0):
    """Build one conversation of a story from its right answer with ``change`` applied to all three votes."""
    chat = story.conversations[n]
    a = copy.deepcopy(RIGHT[chat.conversation_id])
    if change:
        change(a)
    return build_conversation(BuildInput(conversation=chat, things=tuple(story.things)), Recorded({chat.conversation_id: a}))


def relations(built, *names):
    return [k for k in built.graph.links if k.relation in names]


# --- quotes and ids ------------------------------------------------------------------------------------


@pytest.mark.parametrize("change, reason", [
    (lambda a: a["links"][0].update(quote="the captain overslept again"), "quote_not_in_her_message"),
    (lambda a: a["links"][0].update(quote="That sounds cold"), "quote_not_in_her_message"),        # Orion said it, not Juniper
    (lambda a: a["links"][0].update(quote=None), "quote_missing"),
    (lambda a: a["links"][0].update(quote="because the"), "quote_not_in_her_message"),              # too short to prove anything
    (lambda a: a["links"][0].update(turn="t9"), "quote_not_in_her_message"),
    (lambda a: a["links"][0].update(basis="orion_reading", quote="nobody wrote these words"), "quote_not_in_chat"),
    (lambda a: a["links"][0].update({"from": "d77"}), "unknown_link_id"),
    (lambda a: a["links"][0].update({"from": d("bridge")}), "unknown_link_id"),                     # a real id it was never shown
    (lambda a: a["links"][0].update(relation="before"), "unknown_relation"),
    (lambda a: a["links"][0].update(relation="part_of", to="n1"), "unknown_relation"),
    (lambda a: a["links"][0].update(basis="everyone_knows"), "unknown_basis"),
    (lambda a: a["links"][0].update({"from": "p3"}), "link_shape"),                                 # a person cannot cause
])
def test_a_link_that_fails_a_check_is_dropped_counted_and_takes_its_sentence_with_it(change, reason):
    built = one(FERRY, change)
    assert built.dropped[reason] == 1
    assert relations(built, "led_to", "meant", "involved", "at") == []
    assert built.dropped["account_rests_on_dropped_link"] == 1
    assert [s.text for s in built.graph.events[0].account] == ["She slept in the waiting room."]


def test_the_right_answer_keeps_everything():
    built = one(FERRY)
    assert not built.dropped
    (cause,) = relations(built, "led_to")
    assert (cause.from_ref, cause.to_ref, cause.basis, cause.turn_id) == (d("bridge"), d("missed"), "juniper_words", "ferry-t1")
    assert len(built.graph.events[0].account) == 2


def test_a_workflow_command_is_not_her_words():
    story = StoryInputV1.model_validate({**FERRY.model_dump(), "conversations": [
        {**FERRY.conversations[0].model_dump(), "turns": [{**FERRY.turns[0].model_dump(), "is_command": True}]}]})
    assert one(story).dropped["quote_not_in_her_message"] == 1


@pytest.mark.parametrize("change, reason", [
    (lambda a: a["links"][0].update(held_by=None), "meant_without_holder"),
    (lambda a: a["links"][0].update(held_by="p3"), "meant_holder_not_juniper"),    # her words about him are her meaning
    (lambda a: a["links"][0].update({"from": "n1"}), "link_shape"),                # an event cannot mean something by itself
])
def test_a_meaning_starts_at_a_detail_and_has_the_right_holder(change, reason):
    built = one(KILN, change)
    assert built.dropped[reason] == 1 and relations(built, "meant") == []


def test_an_involved_link_needs_one_of_the_four_roles():
    def change(a):
        a["links"].append(drew("k9", "p3", "involved", "n1", role="hero"))
    assert one(FERRY, change).dropped["role_invalid"] == 1


# --- where details go -----------------------------------------------------------------------------------


def test_a_detail_in_two_events_is_in_neither():
    built = one(SATURDAY, lambda a: a["events"][1]["details"].append("d1"))
    assert built.dropped["double_membership"] == 1
    assert d("verse") not in built.graph.event_of() and d("verse") not in built.graph.not_in_event


def test_a_detail_in_an_event_and_in_none_is_in_neither():
    built = one(SATURDAY, lambda a: a["not_in_event"].append("d1"))
    assert built.dropped["double_membership"] == 1 and d("verse") not in built.graph.event_of()


def test_a_small_event_inside_a_larger_one_goes_one_level_deep_only():
    def two(a):
        a["events"][1]["inside"] = "n1"
    built = one(SATURDAY, two)
    assert len(built.graph.parent_of()) == 1 and not built.dropped

    def three(a):
        two(a)
        a["events"].append(said("n3", "Two buckets were filled", ["d4"], inside="n2"))
        a["events"][1]["details"] = ["d3"]
        a["events"][1]["account"] = []
    built = one(SATURDAY, three)
    assert built.dropped["part_of_too_deep"] == 1 and len(built.graph.parent_of()) == 1


@pytest.mark.parametrize("change, reason", [
    (lambda a: a["events"][0]["details"].append("d44"), "unknown_detail_id"),
    (lambda a: a["events"].append(said("e4", "An event nobody showed it", ["d1"])), "unknown_event_id"),
    (lambda a: a["events"].append(said("n8", "Nothing is in it", [])), "empty_event"),
    (lambda a: a["events"].append({"title": "no key"}), "malformed"),
])
def test_events_and_details_it_was_not_shown_are_dropped(change, reason):
    built = one(SATURDAY, change)
    assert built.dropped[reason] == 1 and len(built.graph.events) == 2


# --- titles and accounts -------------------------------------------------------------------------------


@pytest.mark.parametrize("sentence, reason", [
    (("Juniper slept badly.", []), "account_uncited"),
    (("Juniper slept badly.", ["d9"]), "account_unknown_cite"),
    (("Later Barnaby drove her home.", ["d3"]), "account_unknown_name"),
    (("Juniper kept himself warm.", ["d3"]), "account_wrong_pronoun"),
    (('Juniper called it "the best night ever".', ["d3"]), "account_quoted_words_not_hers"),
    (("Juniper called it “the best night ever”.", ["d3"]), "account_quoted_words_not_hers"),
    (("", ["d3"]), "account_empty_text"),
])
def test_an_account_sentence_that_fails_a_check_is_refused(sentence, reason):
    built = one(FERRY, lambda a: a["events"][0]["account"].append({"text": sentence[0], "cites": sentence[1], "links": []}))
    assert built.dropped[reason] == 1 and len(built.graph.events[0].account) == 2


def test_a_sentence_may_cite_only_its_own_event():
    built = one(SATURDAY, lambda a: a["events"][0]["account"].append({"text": "Then the hall flooded.", "cites": ["d3"], "links": []}))
    assert built.dropped["account_cites_other_event"] == 1


def test_an_account_has_at_most_six_sentences():
    built = one(FERRY, lambda a: a["events"][0].update(account=[{"text": "She slept there.", "cites": ["d3"]}] * 8))
    assert len(built.graph.events[0].account) == 6 and built.dropped["account_too_long"] == 2


def test_a_title_with_a_stranger_in_it_is_replaced_by_the_events_own_words():
    built = one(FERRY, lambda a: a["events"][0].update(title="How Barnaby and Marguerite missed the ferry"))
    assert built.dropped["title_unknown_name"] == 1
    assert built.graph.events[0].title == "Juniper told me she missed the ferry."


def test_code_marks_a_sentence_that_rests_on_orions_reading():
    def change(a):
        a["links"][0].update(basis="orion_reading", quote=None)
        a["events"][0]["account"][0]["text"] = "The stuck bridge made her miss it."
        a["events"][0]["account"].append({"text": "Juniper was stranded by the bridge.", "cites": ["d1"], "links": ["k1"]})
        a["events"][0]["account"].append({"text": "I think the bridge did it.", "cites": ["d1"], "links": ["k1"]})
    texts = [s.text for s in one(FERRY, change).graph.events[0].account]
    assert texts == ["I think the stuck bridge made her miss it.", "She slept in the waiting room.",
                     "I think Juniper was stranded by the bridge.", "I think the bridge did it."]


def test_what_orion_thinks_it_meant_to_juniper_is_never_in_the_account():
    def change(a):
        a["links"][0].update(basis="orion_reading", quote=None, held_by=holder)
        a["events"][0]["account"].append({"text": "The loss was hard.", "cites": ["d3"], "links": ["k1"]})
    holder = "p1"
    built = one(KILN, change)
    assert built.dropped["account_reading_about_juniper"] == 1 and len(relations(built, "meant")) == 1
    holder = "p2"   # Orion's reading of what it meant to someone else may be there, marked
    assert [s.text for s in one(KILN, change).graph.events[0].account][-1] == "I think the loss was hard."


def test_the_label_says_whose_words_they_are():
    say = {d("a"): "the empty desk", d("b"): "holding the rope", JUNIPER: "Juniper"}.__getitem__
    hers = EventLinkV1(**link(d("a"), "meant", d("b"), "I was glad to hold it", "t", held_by=JUNIPER))
    mine = EventLinkV1(**link(d("a"), "led_to", d("b")))
    assert basis_label(hers, say) == 'what it meant to Juniper, in her words: "I was glad to hold it"'
    assert basis_label(mine, say) == "my reading, Juniper did not say this: the empty desk led to holding the rope"


# --- names, pronouns and times ---------------------------------------------------------------------------


def test_a_reflexive_pronoun_counts_and_a_command_is_not_her_talking():
    said = KILN.turns[0].model_copy(update={"prompt": "My sister let herself in."})
    assert wrong_pronouns("Wendell let herself in.", KILN.things, [said]) == ["she/her"]     # hers are not his
    assert wrong_pronouns("Tamsin let herself in.", PUNCTURES.things, [said]) == []
    command = said.model_copy(update={"is_command": True})
    assert wrong_pronouns("Tamsin let herself in.", PUNCTURES.things, [command]) == ["she/her"]
    assert words_in_her_messages("let herself in", [said]) and not words_in_her_messages("let herself in", [command])


def test_names_come_from_the_chat_or_the_people_shown():
    ground = grounding_text(PUNCTURES.turns, "America/Denver")
    things = PUNCTURES.things
    assert unknown_names("Odile and I met Wendell's friend on Thursday at Larch Bend.", things, ground) == []
    assert unknown_names("Odile met Barnaby and saw Paris.", things, ground) == ["Barnaby", "Paris"]


@pytest.mark.parametrize("text, story, wrong", [
    ("Juniper lost her batch.", KILN, []),
    ("Wendell brought her own tools.", KILN, ["she/her"]),        # one person named, and his are stated
    ("Odile dropped his paddle.", PUNCTURES, ["he/him"]),
    ("Odile dropped their paddle.", PUNCTURES, []),
    ("Tamsin dropped his paddle.", PUNCTURES, ["he/him"]),        # none stated, and Juniper used none
    ("He fixed it.", KILN, []),                                   # Wendell is he
    ("Orion said she would wait.", PUNCTURES, ["she/her"]),
])
def test_pronouns_are_stated_ones(text, story, wrong):
    assert wrong_pronouns(text, story.things, story.turns) == wrong


@pytest.mark.parametrize("text, basis", [
    ("Juniper lost her batch.", "stated"),
    ("Wendell brought her own tools.", "stated"),                  # refused, because his are stated
    ("Tamsin dropped his paddle.", "only_that_the_chat_uses_it"),  # nobody stated hers
    ("He fixed it.", "someone_in_the_story_has_it"),               # nobody is named, and Wendell is he
    ("Orion said it would wait.", "they_or_it_not_checked"),
    ("Odile dropped their paddle.", "they_or_it_not_checked"),
    ("The ferry left.", "no_pronoun"),
])
def test_what_a_pronoun_was_checked_against_is_known(text, basis):
    assert pronoun_basis(text, KILN.things) == basis


@pytest.mark.parametrize("change, kept", [
    ({}, "2025-03-04T16:00:00-07:00"),
    ({"happened_at": "2025-03-04T16:20:00"}, "2025-03-04T16:00:00-07:00"),   # no offset means her timezone, cut to the hour
    ({"precision": "day"}, "2025-03-04T00:00:00-07:00"),
    ({"happened_at": "2025-03-04T16:20:31", "precision": "minute"}, "2025-03-04T16:20:00-07:00"),
    ({"time_quote": "at 9pm today"}, None),
    ({"time_quote": None}, None),
    ({"happened_at": "in the afternoon"}, None),
    ({"precision": "roughly"}, None),
])
def test_a_time_needs_her_words_for_it(change, kept):
    def edit(a):
        a["events"][0]["key"] = "n1"
        a["events"][0]["details"][0].update(change)
        a["links"] = []
    built = one(KILN, edit, n=1)
    (belongs,) = [k for k in built.graph.links if k.from_ref == d("rewired")]
    assert (belongs.happened_at.isoformat() if belongs.happened_at else None) == kept
    assert built.dropped["time_without_her_words"] == (kept is None)


def kiln2(change):
    a = copy.deepcopy(RIGHT["kiln-2"])
    change(a)
    return build_story(KILN, Recorded({"kiln-2": a}))


@pytest.mark.parametrize("change, reason", [
    (lambda a: a["events"][0]["details"].append("d1"), None),                     # said twice in one event is said once
    (lambda a: a["events"].append(said("e1", "The kiln once more", [])), "duplicate_event"),
    (lambda a: a["not_in_event"].append("d9"), "unknown_detail_id"),
    (lambda a: a["events"][0].update(inside="n9"), "unknown_event_id"),
    (lambda a: a["events"].append(said("n2", "A shelf", ["d2"])) or a["events"][0].update(inside="n2") or a.update(not_in_event=[]), "moves_an_old_event"),
    (lambda a: a["events"][0]["details"].append("o1"), None),                     # an earlier detail in its own event is no news
    (lambda a: a["events"].append(said("n2", "A shelf", ["d2", "o1"])) or a.update(not_in_event=[]), "moves_an_old_detail"),
    (lambda a: a["links"].append({**a["links"][0], "key": "k2"}), "duplicate_link"),
    (lambda a: a["events"].append(said("n5", "Empty", [])) or a["links"].append(drew("k5", "p3", "involved", "n5", role="did")), "link_to_dropped_event"),
    (lambda a: a["events"][0].update(account=[{"text": "No source.", "cites": []}]), "account_kept_old"),
])
def test_a_continued_event_keeps_what_it_had(change, reason):
    built = kiln2(change)
    assert reason is None and not built.dropped or built.dropped[reason] == 1
    whole = next(e for e in built.graph.events if "kiln" in e.title.lower())
    assert built.graph.members(whole.event_id) == {d("kiln-died"), d("batch-ruined"), d("batch-meant"), d("rewired")}
    assert whole.account and len([k for k in built.graph.links if k.relation == "involved"]) == 1
    assert whole.event_id not in built.graph.parent_of()


def test_a_small_event_joins_an_earlier_one_only_when_all_agree():
    small = copy.deepcopy(RIGHT["kiln-2"])
    small["events"] = [said("n1", "Wendell rewired the socket", ["d1"], inside="e1")]
    small["links"] = []
    apart = copy.deepcopy(small)
    apart["events"][0]["inside"] = None
    together = build_story(KILN, Recorded({"kiln-2": small}))
    assert len(together.graph.parent_of()) == 1 and not together.dropped
    split = build_story(KILN, Recorded({"kiln-2": [small, small, apart]}))
    assert split.graph.parent_of() == {} and split.dropped["join_not_agreed"] == 1 and len(split.graph.events) == 2


def test_the_builder_is_shown_only_links_it_can_use():
    built = build_story(KILN, Recorded())
    (shown,) = candidates_for(KILN.conversations[1], built.graph, KILN)
    assert {k.relation for k in shown.links} == {"meant", "involved"}
    hidden = KILN.model_copy(update={"things": [t for t in KILN.things if t.ref != WENDELL]})
    (shown,) = candidates_for(KILN.conversations[1], built.graph, hidden)
    assert {k.relation for k in shown.links} == {"meant"}


# --- three answers must agree ------------------------------------------------------------------------------


def votes(cid, change):
    """Two right answers and one that differs, in every position."""
    odd = copy.deepcopy(RIGHT[cid])
    change(odd)
    right = RIGHT[cid]
    return [[odd, right, right], [right, odd, right], [right, right, odd]]


@pytest.mark.parametrize("position", range(3))
def test_a_cause_only_two_of_three_answers_give_is_dropped(position):
    model = Recorded({"ferry": votes("ferry", lambda a: a.update(links=[]))[position]})
    built = build_story(FERRY, model)
    assert not [k for k in built.graph.links if k.relation == "led_to"]
    if position:   # when the first answer has no cause there is nothing risky to ask about again
        assert built.dropped["led_to_not_agreed"] == 1 and model.asked["ferry"] == 3
    else:
        assert model.asked["ferry"] == 1


def test_a_cause_the_other_way_round_is_not_the_same_cause():
    turned = votes("ferry", lambda a: a["links"][0].update({"from": "d1", "to": "d2"}))[2]
    assert build_story(FERRY, Recorded({"ferry": turned})).dropped["led_to_not_agreed"] == 1


@pytest.mark.parametrize("ends", [{"from": "d3"}, {"to": "d3"}])
def test_a_cause_between_other_ends_is_not_the_same_cause(ends):
    other = votes("ferry", lambda a: a["links"][0].update(ends))[2]
    assert build_story(FERRY, Recorded({"ferry": other})).dropped["led_to_not_agreed"] == 1


def test_a_cause_between_events_needs_mostly_the_same_events():
    def with_cause(first, second, none=()):
        return answer([said("n1", "The choir forgot a verse", first), said("n2", "The ceiling in the hall leaked", second)],
                      [drew("k1", "n1", "led_to", "n2")], list(none))
    same = with_cause(["d1", "d2"], ["d3", "d4"])
    close = with_cause(["d1"], ["d3", "d4"], ["d2"])
    other = with_cause(["d2", "d3"], ["d4"], ["d1"])
    for third, dropped in ((close, 0), (other, 1)):
        built = build_story(SATURDAY, Recorded({"saturday": [same, same, third]}))
        assert built.dropped["led_to_not_agreed"] == dropped


@pytest.mark.parametrize("bad", ['{"events": ' + "[" * 200_000 + "]" * 200_000 + "}", None])
def test_an_answer_no_code_can_hold_is_a_failed_attempt_and_is_kept(bad):
    if bad is None:
        a = copy.deepcopy(RIGHT["ferry"])
        a["events"][0]["details"][0] = {"id": "d1", "happened_at": "0001-01-01T00:00:00+00:00", "precision": "day", "time_quote": "in the waiting room"}
        bad = json.dumps(a)
    built = build_story(FERRY, Recorded({"ferry": bad}))
    assert built.failed and len(built.conversations[0].raw) == MAX_ATTEMPTS


def test_a_meaning_needs_all_three_too():
    odd = votes("kiln-1", lambda a: a.update(links=[]))[1]
    built = build_story(KILN, Recorded({"kiln-1": odd}))
    assert built.dropped["meant_not_agreed"] == 1 and not [k for k in built.graph.links if k.relation == "meant"]


def test_when_they_agree_it_is_so_but_not_that_she_said_it_the_link_is_orions_reading():
    odd = votes("ferry", lambda a: a["links"][0].update(basis="orion_reading", quote=None))[2]
    built = build_story(FERRY, Recorded({"ferry": odd}))
    (cause,) = [k for k in built.graph.links if k.relation == "led_to"]
    assert cause.basis == "orion_reading" and built.dropped["basis_lowered"] == 1
    assert built.graph.events[0].account[0].text.startswith("I think Juniper missed the ferry")


def test_a_second_chat_joins_the_event_when_all_three_agree():
    built = build_story(KILN, Recorded())
    (event,) = built.graph.events
    assert event.title == "The kiln died and Wendell fixed it"
    assert built.graph.members(event.event_id) == {d("kiln-died"), d("batch-ruined"), d("batch-meant"), d("rewired")}


@pytest.mark.parametrize("position", [1, 2])
def test_a_join_that_is_not_agreed_becomes_a_new_event(position):
    def apart(a):
        a["events"][0]["key"] = "n1"
        a["events"][0]["account"] = []
        a["links"][0]["to"] = "n1"
    built = build_story(KILN, Recorded({"kiln-2": votes("kiln-2", apart)[position]}))
    assert built.dropped["join_not_agreed"] == 1
    old, new = built.graph.events
    assert old.title == "The kiln died in the middle of a firing"          # left exactly as it was
    assert built.graph.event_of()[d("rewired")] == new.event_id
    (helped,) = [k for k in built.graph.links if k.relation == "involved"]
    assert helped.to_ref == new.event_id                                   # what it said about "the event" moves too


def test_nobody_is_added_to_an_earlier_event_it_does_not_continue():
    def change(a):
        a["events"], a["not_in_event"] = [], ["d1", "d2"]
    a = copy.deepcopy(RIGHT["kiln-2"])
    change(a)
    built = build_story(KILN, Recorded({"kiln-2": a}))
    assert built.dropped["link_without_join"] == 1 and not [k for k in built.graph.links if k.relation == "involved"]


# --- failure is not "no events" -------------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "I could not find any events.", "{broken", json.dumps(answer()), json.dumps({"events": None})])
def test_an_unreadable_or_empty_answer_is_a_failed_build(text):
    model = Recorded({"code": text})
    built = build_story(STORIES["code"], model)
    assert built.failed and model.asked["code"] == MAX_ATTEMPTS
    assert built.graph == EventGraphV1()


def test_one_bad_answer_is_asked_again():
    model = Recorded({"code": ["{broken}", RIGHT["code"]]})
    built = build_story(STORIES["code"], model)
    assert not built.failed and built.conversations[0].outcome == "none" and built.dropped["unreadable:event_answer_bad_json"] == 1


def test_a_failed_vote_fails_the_build_instead_of_counting_as_agreement():
    assert build_story(FERRY, Recorded({"ferry": [RIGHT["ferry"], "", "", ""]})).failed


def test_an_answer_the_server_threw_away_is_a_failed_attempt_and_a_broken_connection_is_not():
    def rejects(prompt, temperature):
        raise UnreadableReply("server_rejected_json")

    def breaks(prompt, temperature):
        raise ConnectionError("down")
    assert build_story(FERRY, rejects).failed
    with pytest.raises(ConnectionError):
        build_story(FERRY, breaks)


# --- what the model is shown ------------------------------------------------------------------------------------


def test_the_prompt_shows_the_whole_chat_and_short_labels_but_no_real_id():
    model = Recorded()
    build_story(KILN, model)
    second = model.prompts[-1]
    assert "Kiln news: Wendell rewired the socket at 4pm today and it fires again." in second
    assert "- p3: Wendell (person, he/him)" in second and "- p1: Juniper (person, she/her)" in second
    assert "- e1: The kiln died in the middle of a firing" in second and "detail o1: Juniper told me the kiln died" in second
    for text in model.prompts:
        assert "memory_episode:" not in text and "memory_event:" not in text and "referent:" not in text


def test_the_prompt_says_its_version_and_its_example_is_none_of_the_stories():
    assert prompt_mod.prompt_version() == "memory_event_build.v1"
    template = prompt_mod.PROMPT_PATH.read_text(encoding="utf-8").lower()
    for word in ("kiln", "canoe", "kayak", "ferry", "choir", "rehearsal", "wendell", "odile", "tamsin", "biscuit", "robin"):
        assert word not in template


def test_the_prompts_own_example_passes_the_checks_on_ids():
    text = prompt_mod.PROMPT_PATH.read_text(encoding="utf-8")
    example = parse_answer(text[text.rindex('{"events"'):])
    assert example.malformed == 0 and {x.key for x in example.links} == {"k1", "k2"}
    placed = [x.id for e in example.events for x in e.details] + example.not_in_event
    assert sorted(placed) == ["d1", "d2", "d3", "d4"]


def test_only_events_that_could_be_continued_are_offered():
    built = build_story(KILN, Recorded())
    chat = KILN.conversations[1]

    def later(days, things):
        moved = chat.model_copy(update={
            "turns": [t.model_copy(update={"created_at": t.created_at.replace(month=3 + days // 28, day=1 + days % 28)}) for t in chat.turns],
            "details": [x.model_copy(update={"things": things}) for x in chat.details]})
        return [c.event.event_id for c in candidates_for(moved, built.graph, KILN)]
    assert later(4, [])                     # within three days: offered whoever it is about
    assert not later(20, [])                # later, with nobody in common
    assert later(20, [WENDELL])             # later, about the same person
    assert not later(20, [JUNIPER, ORION])  # those two are in everything
    assert not later(60, [WENDELL])         # more than a month


# --- the contracts ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("fields", [
    link(ev("a"), "meant", d("b"), "words she said once", "t", held_by=JUNIPER),
    link(d("a"), "meant", d("b"), "words she said once", "t"),
    link(d("a"), "involved", ev("b"), role="did"),
    link(ODILE, "involved", ev("b")),
    link(QUAY, "at", ev("b")),
    link(d("a"), "led_to", d("a")),
    {**link(d("a"), "led_to", d("b")), "basis": "juniper_words"},
    {**link(d("a"), "led_to", d("b")), "sure": True},
    {**link(d("a"), "part_of", ev("b")), "happened_precision": "day"},
    {**link(d("a"), "part_of", ev("b")), "happened_precision": "day", "happened_at": "2025-03-04T00:00:00", "time_quote": "on Tuesday"},
    {**link(d("a"), "led_to", d("b")), "happened_precision": "unknown"},
    {**link(d("a"), "led_to", d("b")), "quote": "she said it here"},
])
def test_a_link_that_makes_no_sense_cannot_exist(fields):
    with pytest.raises(ValidationError):
        EventLinkV1(**fields)


@pytest.mark.parametrize("change", [
    lambda g: g["links"].append(link(d("verse"), "part_of", ev("leak"))),
    lambda g: g["not_in_event"].append(d("verse")),
    lambda g: g["not_in_event"].append(ODILE),
    lambda g: g["events"].append(g["events"][0]),
    lambda g: g["links"].append(g["links"][0]),
    lambda g: g["events"].append({"event_id": "choir", "title": "x"}),
    lambda g: g["events"].append({"event_id": ev("c"), "title": "x"}) or g["links"].extend(
        [link(ev("c"), "part_of", ev("leak")), link(ev("leak"), "part_of", ev("choir"))]),
    lambda g: g["links"].append(link(d("x"), "part_of", ev("nowhere"))),
    lambda g: g["events"][0].update(account=[{"text": "x", "cites": []}]),
    lambda g: g["events"][0].update(account=[{"text": "x", "cites": [d("verse")], "links": ["no-such-link"]}]),
    lambda g: g["events"][0].update(account=[{"text": "x", "cites": [d("verse")]}] * 7),
])
def test_a_graph_that_contradicts_itself_cannot_exist(change):
    graph = GOLD["saturday"].model_dump()
    change(graph)
    with pytest.raises(ValidationError):
        EventGraphV1.model_validate(graph)


@pytest.mark.parametrize("change", [
    lambda s: s["things"].pop(0),                                                   # nobody is Juniper
    lambda s: s["things"][2].update(role="juniper"),
    lambda s: s["things"][1].update(ref=JUNIPER),
    lambda s: s["things"][1].update(ref="orion"),
    lambda s: s["conversations"][0]["details"][0].update(ref="missed"),
    lambda s: s["conversations"][0]["turns"][0].update(created_at="2025-03-03T18:00:00"),
    lambda s: s.update(right_answer={}),
])
def test_a_story_that_makes_no_sense_cannot_exist(change):
    raw = FERRY.model_dump()
    change(raw)
    with pytest.raises(ValidationError):
        StoryInputV1.model_validate(raw)


def test_a_right_graph_can_not_load_as_a_story_and_labels_are_the_only_ids():
    with pytest.raises(ValidationError):
        StoryInputV1.model_validate(GOLD["kiln"].model_dump())
    inp = BuildInput(conversation=REHEARSAL.conversations[0], things=tuple(REHEARSAL.things))
    assert set(inp.labels) == {"d1", "d2", "d3", *(f"p{i}" for i in range(1, 8))}
    assert check_answer(parse_answer(json.dumps(RIGHT["rehearsal"])), inp).joined == set()
    assert render_prompt(inp).count("- d") == 3
