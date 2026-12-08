"""Record-derived former -> current names (issue #4428, cognition-walls Epic 1b).

Every pair comes from a supersede successor next to the row it retired. Fictional names
(Pip -> Biscuit) prove nothing is keyed to the Arturo rows; one live-shaped case pins the
night that started this.
"""
from __future__ import annotations

from orion.memory.episode.name_aliases import (
    FORMER_NAME_AS_LIVING, ONE_REFERENT_AS_TWO, NameAlias, alias_from_pair, alias_note, aliases_from_rows,
    page_referent_errors, referent_retry_note, rewrite_living_former_names,
)

PIP_ROWS = [
    {"old_statement": "Juniper told me she adopted a puppy named Pip Starling from the shelter.",
     "new_statement": "Juniper told me she adopted a puppy named Biscuit (formerly Pip Starling) from the shelter."},
    {"old_statement": "Juniper said Pip chewed a shoe.",
     "new_statement": "Juniper said Biscuit (formerly Pip) chewed a shoe."},
]
PIP = aliases_from_rows(PIP_ROWS)

# Live rows (episode_memory daaa8510 / 93b48ee0 and the rows they retired, 2026-12-04).
ARTURO_ROWS = [
    {"old_statement": "Juniper told me she adopted a 3-year-old dog named Arturo Sol, who was rescued from a "
                      "Mexican dump and brought to Utah.",
     "new_statement": "Juniper told me she adopted a 3-year-old dog named el Coco (formerly Arturo Sol), who was "
                      "rescued from a Mexican dump and brought to Utah."},
    {"old_statement": "Juniper told me Amanda is adamant that Arturo goes to the crate.",
     "new_statement": "Juniper told me Amanda is adamant that el Coco (formerly Arturo) goes to the crate."},
]
ARTURO = aliases_from_rows(ARTURO_ROWS)
# page:juniper v17 (stored 2026-12-06) and v16 (2026-12-04), cites removed.
V17 = ("The family recently adopted a 3-year-old dog named el Coco, formerly Arturo Sol, rescued from a Mexican "
       "dump, though they also have a dog named el Coco, who is a dog, not a cat, as Juniper explicitly corrected me.")
V16 = ("The family recently adopted a 3-year-old dog named Arturo Sol, rescued from a Mexican dump, though they "
       "also have a dog named el Coco, who is a dog, not a cat, as Juniper explicitly corrected me.")


def test_pairs_come_from_the_successor_diff():
    assert PIP == [NameAlias("Biscuit", "Pip Starling"), NameAlias("Biscuit", "Pip")]
    assert ARTURO == [NameAlias("el Coco", "Arturo Sol"), NameAlias("el Coco", "Arturo")]


def test_a_successor_that_changed_more_than_the_name_gives_no_pair():
    assert alias_from_pair("Juniper said Biscuit (formerly Pip) ate dinner.", "Juniper said Pip chewed a shoe.") == []
    assert alias_from_pair("A note with no rename.", "A note with no rename.") == []
    assert aliases_from_rows([{"new_statement": None, "old_statement": "x"}, {"statement": "no pair keys"}]) == []


def test_name_edges_snap_to_words():
    (alias,) = alias_from_pair("We met Cocoa (formerly Coco) today.", "We met Coco today.")
    assert alias == NameAlias("Cocoa", "Coco")


def test_live_v17_and_v16_are_refused_and_the_one_name_page_passes():
    assert page_referent_errors([V17], ARTURO)[0].startswith(f"{ONE_REFERENT_AS_TWO}: el Coco in: ")
    v16_kinds = [e.split(":", 1)[0] for e in page_referent_errors([V16], ARTURO)]
    assert v16_kinds == [FORMER_NAME_AS_LIVING, ONE_REFERENT_AS_TWO]
    good = "The family adopted el Coco (formerly Arturo Sol), a 3-year-old dog rescued from a Mexican dump."
    assert page_referent_errors([good, "el Coco is a dog, not a cat."], ARTURO) == []


def test_former_name_spoken_as_living_is_refused():
    (err,) = page_referent_errors(["Juniper has a puppy named Pip Starling."], PIP)
    assert err.startswith(f"{FORMER_NAME_AS_LIVING}: Biscuit in: ")


def test_no_aliases_no_errors():
    assert page_referent_errors([V17], []) == []


def test_retry_note_names_the_current_form_from_the_records():
    note = referent_retry_note(page_referent_errors([V17], ARTURO), ARTURO)
    assert "el Coco (formerly Arturo Sol)" in note
    assert referent_retry_note(["uncited: x"], ARTURO) is None
    assert alias_note(PIP).count("Biscuit (formerly Pip Starling, Pip)") == 1
    assert alias_note([]) is None


def test_stale_name_in_a_draft_reply_is_rewritten_to_the_current_name():
    text, hits = rewrite_living_former_names("How is Arturo Sol today? I hope Arturo slept in the crate.", ARTURO)
    assert text == "How is el Coco today? I hope el Coco slept in the crate."
    assert hits == [{"current": "el Coco", "former": "Arturo", "count": 1},
                    {"current": "el Coco", "former": "Arturo Sol", "count": 1}]


def test_past_tense_mention_is_not_rewritten():
    for reply in ("He was named Arturo Sol when you adopted him.",
                  "el Coco was formerly Arturo Sol.",
                  "Did he ever turn around for the name Arturo?",
                  "He used to be Arturo, back in November."):
        assert rewrite_living_former_names(reply, ARTURO) == (reply, [])


def test_a_sentence_that_relates_both_names_and_quoted_words_are_left_alone():
    reply = 'Arturo Sol and el Coco are the same dog. You wrote "Arturo is home" that night.'
    assert rewrite_living_former_names(reply, ARTURO) == (reply, [])


def test_a_turn_with_no_household_names_is_untouched():
    reply = "Tell Amanda I said hi, and that the cabinet is cool tonight."
    assert rewrite_living_former_names(reply, ARTURO) == (reply, [])
    assert rewrite_living_former_names(reply, []) == (reply, [])


def test_former_names_match_case_sensitively():
    # "pip" as a word is not the puppy's old name.
    reply = "I will pip install the package."
    assert rewrite_living_former_names(reply, PIP) == (reply, [])


# Live active rows (2026-12-08 audit): the rename records relate the two names; successors do not.
RENAME = "Juniper told me that Arturo Sol and el Coco are the same dog, renamed the day after adoption."
RENAMED = "Juniper told me the dog formerly named Arturo Sol has been renamed el Coco."
ASK = "I want to ask Juniper if el Coco ever turned around for the name Arturo."


def test_a_rename_sentence_passes_only_with_a_rename_record_cited():
    assert page_referent_errors([(RENAMED, [RENAMED])], ARTURO) == []
    assert page_referent_errors([(ASK, [ASK])], ARTURO) == []
    assert page_referent_errors([(RENAMED, [ARTURO_ROWS[0]["new_statement"]])], ARTURO) != []
    assert page_referent_errors([RENAMED], ARTURO) != []   # stored page: cites not read, strict


def test_living_former_name_is_refused_even_beside_the_rename_record():
    kinds = [e.split(":", 1)[0] for e in page_referent_errors([(RENAME, [RENAME])], ARTURO)]
    assert kinds == [FORMER_NAME_AS_LIVING, ONE_REFERENT_AS_TWO]
