"""page:juniper one-referent check and the stale-carrier drop (issue #4428)."""
from __future__ import annotations

from datetime import datetime, timezone

from orion.memory.pages.fold import CurrentPage, PageSource, check_page, handle_map
from orion.memory.pages.juniper import build_fold_prompt
from orion.memory.pages.referents import (
    ALIAS_PAGE_ALL_DROPPED, ALIAS_SENTENCES_DROPPED, NameAlias, alias_note, apply_referent_check, drop_notes,
    prompt_current,
)

# Example text: every dog name and sentence in this file is made up.
ALIASES = [NameAlias("el Pomo", "Ruperto Luz"), NameAlias("el Pomo", "Ruperto")]
# Example text: made up, in the shape of a stored page that named one dog as two.
STORED_V17 = (
    "Juniper uses she/her [person_fact:f1]. The family recently adopted a 5-year-old dog named el Pomo, formerly "
    "Ruperto Luz, found at a market, though they also have a dog named el Pomo, who is a dog, not a cat "
    "[episode_memory:daaa, episode_memory:357b]. Juniper is not a morning person [episode_memory:bdec].\n\n"
    "She loves building things [person_fact:f2]."
)
RENAME = PageSource(ref="episode_memory:bf26", kind="episode_memory", label="my memory",
                    text="Juniper told me that Ruperto Luz and el Pomo are the same dog, renamed the day after adoption.")
SOURCES = [
    PageSource(ref="person_fact:f1", kind="person_fact", text="she/her", label="People page"),
    PageSource(ref="episode_memory:daaa", kind="episode_memory", label="my memory",
               text="Juniper told me she adopted a 5-year-old dog named el Pomo (formerly Ruperto Luz)."),
    PageSource(ref="episode_memory:357b", kind="episode_memory", label="my memory",
               text="Juniper told me that el Pomo is a dog, not a cat."),
]


def test_stored_two_dog_sentence_never_reaches_the_fold_prompt():
    current = CurrentPage(version=17, content=STORED_V17, created_at=datetime(2026, 12, 6, tzinfo=timezone.utc))
    shown, dropped = prompt_current(current, ALIASES)
    assert dropped == 1 and shown.version == 17
    prompt = build_fold_prompt(SOURCES, shown)
    assert "also have a dog named el Pomo" not in prompt
    assert "Juniper is not a morning person" in prompt and "She loves building things" in prompt


def test_prompt_current_is_a_no_op_without_aliases_or_a_page():
    current = CurrentPage(version=17, content=STORED_V17)
    assert prompt_current(current, []) == (current, 0)
    assert prompt_current(None, ALIASES) == (None, 0)


def test_fold_output_naming_one_dog_twice_is_refused_with_an_error_kind():
    draft = ("Juniper uses she/her [S1]. She adopted a dog named el Pomo, formerly Ruperto Luz, and they also have "
             "a dog named el Pomo [S2, S3]. el Pomo is a dog, not a cat [S3].")
    check = apply_referent_check(check_page(draft, handle_map(SOURCES)), ALIASES, handle_map(SOURCES))
    assert not check.ok
    assert [e.split(":", 1)[0] for e in check.errors] == ["one_referent_as_two"]


def test_fold_output_with_one_name_passes():
    draft = ("Juniper uses she/her [S1]. She adopted el Pomo (formerly Ruperto Luz), a 5-year-old dog [S2]. "
             "el Pomo is a dog, not a cat [S3].")
    check = apply_referent_check(check_page(draft, handle_map(SOURCES)), ALIASES, handle_map(SOURCES))
    assert check.ok, check.errors


def test_alias_note_lists_the_record_pairs():
    assert "el Pomo (formerly Ruperto Luz, Ruperto)" in alias_note(ALIASES)


def test_rename_sentence_citing_the_rename_record_passes():
    sources = [*SOURCES, RENAME]
    draft = ("Juniper uses she/her [S1]. The dog formerly named Ruperto Luz was renamed el Pomo the day after "
             "adoption [S4]. el Pomo is a dog, not a cat [S3].")
    check = apply_referent_check(check_page(draft, handle_map(sources)), ALIASES, handle_map(sources))
    assert check.ok, check.errors


def test_same_rename_sentence_citing_only_an_adoption_row_is_refused():
    # daaa writes "el Pomo (formerly Ruperto Luz)": one mention, not a rename record.
    draft = ("Juniper uses she/her [S1]. She adopted a dog that was named Ruperto Luz, and they also have el "
             "Pomo [S2, S3]. el Pomo is a dog, not a cat [S3].")
    check = apply_referent_check(check_page(draft, handle_map(SOURCES)), ALIASES, handle_map(SOURCES))
    assert [e.split(":", 1)[0] for e in check.errors] == ["one_referent_as_two"]


def test_living_former_name_is_refused_even_citing_the_rename_record():
    sources = [*SOURCES, RENAME]
    draft = ("Juniper uses she/her [S1]. They adopted Ruperto Luz, and they also have a dog named el Pomo [S4]. "
             "el Pomo is a dog, not a cat [S3].")
    check = apply_referent_check(check_page(draft, handle_map(sources)), ALIASES, handle_map(sources))
    assert "former_name_as_living" in [e.split(":", 1)[0] for e in check.errors]


def test_a_stored_rename_sentence_citing_the_rename_record_survives():
    # Orion r1 q10: the prompt drop reads the stored cites the same way the output check does.
    stored = ("el Pomo, who was named Ruperto Luz at the market, sleeps in the basket [episode_memory:bf26]. "
              "She loves building things [person_fact:f2].")
    current = CurrentPage(version=18, content=stored, created_at=datetime(2026, 12, 7, tzinfo=timezone.utc))
    shown, dropped = prompt_current(current, ALIASES, [*SOURCES, RENAME])
    assert dropped == 0 and shown is current
    # The same sentence without the rename record among this fold's sources is dropped.
    shown, dropped = prompt_current(current, ALIASES, SOURCES)
    assert dropped == 1 and "Ruperto" not in shown.content
    assert drop_notes(current, shown, dropped) == [ALIAS_SENTENCES_DROPPED]


def test_an_attached_formerly_sentence_always_survives():
    stored = "They have a spotted dog named el Pomo (formerly Ruperto Luz) [episode_memory:daaa]."
    current = CurrentPage(version=18, content=stored, created_at=datetime(2026, 12, 7, tzinfo=timezone.utc))
    assert prompt_current(current, ALIASES) == (current, 0)


def test_a_page_dropped_whole_is_noted_distinctly():
    stored = "We have Ruperto Luz and el Pomo, two dogs [episode_memory:daaa]."
    current = CurrentPage(version=18, content=stored, created_at=datetime(2026, 12, 7, tzinfo=timezone.utc))
    shown, dropped = prompt_current(current, ALIASES, SOURCES)
    assert shown is None and dropped == 1
    assert drop_notes(current, shown, dropped) == [ALIAS_SENTENCES_DROPPED, ALIAS_PAGE_ALL_DROPPED]
    assert drop_notes(current, current, 0) == []
