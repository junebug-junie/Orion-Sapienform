"""Record-derived former -> current names (issue #4428, cognition-walls Epic 1b).

Every pair comes from a supersede successor next to the row it retired. Fictional names
(Pip -> Biscuit) prove nothing is keyed to one dog's rows; one live-shaped case pins the
night that started this.
"""
from __future__ import annotations

from orion.memory.episode.name_aliases import (
    FORMER_NAME_AS_LIVING, ONE_REFERENT_AS_TWO, NameAlias, alias_from_pair, alias_note, aliases_from_rows,
    page_referent_errors, referent_retry_note, rewrite_living_former_names, two_name_sentences,
)

PIP_ROWS = [
    {"old_statement": "Juniper told me she adopted a puppy named Pip Starling from the shelter.",
     "new_statement": "Juniper told me she adopted a puppy named Biscuit (formerly Pip Starling) from the shelter."},
    {"old_statement": "Juniper said Pip chewed a shoe.",
     "new_statement": "Juniper said Biscuit (formerly Pip) chewed a shoe."},
]
PIP = aliases_from_rows(PIP_ROWS)

# Example text: made up, in the shape of two rename rows and the rows they retired.
DOG_ROWS = [
    {"old_statement": "Juniper told me she adopted a 5-year-old dog named Ruperto Luz, who was found at a "
                      "market and brought to Ohio.",
     "new_statement": "Juniper told me she adopted a 5-year-old dog named el Pomo (formerly Ruperto Luz), who was "
                      "found at a market and brought to Ohio."},
    {"old_statement": "Juniper told me her neighbour is adamant that Ruperto goes to the basket.",
     "new_statement": "Juniper told me her neighbour is adamant that el Pomo (formerly Ruperto) goes to the basket."},
]
DOG = aliases_from_rows(DOG_ROWS)
# Example text: made up, in the shape of two page versions that named one dog as two.
V17 = ("The family recently adopted a 5-year-old dog named el Pomo, formerly Ruperto Luz, found at a "
       "market, though they also have a dog named el Pomo, who is a dog, not a cat, as Juniper explicitly corrected me.")
V16 = ("The family recently adopted a 5-year-old dog named Ruperto Luz, found at a market, though they "
       "also have a dog named el Pomo, who is a dog, not a cat, as Juniper explicitly corrected me.")


def test_pairs_come_from_the_successor_diff():
    assert PIP == [NameAlias("Biscuit", "Pip Starling"), NameAlias("Biscuit", "Pip")]
    assert DOG == [NameAlias("el Pomo", "Ruperto Luz"), NameAlias("el Pomo", "Ruperto")]


def test_a_successor_that_changed_more_than_the_name_gives_no_pair():
    assert alias_from_pair("Juniper said Biscuit (formerly Pip) ate dinner.", "Juniper said Pip chewed a shoe.") == []
    assert alias_from_pair("A note with no rename.", "A note with no rename.") == []
    assert aliases_from_rows([{"new_statement": None, "old_statement": "x"}, {"statement": "no pair keys"}]) == []


def test_name_edges_snap_to_words():
    (alias,) = alias_from_pair("We met Pomona (formerly Pomo) today.", "We met Pomo today.")
    assert alias == NameAlias("Pomona", "Pomo")


def test_live_v17_and_v16_are_refused_and_the_one_name_page_passes():
    assert page_referent_errors([V17], DOG)[0].startswith(f"{ONE_REFERENT_AS_TWO}: el Pomo in: ")
    v16_kinds = [e.split(":", 1)[0] for e in page_referent_errors([V16], DOG)]
    assert v16_kinds == [FORMER_NAME_AS_LIVING, ONE_REFERENT_AS_TWO]
    good = "The family adopted el Pomo (formerly Ruperto Luz), a 5-year-old dog found at a market."
    assert page_referent_errors([good, "el Pomo is a dog, not a cat."], DOG) == []


def test_former_name_spoken_as_living_is_refused():
    (err,) = page_referent_errors(["Juniper has a puppy named Pip Starling."], PIP)
    assert err.startswith(f"{FORMER_NAME_AS_LIVING}: Biscuit in: ")


def test_no_aliases_no_errors():
    assert page_referent_errors([V17], []) == []


def test_retry_note_names_the_current_form_from_the_records():
    note = referent_retry_note(page_referent_errors([V17], DOG), DOG)
    assert "el Pomo (formerly Ruperto Luz)" in note
    assert referent_retry_note(["uncited: x"], DOG) is None
    assert alias_note(PIP).count("Biscuit (formerly Pip Starling, Pip)") == 1
    assert alias_note([]) is None


def test_stale_name_in_a_draft_reply_is_rewritten_to_the_current_name():
    text, hits = rewrite_living_former_names("How is Ruperto Luz today? I hope Ruperto slept in the basket.", DOG)
    # The full former name is replaced; the one-word given name keeps its word and gains the current one
    # (Orion r1 q1: "Ruperto" alone could be a person).
    assert text == "How is Ruperto Luz (now el Pomo) today? I hope Ruperto (now el Pomo) slept in the basket."
    assert hits == [{"current": "el Pomo", "former": "Ruperto", "count": 1, "annotated": 1},
                    {"current": "el Pomo", "former": "Ruperto Luz", "count": 1, "annotated": 1}]
    # Only a full former name used as a possessive is replaced (the 2026-12-03 slips).
    assert rewrite_living_former_names("Ruperto Luz's raincoat is due.", DOG)[0] == "el Pomo's raincoat is due."


def test_past_tense_mention_is_not_rewritten():
    for reply in ("He was named Ruperto Luz when you adopted him.",
                  "el Pomo was formerly Ruperto Luz.",
                  "Did he ever turn around for the name Ruperto?",
                  "He used to be Ruperto, back in March."):
        assert rewrite_living_former_names(reply, DOG) == (reply, [])


def test_a_sentence_that_relates_both_names_and_quoted_words_are_left_alone():
    reply = 'Ruperto Luz and el Pomo are the same dog. You wrote "Ruperto is home" that night.'
    assert rewrite_living_former_names(reply, DOG) == (reply, [])


def test_a_turn_with_no_household_names_is_untouched():
    reply = "Tell Rowan I said hi, and that the cabinet is cool tonight."
    assert rewrite_living_former_names(reply, DOG) == (reply, [])
    assert rewrite_living_former_names(reply, []) == (reply, [])


def test_former_names_match_case_sensitively():
    # "pip" as a word is not the puppy's old name.
    reply = "I will pip install the package."
    assert rewrite_living_former_names(reply, PIP) == (reply, [])


# Example text: made up, in the shape of the active rows of the 2026-12-08 audit: the rename records relate the two names; successors do not.
RENAME = "Juniper told me that Ruperto Luz and el Pomo are the same dog, renamed the day after adoption."
RENAMED = "Juniper told me the dog formerly named Ruperto Luz has been renamed el Pomo."
ASK = "I want to ask Juniper if el Pomo ever turned around for the name Ruperto."


def test_a_rename_sentence_passes_only_with_a_rename_record_cited():
    assert page_referent_errors([(RENAMED, [RENAMED])], DOG) == []
    assert page_referent_errors([(ASK, [ASK])], DOG) == []
    assert page_referent_errors([(RENAMED, [DOG_ROWS[0]["new_statement"]])], DOG) != []
    assert page_referent_errors([RENAMED], DOG) != []   # stored page: cites not read, strict


def test_living_former_name_is_refused_even_beside_the_rename_record():
    kinds = [e.split(":", 1)[0] for e in page_referent_errors([(RENAME, [RENAME])], DOG)]
    assert kinds == [FORMER_NAME_AS_LIVING, ONE_REFERENT_AS_TWO]



# ---- review findings (PR round 0) ----

def test_rename_sentence_with_renamed_marker_passes_with_the_rename_record():
    s = "Juniper renamed Ruperto Luz to el Pomo the day after adoption."
    assert page_referent_errors([(s, [RENAME])], DOG) == []
    assert page_referent_errors([s], DOG) != []          # no rename record cited: refused, retry note asks


def test_current_name_twice_in_one_sentence_is_still_one_referent_as_two():
    # Kept strict on purpose: live v17 is exactly this shape. A true "el Pomo ... el Pomo's toy" sentence
    # costs one retry, and the retry note says "name each once per sentence".
    kinds = [e.split(":", 1)[0] for e in page_referent_errors(["el Pomo naps; el Pomo eats."], DOG)]
    assert kinds == [ONE_REFERENT_AS_TWO]


def test_short_form_of_the_current_name_counts_as_the_current_name():
    reply = "Pomo and Ruperto are both hungry."
    assert rewrite_living_former_names(reply, DOG) == (reply, [])
    assert two_name_sentences(reply, DOG) == 1


def test_code_links_and_single_quotes_are_not_rewritten():
    for reply in ("See https://example.com/Ruperto/photo.jpg for the photo.",
                  "Run `python Ruperto.py` to check.",
                  "```\nRuperto = 1\n```",
                  "You called him 'Ruperto' that night."):
        assert rewrite_living_former_names(reply, DOG) == (reply, []), reply
    text, hits = rewrite_living_former_names("Ruperto's basket is by the door.", DOG)
    assert text == "Ruperto's (now el Pomo's) basket is by the door." and hits
    assert rewrite_living_former_names("Ruperto Luz's basket is here.", DOG)[0] == "el Pomo's basket is here."


def test_diff_must_end_at_the_formerly_paren():
    assert alias_from_pair("Juniper took el Pomo (formerly Ruperto Luz) and Bob out.",
                           "Juniper took Ruperto Luz out.") == []
    assert alias_from_pair("Juniper walked the dog (formerly Ruperto) today.", "Juniper walked Ruperto today.") == []


def test_chained_renames_resolve_to_the_last_name():
    rows = [{"old_statement": "We met Ada today.", "new_statement": "We met Bea (formerly Ada) today."},
            {"old_statement": "Bea slept.", "new_statement": "Cleo (formerly Bea) slept."}]
    assert aliases_from_rows(rows) == [NameAlias("Cleo", "Ada"), NameAlias("Cleo", "Bea")]
    assert rewrite_living_former_names("Ada slept.", aliases_from_rows(rows))[0] == "Ada (now Cleo) slept."


def test_the_old_name_as_subject_of_a_being_verb_is_left_and_counted():
    # Orion r1 q3, r2 b: any change ties "is no more" to the living dog. Structural check: output == input.
    from orion.memory.episode.name_aliases import rewrite_detail
    for reply in ("Ruperto Luz is no more.", "Ruperto Luz was a good name.", "Ruperto has been on my mind."):
        r = rewrite_detail(reply, DOG)
        assert r.text == reply and r.hits == [] and r.left == {"name_subject": 1}, reply


def test_the_old_name_as_an_object_keeps_the_name():
    # Orion r2 a: "I miss el Pomo" would erase the name being missed. Structural check: the former name stays.
    for reply in ("I miss Ruperto Luz.", "I keep thinking of Ruperto Luz", "A humanoid learns to fall on Ruperto Luz."):
        text, hits = rewrite_living_former_names(reply, DOG)
        assert "Ruperto Luz" in text and "(now el Pomo)" in text and hits[0]["annotated"] == 1, reply


def test_a_former_name_that_is_a_persons_name_is_never_a_pair():
    # Orion r1 q1: the person table is read with the pairs; a shared word drops the pair.
    rows = [{"old_statement": "We met Ada Lin today.", "new_statement": "We met Bea Sol (formerly Ada Lin) today.",
             "person_names": ["Ada Smith"]},
            {"old_statement": "Pip slept.", "new_statement": "Biscuit (formerly Pip) slept.", "person_names": ["Ada Smith"]}]
    assert aliases_from_rows(rows) == [NameAlias("Biscuit", "Pip")]


def test_pairs_come_from_the_rename_pass_or_a_cited_message_of_hers():
    # Orion r1 q2 on PR #4671, then issue #4705: a rename_alias.* row, or a successor citing her chat message.
    from orion.memory.episode.name_aliases import ALIAS_PAIRS_SQL, MINTED_BY_PREFIX
    from orion.memory.episode.rename_alias import CHECK_VERSION
    assert CHECK_VERSION.startswith(MINTED_BY_PREFIX)
    assert f"n.prompt_version LIKE '{MINTED_BY_PREFIX}%%'" in ALIAS_PAIRS_SQL
    assert "e.source_kind = 'chat_prompt' AND e.verified" in ALIAS_PAIRS_SQL
    assert "c.source IN ('hub_orion', 'hub_ws', 'hub_http')" in ALIAS_PAIRS_SQL
    assert "FROM person p WHERE p.status = 'active'" in ALIAS_PAIRS_SQL and "AS told_names" in ALIAS_PAIRS_SQL


def test_a_name_somebody_told_orion_drops_a_pair_only_when_it_is_the_whole_name():
    # Review 2 of PR #6116: whoever tells a name picks it, so one word of it must not switch a rule off.
    rows = [{"old_statement": "Pip slept.", "new_statement": "Biscuit (formerly Pip) slept.", "person_names": ["Ada Smith"], "told_names": ["Pip Marrow"]}]
    assert aliases_from_rows(rows) == [NameAlias("Biscuit", "Pip")]
    assert aliases_from_rows([{**rows[0], "told_names": ["pip"]}]) == []


# Issue #4705: a rename Juniper states herself in chat becomes a rule; "(formerly X)" written on its own does not.
_PIP_CHAT = {"successor_id": "s-1", "minted_by": "juniper_chat",
             "old_statement": "Juniper said Pip chewed a shoe.",
             "new_statement": "Juniper said Biscuit (formerly Pip) chewed a shoe."}


def test_a_rename_juniper_states_in_chat_mints_with_its_turn_id():
    from orion.memory.episode.name_aliases import minted_pairs
    row = {**_PIP_CHAT, "juniper_turns": [
        {"turn_id": "t-0", "text": "Pip chewed my shoe again."},
        {"turn_id": "t-1", "text": "Oh and we renamed Pip, he's Biscuit now"}]}
    assert aliases_from_rows([row]) == [NameAlias("Biscuit", "Pip")]
    assert minted_pairs([row]) == [{"current": "Biscuit", "former": "Pip", "minted_by": "juniper_chat",
                                    "successor_id": "s-1", "turn_id": "t-1", "refused": None}]
    # The driver may hand the json column back as a string.
    import json
    assert aliases_from_rows([{**row, "juniper_turns": json.dumps(row["juniper_turns"])}]) == [NameAlias("Biscuit", "Pip")]


def test_an_orion_only_formerly_mints_nothing():
    # No cited message of hers: the successor's "(formerly Pip)" is Orion's or the distiller's own words.
    from orion.memory.episode.name_aliases import minted_pairs
    for turns in (None, [], "[]"):
        row = {**_PIP_CHAT, "juniper_turns": turns}
        assert aliases_from_rows([row]) == []
        assert minted_pairs([row])[0]["refused"] == "no_juniper_turn_names_both"


def test_her_message_lacking_the_former_name_mints_nothing():
    from orion.memory.episode.name_aliases import minted_pairs
    for text in ("Biscuit chewed a shoe.",            # current name only
                 "Pip chewed a shoe.",                 # former name only
                 "Pipsqueak met Biscuits today.",      # neither as a whole word
                 "pip ate a Biscuit.",                 # lowercase "pip" is a word, not the name (Orion r1 q11)
                 "Pip chewed a shoe. I bought Biscuit treats."):  # both names, never in one sentence
        row = {**_PIP_CHAT, "juniper_turns": [{"turn_id": "t-1", "text": text}]}
        assert aliases_from_rows([row]) == [], text
        assert minted_pairs([row])[0]["refused"] == "no_juniper_turn_names_both", text


def test_chat_pairs_keep_the_person_name_rule_and_an_unknown_minter_is_refused():
    from orion.memory.episode.name_aliases import minted_pairs
    row = {**_PIP_CHAT, "person_names": ["Pip Jones"],
           "juniper_turns": [{"turn_id": "t-1", "text": "Pip is Biscuit now."}]}
    assert aliases_from_rows([row]) == []
    assert minted_pairs([row])[0]["refused"] == "person_name"
    assert minted_pairs([{**_PIP_CHAT, "minted_by": "orion"}])[0]["refused"] == "unknown_minter"


def test_a_rename_turn_shaped_like_the_live_one_would_have_minted_both_pairs():
    # Example text: made up, in the shape of the 2026-11-26 rename turn. Had the distiller written the successors, this turn mints both pairs.
    turns = [{"turn_id": "befe3cca", "text": "Good soup. Also, Ruperto Luz = el Pomo. We renamed "
                                             "Ruperto to el Pomo that same week."}]
    rows = [{**r, "minted_by": "juniper_chat", "juniper_turns": turns} for r in DOG_ROWS]
    assert aliases_from_rows(rows) == DOG


def test_a_swapped_successor_is_refused_by_her_word_order():
    # Orion r1 q5 on PR #4784: "Ruperto (formerly el Pomo)" diffs cleanly if the wrong row was retired, and her
    # sentence names both words. She says the former name first, so the swapped pair is refused.
    from orion.memory.episode.name_aliases import minted_pairs
    turns = [{"turn_id": "befe3cca", "text": "Also, Ruperto Luz = el Pomo. We renamed Ruperto to el Pomo."}]
    swapped = {"minted_by": "juniper_chat", "juniper_turns": turns,
               "old_statement": "Juniper said el Pomo naps.", "new_statement": "Juniper said Ruperto (formerly el Pomo) naps."}
    assert aliases_from_rows([swapped]) == []
    assert minted_pairs([swapped])[0]["refused"] == "no_juniper_turn_names_both"
    # Current name first in her sentence: fails closed, no rule.
    row = {**_PIP_CHAT, "juniper_turns": [{"turn_id": "t-1", "text": "Biscuit used to be called Pip."}]}
    assert aliases_from_rows([row]) == []


def test_a_curly_apostrophe_in_her_message_still_matches():
    row = {"successor_id": "s-2", "minted_by": "juniper_chat",
           "old_statement": "Juniper said O'Neil barks.", "new_statement": "Juniper said Rex (formerly O'Neil) barks.",
           "juniper_turns": [{"turn_id": "t-2", "text": "O" + chr(0x2019) + "Neil is Rex now."}]}
    assert aliases_from_rows([row]) == [NameAlias("Rex", "O'Neil")]


def test_a_person_named_link_still_resolves_its_chain():
    # Review of the issue #4705 patch: A -> B, B -> C, where B is a person's name. A must point at C, as
    # before; the B -> C pair alone is dropped. Filtering B -> C before the chain would leave A -> B.
    rows = [{"old_statement": "We met Ruperto today.", "new_statement": "We met Bob (formerly Ruperto) today."},
            {"old_statement": "Bob slept.", "new_statement": "Pomo (formerly Bob) slept.",
             "person_names": ["Bob Smith"]}]
    assert aliases_from_rows(rows) == [NameAlias("Pomo", "Ruperto")]


def test_a_row_without_minted_by_is_an_operator_row():
    # Fixtures and replay files from before issue #4705 carry no minted_by; the SQL always sets it.
    from orion.memory.episode.name_aliases import minted_pairs
    (m,) = minted_pairs([{k: v for k, v in _PIP_CHAT.items() if k != "minted_by"}])
    assert (m["minted_by"], m["refused"], m["turn_id"]) == ("operator", None, None)


def test_a_lowercase_head_word_is_not_the_current_name():
    # Orion r1 q11: "pomo" in lowercase is a word; only "Pomo" (or the full name in any case) is the dog.
    aliases = [NameAlias("el Pomo", "Ruperto Luz")]
    # Under the old IGNORECASE match "pomo" counted as the current name, so this was left as written.
    assert rewrite_living_former_names("Ruperto Luz ate pomo flakes.", aliases)[0] == \
        "Ruperto Luz (now el Pomo) ate pomo flakes."
    assert two_name_sentences("Pomo and Ruperto Luz are real dogs.", aliases) == 1
    assert two_name_sentences("pomo and Ruperto Luz are real dogs.", aliases) == 0
    assert two_name_sentences("El Pomo and Ruperto Luz are real dogs.", aliases) == 1


def test_long_reply_stays_linear():
    import time

    text = ("Ruperto " * 5000).strip()
    started = time.monotonic()
    rewrite_living_former_names(text, DOG)
    assert time.monotonic() - started < 2.0


def test_a_change_in_the_loaded_pairs_is_logged_once(monkeypatch, caplog):
    # Orion r1 q3 on PR #4784: 0 -> 1 pair shows in the governor log, and a steady set logs nothing more.
    from orion.memory.episode import name_aliases as na
    loads = [[], [NameAlias("Biscuit", "Pip")], [NameAlias("Biscuit", "Pip")]]
    monkeypatch.setattr(na, "_load_sync", lambda dsn: loads.pop(0))
    monkeypatch.setattr(na, "_cache", {})
    caplog.set_level("WARNING")
    for _ in range(3):
        na.load_aliases("dsn://x", ttl_sec=0)
    lines = [r.getMessage() for r in caplog.records if "name_alias_pairs_loaded" in r.getMessage()]
    assert lines == ["name_alias_pairs_loaded count=0 added=[] removed=[]",
                     "name_alias_pairs_loaded count=1 added=['Pip->Biscuit'] removed=[]"]
