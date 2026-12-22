"""Core-page flattening guard (issue #3553). Made-up fixtures only (a dog named Biscuit)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.memory.pages.fold import PageSource, juniper_words
from orion.memory.pages.guard import (
    ANCHOR_FIRST, ANCHOR_REVIEWED, EPOCH, FLAG_CITE_LOSS, FLAG_CLAIMS_MISSING, FLAG_LARGE_REWRITE,
    FLAG_QUOTE_NOT_HERS, FLAG_QUOTE_RELEASED, FLAG_STEADY_SHRINK, PageVersion, RecordState, Veto, corrections_between,
    guard_report, page_refs, page_sentences, pin_check, pin_note, pins_for, rolling_anchor, veto_check, veto_note,
    veto_retry_note,
)
from orion.memory.pages.guard_sql import (
    episode_ids, error_counts, error_kinds, guard_row, ids_by_kind, prompt_quotes_from_rows, records_from_rows,
    with_prompt_quotes,
)

T0 = datetime(2026, 11, 15, 8, 0, tzinfo=timezone.utc)
CID = "page:juniper"

S_PRON = "Juniper uses she/her [person_fact:f1]."
S_DOG = "Biscuit is her dog, a small terrier who naps in the sun [episode_memory:m1]."
S_TEA = "She drinks mint tea every morning before work [episode_memory:m2]."
S_GARDEN = "She grows tomatoes and basil in a garden behind the house [episode_memory:m3]."
S_QUOTE = 'She once told me "the garden is where I think best" [episode_memory:m4].'
S_BIKE = "She rides her bike to the lake on Sundays when the weather is kind [episode_memory:m5]."
FULL = [S_PRON, S_DOG, S_TEA, S_GARDEN, S_QUOTE, S_BIKE]


def v(n, sentences, day=None):
    return PageVersion(version=n, content=" ".join(sentences), created_at=T0 + timedelta(days=(n - 1) if day is None else day))


def rec(ref, text="", gone=None, made=T0 - timedelta(days=30)):
    return RecordState(ref=ref, text=text, created_at=made, gone_at=gone)


def src(ref, text, hers=True):
    return PageSource(ref=ref, kind=ref.split(":")[0], text=text, label="", juniper_words=(text,) if hers else ())


QUOTE_SOURCE = src("episode_memory:m4", "Juniper said the garden is where I think best.")
QUOTE = "the garden is where I think best"


# --------------------------------------------------------------------------- parsing


def test_page_sentences_attach_a_trailing_cite_to_the_sentence_before():
    out = page_sentences("She likes tea [person_fact:f1]. Biscuit is a dog. [episode_memory:m1, person_fact:f2]")
    assert [s.text for s in out] == ["She likes tea.", "Biscuit is a dog."]
    assert out[1].refs == ["episode_memory:m1", "person_fact:f2"]
    assert page_refs(" ".join(FULL))[:2] == ["person_fact:f1", "episode_memory:m1"]


def test_a_cite_never_reaches_back_across_a_line():
    out = page_sentences("Biscuit naps [stance:a].\n[stance:b] He barks.")
    assert [(s.text, s.refs) for s in out] == [("Biscuit naps.", ["stance:a"]), ("He barks.", ["stance:b"])]


def test_a_cite_after_the_period_belongs_to_the_sentence_before():
    # Live shape (page:origin v7): '... "her words". [stance:a] Next sentence. [stance:b]'
    out = page_sentences('She said "the garden is where I think best". [stance:a] Biscuit naps. [stance:b] '
                         'He barks [stance:c].')
    assert [(s.text, s.refs) for s in out] == [
        ('She said "the garden is where I think best".', ["stance:a"]), ("Biscuit naps.", ["stance:b"]),
        ("He barks.", ["stance:c"])]


# --------------------------------------------------------------------------- pin gate


def test_a_fold_that_drops_a_pinned_quote_is_rejected():
    prev = " ".join(FULL)
    new = " ".join(s for s in FULL if s is not S_QUOTE)
    pins = pin_check(prev, new, [QUOTE_SOURCE])
    assert pins.pinned == ["the garden is where I think best"]
    assert pins.dropped == pins.pinned and not pins.ok


def test_a_kept_quote_passes_even_when_the_sentence_around_it_changes():
    new = 'Juniper says "the garden is where I think best", and I believe her [episode_memory:m4].'
    assert pin_check(" ".join(FULL), new, [QUOTE_SOURCE]).ok


def test_her_words_written_as_plain_prose_are_a_dropped_pin():
    # Orion's review of #4105, Q3: the words are all there, the quotation marks are not. That is the smoothing.
    prose = "She says the garden is where I think best [episode_memory:m4]."
    pins = pin_check(" ".join(FULL), prose, [QUOTE_SOURCE])
    assert pins.dropped == [QUOTE] and not pins.ok


def test_a_quote_kept_under_a_cite_that_does_not_hold_it_is_a_dropped_pin():
    other = src("episode_memory:m9", "Biscuit naps in the sun.")
    wrong_cite = 'She says "the garden is where I think best" [episode_memory:m9].'
    assert pin_check(" ".join(FULL), wrong_cite, [QUOTE_SOURCE, other]).dropped == [QUOTE]


def test_a_quote_only_orion_records_hold_is_never_pinned():
    # Q4: who said it comes from the record (kind, voice), not from the page's quotation marks.
    mine = src("episode_memory:m4", "I think the garden is where I think best.", hers=False)
    pins = pin_check(" ".join(FULL), S_PRON, [mine])
    assert pins.ok and pins.pinned == [] and pins.not_hers == [QUOTE]
    assert pin_note(pins) is None          # and the prompt never calls them her words


def test_juniper_words_come_from_where_the_record_came_from():
    assert juniper_words("person_fact", "she/her") == ("she/her",)
    assert juniper_words("stance", "a message") == ("a message",)
    assert juniper_words("chat_history_log", "her prompt") == ("her prompt",)
    # An episode memory is Orion's wording: only its verified prompt quotes are hers.
    assert juniper_words("episode_memory", 'She said "I love the garden" today.') == ()
    assert juniper_words("episode_memory", "She said so.", ["I love the garden"]) == ("I love the garden",)
    assert juniper_words("self_concept_history", "I am Orion") == ()


def test_episode_sources_get_their_verified_prompt_quotes():
    mem = PageSource(ref="episode_memory:m4", kind="episode_memory", text="Juniper said the garden is where I think best.",
                     label="")
    fact = src("person_fact:f1", "she/her")
    rows = [{"memory_id": "m4", "quote": "the garden is where I think best"}, {"memory_id": "m4", "quote": " "}]
    out = with_prompt_quotes([mem, fact], prompt_quotes_from_rows(rows))
    assert out[0].juniper_words == ("the garden is where I think best",) and out[1] is fact
    assert pins_for(" ".join(FULL), out).pinned == [QUOTE]
    assert pins_for(" ".join(FULL), [mem]).not_hers == [QUOTE]     # no evidence: Orion's wording, not hers
    assert episode_ids(["episode_memory:m4", "episode_memory:5f1c2a99-0000-4000-8000-000000000001"]) == [
        "5f1c2a99-0000-4000-8000-000000000001"]


def test_a_correction_releases_a_pin_by_superseding_its_record():
    # Q5: the corrected record is superseded, so the fold no longer reads it: the quote is released, not kept.
    fix = src("episode_memory:m9", "Juniper corrected me: she thinks best on her bike, not in the garden.")
    pins = pin_check(" ".join(FULL), S_PRON, [fix])
    assert pins.ok and pins.released == [QUOTE]


def test_a_quote_no_source_holds_any_more_is_released_not_rejected():
    pins = pin_check(" ".join(FULL), S_PRON, [src("person_fact:x", "something else entirely")])
    assert pins.ok and pins.released == ["the garden is where I think best"]


def test_only_a_quote_veto_unpins_her_words_a_claim_veto_does_not():
    claim_veto = Veto(created_at=T0, refs=("episode_memory:m4",), claim="She once told me the garden is where I think best.")
    assert pins_for(" ".join(FULL), [QUOTE_SOURCE], [claim_veto]).pinned == ["the garden is where I think best"]
    quote_veto = Veto(created_at=T0, quote="the garden is where I think best")
    pins = pin_check(" ".join(FULL), S_PRON, [QUOTE_SOURCE], [quote_veto])
    assert pins.ok and pins.vetoed == ["the garden is where I think best"]


def test_short_quotes_are_not_pinned_and_the_prompt_names_pinned_ones():
    assert pins_for('She calls Biscuit "the boss" [episode_memory:m1].', [src("episode_memory:m1", "the boss")]).pinned == []
    note = pin_note(pins_for(" ".join(FULL), [QUOTE_SOURCE]))
    assert '"the garden is where I think best"' in note and "thrown away" in note and "quotation marks" in note


# --------------------------------------------------------------------------- flags


def test_an_unchanged_page_raises_no_flags():
    history = [v(1, FULL), v(2, FULL)]
    report = guard_report(CID, v(3, FULL), history)
    assert report.flags == [] and report.previous.similarity == 1.0
    assert report.fixed_anchor_kind == ANCHOR_FIRST and report.fixed_anchor.version == 1


def test_slow_erosion_flags_shrink_and_missing_claims_against_the_anchor():
    history = [v(1, FULL), v(2, FULL[:5]), v(3, FULL[:4])]
    report = guard_report(CID, v(4, FULL[:3]), history)
    assert report.shrink_run == 3
    assert FLAG_STEADY_SHRINK in report.flags and "3_folds_shorter" in report.shrink_reasons
    assert "shorter_than_anchor" in report.shrink_reasons
    assert FLAG_CLAIMS_MISSING in report.flags
    assert [m["refs"] for m in report.fixed_anchor.claims_missing] == [
        ["episode_memory:m3"], ["episode_memory:m4"], ["episode_memory:m5"]]
    assert FLAG_CITE_LOSS in report.flags
    # Tonight alone only one sentence left: the pairwise check would barely notice.
    assert len(report.previous.claims_missing) == 1


def test_a_shrink_explained_by_a_correction_is_not_flagged():
    history = [v(1, FULL), v(2, FULL[:5]), v(3, FULL[:4])]
    records = {"episode_memory:m3": rec("episode_memory:m3", gone=T0 + timedelta(days=1, hours=1)),
               "episode_memory:m4": rec("episode_memory:m4", gone=T0 + timedelta(days=1, hours=1)),
               "episode_memory:m5": rec("episode_memory:m5", gone=T0 + timedelta(days=1, hours=1))}
    report = guard_report(CID, v(4, FULL[:3]), history, records=records)
    assert FLAG_STEADY_SHRINK not in report.flags and FLAG_CLAIMS_MISSING not in report.flags
    assert FLAG_CITE_LOSS not in report.flags
    assert {c["kind"] for c in report.corrections} == {"record_gone"}
    assert {tuple(e["why"]) for e in report.fixed_anchor.claims_explained} == {("record_gone",)}


def test_a_new_correction_record_in_the_window_explains_a_shrink():
    history = [v(1, FULL), v(2, FULL[:5]), v(3, FULL[:4])]
    fix = rec("episode_memory:m9", text="Juniper corrected me that Biscuit is a terrier, not a poodle.",
              made=T0 + timedelta(days=2, hours=1))
    new = v(4, FULL[:3] + ["Biscuit is a terrier [episode_memory:m9]."])
    report = guard_report(CID, new, history, records={"episode_memory:m9": fix})
    assert "3_folds_shorter" not in report.shrink_reasons
    assert {"kind": "correction", "ref": "episode_memory:m9"} in report.corrections


def test_a_recited_sentence_is_not_cite_loss():
    recited = [S_PRON, S_DOG.replace("episode_memory:m1", "episode_memory:m7")] + FULL[2:]
    report = guard_report(CID, v(2, recited), [v(1, FULL)])
    assert report.previous.cites_dropped == ["episode_memory:m1"]
    assert report.previous.cites_recited == ["episode_memory:m1"]
    assert FLAG_CITE_LOSS not in report.flags and report.flags == []


def test_cite_loss_needs_a_servable_record_the_fold_could_still_cite():
    dropped = [s for s in FULL if s is not S_BIKE]
    assert FLAG_CITE_LOSS in guard_report(CID, v(2, dropped), [v(1, FULL)]).flags
    gone = {"episode_memory:m5": rec("episode_memory:m5", gone=T0 + timedelta(hours=3))}
    assert FLAG_CITE_LOSS not in guard_report(CID, v(2, dropped), [v(1, FULL)], records=gone).flags
    offered = set(page_refs(" ".join(dropped)))
    report = guard_report(CID, v(2, dropped), [v(1, FULL)], source_refs=offered)
    assert FLAG_CITE_LOSS not in report.flags and report.previous.cites_left_sources == ["episode_memory:m5"]
    veto = Veto(created_at=T0 + timedelta(hours=2), refs=("episode_memory:m5",))
    assert FLAG_CITE_LOSS not in guard_report(CID, v(2, dropped), [v(1, FULL)], vetoes=[veto]).flags


def test_a_claim_carried_by_its_words_under_a_new_cite_is_not_missing():
    reworded = FULL[:5] + ["She rides her bike to the lake on Sundays [episode_memory:m8]."]
    report = guard_report(CID, v(2, reworded), [v(1, FULL)])
    assert report.previous.claims_missing == []


def test_the_fixed_anchor_is_the_last_reviewed_version():
    history = [v(1, FULL), v(2, FULL[:5]), v(3, FULL[:5])]
    report = guard_report(CID, v(4, FULL[:5]), history, reviewed_version=2)
    assert report.fixed_anchor_kind == ANCHOR_REVIEWED and report.fixed_anchor.version == 2
    assert FLAG_CLAIMS_MISSING not in report.flags   # the bike sentence left before her review
    unknown = guard_report(CID, v(4, FULL[:5]), history, reviewed_version=99)
    assert unknown.fixed_anchor_kind == ANCHOR_FIRST and FLAG_CLAIMS_MISSING in unknown.flags


def test_rolling_anchor_is_the_oldest_version_in_seven_days():
    history = [v(1, FULL, day=0), v(2, FULL, day=5), v(3, FULL, day=9)]
    assert rolling_anchor(history, T0 + timedelta(days=11)).version == 2
    assert rolling_anchor(history[:1], T0 + timedelta(days=30)).version == 1


def test_a_large_rewrite_is_flagged_not_blocked():
    other = ["Juniper uses she/her and likes long quiet evenings with friends at home [person_fact:f1].",
             "Biscuit, a terrier, barks at every mail truck that passes by the window [episode_memory:m1]."]
    report = guard_report(CID, v(2, other), [v(1, FULL)])
    assert FLAG_LARGE_REWRITE in report.flags


def test_a_released_quote_is_flagged():
    pins = pin_check(" ".join(FULL), " ".join(FULL[:4]), [])
    assert FLAG_QUOTE_RELEASED in guard_report(CID, v(2, FULL[:4]), [v(1, FULL)], pins=pins).flags


def test_first_version_has_no_comparisons():
    report = guard_report(CID, v(1, FULL), [])
    assert report.flags == [] and report.previous is None and report.detail()["previous"] is None


# --------------------------------------------------------------------------- SQL rows


def test_a_looked_up_record_with_no_row_is_gone_and_unknown_kinds_are_left_out():
    refs = ["episode_memory:m1", "person_fact:f1", "chat_history_log:c1", "self_concept_history:e1"]
    assert ids_by_kind(refs) == {"episode_memory": ["m1"], "person_fact": ["f1"]}
    out = records_from_rows(refs, [{"ref": "person_fact:f1", "text": "she/her", "created_at": T0, "gone_at": None}])
    assert out["person_fact:f1"].servable_at(T0) and out["episode_memory:m1"].gone_at == EPOCH
    assert "chat_history_log:c1" not in out


def test_the_guard_row_holds_flags_and_no_page_text():
    report = guard_report(CID, v(4, FULL[:3]), [v(1, FULL), v(2, FULL[:5]), v(3, FULL[:4])])
    row = guard_row(report, entry_id="e-4", computed_at=T0)
    assert row["flags"] == report.flags and row["prev_version"] == 3 and row["fixed_anchor_version"] == 1
    assert "terrier" not in row["detail"] and "garden" not in row["detail"]



def test_pins_past_the_word_budget_are_released_not_kept_forever():
    long_q = " ".join(["word"] * 40)
    page = (f'She said "{long_q} one" [episode_memory:m1]. She said "{long_q} two" [episode_memory:m2]. '
            'She said "the garden is where I think best" [episode_memory:m4].')
    pins = pins_for(page, [src("episode_memory:m1", f"{long_q} one"), src("episode_memory:m2", f"{long_q} two"),
                           QUOTE_SOURCE])
    assert len(pins.pinned) == 2 and len(pins.over_cap) == 1          # 41 + 7 words kept, the second 41 is over 70
    assert pins.pinned[1] == "the garden is where I think best"
    assert FLAG_QUOTE_RELEASED in guard_report(CID, v(2, FULL), [v(1, FULL)], pins=pins).flags


def test_a_full_reword_under_the_same_cite_is_a_missing_claim():
    smoothed = [S_PRON, "Biscuit is a lovely part of her life [episode_memory:m1]."] + FULL[2:]
    report = guard_report(CID, v(2, smoothed), [v(1, FULL)])
    assert [m["refs"] for m in report.previous.claims_missing] == [["episode_memory:m1"]]
    light = [S_PRON, "Biscuit is her small terrier dog [episode_memory:m1]."] + FULL[2:]
    assert guard_report(CID, v(2, light), [v(1, FULL)]).previous.claims_missing == []


def test_only_uuid_ids_are_queried_for_uuid_kinds():
    good = "episode_memory:5f1c2a99-0000-4000-8000-000000000001"
    refs = [good, "episode_memory:m1", "person_fact:f1"]
    assert ids_by_kind(refs, queryable=True) == {"episode_memory": [good.split(":")[1]], "person_fact": ["f1"]}
    assert records_from_rows(refs, [])["episode_memory:m1"].gone_at == EPOCH



# --------------------------------------------------------------------------- vetoes (#3588)

DOG_VETO = Veto(created_at=T0, refs=("episode_memory:m1",), claim="Biscuit is her dog, a small terrier who naps in the sun.")


def test_a_vetoed_claim_cannot_come_back_through_another_record():
    again = [S_PRON, "Biscuit is her dog, a small terrier who naps in the sun [episode_memory:m9]."] + FULL[2:]
    check = veto_check(" ".join(again), [DOG_VETO])
    assert check.claims == [0] and not check.ok
    assert veto_check(" ".join([S_PRON] + FULL[2:]), [DOG_VETO]).ok


def test_a_claim_veto_ignores_her_quoted_words_and_a_quote_veto_catches_them():
    claim = Veto(created_at=T0, refs=("episode_memory:m4",), claim='She once told me "the garden is where I think best".')
    kept_quote = 'Juniper says "the garden is where I think best" about her mornings outside [episode_memory:m4].'
    assert veto_check(kept_quote, [claim]).ok                       # her words stay; Orion's framing changed
    quote = Veto(created_at=T0, quote="the garden is where I think best", claim=S_QUOTE)
    assert veto_check(kept_quote, [quote]).quotes == [0]


def test_veto_note_lists_claims_and_quotes_and_the_retry_names_only_a_count():
    note = veto_note([DOG_VETO, Veto(created_at=T0, quote="the garden is where I think best", claim="x")])
    assert "Biscuit is her dog" in note and '"the garden is where I think best"' in note
    assert veto_note([]) is None
    assert "2 thing(s)" in veto_retry_note(2) and "Biscuit" not in veto_retry_note(2)



def test_a_claim_veto_on_an_almost_all_quote_sentence_never_blocks_the_fold():
    claim = Veto(created_at=T0, refs=("episode_memory:m4",), claim='Juniper says "the garden is where I think best".')
    again = 'Juniper says "the garden is where I think best" [episode_memory:m4].'
    assert veto_check(again, [claim]).ok                            # her pinned quote must be able to stay
    assert pins_for(" ".join(FULL), [QUOTE_SOURCE], [claim]).pinned == ["the garden is where I think best"]
    assert '"..."' in veto_note([claim]) and "the garden" not in veto_note([claim])


def test_a_quote_veto_inside_a_longer_pinned_quote_releases_the_pin():
    page = 'She said "the garden is where I think best every spring" [episode_memory:m4].'
    veto = Veto(created_at=T0, quote="the garden is where I think best", claim="x")
    pins = pins_for(page, [src("episode_memory:m4", "She said the garden is where I think best every spring.")], [veto])
    assert pins.pinned == [] and pins.vetoed == ["the garden is where I think best every spring"]


def test_a_corrected_fact_is_not_the_vetoed_claim_and_short_claims_match_only_exactly():
    town = Veto(created_at=T0, claim="Juniper lives in Millbrook, Vermont.")
    assert veto_check("Juniper lives in Burlington, Vermont [person_fact:f9].", [town]).ok
    assert not veto_check("Juniper still lives in Millbrook, Vermont [person_fact:f9].", [town]).ok
    kind = Veto(created_at=T0, claim="She is kind.")
    assert veto_check("She is kind to every dog she meets [episode_memory:m1].", [kind]).ok
    assert not veto_check("She is kind [episode_memory:m1].", [kind]).ok



def test_second_review_edges_empty_claim_short_quote_possessive_and_review_strictness():
    quote_only = 'Juniper says "the garden is where I think best" [episode_memory:m4].'
    assert veto_check(quote_only, [Veto(created_at=T0, claim="")]).ok                      # empty claim never gates
    short_quote = Veto(created_at=T0, claim='She calls it "home".')                         # a 1-word quote is never pinned
    assert not veto_check('She calls it "home" [episode_memory:m1].', [short_quote]).ok
    poss = Veto(created_at=T0, claim="Juniper's dog Biscuit naps in the sun.")
    assert not veto_check("Biscuit naps in the sun on the porch [episode_memory:m1].", [poss]).ok
    q = Veto(created_at=T0, claim='Juniper says "the garden is where I think best".')
    assert veto_check(quote_only, [q]).ok                                                   # the fold may keep it
    assert not veto_check(quote_only, [q], review=True).ok                                  # but it is not an anchor


def test_a_hard_deleted_cited_record_explains_the_loss_and_is_not_cite_loss():
    # Q8: a looked-up ref with no row is gone since EPOCH (records_from_rows), never "servable because unknown".
    dropped = [s for s in FULL if s is not S_BIKE]
    records = records_from_rows(page_refs(" ".join(FULL)), [])
    assert records["episode_memory:m5"].gone_at == EPOCH
    report = guard_report(CID, v(2, dropped), [v(1, FULL)], records=records)
    assert FLAG_CITE_LOSS not in report.flags and FLAG_CLAIMS_MISSING not in report.flags
    assert {tuple(e["why"]) for e in report.previous.claims_explained} == {("record_gone",)}


def test_only_a_real_correction_excuses_a_shrink():
    # Q9: "correctly", "she is correct", "is not a" do not excuse a shrink; "corrected" or a supersede does.
    start, end = T0, T0 + timedelta(days=3)
    made = T0 + timedelta(days=1)
    for text in ("She did the crossword correctly.", "She is correct about the bus times.", "Biscuit is not a cat."):
        assert corrections_between(["episode_memory:m9"], {"episode_memory:m9": rec("episode_memory:m9", text, made=made)},
                                   [], start, end) == []
    said = rec("episode_memory:m9", "Juniper corrected me about the bus times.", made=made)
    assert corrections_between(["episode_memory:m9"], {"episode_memory:m9": said}, [], start, end)
    linked = RecordState(ref="episode_memory:m9", text="Biscuit is not a cat.", created_at=made, corrects=True)
    assert corrections_between(["episode_memory:m9"], {"episode_memory:m9": linked}, [], start, end) == [
        {"kind": "correction", "ref": "episode_memory:m9"}]


def test_a_rolling_window_page_does_not_flag_quotes_that_aged_out():
    # Q10: page:lately's records leave its window every night; that is not flattening. Over-cap still flags.
    aged = pin_check(" ".join(FULL), " ".join(FULL[:4]), [])
    assert FLAG_QUOTE_RELEASED in guard_report(CID, v(2, FULL[:4]), [v(1, FULL)], pins=aged).flags
    assert FLAG_QUOTE_RELEASED not in guard_report(CID, v(2, FULL[:4]), [v(1, FULL)], pins=aged,
                                                   rolling_window=True).flags
    crowded = pins_for(" ".join(FULL), [QUOTE_SOURCE])
    crowded.over_cap.append("another long quote of hers")
    assert FLAG_QUOTE_RELEASED in guard_report(CID, v(2, FULL), [v(1, FULL)], pins=crowded, rolling_window=True).flags


def test_record_rows_carry_supersede():
    out = records_from_rows(["episode_memory:m1"], [{"ref": "episode_memory:m1", "text": "t", "created_at": T0,
                                                     "gone_at": None, "corrects": True}])
    assert out["episode_memory:m1"].corrects


def test_the_same_vetoed_claim_on_several_versions_is_one_prompt_line():
    # Orion's review of #4112 (Q10): vetoes stack per version; the prompt does not.
    twice = [DOG_VETO, Veto(created_at=T0 + timedelta(days=1), refs=("episode_memory:m1",), claim=DOG_VETO.claim)]
    assert veto_note(twice).count("Biscuit is her dog") == 1


def test_an_over_cap_quote_flags_only_on_the_fold_it_leaves():
    # Orion #4105 round 2, Q7: an unpinned over-cap quote the model keeps raises nothing; the flag
    # fires once, on the fold where the quote actually left the page.
    crowded = pins_for(" ".join(FULL), [QUOTE_SOURCE])
    crowded.pinned, crowded.over_cap = [], [QUOTE]
    kept = guard_report(CID, v(2, FULL), [v(1, FULL)], pins=crowded)
    assert FLAG_QUOTE_RELEASED not in kept.flags and kept.detail()["pins"]["over_cap"] == 1
    gone = [s for s in FULL if s is not S_QUOTE]
    assert FLAG_QUOTE_RELEASED in guard_report(CID, v(2, gone), [v(1, FULL)], pins=crowded).flags


def test_a_quote_that_is_not_hers_still_on_the_page_is_flagged_for_review():
    # Orion #4105 round 2, Q2: a quoted span only Orion's wording holds is flagged while it stays
    # quoted on the page; the guard never rewrites the page.
    mem = PageSource(ref="episode_memory:m4", kind="episode_memory", text="Juniper said the garden is where I think best.",
                     label="", juniper_words=())
    pins = pin_check(" ".join(FULL), " ".join(FULL), [mem])
    assert pins.not_hers == [QUOTE] and pins.ok
    assert FLAG_QUOTE_NOT_HERS in guard_report(CID, v(2, FULL), [v(1, FULL)], pins=pins).flags
    unquoted = [s for s in FULL if s is not S_QUOTE] + ["She once told me the garden is where she thinks best [episode_memory:m4]."]
    assert FLAG_QUOTE_NOT_HERS not in guard_report(CID, v(2, unquoted), [v(1, FULL)], pins=pins).flags
    vetoed = pins_for(" ".join(FULL), [mem], [Veto(created_at=T0, quote=QUOTE)])
    assert vetoed.not_hers == [] and FLAG_QUOTE_NOT_HERS not in guard_report(
        CID, v(2, FULL), [v(1, FULL)], pins=vetoed).flags


def test_the_fallback_pin_note_does_not_claim_the_quotes_are_hers():
    pins = pins_for(" ".join(FULL), [QUOTE_SOURCE])
    assert "Juniper's own words" in pin_note(pins)
    fb = pin_note(pins, fallback=True)
    assert "Juniper's own words" not in fb and QUOTE in fb and "could not be checked" in fb


def test_attempt_error_kinds_tell_a_number_refusal_from_a_pin_refusal():
    # Orion #4105 round 2, Q5: the attempt row must say which check refused the page.
    assert error_kinds(["unbacked_number: 42 in: She has 42 plants."]) == ["unbacked_number"]
    assert error_kinds(["dropped_pinned_quote: 1 of 1"]) == ["dropped_pinned_quote"]
    assert error_kinds([], her_words_unreadable=True) == ["her_words_unreadable"]
    assert error_counts(["uncited: one sentence.", "uncited: another.", "unresolvable_cite: S9"]) == {
        "uncited": 2, "unresolvable_cite": 1,
    }
    # Colon-free bare kinds stay; a colon-free sentence must not become a kind token.
    assert error_kinds(["empty", "leftover_think"]) == ["empty", "leftover_think"]
    assert error_kinds(["She lives in Boston without a kind prefix"]) == ["malformed_error"]


def test_a_review_after_the_previous_fold_marks_the_anchor_as_moved():
    # Orion #4108 round 2, Q2: re-anchoring to an older version makes old changes show as flags on the
    # next fold. The flags still fire; the row says the anchor moved, so they do not read as tonight's.
    hist = [v(1, FULL), v(2, FULL[:5]), v(3, FULL[:4])]
    moved = guard_report(CID, v(4, FULL[:4]), hist, reviewed_version=2,
                         reviewed_at=hist[-1].created_at + timedelta(hours=2))
    assert moved.anchor_moved and moved.detail()["anchor_moved"] and moved.fixed_anchor_kind == ANCHOR_REVIEWED
    assert FLAG_CLAIMS_MISSING in moved.flags
    steady = guard_report(CID, v(4, FULL[:4]), hist, reviewed_version=1,
                          reviewed_at=hist[-1].created_at - timedelta(hours=2))
    assert not steady.anchor_moved
    # Re-reviewing the version that already was the anchor (v1, the first version) is not a move.
    again = guard_report(CID, v(4, FULL[:4]), hist, reviewed_version=1,
                         reviewed_at=hist[-1].created_at + timedelta(hours=2), previous_reviewed_version=None)
    assert not again.anchor_moved
    back = guard_report(CID, v(4, FULL[:4]), hist, reviewed_version=1,
                        reviewed_at=hist[-1].created_at + timedelta(hours=2), previous_reviewed_version=2)
    assert back.anchor_moved                                              # v2 -> v1: moved back
    assert not guard_report(CID, v(4, FULL[:4]), hist).anchor_moved     # first-version anchor never "moves"


def test_a_quote_veto_gates_only_quoted_occurrences():
    # Orion's #4112 review, round 2 (Q1): the same words in ordinary prose are not her quote.
    veto = Veto(created_at=T0, quote="the front door")
    prose = "The delivery van blocked the front door all afternoon [episode_memory:m1]."
    assert veto_check(prose, [veto]).ok
    quoted = 'She said "the front door" sticks in winter [episode_memory:m1].'
    assert veto_check(quoted, [veto]).quotes == [0]
    assert veto_check(quoted, [Veto(created_at=T0, quote="front door")]).ok       # under PIN_MIN_WORDS: never gates


def test_drop_vetoed_removes_only_the_vetoed_sentences_word_for_word():
    from orion.memory.pages.guard import drop_vetoed

    page = ('Juniper uses she/her [person_fact:f1]. Biscuit is her small brown dog who naps daily [episode_memory:m1]. '
            'She said "the garden is where I think best". [episode_memory:m4] She rides to the lake [episode_memory:m5].'
            "\nShe drinks mint tea every morning [episode_memory:m2].")
    claim = Veto(created_at=T0, claim="Biscuit is her small brown dog who naps daily.", refs=("episode_memory:m1",))
    new, n = drop_vetoed(page, [claim])
    assert n == 1 and veto_check(new, [claim]).ok
    before = [(s.text, s.refs) for s in page_sentences(page)]
    assert [(s.text, s.refs) for s in page_sentences(new)] == [before[0], before[2], before[3], before[4]]
    quote = Veto(created_at=T0, quote="the garden is where I think best")
    new, n = drop_vetoed(page, [quote])
    after = [(s.text, s.refs) for s in page_sentences(new)]
    assert n == 1 and after == [before[0], before[1], before[3], before[4]]   # its after-the-period cite left with it
    assert drop_vetoed(page, []) == (page, 0)


def test_drop_vetoed_keeps_a_cite_that_opens_a_line():
    # Round-3 code review: a cite at the start of a line belongs to its own sentence and must survive.
    from orion.memory.pages.guard import drop_vetoed

    page = ("[episode_memory:a] Juniper likes tea. Biscuit is her small brown dog who naps daily [episode_memory:b]. "
            "[episode_memory:c] She walks daily.")
    claim = Veto(created_at=T0, claim="Biscuit is her small brown dog who naps daily.", refs=("episode_memory:b",))
    new, n = drop_vetoed(page, [claim])
    before = [(s.text, s.refs) for s in page_sentences(page)]
    assert n == 1 and [(s.text, s.refs) for s in page_sentences(new)] == [before[0], before[2]]
    assert before[0][1] == ["episode_memory:a"]


# --------------------------------------------------------------------------- removed facts (issue #5328)


def test_drop_removed_reads_a_cite_after_the_period_as_the_sentence_before():
    from orion.memory.pages.fold import CurrentPage
    from orion.memory.pages.guard import drop_removed

    page = CurrentPage(version=3, content=(
        "She sings. [person_fact:live] Rowan plays the cello. [person_fact:gone, episode_memory:e1] "
        "She bakes [person_fact:live].\n\nHe plays it daily [person_fact:gone]. She reads [episode_memory:e1]."))
    shown, dropped = drop_removed(page, {"person_fact:gone"})
    assert dropped == 2 and shown.version == 3
    assert shown.content == ("She sings. [person_fact:live] She bakes [person_fact:live].\n\n"
                             "She reads [episode_memory:e1].")
    assert drop_removed(page, set()) == (page, 0)
    assert drop_removed(None, {"person_fact:gone"}) == (None, 0)


def test_a_sentence_dropped_for_a_removed_fact_raises_no_flag_for_its_live_co_cite():
    both = "Rowan plays the cello in a quartet on Fridays [person_fact:gone, episode_memory:m9]."
    records = {"person_fact:gone": rec("person_fact:gone", gone=T0 + timedelta(hours=1)),
               "episode_memory:m9": rec("episode_memory:m9")}
    report = guard_report(CID, v(2, FULL), [v(1, FULL + [both])], records=records)
    assert FLAG_CLAIMS_MISSING not in report.flags and FLAG_CITE_LOSS not in report.flags
    assert [(e["refs"], e["why"]) for e in report.fixed_anchor.claims_explained] == [
        (["person_fact:gone", "episode_memory:m9"], ["record_gone"])]
    # The fact still live: losing the sentence is a loss again, and so is another sentence on the same memory.
    live = {**records, "person_fact:gone": rec("person_fact:gone")}
    lost = guard_report(CID, v(2, FULL), [v(1, FULL + [both])], records=live)
    assert {FLAG_CLAIMS_MISSING, FLAG_CITE_LOSS} <= set(lost.flags)
    other = "The quartet once rehearsed in our kitchen during a snowstorm [episode_memory:m9]."
    mixed = guard_report(CID, v(2, FULL), [v(1, FULL + [both, other])], records=records)
    assert {FLAG_CLAIMS_MISSING, FLAG_CITE_LOSS} <= set(mixed.flags)
    assert [m["refs"] for m in mixed.fixed_anchor.claims_missing] == [["episode_memory:m9"]]


def test_a_removed_fact_does_not_excuse_losing_the_claim_a_later_version_kept_on_live_records():
    both = "Rowan plays the cello in a quartet on Fridays [person_fact:gone, episode_memory:m9]."
    alone = "Rowan plays the cello in a quartet on Fridays [episode_memory:m9]."
    records = {"person_fact:gone": rec("person_fact:gone", gone=T0 + timedelta(hours=1)),
               "episode_memory:m9": rec("episode_memory:m9")}
    loss = {FLAG_CLAIMS_MISSING, FLAG_CITE_LOSS}
    v1, v2 = v(1, FULL + [both]), v(2, FULL + [alone])
    # v3 loses the claim v2 kept on the live memory: flagged that night, and against v1 on later nights.
    for new, history in ((v(3, FULL), [v1, v2]), (v(4, FULL), [v1, v2, v(3, FULL)])):
        report = guard_report(CID, new, history, records=records)
        assert loss <= set(report.flags)
        for anchor in (report.fixed_anchor, report.rolling_anchor):
            assert anchor.version == 1 and anchor.cites_dropped_uncorrected == ["episode_memory:m9"]
            assert [m["refs"] for m in anchor.claims_missing] == [["person_fact:gone", "episode_memory:m9"]]
    # The removed fact took it, and later versions never said it: still excused.
    excused = guard_report(CID, v(3, FULL), [v1, v(2, FULL)], records=records)
    assert not loss & set(excused.flags)
    # The last version that said it cited the removed fact again: excused, whatever v2 did.
    again = guard_report(CID, v(4, FULL), [v1, v2, v(3, FULL + [both])], records=records)
    assert not loss & set(again.flags)


def test_a_neighbour_on_the_same_memory_does_not_cancel_the_removed_facts_excuse():
    claim = "Rowan plays the cello [person_fact:gone, episode_memory:m9]."
    page = FULL + [claim, "Rowan lives in Millbrook [episode_memory:m9]."]
    records = {"person_fact:gone": rec("person_fact:gone", gone=T0 + timedelta(hours=1)),
               "episode_memory:m9": rec("episode_memory:m9"), "episode_memory:m10": rec("episode_memory:m10")}
    report = guard_report(CID, v(3, FULL + ["Rowan resides near Millbrook [episode_memory:m10]."]),
                          [v(1, page), v(2, page)], records=records)
    assert FLAG_CLAIMS_MISSING not in report.flags
    assert [e["refs"] for e in report.fixed_anchor.claims_explained] == [["person_fact:gone", "episode_memory:m9"]]


def test_a_later_version_whose_only_record_is_gone_too_keeps_the_excuse():
    words = "Rowan plays the cello in a quartet on Fridays"
    history = [v(1, FULL + [f"{words} [person_fact:gone, episode_memory:m9]."]), v(2, FULL + [f"{words} [episode_memory:m8]."])]
    gone = T0 + timedelta(hours=1)
    records = {"person_fact:gone": rec("person_fact:gone", gone=gone), "episode_memory:m9": rec("episode_memory:m9"),
               "episode_memory:m8": rec("episode_memory:m8", gone=gone)}
    loss = {FLAG_CLAIMS_MISSING, FLAG_CITE_LOSS}
    assert not loss & set(guard_report(CID, v(3, FULL), history, records=records).flags)
    live = {**records, "episode_memory:m8": rec("episode_memory:m8")}
    assert loss <= set(guard_report(CID, v(3, FULL), history, records=live).flags)


def test_an_episode_memory_that_is_gone_still_does_not_excuse_its_live_co_cite():
    both = "Rowan plays the cello in a quartet on Fridays [episode_memory:m8, episode_memory:m9]."
    records = {"episode_memory:m8": rec("episode_memory:m8", gone=T0 + timedelta(hours=1)),
               "episode_memory:m9": rec("episode_memory:m9")}
    report = guard_report(CID, v(2, FULL), [v(1, FULL + [both])], records=records)
    assert {FLAG_CLAIMS_MISSING, FLAG_CITE_LOSS} <= set(report.flags)
