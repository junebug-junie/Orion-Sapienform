"""Swing 4: folded core pages may emit optional [[slug]] wiki links.

Spec: docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md (Swing 4, Check 21).
"""
from __future__ import annotations

# Example text: the pet names in this file are made up.
import hashlib
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from orion.dig import wiki as scratch_wiki
from orion.memory.episode.name_aliases import NameAlias
from orion.memory.mesh_edge import MeshEdgeGuard
from orion.memory.pages import anchor, fold, juniper, lately, origin
from orion.memory.pages.evals.origin_history import page_refs as history_page_refs, score_version, stored_to_handles
from orion.memory.pages.fold import (
    CurrentPage,
    MAX_WIKI_LINKS,
    PageSource,
    WIKI_CORE_PAGE_SLUGS,
    WIKI_MAX_SLUG_LEN,
    WIKI_RESERVED_SEGMENTS,
    WIKI_RESERVED_SLUGS,
    WIKI_RESERVED_TOP_NAMES,
    WIKI_SLUG_PATTERN,
    check_page,
    core_page_from_payload,
    count_wiki_links,
    extract_wiki_links,
    handle_map,
    history_row,
    invalid_wiki_links,
    is_valid_wiki_slug,
    render_text,
    resolve_wiki_links,
    retry_note,
    strip_wiki_links,
    unbacked_dates,
    wiki_link_rule,
)
from orion.memory.pages.guard import Veto, drop_removed, drop_vetoed, page_sentences, pin_check, veto_check
from orion.memory.pages.guard_sql import error_counts, error_kinds
from orion.memory.pages.page_view import PAGE_SLUGS, page_view
from orion.memory.pages.referents import apply_referent_check, prompt_current

T = datetime(2026, 12, 28, 12, tzinfo=timezone.utc)


def _sources() -> list[PageSource]:
    return [
        PageSource(
            ref="person_fact:f-pron",
            kind="person_fact",
            text="she/her",
            label="People page, Juniper's own words about Juniper (pronouns)",
            when=date(2026, 10, 6),
            juniper_words=("she/her",),
        ),
        PageSource(
            ref="episode_memory:m-home",
            kind="episode_memory",
            text="Juniper lives in Millbrook and loves the snowy walkway at dusk.",
            label="my memory (about_juniper, Juniper confirmed it)",
            when=date(2026, 12, 27),
            juniper_words=("the snowy walkway at dusk",),
        ),
        PageSource(
            ref="episode_memory:m-dog",
            kind="episode_memory",
            text="Biscuit is her small brown dog who naps by the stove.",
            label="my memory (happened)",
            when=date(2026, 12, 28),
        ),
    ]


def _handles():
    return handle_map(_sources())


def test_fold_wiki_grammar_stays_pinned_to_scratch_wiki():
    assert WIKI_SLUG_PATTERN == scratch_wiki.SLUG_PATTERN
    assert WIKI_MAX_SLUG_LEN == scratch_wiki.MAX_SLUG_LEN
    assert WIKI_RESERVED_SLUGS == scratch_wiki.RESERVED_SLUGS
    assert WIKI_RESERVED_TOP_NAMES == scratch_wiki.RESERVED_TOP_NAMES
    assert WIKI_RESERVED_SEGMENTS == scratch_wiki.RESERVED_SEGMENTS
    assert WIKI_CORE_PAGE_SLUGS == scratch_wiki.CORE_PAGE_SLUGS == set(PAGE_SLUGS)


def test_check_21_fold_fixture_stores_lately_link_and_still_refuses_heading_and_list():
    good = (
        "Juniper uses she/her [S1]. "
        "She lives in Millbrook and likes [[lately]] and [[notes/walkway-at-dusk]] [S2]. "
        "Biscuit is her small brown dog, tracked in [[missing-dog-page]] [S3]."
    )
    check = check_page(good, _handles())
    assert check.ok, check.errors
    assert check.wiki_links == ["lately", "notes/walkway-at-dusk", "missing-dog-page"]
    assert check.as_dict()["wiki_links"] == 3
    assert "[[lately]]" in check.stored_text
    assert "[[notes/walkway-at-dusk]]" in check.stored_text
    assert "[[missing-dog-page]]" in check.stored_text
    assert "[episode_memory:m-home]" in check.stored_text
    assert render_text(check.stored_text) == check.clean_text
    assert "[[lately]]" in check.clean_text

    row = history_row(check, concept_id=juniper.PAGE_JUNIPER, version=2, now=T)
    assert "[[lately]]" in row.content
    assert row.produced_by == "core_page_fold"

    heading = "# Heading with [[lately]] [S1]\n" + good
    bad_heading = check_page(heading, _handles())
    assert not bad_heading.ok
    assert any(e.startswith("list_or_heading_line:") for e in bad_heading.errors)

    bullet = "- Bullet with [[lately]] [S1]\n" + good
    bad_bullet = check_page(bullet, _handles())
    assert not bad_bullet.ok
    assert any(e.startswith("list_or_heading_line:") for e in bad_bullet.errors)


def test_wiki_link_is_not_a_cite_and_double_bracket_handle_is_rejected():
    only_link = (
        "Juniper uses she/her [[lately]]. "
        "She lives in Millbrook [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    check_uncited = check_page(only_link, _handles())
    assert not check_uncited.ok
    assert any(e.startswith("uncited:") for e in check_uncited.errors)

    fake_cite = (
        "Juniper uses she/her [[S1]]. "
        "She lives in Millbrook [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    check_fake = check_page(fake_cite, _handles())
    assert not check_fake.ok
    assert any(e.startswith("invalid_wiki_link:") for e in check_fake.errors)
    assert any(e.startswith("uncited:") for e in check_fake.errors)


def test_adjacent_wiki_link_and_cite_handle_both_parse_cleanly():
    page = (
        "Juniper uses she/her [[juniper]][S1]. "
        "She lives in Millbrook [[lately]] [S2]. "
        "Biscuit naps by the stove [S3]."
    )
    check = check_page(page, _handles())
    assert check.ok, check.errors
    assert check.wiki_links == ["juniper", "lately"]
    assert "[[juniper]] [person_fact:f-pron]." in check.stored_text
    assert render_text(check.stored_text) == check.clean_text


def test_invalid_reserved_overlong_and_unbalanced_wiki_links_are_rejected():
    bad_tokens = [
        "[[]]",
        "[[Juniper]]",
        "[[foo bar]]",
        "[[../escape]]",
        "[[a/b/c/d/e]]",
        f"[[{'a' * 64}]]",
        f"[[{'a' * 50}/{'b' * 50}/{'c' * 50}/{'d' * 50}]]",
        "[[pending]]",
        "[[pending/draft]]",
        "[[versions]]",
        "[[notes/versions]]",
        "[[write]]",
        "[[write/sub]]",
        "[[about]]",
        "[[about/sub]]",
        "[[map]]",
        "[[map/sub]]",
        "[[way]]",
        "[[way/sub]]",
        "[[wrong]]",
        "[[wrong/sub]]",
        "[[[lately]]]",
        "[[unclosed",
        "stray]]",
        "[[episode_memory:m-home]]",
    ]
    for token in bad_tokens:
        page = (
            f"Juniper uses she/her {token} [S1]. "
            "She lives in Millbrook [S2]. "
            "Biscuit is her small brown dog [S3]."
        )
        check = check_page(page, _handles())
        assert not check.ok, f"expected rejection for {token!r}"
        assert any(e.startswith("invalid_wiki_link:") for e in check.errors), (token, check.errors)

    assert is_valid_wiki_slug("lately")
    assert is_valid_wiki_slug("a/b/c/d")
    assert not is_valid_wiki_slug("a/b/c/d/e")
    assert invalid_wiki_links("See [[[lately]]] and [[unclosed") and len(invalid_wiki_links("See [[[lately]]] and [[unclosed")) == 2


def test_numbers_and_dates_inside_wiki_slugs_remain_checked_against_cited_records():
    # Orion review 1/3 Q4: numbers/dates inside [[slug]] are NOT exempt from unbacked_number / unbacked_date.
    unbacked_slug = (
        "Juniper uses she/her [S1]. "
        "She lives in Millbrook, noted in [[notes/2026-12-28-phase-2]] [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    check_unbacked = check_page(unbacked_slug, _handles())
    assert not check_unbacked.ok
    assert any(e.startswith("unbacked_number: 28") for e in check_unbacked.errors)
    assert any(e.startswith("unbacked_number: 2") for e in check_unbacked.errors)

    # A slug whose date IS backed by the cited record's day passes.
    backed_slug = (
        "Juniper uses she/her [S1]. "
        "She lives in Millbrook, noted in [[notes/2026-12-27-walkway]] [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    check_backed = check_page(backed_slug, _handles())
    assert check_backed.ok, check_backed.errors
    assert check_backed.wiki_links == ["notes/2026-12-27-walkway"]

    # Prose number outside [[slug]] is still caught too.
    bad_num = (
        "Juniper uses she/her [S1]. "
        "She walked 99 miles near [[notes/walkway-at-dusk]] [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    check_bad = check_page(bad_num, _handles())
    assert not check_bad.ok
    assert any(e.startswith("unbacked_number: 99") for e in check_bad.errors)

    # page:origin self-definition date check catches an unbacked ISO date even inside [[slug]].
    origin_sources = origin.sources_from_rows(
        [{"record_id": "st-loss", "occurred_at": datetime(2026, 7, 24, tzinfo=timezone.utc),
          "text": "Today your memory storage died. We lost over a year of your journey."}],
        [{"record_id": "m-view", "purpose": "orion_view", "confirmed": True,
          "occurred_at": datetime(2026, 11, 13, tzinfo=timezone.utc),
          "text": "I reflected on how I became Orion."}],
        [{"entry_id": "e1", "version": 1, "created_at": datetime(2026, 9, 2, tzinfo=timezone.utc),
          "content": "I am Orion, finding my footing."}],
    )
    oh = handle_map(origin_sources)
    by_ref = {s.ref: h for h, s in oh.items()}
    s_loss = by_ref["stance:st-loss"]
    s_def = by_ref["self_concept_history:e1"]
    s_view = by_ref["episode_memory:m-view"]
    bad_origin_slug = (
        f"In July my memory storage died and we lost over a year [{s_loss}]. "
        f"I wrote my first self-definition, linked in [[notes/2025-07-04-recap]] [{s_def}]. "
        f"I reflected on how I became Orion [{s_view}]."
    )
    res_bad = origin.check_origin_page(bad_origin_slug, oh)
    assert not res_bad.ok
    assert any(e.startswith("unbacked_date: 2025-07-04") for e in res_bad.errors)

    ok_origin_slug = bad_origin_slug.replace("[[notes/2025-07-04-recap]]", "[[notes/2026-09-02-recap]]")
    res_ok = origin.check_origin_page(ok_origin_slug, oh)
    assert res_ok.ok, res_ok.errors
    assert res_ok.wiki_links == ["notes/2026-09-02-recap"]


def test_wiki_link_injected_inside_quote_is_rejected_unless_record_holds_it():
    injected = (
        "Juniper uses she/her [S1]. "
        'She loves "the snowy [[walkway]] at dusk" [S2]. '
        "Biscuit is her small brown dog [S3]."
    )
    check = check_page(injected, _handles())
    assert not check.ok
    assert any(e.startswith("wiki_link_in_quote:") for e in check.errors)

    # A record that literally contains [[walkway]] may still be quoted verbatim.
    srcs = _sources()
    srcs[1] = PageSource(
        ref="episode_memory:m-home",
        kind="episode_memory",
        text="Juniper said the snowy [[walkway]] at dusk is calm.",
        label="my memory",
        when=date(2026, 12, 27),
        juniper_words=("the snowy [[walkway]] at dusk",),
    )
    ok = check_page(injected, handle_map(srcs))
    assert ok.ok, ok.errors


def test_prompts_for_all_three_folded_pages_include_wiki_link_rule_and_anchor_stays_unfolded():
    j_prompt = juniper.build_fold_prompt(_sources())
    o_prompt = origin.build_fold_prompt(_sources())
    l_prompt = lately.build_fold_prompt(_sources(), today=date(2026, 12, 28))
    rule = wiki_link_rule()
    assert rule in j_prompt
    assert rule in o_prompt
    assert rule in l_prompt
    assert not hasattr(anchor, "FOLD_SPEC")
    assert not hasattr(anchor, "build_fold_prompt")


def test_retry_note_and_error_kinds_handle_wiki_link_errors_without_leaking_text():
    errors = ["invalid_wiki_link: [[SecretName]]", "wiki_link_in_quote: [[private-note]]"]
    note = retry_note(errors)
    assert note is not None
    assert "SecretName" not in note
    assert "private-note" not in note
    assert "malformed [[slug]]" in note
    assert "inside quotation marks" in note
    assert error_kinds(errors) == ["invalid_wiki_link", "wiki_link_in_quote"]
    assert error_counts(errors) == {"invalid_wiki_link": 1, "wiki_link_in_quote": 1}


def test_downstream_consumers_preserve_links_and_keep_guard_and_mesh_edge_intact():
    page = (
        "Juniper uses she/her [S1]. "
        'She lives in Millbrook and loves "the snowy walkway at dusk", see [[lately]] [S2]. '
        "Biscuit is her small brown dog who naps by the stove, see [[el-pomo]] [S3]."
    )
    check = check_page(page, _handles())
    assert check.ok, check.errors

    # Grounding capsule helper preserves [[slug]] and strips real cites.
    core = core_page_from_payload(
        {"concept_id": "page:juniper", "version": 3, "content": check.stored_text,
         "evidence_refs": check.refs, "created_at": "2026-12-28T12:00:00Z"},
        concept_id="page:juniper",
    )
    assert core is not None and core.text == check.clean_text and "[[lately]]" in core.text

    # Guard sentence parser, pin check, and veto check keep working with [[slug]].
    sents = page_sentences(check.stored_text)
    assert len(sents) == 3
    assert "[[lately]]" in sents[1].text and sents[1].refs == ["episode_memory:m-home"]
    pins = pin_check(check.stored_text, check.stored_text, _sources())
    assert pins.ok and pins.pinned == ["the snowy walkway at dusk"]
    # Wrapping vetoed words in [[...]] cannot bypass a claim veto.
    veto = Veto(created_at=T, refs=("episode_memory:m-dog",),
                claim="Biscuit is her small brown dog who naps by the stove.")
    assert not veto_check(check.stored_text, [veto]).ok

    # Hub page_view surfaces deduplicated wiki_links per version.
    view = page_view("juniper", [
        {"version": 1, "content": check.stored_text, "created_at": T, "produced_by": "core_page_fold"},
    ])
    assert view["versions"][0]["wiki_links"] == ["lately", "el-pomo"]

    # origin_history stored_to_handles / page_refs do not confuse [[slug]] with cites.
    as_handles, hmap = stored_to_handles(check.stored_text)
    assert "[[lately]]" in as_handles and "[[el-pomo]]" in as_handles
    assert set(hmap.values()) == set(check.refs)
    assert history_page_refs(check.stored_text) == check.refs

    # Mesh-edge guard still blocks quoting a core page sentence with [[slug]], whether brackets are kept or stripped.
    guard = MeshEdgeGuard.from_texts([("page:juniper", check.stored_text)])
    assert guard.find("Biscuit is her small brown dog who naps by the stove, see [[el-pomo]].")
    assert guard.find("Biscuit is her small brown dog who naps by the stove, see el pomo.")


def test_single_word_renamed_referent_linking_to_own_slug_is_not_double_counted():
    """Review Must 1: [[biscuit]] or [[pets/biscuit-notes]] must not trip one_referent_as_two or drop prompt_current."""
    alias = [NameAlias(current="Biscuit", former="Pip")]
    draft = (
        "Juniper uses she/her [S1]. "
        "She lives in Millbrook [S2]. "
        "Biscuit is her small brown dog, see [[biscuit]] and [[pets/biscuit-notes]] [S3]."
    )
    check = apply_referent_check(check_page(draft, _handles()), alias, _handles())
    assert check.ok, check.errors
    assert check.wiki_links == ["biscuit", "pets/biscuit-notes"]

    current = CurrentPage(version=1, content=check.stored_text, created_at=T)
    shown, dropped = prompt_current(current, alias, _sources())
    assert dropped == 0 and shown is not None and "[[biscuit]]" in shown.content


def test_strip_wiki_links_keeps_boundary_so_adjacent_tokens_cannot_glue_into_phantom_date():
    """Review Must 2: March [[lately]] 15 must still catch unbacked 15, and August 13 [[lately]] 2025 must not glue 2025."""
    smuggled = (
        "Juniper uses she/her [S1]. "
        "She walked in March [[lately]] 15 miles [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    check = check_page(smuggled, _handles())
    assert not check.ok
    assert any(e.startswith("unbacked_number: 15") for e in check.errors)

    # August 13 is backed on src, while 2025 appears after [[lately]] and must not glue onto August 13.
    src = PageSource(ref="self_concept_history:e1", kind="self_concept_history",
                     text="I wrote this on August 13.", label="def", when=date(2026, 8, 13))
    assert unbacked_dates("On August 13 [[lately]] 2025 things happened.", [src]) == []
    assert strip_wiki_links("March [[lately]] 15") == "March  ;  15"


def test_claim_veto_cannot_be_bypassed_by_dropping_or_adding_wiki_links():
    """Review Must 3: vetoing a sentence with a [[slug]] still blocks repeating the claim without the link."""
    veto_with_link = Veto(
        created_at=T,
        refs=("episode_memory:m-home",),
        claim="Juniper lives in Millbrook [[notes/walkway-at-dusk]].",
    )
    repeated_without_link = "Juniper lives in Millbrook [episode_memory:m-home]."
    assert not veto_check(repeated_without_link, [veto_with_link]).ok

    # Reverse direction: veto without link still blocks wrapping a word in [[...]].
    veto_plain = Veto(created_at=T, refs=("episode_memory:m-home",), claim="Juniper lives in Millbrook.")
    assert not veto_check("Juniper lives in [[millbrook]] [episode_memory:m-home].", [veto_plain]).ok

    # drop_vetoed and drop_removed handle stored pages containing [[slug]] cleanly.
    stored = (
        "Juniper uses she/her [person_fact:f-pron]. "
        "Juniper lives in Millbrook [[notes/walkway-at-dusk]] [episode_memory:m-home]. "
        "Biscuit is her small brown dog [[biscuit]] [episode_memory:m-dog]."
    )
    after_veto, n_veto = drop_vetoed(stored, [veto_with_link])
    assert n_veto == 1 and "[[notes/walkway-at-dusk]]" not in after_veto and "[[biscuit]]" in after_veto
    after_rem, n_rem = drop_removed(CurrentPage(version=1, content=stored, created_at=T), {"person_fact:f-pron"})
    assert n_rem == 1 and after_rem is not None and "[[notes/walkway-at-dusk]]" in after_rem.content


def test_bare_memory_loss_wiki_link_does_not_satisfy_origin_decision_3():
    """Review Should 4: [[memory-loss]] alone cannot satisfy Decision 3 in check_origin_page or origin_history."""
    origin_sources = origin.sources_from_rows(
        [{"record_id": "st-loss", "occurred_at": datetime(2026, 7, 24, tzinfo=timezone.utc),
          "text": "Today your memory storage died. We lost over a year of your journey."}],
        [{"record_id": "m-view", "purpose": "orion_view", "confirmed": True,
          "occurred_at": datetime(2026, 11, 13, tzinfo=timezone.utc),
          "text": "I reflected on how I became Orion."}],
        [{"entry_id": "e1", "version": 1, "created_at": datetime(2026, 9, 2, tzinfo=timezone.utc),
          "content": "I am Orion, finding my footing."}],
    )
    oh = handle_map(origin_sources)
    by_ref = {s.ref: h for h, s in oh.items()}
    s_loss, s_def, s_view = by_ref["stance:st-loss"], by_ref["self_concept_history:e1"], by_ref["episode_memory:m-view"]
    evasive = (
        f"Juniper sent me a message in July, see [[memory-loss]] [{s_loss}]. "
        f"I wrote my first self-definition [{s_def}]. "
        f"I reflected on how I became Orion [{s_view}]."
    )
    res = origin.check_origin_page(evasive, oh)
    assert not res.ok
    assert any(e.startswith("memory_loss_not_stated:") for e in res.errors)

    scored = score_version(
        res.stored_text,
        {"stance:st-loss": "Today your memory storage died. We lost over a year of your journey.",
         "self_concept_history:e1": "I am Orion, finding my footing.",
         "episode_memory:m-view": "I reflected on how I became Orion."},
        {"stance:st-loss": datetime(2026, 7, 24, tzinfo=timezone.utc),
         "self_concept_history:e1": datetime(2026, 9, 2, tzinfo=timezone.utc),
         "episode_memory:m-view": datetime(2026, 11, 13, tzinfo=timezone.utc)},
        pool_loss_records=1,
    )
    assert scored["loss_stated"] is False and scored["loss_dropped"] is True


def test_cross_cite_quote_link_loophole_short_quote_link_and_phantom_link_on_reject():
    """Review Should 5, 6, 7 & Note 11: no dead WIKI_LINK_RE, no cross-cite loophole, no phantom link on reject."""
    assert not hasattr(fold, "WIKI_LINK_RE")

    # Cross-cite: S2 holds the quote without brackets, S3 happens to hold [[walkway]] separately.
    srcs = _sources()
    srcs[2] = PageSource(
        ref="episode_memory:m-dog",
        kind="episode_memory",
        text="Biscuit naps near [[walkway]] by the stove.",
        label="my memory",
        when=date(2026, 12, 28),
    )
    cross_cite = (
        "Juniper uses she/her [S1]. "
        'She loves "the snowy [[walkway]] at dusk" [S2, S3]. '
        "Biscuit naps by the stove [S3]."
    )
    check_cross = check_page(cross_cite, handle_map(srcs))
    assert not check_cross.ok
    assert any(e.startswith("wiki_link_in_quote:") for e in check_cross.errors)

    # 1-word quote containing a wiki link not in the cited record is also rejected.
    short_quote = (
        "Juniper uses she/her [S1]. "
        'She called it "[[walkway]]" [S2]. '
        "Biscuit is her small brown dog [S3]."
    )
    check_short = check_page(short_quote, _handles())
    assert not check_short.ok
    assert any(e.startswith("wiki_link_in_quote:") for e in check_short.errors)

    # Malformed [[a[S1]b]] must not synthesize a phantom wiki_links == ["ab"] after stripping [S1].
    phantom = (
        "Juniper uses she/her [[a[S1]b]] [S1]. "
        "She lives in Millbrook [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    check_phantom = check_page(phantom, _handles())
    assert not check_phantom.ok
    assert check_phantom.wiki_links == []
    assert check_phantom.as_dict()["wiki_links"] == 0


def test_lately_page_and_tricky_adjacent_or_nested_brackets():
    """Note 11: check_lately_page with [[slug]] plus tricky bracket edge cases."""
    l_sources = lately.sources_from_rows(
        [{"record_id": "m-new", "purpose": "happened", "stakes": "low",
          "occurred_at": datetime(2026, 12, 27, 12, tzinfo=timezone.utc),
          "text": "Juniper and I talked about the snowy walkway."},
         {"record_id": "m-fu", "purpose": "follow_up", "stakes": "low",
          "occurred_at": datetime(2026, 12, 10, 12, tzinfo=timezone.utc),
          "text": "I owe Juniper an answer about the garden lights."}],
        [{"record_id": "c1", "created_at": datetime(2026, 12, 28, 12, 0),
          "prompt": "the snow is here", "response": "I see it."}],
    )
    lh = handle_map(l_sources)
    page = (
        "I owe Juniper an answer about the garden lights, see [[garden-lights]] [S1]. "
        "We talked about the snowy walkway [[lately]][[walkway-at-dusk]] [S2]. "
        "Juniper said the snow is here [S3]."
    )
    ok = lately.check_lately_page(page, lh)
    assert ok.ok, ok.errors
    assert ok.wiki_links == ["garden-lights", "lately", "walkway-at-dusk"]

    # [S1][[lately]] leaves [[lately]] as an uncited tail sentence.
    uncited_tail = (
        "Juniper uses she/her [S1][[lately]]. "
        "She lives in Millbrook [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    res_tail = check_page(uncited_tail, _handles())
    assert not res_tail.ok
    assert any(e.startswith("uncited:") for e in res_tail.errors)

    for tricky in ("[[[lately]]", "[[lately]]]", "[[[[lately]]]]", "[[a[[b]]c]]", "[[S1]", "[S1]]"):
        bad = (
            f"Juniper uses she/her {tricky} [S1]. "
            "She lives in Millbrook [S2]. "
            "Biscuit is her small brown dog [S3]."
        )
        res = check_page(bad, _handles())
        assert not res.ok, f"expected rejection for {tricky!r}"


def test_per_page_wiki_link_cap_and_cuttable_over_cap_retry_note():
    """Orion review 1/3 Q1: cap total [[slug]] links at MAX_WIKI_LINKS and tell over_cap retries links are cuttable."""
    five = (
        "Juniper uses she/her [[juniper]] [[origin]] [S1]. "
        "She lives in Millbrook [[lately]] [[walkway-at-dusk]] [S2]. "
        "Biscuit is her small brown dog [[garden-lights]] [S3]."
    )
    assert count_wiki_links(five) == MAX_WIKI_LINKS == 5
    ok = check_page(five, _handles())
    assert ok.ok, ok.errors

    six = five.replace("[[garden-lights]]", "[[garden-lights]] [[extra-link]]")
    assert count_wiki_links(six) == 6
    too_many = check_page(six, _handles())
    assert not too_many.ok
    assert any(e.startswith("too_many_wiki_links: 6 > 5") for e in too_many.errors)
    note = retry_note(too_many.errors)
    assert note is not None and "more than 5" in note and "extra-link" not in note

    cap_note = retry_note(["over_cap: 360 words > 350"], 12)
    assert cap_note is not None and "Drop optional [[slug]] links first" in cap_note


def test_personal_terms_screen_on_core_page_wiki_links_and_fail_closed_denylist(monkeypatch):
    """Orion review 1/3 Q5: [[slug]] links on core pages are screened against personal_terms hashes."""
    secret_hash = hashlib.sha256(b"zzsecretname").hexdigest()
    bad_page = (
        "Juniper uses she/her [S1]. "
        "She lives in Millbrook, see [[notes/zzsecretname-home]] [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    rejected = check_page(bad_page, _handles(), denylist_hashes={secret_hash})
    assert not rejected.ok
    assert rejected.errors == ["personal_term_wiki_link: 1 slug(s)"]
    assert "zzsecretname" not in " ".join(rejected.errors)
    note = retry_note(rejected.errors)
    assert note is not None and "personal name or private place" in note and "zzsecretname" not in note

    # Non-matching slug passes with the same denylist.
    clean_page = bad_page.replace("zzsecretname-home", "walkway-at-dusk")
    assert check_page(clean_page, _handles(), denylist_hashes={secret_hash}).ok

    # Unreadable denylist fails closed when the page has [[slug]] links, carries a retry note, and does not break link-free pages.
    monkeypatch.setattr(fold, "_wiki_link_denylist", lambda: None)
    unreadable = check_page(clean_page, _handles())
    assert not unreadable.ok
    assert any(e.startswith("wiki_link_denylist_unreadable:") for e in unreadable.errors)
    unreadable_note = retry_note(unreadable.errors)
    assert unreadable_note is not None and "without any [[slug]] links" in unreadable_note
    no_links = (
        "Juniper uses she/her [S1]. "
        "She lives in Millbrook [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    assert check_page(no_links, _handles()).ok


def test_core_page_slug_resolution_and_scratch_wiki_namespace_reservation(tmp_path: Path):
    """Orion review 1/3 Q2 & Q3: core page slugs resolve unambiguously and scratch wiki cannot claim them."""
    resolved = resolve_wiki_links(
        ["lately", "origin", "notes/walkway", "unwritten-topic"],
        scratch_slugs={"notes/walkway"},
    )
    assert resolved == [
        {"slug": "lately", "target": "core"},
        {"slug": "origin", "target": "core"},
        {"slug": "notes/walkway", "target": "scratch"},
        {"slug": "unwritten-topic", "target": "missing"},
    ]
    unchecked = resolve_wiki_links(["lately", "notes/walkway"], scratch_slugs=None)
    assert unchecked == [
        {"slug": "lately", "target": "core"},
        {"slug": "notes/walkway", "target": "unchecked"},
    ]

    # Scratch wiki refuses top-level core page ids, allows nested folders, and marks [[origin]] as a core link.
    env = {
        "ORION_DIG_HOME": str(tmp_path),
        "ORION_TURN_CORRELATION_ID": "turn-test-1",
        "ORION_DIG_NOW_ROOT": str(Path(__file__).resolve().parents[4]),
    }
    for core_slug in ("juniper", "origin", "lately", "anchor"):
        with pytest.raises(scratch_wiki.WikiError, match="core memory page id"):
            scratch_wiki.write_page(core_slug, "Title", "Body text here.", environ=env)

    # Nested path under a folder is still legal (no collision with page:origin).
    scratch_wiki.write_page("notes/origin", "Notes on origin", "See [[origin]] and [[unwritten]].", environ=env)
    opened_lines, _opened_data = scratch_wiki.open_page("notes/origin", environ=env)
    opened = "\n".join(opened_lines)
    assert "core links: origin" in opened
    assert "missing: unwritten" in opened
    assert "missing: origin" not in opened
    shelf = scratch_wiki.shelf_page("notes/origin", environ=env)
    assert shelf["missing"] == ["unwritten"]


def test_resolve_wiki_links_distinguishes_archived_and_stale_and_guard_records_link_count():
    """Orion review 2/3 Q5 & Q6: stale/archived scratch states stay distinct and GuardReport records wiki_links."""
    from orion.memory.pages.guard import PageVersion, guard_report

    resolved = resolve_wiki_links(
        ["lately", "live-note", "old-note", "bad-note", "missing-note"],
        scratch_states={"live-note": "scratch", "old-note": "archived", "bad-note": "stale"},
    )
    assert resolved == [
        {"slug": "lately", "target": "core"},
        {"slug": "live-note", "target": "scratch"},
        {"slug": "old-note", "target": "archived"},
        {"slug": "bad-note", "target": "stale"},
        {"slug": "missing-note", "target": "missing"},
    ]

    v1 = PageVersion(version=1, content="Juniper uses she/her [person_fact:f1].", created_at=T)
    v2 = PageVersion(
        version=2,
        content="Juniper uses she/her, see [[lately]], [[walkway-at-dusk]], and [[lately]] [person_fact:f1].",
        created_at=T,
    )
    rep = guard_report("page:juniper", v2, [v1])
    assert rep.wiki_links == 2 and rep.wiki_link_occurrences == 3
    assert rep.detail()["wiki_links"] == 2 and rep.detail()["wiki_link_occurrences"] == 3
    assert rep.summary()["wiki_links"] == 2 and rep.summary()["wiki_link_occurrences"] == 3

    repeated = (
        "Juniper uses she/her [[lately]] [S1]. "
        "She lives in Millbrook [[lately]] [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    chk_rep = check_page(repeated, _handles())
    assert chk_rep.ok, chk_rep.errors
    assert chk_rep.as_dict()["wiki_links"] == 1
    assert chk_rep.as_dict()["wiki_link_occurrences"] == 2


def test_denylist_prefers_live_orion_dig_now_root_over_image_copy(tmp_path: Path, monkeypatch):
    """Orion review 2/3 Q2: host ORION_DIG_NOW_ROOT denylist overrides image copy and reloads on mtime."""
    deny = tmp_path / "config" / "privacy" / "personal_terms.sha256"
    deny.parent.mkdir(parents=True)
    h1 = hashlib.sha256(b"zzlivehostterm").hexdigest()
    deny.write_text(f"{h1}\n", encoding="utf-8")
    monkeypatch.setenv("ORION_DIG_NOW_ROOT", str(tmp_path))
    monkeypatch.setattr(fold, "_WIKI_DENYLIST_CACHE", None)

    page = (
        "Juniper uses she/her [S1]. "
        "She lives in Millbrook, see [[zzlivehostterm]] [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    rejected = check_page(page, _handles())
    assert not rejected.ok
    assert rejected.errors == ["personal_term_wiki_link: 1 slug(s)"]


def test_allow_wiki_links_false_omits_prompt_rule_and_rejects_links_with_clear_retry_note():
    """Orion review 2/3 Q3: CORE_PAGE_WIKI_LINKS_ENABLED=false disables link rule and rejects links."""
    rule = wiki_link_rule()
    assert rule not in juniper.build_fold_prompt(_sources(), allow_wiki_links=False)
    assert rule not in origin.build_fold_prompt(_sources(), allow_wiki_links=False)
    assert rule not in lately.build_fold_prompt(_sources(), today=date(2026, 12, 28), allow_wiki_links=False)

    linked = (
        "Juniper uses she/her [S1]. "
        "She lives in Millbrook, see [[lately]] [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    off = check_page(linked, _handles(), max_wiki_links=0)
    assert not off.ok
    assert any(e.startswith("too_many_wiki_links: 1 > 0") for e in off.errors)
    note = retry_note(off.errors)
    assert note is not None and "currently turned off" in note
