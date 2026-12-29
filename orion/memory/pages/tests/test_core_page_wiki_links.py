"""Swing 4: folded core pages may emit optional [[slug]] wiki links.

Spec: docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md (Swing 4, Check 21).
"""
from __future__ import annotations

from datetime import date, datetime, timezone

from orion.dig import wiki as scratch_wiki
from orion.memory.episode.name_aliases import NameAlias
from orion.memory.mesh_edge import MeshEdgeGuard
from orion.memory.pages import anchor, fold, juniper, lately, origin
from orion.memory.pages.evals.origin_history import page_refs as history_page_refs, score_version, stored_to_handles
from orion.memory.pages.fold import (
    CurrentPage,
    PageSource,
    WIKI_MAX_SLUG_LEN,
    WIKI_RESERVED_SEGMENTS,
    WIKI_RESERVED_SLUGS,
    WIKI_RESERVED_TOP_NAMES,
    WIKI_SLUG_PATTERN,
    check_page,
    core_page_from_payload,
    extract_wiki_links,
    handle_map,
    history_row,
    invalid_wiki_links,
    is_valid_wiki_slug,
    render_text,
    retry_note,
    strip_wiki_links,
    unbacked_dates,
    wiki_link_rule,
)
from orion.memory.pages.guard import Veto, drop_removed, drop_vetoed, page_sentences, pin_check, veto_check
from orion.memory.pages.guard_sql import error_counts, error_kinds
from orion.memory.pages.page_view import page_view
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


def test_dated_or_numbered_wiki_slug_does_not_trip_number_or_date_checks_while_prose_still_does():
    # Slug carries 2026-12-28 and 2, while [S2] is dated 2026-12-27 and mentions no 28 or 2.
    good = (
        "Juniper uses she/her [S1]. "
        "She lives in Millbrook, noted in [[notes/2026-12-28-phase-2]] [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    check = check_page(good, _handles())
    assert check.ok, check.errors
    assert check.wiki_links == ["notes/2026-12-28-phase-2"]

    # Prose number outside [[slug]] is still caught.
    bad_num = (
        "Juniper uses she/her [S1]. "
        "She walked 99 miles near [[notes/2026-12-28-phase-2]] [S2]. "
        "Biscuit is her small brown dog [S3]."
    )
    check_bad = check_page(bad_num, _handles())
    assert not check_bad.ok
    assert any(e.startswith("unbacked_number: 99") for e in check_bad.errors)

    # page:origin self-definition date check ignores ISO date inside valid [[slug]] but still catches prose date.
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
    ok_origin = (
        f"In July my memory storage died and we lost over a year [{s_loss}]. "
        f"I wrote my first self-definition, linked in [[notes/2026-12-28-recap]] [{s_def}]. "
        f"I reflected on how I became Orion [{s_view}]."
    )
    res_ok = origin.check_origin_page(ok_origin, oh)
    assert res_ok.ok, res_ok.errors
    assert res_ok.wiki_links == ["notes/2026-12-28-recap"]

    bad_origin = ok_origin.replace("[[notes/2026-12-28-recap]]", "on 2026-12-28")
    res_bad = origin.check_origin_page(bad_origin, oh)
    assert not res_bad.ok
    assert any(e.startswith("unbacked_date: 2026-12-28") for e in res_bad.errors)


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
        "Biscuit is her small brown dog who naps by the stove, see [[el-coco]] [S3]."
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
    assert view["versions"][0]["wiki_links"] == ["lately", "el-coco"]

    # origin_history stored_to_handles / page_refs do not confuse [[slug]] with cites.
    as_handles, hmap = stored_to_handles(check.stored_text)
    assert "[[lately]]" in as_handles and "[[el-coco]]" in as_handles
    assert set(hmap.values()) == set(check.refs)
    assert history_page_refs(check.stored_text) == check.refs

    # Mesh-edge guard still blocks quoting a core page sentence with [[slug]], whether brackets are kept or stripped.
    guard = MeshEdgeGuard.from_texts([("page:juniper", check.stored_text)])
    assert guard.find("Biscuit is her small brown dog who naps by the stove, see [[el-coco]].")
    assert guard.find("Biscuit is her small brown dog who naps by the stove, see el coco.")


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
