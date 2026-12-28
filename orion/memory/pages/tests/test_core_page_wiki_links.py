"""Swing 4: folded core pages may emit optional [[slug]] wiki links.

Spec: docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md (Swing 4, Check 21).
"""
from __future__ import annotations

from datetime import date, datetime, timezone

from orion.dig import wiki as scratch_wiki
from orion.memory.mesh_edge import MeshEdgeGuard
from orion.memory.pages import anchor, fold, juniper, lately, origin
from orion.memory.pages.evals.origin_history import page_refs as history_page_refs, stored_to_handles
from orion.memory.pages.fold import (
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
    wiki_link_rule,
)
from orion.memory.pages.guard import page_sentences, pin_check, veto_check, Veto
from orion.memory.pages.guard_sql import error_counts, error_kinds
from orion.memory.pages.page_view import page_view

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
