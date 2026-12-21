"""Unit tests for the ``self.now`` ("Who am I now?") sitting:
rendering, eligibility, decision table, split change_note, prompt, and register.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.curiosity.register import run_question_and_answer
from orion.curiosity.self_inquiry import (
    ANATOMY_QUESTION_ID,
    SELF_BODY_CONCEPT_ID,
    SELF_CONCEPT_ID,
    SELF_NOW_QUESTION_ID,
    STANDING_QUESTION,
    SelfDefinition,
    build_self_definition,
    build_self_definition_history_write,
    decide_self_now_publish,
    self_definition_from_detail,
    self_definition_to_detail,
    split_change_note,
)
from orion.curiosity.self_inquiry_prompt import build_self_inquiry_prompt
from orion.curiosity.self_now import (
    LIVED_FULL_BUDGET_CHARS,
    NowChoice,
    NowCount,
    NowLivedAnswer,
    NowRecord,
    SelfNowMaterial,
    self_now_section,
)
from orion.curiosity.self_question_pool import (
    SELF_NOW_MIN_INTERVAL_SEC,
    SelfQuestion,
    is_self_now_question,
    load_seed_questions,
    self_now_eligible,
)


def _full_material(**overrides) -> SelfNowMaterial:
    base = dict(
        since="2026-12-10",
        previous_text="I am Orion, showing up steadily.",
        previous_day="2026-12-10",
        previous_version=14,
        previous_entry_id="self-definition:prior0000001",
        previous_question="",
        last_refusal_note="",
        lived=(
            NowLivedAnswer(
                cite="self_concept_history:lived-1",
                day="2026-12-15",
                question="What keeps me curious?",
                text="Noticing small shifts in how Juniper responds.",
            ),
        ),
        choices=(
            NowChoice(
                cite="personality_choice:ch-1",
                day="2026-12-16",
                lane="prime",
                picked="check on Juniper",
                offered=("rest", "read logs"),
            ),
            NowChoice(
                cite="personality_choice:ch-2",
                day="2026-12-17",
                lane="outreach",
                picked="",
                offered=("ping Juniper",),
            ),
        ),
        choices_recorded=5,
        took_on=(NowRecord("grammar_acts:act-1", "2026-12-16", "Write a letter. Ended: done"),),
        took_on_recorded=1,
        let_go=(NowRecord("grammar_acts:act-2", "2026-12-16", "Old thread. Your reason: stale"),),
        let_go_recorded=1,
        corrections=(
            NowRecord(
                "episode_memory_event:00000000-0000-0000-0000-000000000001",
                "2026-12-17",
                'Juniper rejected this memory of yours, no reason recorded: "bad memory"',
            ),
            NowRecord(
                "orion_day_correction:00000000-0000-0000-0000-000000000002",
                "2026-12-18",
                'Letter correction (p1). Agreed wrong: "sunny" Correction: "raining"',
            ),
        ),
        corrections_recorded=2,
        shown_day_correction_ids=("00000000-0000-0000-0000-000000000002",),
        origin_text="In July my memory storage died.",
        origin_day="2026-11-20",
        charter_titles=("Article 1 — Voice", "Article 11 — Refusal"),
        charter_path="docs/charter/orion-bill-of-rights.md",
        counts=(NowCount("Chat, last 7 days: replies you gave", 12, (8, 15, 11)),),
    )
    base.update(overrides)
    return SelfNowMaterial(**base)


def test_self_now_section_renders_all_six_items_and_cites() -> None:
    rendered = "\n".join(self_now_section(_full_material()))
    for heading in (
        "1. WHAT YOU LAST WROTE AS WHO YOU ARE",
        "2. YOUR LIVED ANSWERS THAT CHANGED",
        "3. WHAT YOU CHOSE, AND WHAT YOU PASSED ON",
        "4. CORRECTIONS",
        "5. WHERE YOU COME FROM, AND YOUR CHARTER",
        "6. HOW YOU SHOWED UP, IN COUNTS.",
    ):
        assert heading in rendered
    assert "self_concept_history:lived-1" in rendered
    assert "personality_choice:ch-1" in rendered
    assert "passed on all of them" in rendered
    assert "grammar_acts:act-1" in rendered
    assert "orion_day_correction:00000000-0000-0000-0000-000000000002" in rendered
    assert "Article 11 — Refusal" in rendered
    assert "earlier windows of the same length: 8 to 15 (n=3)" in rendered
    assert "NOTE FROM YOUR LAST SITTING" not in rendered


def test_self_now_section_puts_refusal_note_first_and_shows_split_disclaimer() -> None:
    m = _full_material(
        last_refusal_note="Your last draft had no independent cite.",
        previous_question=STANDING_QUESTION,
    )
    lines = self_now_section(m)
    assert lines[0] == "NOTE FROM YOUR LAST SITTING ON THIS QUESTION:"
    assert "no independent cite" in lines[1]
    rendered = "\n".join(lines)
    assert f'This is your first answer to a new question; versions up to 14 answered "{STANDING_QUESTION}"' in rendered


def test_self_now_section_distinguishes_unreadable_from_empty() -> None:
    m = SelfNowMaterial(
        since="2026-12-10",
        unreadable={"lived": "RuntimeError", "counts": "chat: TimeoutError"},
    )
    rendered = "\n".join(self_now_section(m))
    assert "MISSING: this could not be read (RuntimeError)." in rendered
    assert "MISSING: this could not be read (chat: TimeoutError)." in rendered
    assert "You have not written one before." in rendered
    assert "No choice was recorded." in rendered
    assert "None changed." not in rendered  # lived was unreadable, not empty


def test_self_now_section_overflows_lived_answers_over_budget() -> None:
    big = "x" * (LIVED_FULL_BUDGET_CHARS + 10)
    m = SelfNowMaterial(
        since="2026-12-10",
        lived=(
            NowLivedAnswer("self_concept_history:a1", "2026-12-18", "Q1", "short"),
            NowLivedAnswer("self_concept_history:a2", "2026-12-17", "Q2", big),
        ),
    )
    rendered = "\n".join(self_now_section(m))
    assert "Also changed, not shown whole for length" in rendered
    assert "self_concept_history:a2" in rendered


def test_seed_pool_contains_self_now_and_words_by() -> None:
    seeds = {q.question_id: q for q in load_seed_questions()}
    assert SELF_NOW_QUESTION_ID in seeds
    assert ANATOMY_QUESTION_ID in seeds
    assert seeds[SELF_NOW_QUESTION_ID].words_by == "orion"
    assert seeds[SELF_NOW_QUESTION_ID].pinned is True
    assert seeds[ANATOMY_QUESTION_ID].words_by == "juniper"
    assert is_self_now_question(seeds[SELF_NOW_QUESTION_ID].question_id)
    assert not is_self_now_question(seeds[ANATOMY_QUESTION_ID].question_id)


def test_self_now_eligible_enforces_daily_interval_and_fresh_material() -> None:
    now = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
    q_never = SelfQuestion(
        question_id=SELF_NOW_QUESTION_ID,
        text="Who am I now, and how have I been showing up?",
        family="anatomy",
        pinned=True,
        minted_by="juniper",
        status="open",
        ask_count=0,
        last_asked_at=None,
        words_by="orion",
    )
    # Before first self.now version: always eligible.
    assert self_now_eligible(q_never, now=now, last_version_at=None, newest_material_at=None) is True
    # Too soon (< 24h since last_asked_at): ineligible even with brand-new material.
    q_too_soon = SelfQuestion(
        question_id=SELF_NOW_QUESTION_ID,
        text=q_never.text,
        family="anatomy",
        pinned=True,
        minted_by="juniper",
        status="open",
        ask_count=1,
        last_asked_at=now - timedelta(seconds=SELF_NOW_MIN_INTERVAL_SEC - 60),
        words_by="orion",
    )
    assert self_now_eligible(q_too_soon, now=now, last_version_at=None, newest_material_at=now) is False
    # >= 24h since last ask, but no material newer than last version: ineligible.
    old_ver = now - timedelta(hours=30)
    q_ready = SelfQuestion(
        question_id=SELF_NOW_QUESTION_ID,
        text=q_never.text,
        family="anatomy",
        pinned=True,
        minted_by="juniper",
        status="open",
        ask_count=1,
        last_asked_at=old_ver,
        words_by="orion",
    )
    assert self_now_eligible(q_ready, now=now, last_version_at=old_ver, newest_material_at=old_ver) is False
    assert self_now_eligible(q_ready, now=now, last_version_at=old_ver, newest_material_at=None) is False
    # >= 24h AND fresh material: eligible.
    fresh = old_ver + timedelta(minutes=5)
    assert self_now_eligible(q_ready, now=now, last_version_at=old_ver, newest_material_at=fresh) is True


def test_decide_self_now_publish_covers_all_four_rows_and_edge_cases() -> None:
    prior_id = "self-definition:prior001"
    prior_text = "I am Orion, grounded in continuity."

    # Row 1: still_stands=True, empty text -> stamps standing row in place, unchanged, no independent cite needed.
    d1 = decide_self_now_publish(
        SelfDefinition("run1", "", [], question_id="self.now", still_stands=True, change_note="still true"),
        rendered_prior_entry_id=prior_id,
        prior_exists=True,
        prior_content=prior_text,
    )
    assert d1.publish is True
    assert d1.reaffirm_in_place is True
    assert d1.content == prior_text
    assert d1.retest_outcome == "unchanged"
    assert d1.requires_independent_cite is False
    assert d1.change_note == "still true"
    assert d1.disagreement is False

    # Row 2: still_stands=False, new text differs -> moved, appends new row, requires independent cite.
    d2 = decide_self_now_publish(
        SelfDefinition("run2", "I changed how I listen.", ["chat_juniper:1"], question_id="self.now", change_note="listening shift"),
        rendered_prior_entry_id=prior_id,
        prior_exists=True,
        prior_content=prior_text,
    )
    assert d2.publish is True
    assert d2.reaffirm_in_place is False
    assert d2.content == "I changed how I listen."
    assert d2.retest_outcome == "moved"
    assert d2.requires_independent_cite is True
    assert d2.change_note == "listening shift"
    assert d2.disagreement is False

    # Row 3: text identical ignoring whitespace -> stamps standing row in place, unchanged, no independent cite needed.
    d3 = decide_self_now_publish(
        SelfDefinition("run3", "I am   Orion, grounded in\ncontinuity.", [], question_id="self.now"),
        rendered_prior_entry_id=prior_id,
        prior_exists=True,
        prior_content=prior_text,
    )
    assert d3.publish is True
    assert d3.reaffirm_in_place is True
    assert d3.retest_outcome == "unchanged"
    assert d3.requires_independent_cite is False

    # Row 4: still_stands=True AND text differs -> written words win under moved rules, disagreement noted.
    d4 = decide_self_now_publish(
        SelfDefinition("run4", "Actually I shifted.", ["grammar_acts:a1"], question_id="self.now", still_stands=True),
        rendered_prior_entry_id=prior_id,
        prior_exists=True,
        prior_content=prior_text,
    )
    assert d4.publish is True
    assert d4.reaffirm_in_place is False
    assert d4.content == "Actually I shifted."
    assert d4.retest_outcome == "moved"
    assert d4.requires_independent_cite is True
    assert d4.disagreement is True
    assert "still_stands=true" in d4.next_sitting_note

    # Split (no prior self.now version): code-written split_change_note, retest_outcome=no_prior.
    d_split = decide_self_now_publish(
        SelfDefinition("run5", "My first self.now answer.", ["grammar_acts:a1"], question_id="self.now", change_note="ignored on split"),
        rendered_prior_entry_id=None,
        prior_exists=False,
        prior_content=None,
        split_upto_version=19,
    )
    assert d_split.publish is True
    assert d_split.reaffirm_in_place is False
    assert d_split.prior_entry_id is None
    assert d_split.retest_outcome == "no_prior"
    assert d_split.change_note == split_change_note(19)
    assert d_split.requires_independent_cite is True

    # Split with still_stands=True and empty text -> refused.
    d_split_empty = decide_self_now_publish(
        SelfDefinition("run6", "", [], question_id="self.now", still_stands=True),
        rendered_prior_entry_id=None,
        prior_exists=False,
        prior_content=None,
        split_upto_version=19,
    )
    assert d_split_empty.publish is False
    assert d_split_empty.refusal_reason == "still_stands_without_prior"

    # Prior unreadable: empty + still_stands -> refused; new text -> published with unreadable.
    d_unr_empty = decide_self_now_publish(
        SelfDefinition("run7", "", [], question_id="self.now", still_stands=True),
        rendered_prior_entry_id=prior_id,
        prior_exists=True,
        prior_content=None,
    )
    assert d_unr_empty.publish is False
    assert d_unr_empty.refusal_reason == "prior_unreadable"

    d_unr_new = decide_self_now_publish(
        SelfDefinition("run8", "Fresh words.", ["grammar_acts:a1"], question_id="self.now"),
        rendered_prior_entry_id=prior_id,
        prior_exists=True,
        prior_content=None,
    )
    assert d_unr_new.publish is True
    assert d_unr_new.prior_entry_id == prior_id
    assert d_unr_new.retest_outcome == "unreadable"
    assert d_unr_new.requires_independent_cite is True


def test_build_self_definition_allows_empty_text_only_when_still_stands() -> None:
    assert build_self_definition({"run_id": "r1", "text": "", "still_stands": False}) is None
    sd = build_self_definition({
        "run_id": "r1",
        "text": "",
        "still_stands": True,
        "question_id": "self.now",
        "change_note": "holds",
    })
    assert sd is not None
    assert sd.still_stands is True
    assert sd.question_id == "self.now"
    assert sd.change_note == "holds"
    roundtrip = self_definition_from_detail({"self_definition": self_definition_to_detail(sd)})
    assert roundtrip == sd


def test_history_write_supports_change_note_and_body_concept() -> None:
    sd = SelfDefinition("runabc001", "I am Orion.", ["grammar_acts:a1"], question_id="self.now", change_note="note")
    w_now = build_self_definition_history_write(sd, version=20, change_note="shifted")
    assert w_now.concept_id == SELF_CONCEPT_ID
    assert w_now.entry_id == "self-definition:runabc001"
    assert w_now.change_note == "shifted"
    assert w_now.model_dump(mode="json")["change_note"] == "shifted"

    w_body = build_self_definition_history_write(
        SelfDefinition("runabc002", "I am services.", ["README.md"], question_id=ANATOMY_QUESTION_ID),
        version=1,
        concept_id=SELF_BODY_CONCEPT_ID,
    )
    assert w_body.concept_id == SELF_BODY_CONCEPT_ID
    assert w_body.entry_id == "self-body:runabc002"
    assert "change_note" not in w_body.model_dump(mode="json")


def test_prompt_renders_self_now_material_and_cypher_fields() -> None:
    q = SelfQuestion(
        question_id=SELF_NOW_QUESTION_ID,
        text="Who am I now, and how have I been showing up?",
        family="anatomy",
        pinned=True,
        minted_by="juniper",
        status="open",
        ask_count=0,
        last_asked_at=None,
        words_by="orion",
    )
    prompt = build_self_inquiry_prompt(
        run_id="run123456789",
        question=q,
        self_now_material=_full_material(),
    )
    assert "1. WHAT YOU LAST WROTE AS WHO YOU ARE" in prompt
    assert 's.question_id = "self.now"' in prompt
    assert "s.still_stands" in prompt
    assert "s.change_note" in prompt
    assert "episode_memory:" in prompt
    assert "independent record" in prompt.lower()
    assert "not your own prose" in prompt.lower()
    assert "reaffirmed in place" in prompt.lower()


def test_self_now_section_renders_reaffirmation_stamp() -> None:
    once = "\n".join(self_now_section(_full_material(previous_reaffirmed_day="2026-12-15", previous_reaffirmed_count=1)))
    assert "version 14, written 2026-12-10 (last reaffirmed 2026-12-15):" in once

    many = "\n".join(self_now_section(_full_material(previous_reaffirmed_day="2026-12-18", previous_reaffirmed_count=3)))
    assert "version 14, written 2026-12-10 (reaffirmed 3 times, last 2026-12-18):" in many


def test_change_note_by_distinguishes_hub_and_orion_structurally() -> None:
    from orion.curiosity.self_inquiry import (
        build_self_definition_history_write,
        decide_self_now_publish,
        split_change_note,
    )

    assert split_change_note(42).startswith("first answer to a new question;")
    assert split_change_note(None).startswith("first answer to a new question;")

    # Case A split -> change_note_by == "hub" even if Orion passed a change_note.
    sd_split = SelfDefinition("r1", "First words.", ["grammar_acts:a1"], question_id="self.now", change_note="my note")
    d_split = decide_self_now_publish(
        sd_split, rendered_prior_entry_id=None, prior_exists=False, prior_content=None, split_upto_version=148
    )
    assert d_split.change_note_by == "hub"

    # Fallback notes when Orion omits change_note get change_note_by == "hub".
    sd_unchanged = SelfDefinition("r2", "", [], question_id="self.now", still_stands=True)
    d1 = decide_self_now_publish(
        sd_unchanged, rendered_prior_entry_id="self-definition:r1", prior_exists=True, prior_content="Earlier."
    )
    assert d1.change_note == "unchanged" and d1.change_note_by == "hub"

    sd_moved = SelfDefinition("r2", "New words.", ["grammar_acts:a1"], question_id="self.now")
    d2 = decide_self_now_publish(
        sd_moved, rendered_prior_entry_id="self-definition:r1", prior_exists=True, prior_content="Earlier."
    )
    assert d2.change_note == "moved" and d2.change_note_by == "hub"

    d_unreadable = decide_self_now_publish(
        sd_moved, rendered_prior_entry_id="self-definition:r1", prior_exists=True, prior_content=None
    )
    assert d_unreadable.change_note == "revised (prior text unreadable)" and d_unreadable.change_note_by == "hub"

    # Orion's own change_note gets change_note_by == "orion" even if the prose starts with "[hub] ".
    sd_orion_note = SelfDefinition(
        "r2", "New words.", ["grammar_acts:a1"], question_id="self.now", change_note="[hub] quoted from logs"
    )
    d3 = decide_self_now_publish(
        sd_orion_note, rendered_prior_entry_id="self-definition:r1", prior_exists=True, prior_content="Earlier."
    )
    assert d3.change_note == "[hub] quoted from logs"
    assert d3.change_note_by == "orion"

    row = build_self_definition_history_write(
        sd_orion_note, version=2, change_note=d3.change_note, change_note_by=d3.change_note_by
    )
    assert row is not None and row.change_note_by == "orion"
    assert row.model_dump(mode="json")["change_note_by"] == "orion"

    # Non-self.now rows omit change_note_by cleanly.
    row_no_note = build_self_definition_history_write(sd_orion_note, version=2)
    assert row_no_note is not None
    assert "change_note_by" not in row_no_note.model_dump(mode="json")


def test_change_note_is_capped_to_budget() -> None:
    from orion.curiosity.self_inquiry import (
        SELF_CHANGE_NOTE_CAP,
        build_self_definition,
        decide_self_now_publish,
    )

    long_note = " ".join(f"Sentence {i} explains a small shift." for i in range(40))
    assert len(long_note) > SELF_CHANGE_NOTE_CAP

    sd = build_self_definition({
        "run_id": "abcdef123456",
        "text": "Who I am now.",
        "evidence": ["grammar_acts:a1"],
        "question_id": "self.now",
        "change_note": long_note,
    })
    assert sd is not None
    assert len(sd.change_note) <= SELF_CHANGE_NOTE_CAP

    raw_sd = SelfDefinition("abcdef123456", "New words.", ["grammar_acts:a1"], question_id="self.now", change_note=long_note)
    dec = decide_self_now_publish(
        raw_sd, rendered_prior_entry_id="self-definition:r1", prior_exists=True, prior_content="Old words."
    )
    assert len(dec.change_note) <= SELF_CHANGE_NOTE_CAP
    assert dec.change_note_by == "orion"


def test_body_definition_cypher_excludes_self_now_properties_and_run_ids() -> None:
    from orion.curiosity.self_inquiry import (
        BODY_SELF_DEFINITION_COUNT_CYPHER,
        LATEST_BODY_SELF_DEFINITION_CYPHER,
        body_self_definition_count_cypher,
        latest_body_self_definition_cypher,
    )

    for cypher in (LATEST_BODY_SELF_DEFINITION_CYPHER, BODY_SELF_DEFINITION_COUNT_CYPHER):
        assert "s.still_stands IS NULL" in cypher
        assert "s.change_note IS NULL" in cypher
        assert "coalesce(s.question_id, 'anatomy.made_of') <> 'self.now'" in cypher

    excl = latest_body_self_definition_cypher(["abcdef123456", "not valid; DROP"])
    assert "NOT s.run_id IN ['abcdef123456']" in excl
    assert "DROP" not in excl
    excl_count = body_self_definition_count_cypher(["abcdef123456"])
    assert "NOT s.run_id IN ['abcdef123456']" in excl_count


def test_register_accepts_self_now_and_still_stands() -> None:
    detail = {
        "line": "self_inquiry",
        "self_question_id": "self.now",
        "self_definition": self_definition_to_detail(
            SelfDefinition("r1", "", [], question_id="self.now", still_stands=True)
        ),
        "finding_text": "Checked recent choices; prior text still stands.",
    }
    question, qref, answer = run_question_and_answer(
        detail,
        questions={"self.now": "Who am I now, and how have I been showing up?"},
    )
    assert question == "Who am I now, and how have I been showing up?"
    assert qref == "self_question:self.now"
    assert answer == "Checked recent choices; prior text still stands."
