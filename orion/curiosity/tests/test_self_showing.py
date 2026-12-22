"""Unit tests for ``orion/curiosity/self_showing.py`` and Patch 2 contracts."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from random import Random

import pytest

from orion.curiosity.self_inquiry import (
    LivedAnswer,
    build_lived_answer_history_write,
    lived_concept_id,
)
from orion.curiosity.self_inquiry_prompt import build_self_inquiry_prompt
from orion.curiosity.self_now import NowCount, SelfNowMaterial, self_now_section
from orion.curiosity.self_now_cites import verify_self_now_cites
from orion.curiosity.self_question_pool import (
    load_seed_questions,
    pick_question,
    rendered_lived_concept_ids,
    rendered_lived_question_ids,
    with_ask_recorded,
)
from orion.curiosity.self_showing import (
    SHOWING_CHAT_CONCEPT_ID,
    SHOWING_CHAT_QUESTION_ID,
    SHOWING_NOTE_RENDER_CHARS,
    SHOWING_PRIME_CONCEPT_ID,
    SHOWING_PRIME_QUESTION_ID,
    ShowingNote,
    ShowingReadout,
    check_showing_note_length,
    is_showing_question,
    render_showing_notes_for_self_now,
    showing_concept_id,
    showing_note_as_rendered,
    showing_readout_section,
    showing_surface,
)


def test_showing_id_helpers_accept_bare_concept_and_legacy_forms() -> None:
    assert showing_surface("showing.chat") == "chat"
    assert showing_surface("self:showing:chat") == "chat"
    assert showing_surface("self:lived:showing.chat") == "chat"
    assert showing_surface("showing.prime") == "prime"
    assert showing_surface("self:showing:prime") == "prime"
    assert showing_surface("showing.other") is None
    assert showing_surface("lived.care") is None
    assert showing_surface("") is None

    assert is_showing_question("showing.chat")
    assert is_showing_question("showing.prime")
    assert is_showing_question("self:showing:prime")
    assert not is_showing_question("lived.voice")
    assert not is_showing_question("self.now")

    assert showing_concept_id("showing.chat") == SHOWING_CHAT_CONCEPT_ID
    assert showing_concept_id("showing.prime") == SHOWING_PRIME_CONCEPT_ID
    assert showing_concept_id("lived.care") is None

    assert lived_concept_id("showing.chat") == SHOWING_CHAT_CONCEPT_ID
    assert lived_concept_id("showing.prime") == SHOWING_PRIME_CONCEPT_ID
    assert lived_concept_id("lived.care") == "self:lived:lived.care"


def test_showing_history_write_targets_self_showing_concept_and_entry_id() -> None:
    chat_ans = LivedAnswer(
        run_id="run01",
        question_id=SHOWING_CHAT_QUESTION_ID,
        family="lived",
        text="In chat I stayed direct and asked one follow-up.",
        evidence=["showing_readout:run01"],
    )
    payload = build_lived_answer_history_write(chat_ans)
    assert payload is not None
    assert payload.concept_id == SHOWING_CHAT_CONCEPT_ID
    assert payload.entry_id == "self-showing:run01"
    assert payload.content == "In chat I stayed direct and asked one follow-up."
    assert payload.produced_by == "curiosity_self_inquiry"

    prime_ans = LivedAnswer(
        run_id="run02",
        question_id=SHOWING_PRIME_QUESTION_ID,
        family="lived",
        text="In Prime I held two concerns and passed when nothing pulled me.",
        evidence=["showing_readout:run02"],
    )
    p2 = build_lived_answer_history_write(prime_ans)
    assert p2 is not None
    assert p2.concept_id == SHOWING_PRIME_CONCEPT_ID
    assert p2.entry_id == "self-showing:run02"


def test_check_showing_note_length_and_as_rendered_never_truncates() -> None:
    at_limit = "a" * SHOWING_NOTE_RENDER_CHARS
    ok, n = check_showing_note_length(at_limit)
    assert ok and n == SHOWING_NOTE_RENDER_CHARS

    # Collapsing extra whitespace brings a 504-raw-char string under 500.
    ok_ws, n_ws = check_showing_note_length("word   " * 50)
    assert ok_ws and n_ws < SHOWING_NOTE_RENDER_CHARS

    over = "b" * (SHOWING_NOTE_RENDER_CHARS + 1)
    ok_over, n_over = check_showing_note_length(over)
    assert not ok_over and n_over == SHOWING_NOTE_RENDER_CHARS + 1

    rendered = showing_note_as_rendered(over)
    assert over in rendered
    assert str(SHOWING_NOTE_RENDER_CHARS) in rendered


def test_showing_readout_section_shows_ranges_unreadable_and_refusal_without_should() -> None:
    readout = ShowingReadout(
        surface="chat",
        now_day="2026-12-20",
        counts=(
            NowCount("Chat, last 7 days: replies you gave", 42, (30, 44, 55)),
            NowCount("Chat, last 7 days: relational-stance turns", 28, (15, 22, 35)),
        ),
        unreadable={"chat repairs": "OperationalError: timeout"},
        notes=(
            "Voice note (v4, 2026-12-18): I want to stay plain and direct.",
            "Turn-level chat refusals are not recorded in a separate table yet (issue #4771).",
        ),
        last_refusal_note="Your last draft was 540 characters (limit is 500).",
    )
    rendered = "\n".join(showing_readout_section(readout, run_id="abc123"))
    assert "HOW YOU HAVE BEEN SHOWING UP — CHAT (CONVERSATIONS)" in rendered
    assert "42" in rendered and "30" in rendered and "55" in rendered
    assert "MISSING (chat repairs): could not be read (OperationalError: timeout)." in rendered
    assert "issue #4771" in rendered
    assert "Voice note (v4, 2026-12-18): I want to stay plain and direct." in rendered
    assert "540 characters" in rendered
    assert "showing_readout:abc123" in rendered
    assert f"{SHOWING_NOTE_RENDER_CHARS} characters or fewer" in rendered
    assert "There is no target and no 'should'." in rendered


def test_build_self_inquiry_prompt_accepts_showing_readout_only_for_showing_questions() -> None:
    from orion.curiosity.self_question_pool import SelfQuestion
    from orion.curiosity.worldview import WorldviewSnapshot

    readout = ShowingReadout(
        surface="prime",
        now_day="2026-12-20",
        counts=(NowCount("Prime, last 7 days: concerns held (opened)", 5, (3, 6, 9)),),
    )
    prime_q = SelfQuestion(
        SHOWING_PRIME_QUESTION_ID,
        "How have I been showing up in Prime?",
        "lived",
        True,
        "juniper",
        "open",
        1,
        None,
    )
    prompt = build_self_inquiry_prompt(
        run_id="run99",
        view=WorldviewSnapshot(),
        question=prime_q,
        showing_readout=readout,
    )
    assert "HOW YOU HAVE BEEN SHOWING UP — PRIME (BETWEEN CONVERSATIONS)" in prompt
    assert "showing_readout:run99" in prompt
    assert f"At most {SHOWING_NOTE_RENDER_CHARS} characters." in prompt
    assert "1200 characters" not in prompt
    assert "extra turn to shorten it" not in prompt

    care_q = SelfQuestion("lived.care", "What do I care about?", "lived", True, "juniper", "open", 1, None)
    with pytest.raises(ValueError, match="showing_readout"):
        build_self_inquiry_prompt(
            run_id="run99",
            view=WorldviewSnapshot(),
            question=care_q,
            showing_readout=readout,
        )


def test_showing_questions_pinned_for_weekly_floor_but_excluded_from_rendered_lived_lane() -> None:
    seed = {q.question_id: q for q in load_seed_questions()}
    for qid in (SHOWING_CHAT_QUESTION_ID, SHOWING_PRIME_QUESTION_ID):
        assert qid in seed
        assert seed[qid].pinned and seed[qid].family == "lived"
        assert qid not in rendered_lived_question_ids()
        assert f"self:lived:{qid}" not in rendered_lived_concept_ids()

    # When only showing.chat is overdue (7 days), pick_question selects it on the weekly floor.
    now = datetime(2026, 12, 20, tzinfo=timezone.utc)
    recent = now - timedelta(days=1)
    pool = [with_ask_recorded(q, now=recent) for qid, q in seed.items() if qid != SHOWING_CHAT_QUESTION_ID]
    pool.append(with_ask_recorded(seed[SHOWING_CHAT_QUESTION_ID], now=now - timedelta(days=7)))
    picked = pick_question(pool=pool, recent_families=["lived"] * 12, now=now, rng=Random(0))
    assert picked.question_id == SHOWING_CHAT_QUESTION_ID


def test_showing_notes_render_in_self_now_section_and_fail_self_now_cite_check() -> None:
    note = ShowingNote(
        surface="chat",
        concept_id=SHOWING_CHAT_CONCEPT_ID,
        entry_id="self-showing:run01",
        version=1,
        day="2026-12-19",
        text="Direct and brief in chat.",
    )
    rendered_notes = "\n".join(render_showing_notes_for_self_now((note,)))
    assert "chat (conversations) (self:showing:chat, v1, written 2026-12-19):" in rendered_notes
    assert "Direct and brief in chat." in rendered_notes

    mat = SelfNowMaterial(since="2026-12-18", showing_notes=(note,))
    section = "\n".join(self_now_section(mat))
    assert "Your own notes on how you have been showing up, by surface:" in section
    assert "Direct and brief in chat." in section

    # Showing notes are Orion's own words, so citing them does not satisfy self.now's cite check.
    import asyncio

    async def _fetch(sql: str, *args):
        return [{"concept_id": SHOWING_CHAT_CONCEPT_ID}]

    result = asyncio.run(
        verify_self_now_cites(
            [f"self_concept_history:self-showing:run01", SHOWING_CHAT_CONCEPT_ID],
            _fetch,
        )
    )
    assert result.has_independent_cite is False
    assert result.independent_cites == ()
    assert any("non_lived_concept:self:showing:chat" in reason for _, reason in result.dropped_cites)


def test_count_line_renders_single_earlier_window_as_point_with_start_date() -> None:
    from orion.curiosity.self_now import _count_line

    single = NowCount(
        "Chat replies (hub_orion), last 7 days: stance regime = relational",
        29,
        (33,),
        first_day="2026-12-06",
    )
    line = _count_line(single)
    assert "1 earlier window of the same length: 33 (n=1)" in line
    assert "33 to 33" not in line
    assert "; recorded since 2026-12-06" in line


def test_showing_readout_as_constants_and_refs_for_run() -> None:
    from orion.curiosity.self_showing import showing_readout_refs_for_run

    readout = ShowingReadout(
        surface="chat",
        now_day="2026-12-20",
        counts=(NowCount("Chat replies", 63, (57,), first_day="2026-12-06"),),
        unreadable={"voice note": "TimeoutError: db slow"},
        notes=("gap note",),
    )
    consts = readout.as_constants()
    assert consts["surface"] == "chat"
    assert consts["now_day"] == "2026-12-20"
    assert consts["window_days"] == 7
    assert consts["counts"][0]["first_day"] == "2026-12-06"
    assert consts["unreadable"] == {"voice note": "TimeoutError: db slow"}

    kept, dropped = showing_readout_refs_for_run(
        ["showing_readout:old_run", "other:123"], "new_run"
    )
    assert dropped == ["showing_readout:old_run"]
    assert kept == ["other:123", "showing_readout:new_run"]


def test_showing_history_write_keeps_readout_ref_after_24_cite_cap() -> None:
    many_cites = [f"grammar_acts:act_{i}" for i in range(30)] + ["showing_readout:run99"]
    ans = LivedAnswer(
        run_id="run99",
        question_id=SHOWING_CHAT_QUESTION_ID,
        family="lived",
        text="Short note with many citations.",
        evidence=many_cites,
    )
    row = build_lived_answer_history_write(ans)
    assert row is not None
    assert "showing_readout:run99" in row.evidence_refs
    assert "worldview:LivedAnswer:run99" in row.evidence_refs
    # 24 Orion cites + own_ref + showing_readout:run99 = 26 refs total.
    assert len(row.evidence_refs) == 26


def test_prime_concern_outcome_prefixes_pinned_in_one_place_and_let_go_sql_scoped() -> None:
    """Issue #5554: Prime concern outcome prefixes share one constant in orion/prime/state.py,
    and LET_GO_COUNTS_SQL scopes first_at and main FROM grammar_acts to the same Prime population."""
    from orion.curiosity.self_now_gather import LET_GO_COUNTS_SQL, LET_GO_SQL
    from orion.curiosity.self_showing_gather import PRIME_CONCERN_COUNTS_SQL
    from orion.prime.state import (
        CONCERN_OUTCOME_DISPLACED_PREFIX,
        CONCERN_OUTCOME_DROPPED_PREFIX,
        CONCERN_OUTCOME_FADED_PREFIX,
        CONCERN_OUTCOME_PREFIXES,
        CONCERN_OUTCOME_SETTLED_PREFIX,
    )

    assert CONCERN_OUTCOME_PREFIXES == (
        CONCERN_OUTCOME_SETTLED_PREFIX,
        CONCERN_OUTCOME_DROPPED_PREFIX,
        CONCERN_OUTCOME_DISPLACED_PREFIX,
        CONCERN_OUTCOME_FADED_PREFIX,
    )
    for prefix in CONCERN_OUTCOME_PREFIXES:
        assert f"'{prefix}%'" in PRIME_CONCERN_COUNTS_SQL

    # LET_GO_COUNTS_SQL and LET_GO_SQL both scope to actor='prime' and concern/intention refs.
    assert "actor = 'prime'" in LET_GO_SQL
    assert "object_ref LIKE 'prime_concern:%' OR a.object_ref LIKE 'intention:%'" in LET_GO_SQL
    assert LET_GO_COUNTS_SQL.count("actor = 'prime'") == 2
    assert LET_GO_COUNTS_SQL.count("object_ref LIKE 'prime_concern:%' OR object_ref LIKE 'intention:%'") == 2
    assert f"'{CONCERN_OUTCOME_DROPPED_PREFIX}%'" in LET_GO_COUNTS_SQL


def test_let_go_prefix_is_one_constant_for_the_writer_and_the_readers() -> None:
    """Orion's review of PR #5577, Q3: 'let go:' lives in one constant, written by prime_loop and
    matched by every let-go SQL, with no hard-coded literal left."""
    from pathlib import Path

    from orion.curiosity import self_now_gather
    from orion.prime.state import INTENTION_OUTCOME_LET_GO_PREFIX

    REPO_ROOT = Path(__file__).resolve().parents[3]

    assert INTENTION_OUTCOME_LET_GO_PREFIX == "let go:"
    for sql in (self_now_gather.LET_GO_SQL, self_now_gather.LET_GO_COUNTS_SQL):
        assert f"'{INTENTION_OUTCOME_LET_GO_PREFIX}%'" in sql
    gather_src = (REPO_ROOT / "orion" / "curiosity" / "self_now_gather.py").read_text()
    assert "'let go:%'" not in gather_src
    loop_src = (REPO_ROOT / "services" / "orion-mind" / "app" / "prime_loop.py").read_text()
    assert 'note=f"{INTENTION_OUTCOME_LET_GO_PREFIX} ' in loop_src
    assert 'note=f"let go:' not in loop_src

