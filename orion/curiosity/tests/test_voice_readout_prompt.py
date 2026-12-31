"""The self-inquiry prompt for lived.voice: the readout section and the habit lines.

Spec: docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md, sections 2-3, acceptance 4-5.
"""
from __future__ import annotations

import re

import pytest

from orion.curiosity.self_inquiry import (
    LivedAnswer,
    build_lived_answer,
    build_lived_answer_history_write,
    lived_answer_from_detail,
    lived_answer_merge_lines,
    lived_answer_to_detail,
)
from orion.curiosity.self_inquiry_prompt import (
    PreviousLivedAnswer,
    _voice_readout_section,
    build_self_inquiry_prompt,
)
from orion.curiosity.self_question_pool import load_seed_questions
from orion.curiosity.worldview import WorldviewSnapshot
from orion.personality.voice_mirror import ReplyRow, build_readout, failed_readout

LONG_CONTRAST = "That is a choice, not a rule. " * 10
LONG_PLAIN = "The cache was cold after the restart today. " * 6

# An imperative toward lower numbers, a target, or a "should" (acceptance 4).
IMPERATIVE_RE = re.compile(
    r"\b(should|must|ought|reduce|lower|fewer|less often|avoid|target|goal|aim to|try to|"
    r"cut (?:down|back)|too (?:many|much|often)|better)\b",
    re.IGNORECASE,
)


def _readout(choices=None, n=45):
    rows = [ReplyRow(f"c{i}", LONG_CONTRAST if i % 3 else LONG_PLAIN, "flash") for i in range(n)]
    rows.append(ReplyRow("q", LONG_CONTRAST, "qwen"))
    return build_readout(rows, shown_habits=["contrast_not"], choices=choices or {})


def _voice_question():
    # lived.voice is seeded in Patch 3, with its renderer (spec rev 5); a stand-in until then.
    from orion.curiosity.self_question_pool import SelfQuestion

    return SelfQuestion(
        question_id="lived.voice", text="How do I want to sound when I talk? Here is how I have sounded lately.",
        family="lived", pinned=True, minted_by="juniper", status="open", ask_count=0, last_asked_at=None,
    )


def _prompt(readout, previous=None):
    return build_self_inquiry_prompt(
        view=WorldviewSnapshot(),
        run_id="run-voice-1",
        question=_voice_question(),
        previous_lived=previous,
        voice_readout=readout,
    )


def test_readout_states_rate_with_n_and_no_reply_text() -> None:
    text = "\n".join(_voice_readout_section(_readout()))
    assert 'with ", not X" in 30 of 45 replies (67%)' in text
    assert "served by flash" in text and "1 on other models" in text
    assert "choice, not a rule" not in text and "cache was cold" not in text


def test_readout_has_no_imperative_or_target() -> None:
    for readout in (_readout(), _readout({"contrast_not": "stop"}),
                    failed_readout("TimeoutError", choices={}, failed_at="2026-12-09", last_good_at="2026-12-02"),
                    build_readout([], shown_habits=[], choices={})):
        text = "\n".join(_voice_readout_section(readout))
        assert not IMPERATIVE_RE.search(text), IMPERATIVE_RE.search(text)
        assert text.rstrip().endswith("You may keep any of these. Write what you choose.")


def test_readout_shows_current_choices_and_the_four_values() -> None:
    first = "\n".join(_voice_readout_section(_readout()))
    assert "contrast_not = no_choice" in first
    assert "keep, ease, stop, no_choice" in first
    later = "\n".join(_voice_readout_section(_readout({"contrast_not": "stop"})))
    assert "contrast_not = stop" in later


def test_failed_readout_says_so_in_plain_words() -> None:
    text = "\n".join(_voice_readout_section(
        failed_readout("TimeoutError", choices={}, failed_at="2026-12-09", last_good_at="2026-12-02")
    ))
    assert "The measurement failed on 2026-12-09 (TimeoutError). The last good count is from 2026-12-02." in text


def test_no_cleared_habit_shows_no_numbers() -> None:
    text = "\n".join(_voice_readout_section(build_readout([], shown_habits=[], choices={})))
    assert "No habit is shown yet" in text and "%" not in text


def test_voice_prompt_carries_readout_and_habit_merge_line() -> None:
    prompt = _prompt(_readout())
    assert "HOW YOU HAVE SOUNDED LATELY" in prompt
    assert 'a.habit_contrast_not = "<keep|ease|stop|no_choice>",' in prompt
    assert '"voice_readout:run-voice-1"' in prompt
    assert "<RUN_ID>" not in prompt


def test_other_questions_get_no_readout_and_no_habit_line() -> None:
    other = next(q for q in load_seed_questions() if q.question_id == "lived.alive")
    prompt = build_self_inquiry_prompt(view=WorldviewSnapshot(), run_id="r2", question=other)
    assert "HOW YOU HAVE SOUNDED LATELY" not in prompt and "habit_" not in prompt
    assert not any("habit_" in line for line in lived_answer_merge_lines(question_id="lived.alive"))


def _answer(**over):
    base = dict(run_id="r1", question_id="lived.voice", family="lived", text="I want to sound plain.",
                evidence=["voice_readout:r1"])
    base.update(over)
    return LivedAnswer(**base)


def test_habits_mirror_to_refs() -> None:
    row = build_lived_answer_history_write(_answer(habits={"contrast_not": "stop"}), version=3)
    assert row.concept_id == "self:lived:lived.voice"
    assert "voice_habit:contrast_not=stop" in row.evidence_refs
    assert "worldview:LivedAnswer:r1" in row.evidence_refs


@pytest.mark.parametrize("habits", [{}, {"contrast_not": "whatever"}])
def test_missing_or_unknown_habit_mirrors_as_no_choice_never_keep(habits) -> None:
    node = {"run_id": "r1", "question_id": "lived.voice", "text": "t", "evidence": ["x"],
            **{f"habit_{k}": v for k, v in habits.items()}}
    answer = build_lived_answer(node)
    assert answer.habits == {"contrast_not": "no_choice"}
    row = build_lived_answer_history_write(answer)
    assert "voice_habit:contrast_not=no_choice" in row.evidence_refs
    assert not any(r.endswith("=keep") for r in row.evidence_refs)


def test_habit_refs_survive_the_evidence_cap() -> None:
    answer = _answer(evidence=[f"e{i}" for i in range(60)], habits={"contrast_not": "ease"})
    row = build_lived_answer_history_write(answer)
    assert row.evidence_refs[-1] == "voice_habit:contrast_not=ease"


def test_derived_refs_never_push_out_one_of_orions_citations() -> None:
    """Orion on #4325, round 2 Q7: with 24 citations (the cap every lived answer gets), all 24 stay,
    and the worldview ref, the readout ref, and the habit ref all follow them."""
    from orion.curiosity.self_inquiry import SELF_DEFINITION_EVIDENCE_CAP, lived_worldview_evidence_ref

    cited = [f"chat_message:{i}" for i in range(SELF_DEFINITION_EVIDENCE_CAP)]
    answer = _answer(evidence=cited + ["voice_readout:r1"], habits={"contrast_not": "stop"})
    refs = build_lived_answer_history_write(answer).evidence_refs
    assert refs[:SELF_DEFINITION_EVIDENCE_CAP] == cited
    assert refs[SELF_DEFINITION_EVIDENCE_CAP:] == [
        lived_worldview_evidence_ref(answer.run_id), "voice_readout:r1", "voice_habit:contrast_not=stop",
    ]


def test_orion_written_habit_refs_cannot_override_the_node() -> None:
    answer = _answer(evidence=["voice_habit:contrast_not=keep"], habits={"contrast_not": "stop"})
    refs = build_lived_answer_history_write(answer).evidence_refs
    assert "voice_habit:contrast_not=keep" not in refs and "voice_habit:contrast_not=stop" in refs


def test_other_questions_never_get_habits_or_refs() -> None:
    node = {"run_id": "r1", "question_id": "lived.alive", "text": "t", "evidence": ["x"],
            "habit_contrast_not": "stop"}
    answer = build_lived_answer(node)
    assert answer.habits == {}
    assert not any(r.startswith("voice_habit:") for r in build_lived_answer_history_write(answer).evidence_refs)


def test_detail_round_trip_keeps_habits() -> None:
    answer = _answer(habits={"contrast_not": "ease"})
    assert lived_answer_from_detail({"lived_answer": lived_answer_to_detail(answer)}).habits == {"contrast_not": "ease"}


def test_previous_answer_shown_with_its_choices() -> None:
    prev = PreviousLivedAnswer(content="Plain and warm.", evidence=["voice_habit:contrast_not=stop"],
                               run_id="r0", habits={"contrast_not": "stop"})
    prompt = _prompt(_readout(prev.habits), previous=prev)
    assert "contrast_not = stop" in prompt and "Plain and warm." in prompt


def test_failed_readout_prompt_still_offers_the_habit_line() -> None:
    """Review of Patch 2: a failed read listed the choice but the MERGE had no habit line, so a
    choice reset to no_choice on every failed read."""
    failed = failed_readout("TimeoutError", choices={"contrast_not": "stop"}, failed_at="2026-12-09",
                            last_good_at="2026-12-02")
    prompt = _prompt(failed)
    assert "contrast_not = stop" in prompt
    assert prompt.count('a.habit_contrast_not = "<keep|ease|stop|no_choice>",') == 2


def test_first_write_carries_the_habit_line_too() -> None:
    prompt = _prompt(_readout())
    first_call = prompt.split("YOUR FIRST TOOL CALL", 1)[1].split("  2. Look", 1)[0]
    assert 'a.habit_contrast_not = "<keep|ease|stop|no_choice>"' in first_call


def test_under_40_replies_prints_the_count_and_no_percent() -> None:
    """Orion's review of #4325, Q9."""
    text = "\n".join(_voice_readout_section(_readout(n=9)))
    assert "6 of 9 replies (too few for a rate; a rate needs 40)" in text and "%" not in text


def test_previous_models_rate_is_shown_beside_the_current_one() -> None:
    rows = [ReplyRow(f"n{i}", LONG_PLAIN, "new") for i in range(41)]
    rows += [ReplyRow(f"o{i}", LONG_CONTRAST, "old") for i in range(40)]
    text = "\n".join(_voice_readout_section(build_readout(rows, shown_habits=["contrast_not"], choices={})))
    assert 'with ", not X" in 0 of 41 replies (0%)' in text
    assert "On the model before (old): 40 of 40 replies (100%)." in text


def test_nothing_cleared_offers_no_choice_and_promises_no_weekly_count() -> None:
    """Orion on PR #4325 round 3, Q4: with no habit cleared and no choice held, no keep/ease/stop
    is asked for and no weekly check is promised."""
    readout = build_readout([ReplyRow("c", LONG_CONTRAST, "flash")], shown_habits=[], choices={})
    text = "\n".join(_voice_readout_section(readout))
    assert "YOUR CURRENT CHOICES" not in text and "weekly count" not in text
    assert "habit_contrast_not" not in _prompt(readout)


def test_a_held_choice_is_kept_when_the_habit_is_not_shown() -> None:
    readout = build_readout([], shown_habits=[], choices={"contrast_not": "ease"})
    assert "contrast_not = ease" in "\n".join(_voice_readout_section(readout))
    assert _prompt(readout).count('a.habit_contrast_not = "<keep|ease|stop|no_choice>",') == 2


def test_shown_habit_states_what_the_weekly_count_can_see() -> None:
    text = " ".join(_voice_readout_section(_readout()))
    assert "about 20 points" in text and "1 week in 20" in text


def test_counted_line_names_unmeasurable_replies() -> None:
    """Orion on PR #4325 round 3, Q6."""
    rows = [ReplyRow(f"c{i}", LONG_CONTRAST, "flash") for i in range(41)]
    rows.append(ReplyRow("code", "```\n" + "x = 1\n" * 60 + "```", "flash"))
    text = " ".join(_voice_readout_section(build_readout(rows, shown_habits=["contrast_not"], choices={})))
    assert "long replies with nothing left to measure" in text


def test_last_good_sql_requires_a_shown_number() -> None:
    """Orion on PR #4325 round 3, Q5: a readout that showed nothing is not the last good count."""
    from pathlib import Path

    path = Path(__file__).resolve().parents[3] / "services/orion-hub/scripts/voice_readout.py"
    sql = path.read_text(encoding="utf-8").split("LAST_GOOD_SQL = ", 1)[1].split('"""', 2)[1]
    assert "jsonb_array_length" in sql and "shown_habits" in sql


def test_readout_names_its_population_and_says_choices_are_a_record_not_a_promise() -> None:
    """Orion's review of #4325, Q7 and Q11."""
    text = " ".join(_voice_readout_section(_readout()))
    assert "replies to Juniper's messages in Hub chat" in text
    assert "Messages you started (outreach, game commentary, room turns) are not counted" in text
    assert "a record of what you chose, not a promise" in text
    assert "only your note's words are read back to you" in text
