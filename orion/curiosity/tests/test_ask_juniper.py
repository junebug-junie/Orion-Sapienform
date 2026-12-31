"""A run that began from a reverie question may ask Juniper; every other run reads as before
(docs/superpowers/specs/2026-12-25-old-memories-dice-canary-ask-juniper-design.md, parts 3 to 5)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.curiosity.ask_juniper import ASK_VIEW, CARD_STATUS, answers_section, ask_cypher, cards_section, parse_ask
from orion.curiosity.focus import FocusRow, focus_story, format_focus_section
from orion.curiosity.kickoff_prompt import build_kickoff_prompt
from orion.curiosity.study_material import StudyMaterial
from orion.curiosity.worldview import WorldviewSnapshot

NOW = datetime(2026, 12, 26, 15, 0, tzinfo=timezone.utc)
RUN = "a1b2c3d4e5f6"


def _focus(chat="reverie:q1"):
    return FocusRow(focus_id="f1", question="What did the garden smell like?", why="I only have the picture",
                    origin="self", status="taken", created_at=NOW - timedelta(hours=2),
                    expires_at=NOW + timedelta(hours=40), offered_at=NOW, offered_run_id=RUN, chat_correlation_id=chat)


def _prompt(focus=None, **kw):
    return build_kickoff_prompt(StudyMaterial(generated_at=NOW), view=WorldviewSnapshot(), run_id=RUN, focus=focus, **kw)


def test_a_reverie_question_is_not_said_to_come_from_a_conversation():
    text = "\n".join(format_focus_section(_focus()))
    assert "In a conversation with Juniper" not in text and "Alone, in a quiet stretch" in text
    assert "In a conversation with Juniper" in "\n".join(format_focus_section(_focus("chat-1")))
    assert "you left it in a quiet stretch" in focus_story(_focus())


def test_only_a_reverie_run_is_told_it_can_ask():
    asked = _prompt(_focus(), ask_juniper_enabled=True)
    for words in ("Why does this matter to you?", "t.known_by", "t.ask_juniper", "ASKING JUNIPER"):
        assert words in asked
    for other in (_prompt(_focus("chat-1"), ask_juniper_enabled=True), _prompt(_focus("prime:t1"), ask_juniper_enabled=True),
                  _prompt(None, ask_juniper_enabled=True), _prompt(_focus(), ask_juniper_enabled=False)):
        assert "ask_juniper" not in other and "ASKING JUNIPER" not in other and "Before you look" not in other


def test_the_node_as_shown_asks_nothing_when_copied_unchanged():
    ask = parse_ask({"known_by": "<record | look | person | nobody>", "ask_juniper": "", "ask_why": "", "ask_found": ""})
    assert ask.question == "" and ask.known_by is None
    assert parse_ask(None).question == ""


def test_what_the_run_wrote_is_read_back():
    ask = parse_ask({"known_by": " Person ", "ask_juniper": "What  did it\nsmell like?", "ask_why": "w", "ask_found": "f" * 900})
    assert (ask.question, ask.known_by, len(ask.found)) == ("What did it smell like?", "person", 600)
    with pytest.raises(ValueError):
        ask_cypher("x' OR 1=1")


def test_her_words_are_shown_exactly_and_a_pass_is_never_a_no():
    rows = [{"ask_id": f"curiosity-question-{i}", **r} for i, r in enumerate([{"question": "Q1?", "status": "answered", "answer": "Wet soil.\n\nAnd MINT."},
            {"question": "Q2?", "status": "dismissed", "answer": None},
            {"question": "Q3?", "status": "expired", "answer": None},
            {"question": "Q4?", "status": "withdrawn", "answer": None, "not_asked": "one was open"}])]
    text = _prompt(juniper_answers=rows)
    assert "Wet soil." in text and "And MINT." in text
    q2 = text[text.index("Q2?"):text.index("Q3?")]
    q3 = text[text.index("Q3?"):text.index("Q4?")]
    assert "passed" in q2 and "not a no" in q2 and "did not pass" in q3
    assert "You wanted to ask: Q4?" in text and "She was not asked: one was open." in text
    assert all(f"ask_id: curiosity-question-{i}" in text for i in range(4)) and ASK_VIEW in text
    assert answers_section([]) == [] and "QUESTIONS YOU HAD FOR JUNIPER" not in _prompt()


def test_the_last_30_days_of_cards_are_listed_by_id_without_words():
    cards = [{"ask_id": f"curiosity-question-{s}", "status": s, "created_at": NOW, "question": "Q?", "answer": "MINT"} for s in CARD_STATUS]
    text = _prompt(juniper_cards=cards)
    for status, words in CARD_STATUS.items():
        assert f"curiosity-question-{status}  2026-12-26  {words}" in text
    assert ASK_VIEW in text and "MINT" not in text and "Q?" not in text
    assert cards_section([]) == [] and "FROM THE LAST 30 DAYS (ids only" not in _prompt()
