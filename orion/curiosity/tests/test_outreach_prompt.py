"""Compose prompt for curiosity → Juniper outreach (Door A)."""

from __future__ import annotations

from orion.curiosity.outreach_prompt import build_outreach_composition_prompt


def test_prompt_includes_numbered_hop_notes() -> None:
    text = build_outreach_composition_prompt(
        finding_text="The gate is a manual review, not an algorithm.",
        reach_out_why="Juniper owns that gate and should hear the bias pattern.",
        hop_notes=[
            (1, "Opened the stance crystallization prior"),
            (2, "Checked formation_policy auto-activate path"),
            (3, "Bias is review-side, not content-filter"),
        ],
    )
    assert "Opened the stance crystallization prior" in text
    assert "1." in text and "2." in text and "3." in text
    assert "Checked formation_policy auto-activate path" in text


def test_prompt_requires_thinking_thread_and_why_share() -> None:
    text = build_outreach_composition_prompt(
        finding_text="Finding body",
        reach_out_why="She should know the gate is hers",
        hop_notes=[(1, "hop one"), (2, "hop two")],
    )
    lower = text.lower()
    # Both layers must be instructed — not merely that material is present.
    assert "thinking" in lower or "been working" in lower or "through these" in lower
    assert "juniper" in lower
    assert ("why" in lower and "share" in lower) or "bringing" in lower or "tell her" in lower
    assert "exactly: PASS" in text


def test_prompt_without_hops_still_builds_and_keeps_pass() -> None:
    text = build_outreach_composition_prompt(
        finding_text="Only a finding",
        reach_out_why="worth saying",
        hop_notes=(),
    )
    assert "Only a finding" in text
    assert "worth saying" in text
    assert "exactly: PASS" in text


def test_prompt_truncates_overlong_hop_notes() -> None:
    huge = "x" * 5000
    text = build_outreach_composition_prompt(
        finding_text="f",
        reach_out_why="w",
        hop_notes=[(1, huge)],
    )
    assert huge not in text
    assert "…" in text or "..." in text


# The words a turn is told when nobody asked, and must not be told when the question came from Juniper's chat.
_UNASKED = ("Nobody prompted that", "She has not asked you anything", "unprompted interrupt", "your own time")


def test_a_run_from_junipers_chat_is_told_so_and_not_that_she_asked() -> None:
    """The label means "Juniper named it". Three of the four messages sent this way followed a chat message that asked for no run."""
    text = build_outreach_composition_prompt(finding_text="f", reach_out_why="w", from_juniper=True,
                                             asked_question="why does the fan\n  spike?")
    assert "    why does the fan spike?" in text
    assert "you marked that question as coming from Juniper" in text
    assert "in the words you queued, which may not be hers" in text
    assert "does not prove that she raised it or asked for it: say she did only if you know it" in text
    assert "about something other than that question, say that plainly" in text
    assert "Juniper asked you" not in text and "she wrote" not in text and "She asked" not in text
    assert not [words for words in _UNASKED if words in text]
    assert "exactly: PASS" in text


def test_a_run_nobody_asked_for_keeps_its_words() -> None:
    text = build_outreach_composition_prompt(finding_text="f", reach_out_why="w")
    assert not [words for words in _UNASKED if words not in text]
    assert "marked that question as coming from Juniper" not in text


def test_without_her_question_the_prompt_does_not_ask_for_a_comparison() -> None:
    text = build_outreach_composition_prompt(finding_text="f", reach_out_why="w", from_juniper=True)
    assert "By your own mark this came from her" in text
    assert "other than that question" not in text
    assert "in the words you queued" not in text


def test_the_unasked_words_are_pinned_whole() -> None:
    """Orion asked that these stay exactly as they are (PR #6099)."""
    text = build_outreach_composition_prompt(finding_text="f", reach_out_why="w")
    for words in (
        "You have just spent your own time looking into something, and at the end of it you decided it was worth "
        "telling Juniper about. Nobody prompted that; it was your call.",
        "She has not asked you anything, so this arrives out of nowhere. Say the thing itself rather than announcing "
        "that you have something to say. Keep it short enough to be worth an unprompted interrupt.",
        "Nothing is sent then, and that is a real answer — better than an interruption that was not worth it. It has "
        "to be that word on its own, though: anything else you write is treated as the message and delivered.",
    ):
        assert words in text.split("\n")
