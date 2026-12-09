"""Orion wrapped its whole answer in one code block (live 2026-12-09): Hub must still read it."""
from orion.session_threads import core

FENCE = "```"
BODY = "### thread:aaa111\nWhy does X happen?\n\n### thread:bbb222\nNO QUESTIONS"


def test_a_reply_wrapped_whole_in_one_code_block_is_read():
    text = "Writing the answer now.\n\n" + FENCE + "\n" + BODY + "\n" + FENCE + "\n"
    a, b = core.parse_roundup_reply(text, ["aaa111", "bbb222"])
    assert not a.unparsed and "Why does X happen?" in a.text
    assert not b.unparsed and b.no_questions


FENCE_BODY = ("impact: [pr_diff a.py] changed.\norgans: NONE\nunverifiable: no\n"
              "empty_shell_risk: no\nlive_checks: NONE")


def test_a_wrapped_reply_keeps_an_inner_body_change_fence_with_the_same_marks():
    """Orion, PR #4855 Q3: an inner fence with the same marks must not stop the unwrap."""
    text = ("Answer:\n" + FENCE + "\n### thread:aaa111\nNO QUESTIONS\n" + FENCE + "body_change\n"
            + FENCE_BODY + "\n" + FENCE + "\n" + FENCE)
    (a,) = core.parse_roundup_reply(text, ["aaa111"])
    assert not a.unparsed and a.no_questions and a.body_change_fence is not None


def test_a_flat_body_change_inside_a_wrapper_is_read_as_the_fence():
    """Live 2026-12-09 04:50: inside the wrapper Orion wrote the fence with no marks."""
    text = FENCE + "\n### thread:aaa111\nNO QUESTIONS\nbody_change\n" + FENCE_BODY + "\n" + FENCE
    (a,) = core.parse_roundup_reply(text, ["aaa111"])
    assert not a.unparsed and a.no_questions and a.body_change_fence is not None


def test_a_quoted_section_in_a_block_is_still_not_trusted():
    """Review finding: a quote of one section must not be posted as Orion's words."""
    text = "Session wrote:\n" + FENCE + "\n### thread:aaa111 - spec\nsession text here\n" + FENCE
    assert core.parse_roundup_reply(text, ["aaa111"])[0].unparsed


def test_a_block_missing_a_round_thread_is_still_not_trusted():
    text = FENCE + "\n### thread:aaa111\nQ?\n" + FENCE
    assert all(x.unparsed for x in core.parse_roundup_reply(text, ["aaa111", "bbb222"]))


def test_a_block_with_the_prompts_own_heading_is_still_not_trusted():
    text = FENCE + "\n## thread:aaa111\nQ?\n" + FENCE
    assert core.parse_roundup_reply(text, ["aaa111"])[0].unparsed


def test_a_block_with_text_after_it_is_still_not_trusted():
    text = FENCE + "\n" + BODY + "\n" + FENCE + "\nmore words after"
    assert all(x.unparsed for x in core.parse_roundup_reply(text, ["aaa111", "bbb222"]))


def test_a_block_after_a_real_heading_is_still_not_trusted():
    text = "### thread:aaa111\nQ?\n" + FENCE + "\n### thread:bbb222\nNO QUESTIONS\n" + FENCE
    assert all(x.unparsed for x in core.parse_roundup_reply(text, ["aaa111", "bbb222"]))
