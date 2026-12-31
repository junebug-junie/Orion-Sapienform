"""Orion wrapped its whole answer in one code block (live 2026-12-09): Hub must still read it."""
from orion.session_threads import core

FENCE = "```"
BODY = "### thread:aaa111\nWhy does X happen?\n\n### thread:bbb222\nNO QUESTIONS"


def test_a_reply_wrapped_whole_in_one_code_block_is_read():
    text = "Writing the answer now.\n\n" + FENCE + "\n" + BODY + "\n" + FENCE + "\n"
    a, b = core.parse_roundup_reply(text, ["aaa111", "bbb222"])
    assert not a.unparsed and "Why does X happen?" in a.text
    assert not b.unparsed and b.no_questions
    assert a.normalized == b.normalized == "unwrapped"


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
    assert a.normalized == "unwrapped+fence_repaired:1"


def test_a_flat_spec_quote_mid_answer_stays_words():
    """Orion, PR #4855 r2 Q2: quoting Hub's format spec in the middle of a section mints no fence."""
    text = (FENCE + "\n### thread:aaa111\nYour prompt says to write:\nbody_change\n" + FENCE_BODY
            + "\nWhy is organs NONE here?\n" + FENCE)
    (a,) = core.parse_roundup_reply(text, ["aaa111"])
    assert not a.unparsed and a.body_change_fence is None and "Why is organs NONE" in a.text
    assert a.normalized == "unwrapped+fence_left_flat:1"   # said, never silent (r3 Q5)


def test_a_flat_fence_followed_by_a_line_is_marked_left_flat():
    """Orion, PR #4855 r3 Q5: a flat fence Hub does not repair drops the claim; the mark says so."""
    text = FENCE + "\n### thread:aaa111\nNO QUESTIONS\nbody_change\n" + FENCE_BODY + "\nthanks\n" + FENCE
    (a,) = core.parse_roundup_reply(text, ["aaa111"])
    assert a.body_change_fence is None and a.normalized == "unwrapped+fence_left_flat:1"


def test_a_flat_shape_is_not_repaired_when_the_section_has_a_real_fence():
    text = (FENCE * 2 + "\n### thread:aaa111\nNO QUESTIONS\n" + FENCE + "body_change\n" + FENCE_BODY + "\n"
            + FENCE + "\nbody_change\n" + FENCE_BODY + "\n" + FENCE * 2)
    (a,) = core.parse_roundup_reply(text, ["aaa111"])
    assert a.normalized == "unwrapped"


def test_a_quoted_section_in_a_block_is_still_not_trusted():
    """Review finding: a quote of one section must not be posted as Orion's words."""
    text = "Session wrote:\n" + FENCE + "\n### thread:aaa111 - spec\nsession text here\n" + FENCE
    (a,) = core.parse_roundup_reply(text, ["aaa111"])
    assert a.unparsed and a.normalized == "refused:first_line_not_answer_heading"


def test_a_block_missing_a_round_thread_is_still_not_trusted():
    text = FENCE + "\n### thread:aaa111\nQ?\n" + FENCE
    answers = core.parse_roundup_reply(text, ["aaa111", "bbb222"])
    assert all(x.unparsed and x.normalized == "refused:headings_not_round_threads_in_order" for x in answers)


def test_a_block_with_the_prompts_own_heading_is_still_not_trusted():
    text = FENCE + "\n## thread:aaa111\nQ?\n" + FENCE
    assert core.parse_roundup_reply(text, ["aaa111"])[0].unparsed


def test_a_block_with_text_after_it_is_still_not_trusted():
    text = FENCE + "\n" + BODY + "\n" + FENCE + "\nmore words after"
    assert all(x.unparsed for x in core.parse_roundup_reply(text, ["aaa111", "bbb222"]))


def test_a_block_after_a_real_heading_is_still_not_trusted():
    text = "### thread:aaa111\nQ?\n" + FENCE + "\n### thread:bbb222\nNO QUESTIONS\n" + FENCE
    answers = core.parse_roundup_reply(text, ["aaa111", "bbb222"])
    assert all(x.unparsed and x.normalized == "refused:heading_before_block" for x in answers)


def test_a_normal_reply_that_ends_in_a_body_change_fence_is_not_marked_refused():
    """Issue #4922: a section that ends in its own fence was marked refused:heading_before_block."""
    text = ("### thread:aaa111\nWhy does X happen?\n\n" + FENCE + "body_change\n" + FENCE_BODY
            + "\n" + FENCE + "\n")
    (a,) = core.parse_roundup_reply(text, ["aaa111"])
    assert not a.unparsed and a.normalized == ""
    assert "Why does X happen?" in a.text and a.body_change_fence is not None


def test_two_threads_that_each_end_in_a_fence_are_not_marked_refused():
    section = "\n\n" + FENCE + "body_change\n" + FENCE_BODY + "\n" + FENCE + "\n"
    text = "### thread:aaa111\nWhy does X happen?" + section + "### thread:bbb222\nNO QUESTIONS" + section
    a, b = core.parse_roundup_reply(text, ["aaa111", "bbb222"])
    assert not a.unparsed and not b.unparsed
    assert a.normalized == b.normalized == ""
    assert "Why does X happen?" in a.text and b.no_questions


def test_a_normal_reply_that_ends_in_an_ordinary_code_block_is_not_marked_refused():
    text = "### thread:aaa111\nSee this.\n\n" + FENCE + "\nprint(1)\n" + FENCE + "\n"
    (a,) = core.parse_roundup_reply(text, ["aaa111"])
    assert not a.unparsed and a.normalized == ""
    assert "See this." in a.text and "print(1)" in a.text


def test_a_quoted_round_heading_with_words_after_the_block_names_why():
    """The round is not posted, and the mark says so when unwrap itself had nothing to mark."""
    text = ("### thread:aaa111\nAnswer.\n\n" + FENCE + "\n### thread:bbb222\nquoted\n"
            + FENCE + "\nmore words after\n")
    answers = core.parse_roundup_reply(text, ["aaa111", "bbb222"])
    assert all(a.unparsed and a.normalized == "refused:quoted_round_heading" for a in answers)


def test_an_open_fence_before_the_body_change_fence_is_not_marked_refused():
    """A clock cut can leave a fence open. The words stay, and the reply is not a refused unwrap."""
    text = ("### thread:aaa111\nClock cut after an open fence.\n\n" + FENCE + "\nsome code\n\n"
            + FENCE + "body_change\n" + FENCE_BODY + "\n" + FENCE + "\n")
    (a,) = core.parse_roundup_reply(text, ["aaa111"])
    assert not a.unparsed and a.normalized == ""
    assert "Clock cut after an open fence." in a.text


def test_a_plain_reply_is_not_marked():
    (a,) = core.parse_roundup_reply("### thread:aaa111\nQ?", ["aaa111"])
    assert a.normalized == ""
