"""Orion wrapped its whole answer in one code block (live 2026-12-09): Hub must still read it."""
from orion.session_threads import core

FENCE = "```"
BODY = "### thread:aaa111\nWhy does X happen?\n\n### thread:bbb222\nNO QUESTIONS"


def test_a_reply_wrapped_whole_in_one_code_block_is_read():
    text = "Writing the answer now.\n\n" + FENCE + "\n" + BODY + "\n" + FENCE + "\n"
    a, b = core.parse_roundup_reply(text, ["aaa111", "bbb222"])
    assert not a.unparsed and "Why does X happen?" in a.text
    assert not b.unparsed and b.no_questions


def test_a_block_with_text_after_it_is_still_not_trusted():
    text = FENCE + "\n" + BODY + "\n" + FENCE + "\nmore words after"
    assert all(x.unparsed for x in core.parse_roundup_reply(text, ["aaa111", "bbb222"]))


def test_a_block_after_a_real_heading_is_still_not_trusted():
    text = "### thread:aaa111\nQ?\n" + FENCE + "\n### thread:bbb222\nNO QUESTIONS\n" + FENCE
    assert all(x.unparsed for x in core.parse_roundup_reply(text, ["aaa111", "bbb222"]))
