"""One past choice in Prime's frame, and what Prime may say about it (orion/prime/worth_doing.py)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from orion.prime import worth_doing as wd
from orion.prime.reads import prime_reads
from orion.prime.state import PrimeStateV1
from orion.prime.thought import FrameInputs, build_frame, parse_answer, system_prompt

NOW = datetime(2027, 1, 1, tzinfo=timezone.utc)
ACT = wd.PastActV1(source_ref="act:act_1", when="2026-12-01 10:00 UTC", about="Is the lemon tree alive?", came="It closed. You looked, and it was.")


def test_not_shown_is_the_prompt_and_the_frame_of_before():
    assert system_prompt(None) == system_prompt(None, worth_doing=False) and "worth_doing" not in system_prompt(None)
    assert wd.HEADER not in build_frame(PrimeStateV1(), FrameInputs(now=NOW))
    names = lambda **s: prime_reads(SimpleNamespace(PRIME_INTENTION_TAKE_ON_ENABLED=True, **s), PrimeStateV1())  # noqa: E731
    assert names() == names(WAY_ROUND_ANSWERS_ENABLED=False)
    assert set(names(WAY_ROUND_ANSWERS_ENABLED=True)) - set(names()) == {wd.HEADER}


@pytest.mark.parametrize("more", [{}, {"to_juniper": True, "experiences": True, "processes": True, "decide_in": "3 days", "take_on": True, "run_now": True}])
def test_shown_the_reply_has_the_key_in_its_template_before_the_move(more):
    text = system_prompt(None, worth_doing=True, **more)
    assert text.count(wd.REPLY + '\n "move": null | {"kind": "curiosity_focus"') == 1 == text.count(wd.REPLY)
    assert wd.PROMPT in text
    frame = build_frame(PrimeStateV1(), FrameInputs(now=NOW, worth_doing=wd.frame_lines(ACT)))
    assert f"{wd.HEADER} (one concern you took up before):\n- 2026-12-01 10:00 UTC: Is the lemon tree alive?\n  What came of it: It closed." in frame


@pytest.mark.parametrize("said, want", [
    ({"answer": "keep", "why": "it  mattered"}, ("keep", "it mattered")), ({"answer": "Let go", "why": None}, ("let_go", "")), ("not sure", ("not_sure", "")),
    (None, ("not_answered", "")), ([1], ("not_answered", "")), ({"answer": "yes", "why": "good"}, ("not_answered", "good"))])
def test_the_reply_is_one_of_the_four_words_or_no_answer_and_never_costs_the_thought(said, want):
    reply = {"reading": "quiet", "concerns": {}, "move": None, wd.KEY: said}
    assert wd.read_reply(reply) == want and wd.read_reply(None) == ("not_answered", "")
    assert parse_answer(json.loads(json.dumps(reply)))[0].reading == "quiet"
