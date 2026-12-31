"""The runs no test may touch (acceptance check 3), and the draw in blocks of eight."""
from __future__ import annotations

import random
import subprocess
import sys
from collections import Counter
from dataclasses import fields, replace
from itertools import combinations
from pathlib import Path

import pytest

from orion.self_tests import draw as d
from orion.self_tests import never_touch as nt

INVESTIGATE = nt.RunFacts(kind="investigate", question_id="", family="", from_juniper=False, urgent=False, forced=False,
                          carried_over=False, naming=False, feed_set=False)
SELF = replace(INVESTIGATE, kind="self_inquiry", question_id="lived.orion.stale_cites", family="lived")


@pytest.mark.parametrize("plain", [INVESTIGATE, SELF])
def test_a_plain_run_may_draw_and_juniper_s_urgent_forced_carried_and_naming_runs_may_not(plain):
    assert nt.reason(plain) == ""
    flags = [f.name for f in fields(nt.RunFacts) if f.name not in ("kind", "question_id", "family")]
    assert flags == ["from_juniper", "urgent", "forced", "carried_over", "naming", "feed_set"]
    for name in flags:
        assert nt.reason(replace(plain, **{name: True})) == name


def test_who_am_i_body_anatomy_voice_and_showing_are_never_touched():
    for question in ("self.now", "anatomy.as_one", "anatomy.made_of", "lived.voice", "showing.chat", "showing.prime", "showing.new_one"):
        assert nt.reason(replace(SELF, question_id=question)), question
    assert nt.reason(replace(SELF, question_id="how_is_my_body", family="anatomy"))
    assert nt.reason(replace(SELF, question_id="")) == "its question is not known"


def test_every_question_the_self_sense_grader_reads_is_never_touched():
    from orion.evals.self_sense import LIVED_QUESTION_KEY_TO_ID, pinned_lived_concept_ids
    from orion.schemas.self_sense import SELF_SENSE_QUESTIONS

    assert list(nt.SELF_SENSE_READ_FROM) == [key for key, _ in SELF_SENSE_QUESTIONS]
    for key, question in LIVED_QUESTION_KEY_TO_ID.items():
        assert question in nt.SELF_SENSE_READ_FROM[key]
    # The grader's turns are shown all of these answers, so each could move any score.
    shown = {concept.removeprefix("self:lived:") for concept in pinned_lived_concept_ids()}
    assert len(shown) >= 7 and all(q.startswith("lived.") for q in shown)
    for question in {*shown, *(q for read in nt.SELF_SENSE_READ_FROM.values() for q in read)}:
        assert nt.reason(replace(SELF, question_id=question)), question


def test_every_question_pinned_for_orion_is_on_the_list():
    from orion.curiosity.self_question_pool import RETIRED_QUESTION_IDS, load_seed_questions

    pinned = {q.question_id for q in load_seed_questions() if q.pinned}
    assert pinned | RETIRED_QUESTION_IDS == set(nt.QUESTIONS)


def test_another_kind_of_run_is_never_touched():
    for kind in ("chat", "dream", "prime", ""):
        assert nt.reason(replace(INVESTIGATE, kind=kind)) == "another kind of run"


def test_a_fact_nobody_looked_up_is_an_error_and_not_a_no():
    with pytest.raises(TypeError, match="forced"):
        nt.reason(replace(INVESTIGATE, forced=None))
    with pytest.raises(TypeError, match="question_id"):
        nt.reason(replace(INVESTIGATE, question_id=None))
    with pytest.raises(TypeError):
        nt.RunFacts(kind="investigate")


def block(losses, rng):
    out: list[bool] = []
    while len(out) < d.BLOCK:
        out.append(d.next_loss(out, losses, rng))
    return out


@pytest.mark.parametrize("losses", [1, 2])
def test_each_block_loses_its_number_and_every_set_of_places_comes_as_often(losses):
    rng, n = random.Random(4), 14_000
    seen = Counter(tuple(i for i, lost in enumerate(block(losses, rng)) if lost) for _ in range(n))
    every = list(combinations(range(d.BLOCK), losses))
    assert set(seen) == set(every)
    chi = sum((c - n / len(every)) ** 2 / (n / len(every)) for c in seen.values())
    assert chi < {1: 24.3, 2: 55.5}[losses]     # 7 and 27 degrees of freedom: 0.1% of fair draws are higher


def test_the_draw_refuses_a_block_that_is_not_its_own():
    with pytest.raises(ValueError, match="full"):
        d.next_loss([True, True, *[False] * 6])
    with pytest.raises(ValueError, match="this rate"):
        d.next_loss([True, True], 1)
    with pytest.raises(ValueError, match="this rate"):
        d.next_loss([False] * 7, 2)
    for losses in (0, 8):
        with pytest.raises(ValueError, match="not a test"):
            d.next_loss([], losses)


def test_hub_s_loop_loads_the_draw_without_numpy():
    """Some of CI's jobs load Hub's curiosity loop on a machine without numpy. Only the answer needs it."""
    code = "import sys; sys.modules['numpy'] = None; import orion.self_tests.store, orion.self_tests.card, orion.self_tests.size_act"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parents[3])
