"""The rule of the baseline for the value question (orion/prime/evals/run_prime_value_baseline.py), without a model."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.prime import values as pv
from orion.prime.evals import run_prime_value_baseline as m
from orion.prime.readings import PrimeHeldV1, PrimeReadingV1

AT = datetime(2026, 12, 20, tzinfo=timezone.utc)


def reading(n, took=True, words="r"):
    held = [PrimeHeldV1(concern_id=f"c{n}", text=f"concern {n}", why="done" if n % 2 else None)]
    return PrimeReadingV1(thought_id=f"t{n}", act_id=f"a{n}", at=AT + timedelta(hours=n), reading=f"{words}{n}", took_up=held if took else [], let_go=held if took and n % 2 else [])


def rows(pairs, again=None):
    """(real, swapped) ids, None for none."""
    a = lambda i: {"status": "named" if i else "none", "value_id": i}  # noqa: E731
    return [{"real": a(r), "swapped": a(s), "again": a(r if again is None else again)} for r, s in pairs]


IDS = [f"A{n}" for n in range(1, 12)]


def test_only_thoughts_that_chose_are_asked_and_a_swap_keeps_the_choice_and_takes_a_far_reading():
    picked = m.pick([reading(n, took=n % 3 > 0) for n in range(60)], 20)
    assert len(picked) == 20 and all(r.took_up for r in picked) and picked == sorted(picked, key=lambda r: r.at)
    texts = pv.read_value_texts(m.REPO)
    for r, t in zip(picked, m.triples(picked)):
        assert t["real"].reading == t["again"].reading == r.reading != t["swapped"].reading
        assert t["real"].chosen == t["swapped"].chosen == t["again"].chosen
        order = lambda c: [x.value_id for x in pv.drawn_order(texts, c.thought_id)]  # noqa: E731
        assert order(t["real"]) == order(t["swapped"]) != order(t["again"])
    assert "concern 1" in pv.question_prompt(m.triples([reading(1), reading(2)])[0]["swapped"], texts)


@pytest.mark.parametrize("got,want", [
    (rows([(IDS[n % 11], IDS[n % 11]) for n in range(40)]), "dead"),                                       # named as often for swapped pairs
    (rows([(None, None)] * 40), "dead"),                                                                   # never named: no gap either
    (rows([(None, IDS[n % 11]) for n in range(40)]), "dead"),
    (rows([(IDS[n % 11], None) if n < 20 else (None, None) for n in range(40)]), "works"),
    (rows([("A3", None) if n < 20 else (None, None) for n in range(40)]), "dead"),                         # a gap, but one id is a habit
    (rows([(IDS[n % 11], None) if n < 5 else (IDS[n % 11], IDS[n % 11]) if n < 15 else (None, None) for n in range(25)]), "unclear"),
    (rows([(IDS[n % 11], None) for n in range(10)]), "unclear"),                                           # too few
])
def test_the_rule(got, want):
    assert m.verdict(got)["verdict"] == want


def test_answers_that_can_not_be_read_are_counted_and_enough_of_them_is_dead():
    bad = [{**r, "real": {"status": "unreadable", "value_id": None}} for r in rows([(None, None)] * 12)]
    got = m.verdict(bad + rows([(IDS[n % 11], None) for n in range(28)]))
    assert got["verdict"] == "dead" and got["whole"] == 28 and got["status"]["real"]["unreadable"] == 12
    assert m.verdict(bad * 2)["verdict"] == "dead"


def test_the_paired_test_is_exact():
    assert m.exact_paired(0, 0) == 1.0 and m.exact_paired(5, 5) == 1.0 and m.exact_paired(0, 6) == pytest.approx(0.03125)
