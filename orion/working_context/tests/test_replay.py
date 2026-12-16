"""The replay's scoring, on reads made up so the answer is known."""

from __future__ import annotations

from datetime import date, timedelta

from orion.working_context.replay import Read, day_flip_p, grade, read_score, usable_shape

D0 = date(2027, 1, 1)


def reads(n, *, full_right=0.9, organ="curiosity", days=30, shuffled=False):
    """In each read one of four is cited. The shown order puts it last or first by turns (0.5 on average)."""
    out = []
    for i in range(n):
        shown = {e: -float(k) for k, e in enumerate("abcd")}
        cited = "a" if (i // days) % 2 else "d"
        good = {e: float(e == cited) for e in "abcd"}
        bad = {e: float(e != cited) for e in "abcd"}
        own = good if i % 2 else bad
        out.append(Read(f"r{i}", organ, D0 + timedelta(days=i % days), frozenset(cited), {
            "shown_order": shown, "recency": own, "own_strength": own,
            "full": good if (i % 10) < full_right * 10 else bad}, shuffled=shuffled))
    return out


def test_a_read_scores_the_chance_a_cited_one_ranks_above():
    assert read_score({"a": 3, "b": 2, "c": 1}, frozenset("a")) == 1.0
    assert read_score({"a": 1, "b": 1, "c": 1}, frozenset("a")) == 0.5
    assert read_score({"a": 1}, frozenset("a")) is None


def test_which_reads_can_be_used():
    assert usable_shape("curiosity", "curiosity_run:1", ["a", "b"], frozenset("a"))
    assert not usable_shape("curiosity", "curiosity_run:1", ["a", "b"], frozenset("ab"))  # nothing left uncited
    assert not usable_shape("curiosity", "curiosity_run:1", ["a", "b"], frozenset())
    assert not usable_shape("chat", "thought_decision:9", ["a", "b"], frozenset("a"))     # an arc read
    for organ in ("play", "field_goals", "prime_catchup"):
        assert not usable_shape(organ, "x", ["a", "b"], frozenset("a"))


def test_a_formula_that_predicts_passes_and_one_that_does_not_is_not_shown():
    good, even = grade(reads(320)), grade(reads(320, full_right=0.5))
    assert good["verdict"] == "passed" and set(good["beats"]) == {"shown_order", "own_strength"}
    assert even["verdict"] == "not_shown"


def test_too_few_reads_or_days_is_never_a_verdict():
    assert grade(reads(299))["verdict"] == "too_few" and "beats" not in grade(reads(299))
    assert grade(reads(400, days=20))["verdict"] == "too_few"


def test_reverie_prime_and_shuffled_reads_never_carry_the_result():
    out = grade(reads(320, organ="reverie") + reads(320, organ="prime") + reads(320, shuffled=True))
    assert out["reads"] == 0 and out["verdict"] == "too_few" and out["shuffled_apart"]["reads"] == 320
    assert out["per_organ"]["prime"]["reads"] == 320


def test_the_grade_says_what_it_rests_on_and_the_verdict_does_not_change():
    from dataclasses import replace
    plain = reads(320)
    mixed = [replace(r, reached=3, reached_earned=2 if i < 100 else 0, organ="dream" if i < 80 else r.organ)
             for i, r in enumerate(plain)]
    out = grade(mixed)
    assert out["links"]["shown_reached"] == 960 and out["links"]["reached_only_by_backfill"] == 760
    assert out["links"]["reads_reached_by_earned"]["reads"] == 100
    big = out["without_the_largest_organ"]
    assert (big["organ"], big["its_share"], big["reads"]) == ("curiosity", 0.75, 80)
    assert out["verdict"] == grade(plain)["verdict"] == "passed" and out["beats"] == grade(plain)["beats"]
    assert grade([])["without_the_largest_organ"]["organ"] is None


def test_whole_days_are_flipped_not_reads():
    # 200 reads that all agree but came on two days are two observations: no small p.
    two_days = [(D0 + timedelta(days=i % 2), 1.0) for i in range(200)]
    many_days = [(D0 + timedelta(days=i % 40), 1.0) for i in range(200)]
    assert day_flip_p(two_days, rounds=2000) > 0.4 and day_flip_p(many_days, rounds=2000) < 0.01
