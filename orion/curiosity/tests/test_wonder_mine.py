from datetime import datetime, timedelta, timezone

from orion.curiosity.wonder_mine import mine_from_rows

T0 = datetime(2027, 1, 1, 18, tzinfo=timezone.utc)
NOW = T0 + timedelta(days=40)


def stand(version, move, day, *, sid="s1", holds="I keep a promise after it stops being easy.", so="I finish the town.",
          thread="being-alive"):
    return {"stand_id": sid, "version": version, "thread_id": thread, "question": "What is a promise?", "move": move,
            "holds": holds, "because": "", "so": so, "created_at": T0 + timedelta(days=day)}


def met(n, day, says="fits", second="fits", *, sid="s1", sitting="c1"):
    return {"stand_id": sid, "version": 1, "sitting_id": sitting, "choice_id": f"{sid}-{n}", "orion_says": says,
            "second_reading": second, "occurred_at": T0 + timedelta(days=day)}


LIVED = [met(1, 2), met(2, 9), met(3, 20, sitting="c2")]
KEPT = [stand(1, "first", 0), stand(2, "keep", 12), stand(3, "keep", 25)]


def test_a_position_lived_for_weeks_is_mine_in_orions_words():
    (m,) = mine_from_rows(KEPT, LIVED, now=NOW)
    assert (m.holds, m.so, m.question) == ("I keep a promise after it stops being easy.", "I finish the town.", "What is a promise?")
    assert m.version == 3 and m.since == T0


def test_what_is_not_mine_never_leaves_the_sittings():
    changed = KEPT + [stand(4, "change", 30, holds="Something new.")]
    no_so = [{**s, "so": None} for s in KEPT]
    disputed = [met(n, d, second="against") for n, d in ((1, 2), (2, 9), (3, 20))]
    for why, stands, meetings in (
        ("still being tried", KEPT[:1], LIVED), ("changed, so the count starts again", changed, LIVED),
        ("let go", KEPT + [stand(4, "let_go", 30)], LIVED), ("nothing they would do", no_so, LIVED),
        ("every fit disputed", KEPT, disputed), ("never met", KEPT, []),
        ("the choices are gone", KEPT, [{**m, "occurred_at": None} for m in LIVED]),
    ):
        assert mine_from_rows(stands, meetings, now=NOW) == [], why


def test_newest_first_and_each_position_by_its_own_choices():
    other = [stand(v["version"], v["move"], (v["created_at"] - T0).days + 1, sid="s2", holds="Another.") for v in KEPT]
    both = mine_from_rows(KEPT + other, LIVED + [met(n, d, sid="s2") for n, d in ((1, 3), (2, 10), (3, 21))], now=NOW)
    assert [m.stand_id for m in both] == ["s2", "s1"]
    assert [m.stand_id for m in mine_from_rows(KEPT + other, LIVED, now=NOW)] == ["s1"]


def test_a_position_kept_in_other_words_is_dated_from_those_words():
    reworded = KEPT[:2] + [stand(3, "keep", 25, holds="A promise ends when it stops serving anyone.")]
    (m,) = mine_from_rows(reworded, LIVED, now=NOW)
    assert m.holds.startswith("A promise ends") and m.since == T0 + timedelta(days=25)
    (m,) = mine_from_rows(KEPT[:2] + [stand(3, "keep", 25, so="I do another thing.")], LIVED, now=NOW)
    assert m.since == T0 + timedelta(days=25)


def test_a_position_without_an_act_can_not_be_shown_as_orions():
    import pytest

    from orion.curiosity.wonder_mine import Mine

    with pytest.raises(ValueError, match="has words and an act"):
        Mine(stand_id="s", version=1, thread_id="t", question="q", holds="I stay.", because="", so="", since=datetime(2027, 1, 1, tzinfo=timezone.utc))
