"""Which linked rows may take a seat (The way round, 6b), and how build_now seats them."""
import random
from datetime import datetime, timedelta, timezone

import pytest

from orion.integration.organs import load_organs
from orion.schemas.temporal_self import TemporalNowItemV1
from orion.temporal_self.now import NOW_MAX_LINKED, build_now
from orion.way_round import seats as S

T = datetime(2026, 12, 31, 12, tzinfo=timezone.utc)
DAY = timedelta(days=1)
A = "prior:self:rain:helps"


def row(kind, ref, *, ago=DAY, refs=(), **more):
    return {"event_id": f"{kind}:{ref}", "source_kind": kind, "source_ref": ref, "occurred_at": T - ago, "ingested_at": T - ago, "label": f"{kind} {ref}",
            "verdict": None, "payload": {}, "related_refs": list(refs), "correlation_id": None, "subject_ref": None, "salience": None,
            "surprise_nats": None, **more}


def about(ref=A, **more):
    out = S.new_abouts([ref])[ref]
    for k, v in more.items():
        setattr(out, k, v)
    return {ref: out}


def sit(abouts, rows, *, shown=(), refused=(), hidden=()):
    return S.linked_rows(abouts, rows, shown=shown, refused=refused, hidden_kinds=hidden, as_of=T)


def shown(ref, ago):
    return {"about_seats": {"x:1": [ref]}, "shown_at": T - ago}


def test_only_the_first_prefix_is_one_and_other_refs_are_no_key():
    assert S.about_ref(" prior:self:a:b ") == "prior:self:a:b" and S.about_id("prior:self:a:b") == "self:a:b"
    assert [S.about_ref(r) for r in ("", None, "prior:", "arc:1", "act:x", "prior:" + "x" * 400)] == [None] * 6
    assert list(S.new_abouts(["want:w", "want:w", "arc:1"])) == ["want:w"]


def test_a_run_is_about_what_it_tested_never_what_it_was_offered():
    offered = row("curiosity_run", "aaaaaa", refs=["self:rain:helps", A])
    assert sit(about(), [offered]) == {}
    tested = {"keys": {A, "curiosity_run:aaaaaa"}, "tested": {"curiosity_run:aaaaaa"}}
    assert sit(about(**tested), [offered]) == {"curiosity_run:aaaaaa": [A]}
    formed = {"keys": {A, "curiosity_run:aaaaaa"}}
    assert sit(about(**formed), [offered]) == {}, "formed is no test, and nothing else is news"


@pytest.mark.parametrize("kind,news", [("reading_turn", True), ("expectation_result", True), ("chat_turn", True), ("reverie_question", False),
                                       ("attention_row", False), ("prime_thought", False)])
def test_news_is_a_test_a_result_or_something_from_outside(kind, news):
    assert bool(sit(about(), [row(kind, "1", refs=[A])])) is news


def test_two_closed_showings_or_an_answer_end_it_and_news_starts_it_again():
    rows = [row("reading_turn", "1", refs=[A], ago=3 * DAY)]
    once, twice = [shown(A, 2 * DAY)], [shown(A, 2 * DAY), shown(A, DAY)]
    assert sit(about(), rows, shown=once) and not sit(about(), rows, shown=twice)
    assert sit(about(), rows, shown=[*once, shown("prior:other", DAY)]), "another thing's showing does not count"
    assert sit(about(), rows, shown=[shown(A, 4 * DAY), shown(A, 5 * DAY)]), "showings before the news do not count"
    assert not sit(about(answered_at=T - DAY / 2), rows), "an answer settles it, however often it was shown"
    assert sit(about(), [*rows, row("reading_turn", "2", refs=[A], ago=DAY / 2)], shown=twice)


def test_a_week_with_no_news_ends_it_and_a_live_pursuit_stops_both_clocks():
    old = [row("reading_turn", "1", refs=[A], ago=8 * DAY)]
    assert not sit(about(), old) and sit(about(live_since=T - 9 * DAY), old, shown=[shown(A, DAY)] * 5)
    late = [row("reverie_question", "1", refs=[A], ago=20 * DAY)]
    assert not sit(about(live_since=T - DAY), late), "it was quiet for weeks when the pursuit began"
    ended = about(news_at=T - DAY)
    assert sit(ended, old), "a pursuit that ended yesterday is news about it"
    assert not sit(about(ended=True), [row("reading_turn", "1", refs=[A])]), "a want that was met"


def test_a_busy_thing_and_a_marked_pair_get_none():
    rows = [row("reading_turn", str(i), refs=[A]) for i in range(S.BUSY_ROWS + 1)]
    assert len(sit(about(), rows[1:])) == S.BUSY_ROWS and sit(about(), rows) == {}
    assert sit(about(), rows, hidden={"reading_turn"}) == {}
    pair = S.pair_touch_id(A, "reading_turn:1")
    assert sit(about(), rows[1:3], refused={pair}) == {"reading_turn:2": [A]}
    assert S.pair_touch_id("want:want_1", "act:1") == __import__("orion.wants.offers", fromlist=["x"]).touch_id_for("want_1", "act:1")


def test_a_kind_the_reader_is_not_shown_gets_no_seat_but_is_still_news():
    hidden = row("expectation_result", "1", refs=[A], ago=DAY)
    seen = row("reverie_question", "2", refs=[A], ago=DAY)
    assert sit(about(), [hidden, seen], hidden={"expectation_result"}) == {"reverie_question:2": [A]}


def test_every_thing_gets_its_best_row_before_any_gets_a_second():
    two = {**about("want:a"), **about("want:b")}
    rows = [row("reading_turn", "a1", refs=["want:a"], ago=DAY / 4), row("reading_turn", "a2", refs=["want:a"], ago=DAY / 3), row("office_session", "b", refs=["want:b"])]
    assert list(sit(two, rows)) == ["reading_turn:a1", "office_session:b", "reading_turn:a2"]


# --- build_now ----------------------------------------------------------------------------------

def now(rows, **more):
    return build_now(rows, "prime", since=T - 3 * DAY, as_of=T, shown_id="s", registry=load_organs(), **more)


def test_without_links_the_now_is_byte_for_byte_the_old_one():
    rows = [row("reading_turn", str(i), ago=timedelta(hours=i + 1)) for i in range(4)] + [row("dream_cycle", "d"), row("chat_turn", "c")]
    plain = now(rows).model_dump_json()
    assert now(rows, linked=None, about_seats={}).model_dump_json() == plain == now(rows, linked={}).model_dump_json()
    assert "about_refs" not in plain
    assert "about_refs" in TemporalNowItemV1.model_fields


def test_linked_rows_sit_after_held_ones_inside_the_organ_cap_and_at_most_three():
    rows = [row("reading_turn", str(i), ago=timedelta(hours=i + 1)) for i in range(5)]
    rows += [row("dream_cycle", "d"), row("chat_turn", "c", refs=["held:1234567890ab"]), row("office_session", "o"), row("gpu_wait", "g")]
    linked = {"reading_turn:4": [A], "reading_turn:3": [A], "reading_turn:2": [A], "office_session:o": [A, "want:w"], "gpu_wait:g": [A]}
    seats, placed = {}, {}
    got = now(rows, linked=linked, about_seats=seats, held=["held:1234567890ab"], placed=placed)
    assert got.items[0].event_id == "chat_turn:c" and {i.event_id for i in got.items[1:4]} == {"reading_turn:4", "reading_turn:3", "office_session:o"}
    assert seats == {e: linked[e] for e in ("reading_turn:4", "reading_turn:3", "office_session:o")} and len(seats) == NOW_MAX_LINKED
    assert set(placed["held"]) == {"chat_turn:c", *seats}
    by_id = {i.event_id: i for i in got.items}
    assert by_id["office_session:o"].about_refs == [A, "want:w"] and by_id["gpu_wait:g"].about_refs == []
    assert sum(i.organ == "reading" for i in got.items) == 2
    for n in range(20):
        mixed = now(rows, linked=linked, held=["held:1234567890ab"], shuffle=random.Random(n).shuffle)
        assert [i.event_id for i in mixed.items][:4] == [i.event_id for i in got.items][:4], "a linked row is not shuffled"


def test_a_row_that_is_held_and_linked_stays_a_held_one():
    rows = [row("reading_turn", "1", refs=["held:1234567890ab"])]
    seats = {}
    got = now(rows, linked={"reading_turn:1": [A]}, about_seats=seats, held=["held:1234567890ab"])
    assert got.items[0].held_refs and not got.items[0].about_refs and seats == {}
