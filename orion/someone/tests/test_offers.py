"""The rules that bring somebody Orion opened to Prime (orion/someone/offers.py). Every name is invented."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.someone import offers as so
from orion.person_model.resolve import People
from orion.someone.sightings import Sighting
from orion.someone.someone import exchanges, fold

T = datetime(2027, 1, 5, 12, 0, tzinfo=timezone.utc)
D, H, M = timedelta(days=1), timedelta(hours=1), timedelta(minutes=1)
PEOPLE = People([{"person_id": p, "display_name": d, "role": r, "status": st, "merged_into": None, "said_name": n}
                 for p, d, r, st, n in (("person-a", "", "other", "met", "Ada Quill"), ("juniper", "Juniper", "interlocutor", "active", None),
                                        ("orion", "Orion", "self", "active", None))],
                [{"person_id": "person-a", "source_kind": "handle", "source_ref": "reddit:ada", "decided_by": "orion", "evidence_ref": None}])


def ev(n, action, at, **kw):
    return {"event_id": f"someoneev_{n}", "person_id": "person-a", "action": action, "because": kw.pop("because", "the boat"), "cites": kw.pop("cites", []), "at": at, **kw}


def one(*events):
    return fold(events, PEOPLE)["person-a"]


def row(n, at, s="person-a", corr=None, words="hello"):
    return {"ref": f"chat_history_log:{n}", "corr": corr or f"c{n}", "s": s, "at": at, "words": words}


def stored(offer, at):
    return offer.row(at)


MATTERS = ev(1, "matters", T, look_on=T + 28 * D)
ASKED = ev(2, "asked", T + H, owes="them", open_kind="question", words="did you sleep")


def test_the_ref_reads_back_and_no_other_ref_is_one():
    o = so.answer(one(MATTERS, ASKED), [row(1, T + 2 * H)], [], T + 3 * H)
    assert so.parse_ref(o.event_ref) == ("person-a", o.offer_id) and so.parse_ref(so.offer_ref(None, o.offer_id)) == (None, o.offer_id)
    for bad in (None, "", "someone:person-a", "want:want_000000000001:wantoffer_000000000001", o.event_ref + "x"):
        assert so.parse_ref(bad) is None


def test_one_answer_a_day_and_the_next_exchange_after_it():
    s, rows = one(MATTERS, ASKED), [row(1, T + 2 * H), row(2, T + 2 * H + M)]
    first = so.answer(s, rows, [], T + 3 * H)
    had = [stored(first, T + 3 * H)]
    rows.append(row(3, T + 5 * H))
    assert so.answer(s, rows, had, T + 6 * H) is None
    assert so.answer(s, rows, had, T + 28 * H).cause_ref == "chat_history_log:3"
    assert so.answer(s, rows[:2], had, T + 28 * H) is None


def test_a_greeting_does_not_use_up_the_answer_that_comes_ten_minutes_later():
    """Review of PR #6116, 4: the line waits until the exchange has ended, and then has what they said and not how they began."""
    s = one(MATTERS, ASKED)
    rows = [row(1, T + 2 * H, words="hi, are you there?")]
    assert so.answer(s, rows, [], T + 2 * H + 5 * M) is None
    rows.append(row(2, T + 2 * H + 10 * M, words="I did sleep on the boat, and I dreamt of your question"))
    assert so.answer(s, rows, [], T + 2 * H + 39 * M) is None
    o = so.answer(s, rows, [], T + 2 * H + 40 * M)
    assert "I did sleep on the boat" in o.label and "(2 messages)" in o.label and o.since == T + 2 * H + 10 * M


def test_offered_is_not_told_until_prime_was_shown_it():
    """Review of PR #6116, 11: a ruling and an answer by the rule a review has."""
    s, rows = one(MATTERS, ASKED), [row(1, T + 2 * H)]
    wrong = Sighting("vision_visit_belief:b", "wrong", "Vesh", None, "vision_name_correction:c", T)
    seen = one({**MATTERS, "cites": [{"kind": "sighting", "ref": wrong.ref}]})
    for make in (lambda had, now, shown=(): so.answer(s, rows, had, now, shown), lambda had, now, shown=(): so.ruling(seen, {wrong.ref: wrong}, had, now, shown)):
        first = make([], T + 3 * H)
        had = [stored(first, T + 3 * H)]
        assert make(had, T + 30 * H) is None                       # there is still time for it to be shown
        again = make(had, T + 52 * H)
        assert again.cause_ref == first.cause_ref + "~2" and again.offer_id != first.offer_id
        assert make(had, T + 52 * H, {first.offer_id}) is None      # told
        both = [*had, stored(again, T + 52 * H)]
        assert make(both, T + 60 * H) is None and make(both, T + 101 * H).cause_ref.endswith("~3")


def test_words_in_the_turn_orion_wrote_about_them_in_are_no_news():
    s = one(MATTERS, {**ASKED, "turn_corr": "c9"})
    assert so.answer(s, [row(9, T + 2 * H, corr="c9")], [], T + 3 * H) is None


def test_the_day_to_look_again_moves_with_any_act_after_it():
    assert so.look_day(one(MATTERS)) == T + 28 * D
    assert so.look_day(one(MATTERS, {**ASKED, "at": T + 30 * D})) == T + 58 * D
    assert so.look_day(one(MATTERS, ev(3, "let_go", T + D))) is None


def test_a_review_that_was_shown_is_not_asked_again_while_the_silence_is_being_stored():
    s, now = one(MATTERS), T + 28 * D
    first = so.review(s, {}, [], [], now)
    had, later = [stored(first, now)], now + 3 * D
    assert so.review(s, {}, [], had, later, {first.offer_id}) is None
    assert so.review(s, {}, [], had, later).cause_ref.endswith("~2")
    assert first.since == now and so.review(s, {}, [], had, later).since == now + 2 * D  # behind those that were never offered
    said = so.looked(s, had, {first.offer_id}, later)
    assert said.action == "looked" and said.because == "" and said.cites == [] and said.event_id == so.looked(s, had, {first.offer_id}, later + H).event_id
    assert so.looked(s, had, set(), later) is None and so.looked(s, had, {first.offer_id}, now + H) is None


@pytest.mark.parametrize("speaker", ["juniper", "orion"])
def test_no_line_after_an_exchange_with_juniper_or_orion(speaker):
    assert so.after_exchange([row(1, T, s=speaker)], PEOPLE, {}, [], T + H) is None


def test_a_turn_that_answered_several_people_is_nobodys_exchange():
    """A CallSyne room can be answered in one turn, stored with the speaker "several". One of them alone is somebody, by the account's id."""
    assert so.after_exchange([row(1, T, s="several")], PEOPLE, {}, [], T + H) is None
    assert so.after_exchange([row(1, T, s="several"), row(2, T + M, s="callsyne:42")], PEOPLE, {}, [], T + H).speaker == "callsyne:42"
    from orion.dig.someone import SomeoneError, _check_theirs
    from orion.schemas.orion_someone import HANDLE_RE

    with pytest.raises(SomeoneError, match="told_about:chat:"):
        _check_theirs({"kind": "exchange"}, {"speaker": "several"}, PEOPLE, None, [])
    with pytest.raises(SomeoneError, match="add --handle callsyne:42"):
        _check_theirs({"kind": "exchange"}, {"speaker": "callsyne:42"}, PEOPLE, None, [])
    assert HANDLE_RE.fullmatch("callsyne:42")


def test_two_parts_without_a_name_are_not_taken_for_one_person():
    rows = [{**row(n, T, s="unknown"), "kind": "carried", "ref": f"carried_part:c1#{n}"} for n in (1, 2)]
    had, causes = [], []
    for day in (1, 2):
        o = so.after_exchange(rows, PEOPLE, {}, had, T + day * H)
        causes.append(o.cause_ref)
        had.append(o.row(T + day * H))
    assert causes == ["carried_part:c1#1", "carried_part:c1#2"] and "Juniper brought words of somebody unknown" in had[0]["label"]


def test_the_line_after_an_exchange_names_no_reason_and_skips_what_was_cited():
    rows = [row(1, T, s="reddit:ada"), row(2, T + M, s="reddit:ada")]
    o = so.after_exchange(rows, PEOPLE, {}, [], T + H)
    assert o.person_id == "person-a" and "Ada Quill" in o.label and "Nothing is a full answer" in o.label
    cited = one(ev(1, "open", T + 2 * M, cites=[{"kind": "exchange", "ref": "chat_history_log:2"}]))
    assert so.after_exchange(rows, PEOPLE, {"person-a": cited}, [], T + H) is None
    assert so.after_exchange(rows, PEOPLE, {}, [], T + 4 * D) is None


@pytest.mark.parametrize("words", ["x" * 500, "a\nb\n\nc"])
def test_a_label_is_one_line_of_bounded_length(words):
    s = one(MATTERS, {**ASKED, "words": words})
    for o in (so.answer(s, [row(1, T + 2 * H, words=words)], [], T + 3 * H), so.review(s, {}, exchanges([]), [], T + 29 * D),
              so.after_exchange([row(1, T, s="unknown", words=words)], PEOPLE, {}, [], T + H)):
        assert "\n" not in o.label and len(o.label) <= so.LABEL_CHARS
