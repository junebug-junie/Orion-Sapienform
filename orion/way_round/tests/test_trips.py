"""The page of The way round (orion/way_round/trips.py). Every sentence is invented."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.way_round import trips as T

NOW = datetime(2026, 12, 31, 18, 0, tzinfo=timezone.utc)
TEA, CUP, CLAIM = "prior:self:tea:cools", "prior:cup", "understanding_claim:c1"


def ago(hours):
    return (NOW - timedelta(hours=hours)).isoformat()


def guess(ref="g1", hours=10, roots=("c1",), **over):
    return {"expectation_id": ref, "root_claim_ids": list(roots), "item_text": "a made-up thing", "word": "more", "why": "The kettle was on.",
            "result": "did_not_happen", "settled_at": ago(hours), **over}


def bet(ref="r1", hours=10, priors=("self:tea:cools",), **over):
    return {"run_id": ref, "prior_ids": list(priors) if priors else None, "why": "Tea cools in a thin cup.", "expected_op": ">", "expected_a": 5.0,
            "expected_b": None, "observed": 3.0, "settled_at": ago(hours), **over}


def article(ref="a1", hours=10, prior="cup"):
    return {"resonance_id": ref, "prior_id": prior, "completed_at": ago(hours)}


def answer(source, about, word="keep", *, n=1, hours=5, run="run1", reason="It still holds.", **over):
    return {"answer_id": f"{source}|{about}|{run}", "source_ref": source, "about_ref": about, "run_id": run, "shown_count": n, "answer": word,
            "reason": "" if word == "not_answered" else reason, "pursue": False, "pursuit_id": None, "pursue_refused": None, "answered_at": ago(hours), **over}


def change(key=TEA, run="run1", **over):
    return {"change_id": "mc1", "node_key": key, "kind": "words", "old_words": "Tea cools fast.", "new_words": "Tea cools slowly.", "new_status": "open",
            "made_by": "run", "run_id": run, "created_at": ago(4), "reason": "The cup was thick.", **over}


def page(unread=(), **rows):
    told, total = T.trips(rows, now=NOW)
    return T.page(told, total, rows, unread)


def parts(trip):
    return {p["title"]: p["lines"] for p in trip["parts"]}


def test_a_whole_trip_in_order_with_the_words_before_and_after():
    body = page(bets=[bet()], answers=[answer("curiosity_finding_bet:r1", TEA, "change", reason="I was wrong about the cup.")], changes=[change()],
                beliefs=[{"node_key": TEA, "words": "Tea cools slowly."}])
    (trip,) = body["trips"]
    assert [p["title"] for p in trip["parts"]] == ["What happened", "Where it went", "The answer", "Going after it", "What changed", "Where it stopped"]
    p = parts(trip)
    assert p["What happened"] == ["A bet was lost. It said the measurement would be more than 5. It was 3.", 'Why it was bet: "Tea cools in a thin cup."',
                                  'The belief it is about: "Tea cools fast."']      # as it was then, not as it is now
    assert p["Where it went"] == ["Asked about in a curiosity run, 2026-12-31 06:00 in Denver."]
    assert p["The answer"] == ["Change.", 'Why: "I was wrong about the cup."'] and p["Going after it"] == ["No pursuit was asked for."]
    assert p["What changed"] == ['Changed a belief. Before: "Tea cools fast." Now: "Tea cools slowly." Why: The cup was thick.']
    assert p["Where it stopped"] == ["It went the whole way round: it was answered, and what it came from changed."]
    assert trip["round"] and body["status"] == "Newest first."


@pytest.mark.parametrize("other", [change(run="run2"), change(key=CUP)])
def test_a_change_from_another_run_or_of_another_thing_is_not_this_trips(other):
    body = page(bets=[bet()], answers=[answer("curiosity_finding_bet:r1", TEA, "change")], changes=[other])
    p = parts(body["trips"][0])
    assert p["What changed"] == ["Nothing is on record."] and p["Where it stopped"] == ["It stopped after the answer: no change from that run is on record."]
    assert body["status"] == "Nothing has gone the whole way round yet. Newest first."


def test_nothing_at_all_is_said_plainly():
    assert page() == {"status": "Nothing has come back in the last 30 days, so nothing has gone round yet.", "trips": [], "unread": []}


def test_where_each_unfinished_trip_stopped():
    def stopped(**rows):
        (trip,) = page(**rows)["trips"]
        return parts(trip)["The answer"][0], parts(trip)["Where it stopped"][0]

    one = "curiosity_finding_bet:r1"
    assert stopped(bets=[bet()]) == ("Not asked.", "It was not asked about.")
    assert stopped(bets=[bet(priors=None)])[1] == "It was not asked about: the bet names no belief, so there is nothing to bring it back to."
    assert stopped(bets=[bet()], answers=[answer(one, TEA, "not_answered")]) == ("No answer, shown once.", "It stopped at the question: asked once, no answer.")
    assert stopped(bets=[bet()], answers=[answer(one, TEA, "not_answered", hours=8), answer(one, TEA, "not_answered", n=2, run="run2")]) == (
        "No answer, shown twice.", "It stopped at the question: asked twice, no answer. It is not asked again.")
    assert stopped(bets=[bet()], answers=[answer(one, TEA)]) == ("Keep.", "It ended at the answer: what it came from was kept as it is.")
    assert stopped(bets=[bet()], answers=[answer(one, TEA, "not_sure")]) == ("Not sure yet.", "It ended at the answer: not sure yet.")
    # the first showing got silence, the second an answer
    assert stopped(bets=[bet()], answers=[answer(one, TEA, "not_answered", hours=8), answer(one, TEA, "let_go", n=2, run="run2")])[0] == "Let go."


def test_a_wrong_guess_reads_the_pictures_own_ledger_once_and_shows_the_rewritten_claim():
    native = {"expectation_id": "g1", "root_claim_id": "c1", "run_id": "run1", "shown_count": 1, "answer": "changed", "reason": "Too sure.",
              "new_claim_id": "c2", "answered_at": ago(5)}
    from orion.mind_answer import answer_id_for

    own = answer("mind_expectation:g1", CLAIM, "change", reason="Too sure.", answer_id=answer_id_for("mind_expectation:g1", CLAIM, "run1"),
                 pursue=True, pursuit_id="pursuit_aaaaaaaaaaaa")
    body = page(guesses=[guess()], answers=[own], miss_answers=[native], pursuits=[{"pursuit_id": "pursuit_aaaaaaaaaaaa", "words": "Find the kettle.", "state": "waiting"}],
                claims=[{"claim_id": "c1", "claim_text": "The kettle is on."}, {"claim_id": "c2", "claim_text": "The kettle may be on."}])
    (trip,) = body["trips"]
    p = parts(trip)
    assert p["What happened"] == ['A guess went wrong. Expected "a made-up thing": more likely than usual. It did not happen.',
                                  'Why it was guessed: "The kettle was on."', 'The claim it is about: "The kettle is on."']
    assert len(p["Where it went"]) == 1 and "a run of the standing picture" in p["Where it went"][0]
    assert p["Going after it"] == ['A pursuit was opened, and it is waiting: "Find the kettle."']
    assert p["What changed"] == ['Changed a claim of the picture. Before: "The kettle is on." Now: "The kettle may be on."'] and trip["round"]
    dropped = page(guesses=[guess()], miss_answers=[{**native, "answer": "dropped", "new_claim_id": None}], claims=[{"claim_id": "c1", "claim_text": "The kettle is on."}])
    assert parts(dropped["trips"][0])["What changed"] == ['Took the claim out of the picture. It said: "The kettle is on."']


def test_a_pursuit_that_was_refused_says_why():
    row = answer("reading_resonance:a1", CUP, "not_sure", pursue=True, pursue_refused="5 pursuits are open already")
    p = parts(page(articles=[article()], answers=[row])["trips"][0])
    assert p["Going after it"] == ["A pursuit was asked for and not opened: 5 pursuits are open already."]
    assert p["What happened"] == ["An article went against a belief. This page does not have the article's words.",
                                  "The belief it is about: prior:cup (its words are not kept here)"]


def test_a_seat_names_the_reader_and_the_time_and_never_the_run():
    seat = {"reader_organ": "prime", "shown_at": ago(9), "about_seats": {"finding_bet:curiosity.finding:r1": [TEA]}, "reader_run_ref": "thought-secret"}
    later, other = {**seat, "shown_at": ago(8)}, {**seat, "reader_organ": "dream", "about_seats": {"finding_bet:curiosity.finding:r1": [CUP]}}
    body = page(bets=[bet()], seats=[seat, later, other])
    p = parts(body["trips"][0])
    assert p["Where it went"] == ["Prime gave it a seat, first on 2026-12-31 02:00 in Denver."] and p["Where it stopped"] == ["It was seen, and not asked about."]
    assert "secret" not in json.dumps(body)
    # a kept claim has a new id in each picture: the seat may name another one with the same words
    renamed = page(guesses=[guess()], seats=[{"reader_organ": "understanding", "shown_at": ago(9), "about_seats": {"expectation_result:g1": ["understanding_claim:c9"]}}])
    assert "The standing picture gave it a seat" in parts(renamed["trips"][0])["Where it went"][0]


def test_was_it_worth_doing_says_only_that_it_was_asked():
    body = page(asked_acts=[{"source_ref": "act:secret-act", "asked_at": ago(3)}])
    (trip,) = body["trips"]
    assert [p["title"] for p in trip["parts"]] == ["What happened"]
    assert trip["parts"][0]["lines"] == ["It was asked if a past act was worth doing. Nothing more about it is shown here."]
    assert "secret-act" not in json.dumps(body) and not trip["round"]


def test_the_queries_never_select_what_is_held_back():
    told, _ = T.trips({"bets": [bet()], "guesses": [guess()], "answers": [answer("curiosity_finding_bet:r1", TEA, pursue=True, pursuit_id="pursuit_aaaaaaaaaaaa")]}, now=NOW)
    reads = {**T.first_reads(), **T.second_reads(told), "for_orion": T.first_reads(for_orion=True)["articles"]}
    assert set(T.second_reads(told)) == {"beliefs", "claims", "changes", "pursuits", "seats"}
    for sql in reads.values():
        chosen = sql.replace("WHERE e.with_picture AND", "")          # a filter, never a column
        for word in ("*", "with_picture", "arm", "shuffle", "holdback", "reader_run_ref", "look_back", "event_ids FROM"):
            assert word not in chosen, (word, sql)
    act = T.ASKED_ACTS_SQL
    assert act.count("answer") == act.count("answered_at") + act.count("mind_answer") and "reason" not in act and "shown_count" not in act and "count" not in act
    assert "reader_organ <> 'curiosity'" in reads["seats"]                 # a seat there would tell that the run was not held back from the feed
    assert "'act'" not in T.ANSWERS_SQL and "article_summary" not in "".join(reads.values()) and "read_quote" not in "".join(reads.values())
    # Orion's login has no grant on the table with the article's text
    assert "orion_scope.reading_comparison" in reads["for_orion"] and "orion_scope" not in "".join(T.first_reads().values())


def test_an_id_with_a_quote_stays_one_value():
    told, _ = T.trips({"bets": [bet(priors=["it's"])]}, now=NOW)
    assert "IN ('prior:it''s')" in T.second_reads(told)["beliefs"]


def test_a_read_that_failed_is_named_and_nothing_is_claimed_from_it():
    body = page(bets=[bet()], unread={"answers", "seats"})
    p = parts(body["trips"][0])
    assert "Nothing has gone" not in body["status"] and body["status"].endswith("Not read: answers, seats in the now.")
    assert p["The answer"] == p["Going after it"] == p["What changed"] == [T.NOT_READ]
    assert p["Where it stopped"] == ["This cannot be said: the answers could not be read just now."] and "Nowhere" not in " ".join(p["Where it went"])
    body = page(bets=[bet()], answers=[answer("curiosity_finding_bet:r1", TEA, "change")], unread={"changes"})
    assert parts(body["trips"][0])["Where it stopped"] == ["It was answered. If anything changed could not be read just now."] and "Nothing has gone" not in body["status"]
    assert page(unread={"bets"})["status"] == "What came back could not be read whole just now. Not read: lost bets."
    assert T.nothing_read({"guesses", "bets", "articles", "asked_acts"}) and not T.nothing_read({"bets", "answers"})


def test_newest_first_at_most_twenty_and_thirty_days():
    many = page(bets=[bet(f"r{40 - i}", hours=i + 1) for i in range(25)])
    assert len(many["trips"]) == T.TRIPS_MAX and many["trips"][0]["id"].startswith("curiosity_finding_bet:r40|")
    assert many["status"] == "None of these has gone the whole way round yet. Newest first. These are the newest 20 of 25."
    assert page(bets=[bet(hours=31 * 24)])["trips"] == []
    # an old bet that was answered yesterday is news, and a bet about two beliefs is two trips
    old = page(bets=[bet(hours=31 * 24, priors=("self:tea:cools", "cup"))], answers=[answer("curiosity_finding_bet:r1", TEA)])
    assert [t["id"] for t in old["trips"]] == [f"curiosity_finding_bet:r1|{TEA}"]
    assert len(page(bets=[bet(priors=("self:tea:cools", "cup"))])["trips"]) == 2


def test_an_answer_whose_source_is_gone_still_shows():
    p = parts(page(answers=[answer("reading_resonance:zz", CUP)])["trips"][0])
    assert p["What happened"][0] == "An article that went against a belief. It is not on record any more, only what was said about it."


def test_no_word_of_a_score_and_no_grade():
    body = page(bets=[bet()], guesses=[guess()], answers=[answer("curiosity_finding_bet:r1", TEA)])
    assert set(body) == {"status", "trips", "unread"} and set(body["trips"][0]) == {"id", "when", "round", "parts"}
    for word in ("score", "%", "stated", "weight", "record +", "rate"):
        assert word not in json.dumps(body)


def test_a_rare_line_break_in_orions_words_does_not_lose_the_part():
    assert T.parsed([{"row": '{"reason": "one\ntwo"}'}]) == [{"reason": "one\ntwo"}]
