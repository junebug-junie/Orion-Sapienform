"""Three misses on one thing with no known cause become one thread for Prime (orion/expecting/unexplained.py). All made up."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.expecting import unexplained as un
from orion.prime.agenda import admit, new_agenda, ripe_threads

T = datetime(2026, 12, 25, tzinfo=timezone.utc)
H = timedelta(hours=1)
CAUSE = {"claim_kind": "experimental_effect", "action": "lamp:on", "series_id": "world:juniper_messages", "ci_lo": 0.2, "ci_hi": 0.9}


def miss(n, family="juniper_message", **kw):
    return {**{"expectation_id": f"exp_{n}", "family": family, "item_text": "Juniper writes to me within 3 hours", "word": "more", "usual_n": 28,
               "opened_at": T + n * 4 * H, "deadline": T + (n * 4 + 3) * H, "settled_at": T + (n * 4 + 4) * H, "act_id": None, "orion_can_cause": False,
               "claim_ids": ["c1"], "result": "did_not_happen", "weight": -0.4}, **kw}


def offered(rows, *, effects=(), edges=(), since=T):
    return un.findings(rows, effects=effects, edges=edges, since=since)


def edge(a, b, *, strength=0.5, bh_q=0.01, link="none"):
    return {"source_id": a, "target_id": b, "strength": strength, "bh_q": bh_q, "link": link}


def test_two_misses_are_not_offered_and_the_third_offers_all_three_at_once():
    assert offered([miss(0), miss(1)]) == []
    got = offered([miss(2), miss(0), miss(1)])
    assert [f.finding_id for f in got] == ["miss-exp_0", "miss-exp_1", "miss-exp_2"] and {f.found_at for f in got} == {miss(2)["settled_at"]}
    assert got[0].label == ('3 guesses about when Juniper writes went wrong. This one: "Juniper writes to me within 3 hours": more likely than '
                            "usual, and it did not happen. Cause not known.")


def test_they_are_one_ripe_thread_that_wakes_prime_once():
    now = miss(2)["settled_at"] + H
    three = offered([miss(n) for n in range(3)])
    agenda = admit(new_agenda(now), three, held=[], now=now)
    [thread] = ripe_threads(agenda)
    assert len(agenda.threads) == 1 and thread.support_count == 3 and thread.ripe_reason == "thread:support"
    assert "guess_family:juniper_message" in thread.core_refs
    assert admit(agenda, three, held=[], now=now + H).seq == agenda.seq  # read again a minute later: nothing new
    five = offered([miss(n) for n in range(5)])
    assert [f.finding_id for f in five] == [f.finding_id for f in three]  # the fourth and fifth wait for a sixth


def test_other_things_and_what_does_not_count_do_not_add_up():
    assert offered([miss(0), miss(1), miss(2, "street_event")]) == []
    assert offered([miss(0), miss(1), miss(2, usual_n=13)]) == []       # a thin usual rate
    assert offered([miss(0), miss(1), miss(2, weight=0.4)]) == []       # not a miss
    assert offered([miss(0), miss(1), miss(2, weight=None)]) == []      # unknown
    assert offered([miss(0), miss(1), miss(2, claim_ids=[])]) == []     # no claim stood behind it
    assert offered([miss(0), miss(1), miss(2, opened_at=T + 5 * H)]) == []  # shares its window with the one before


def test_a_measured_cause_ends_the_thread_and_a_lead_only_says_moves_together():
    three = [miss(n) for n in range(3)]
    assert offered(three, effects=[CAUSE]) == []
    assert len(offered(three, effects=[{**CAUSE, "claim_kind": "observational_effect"}])) == 3
    assert len(offered(three, effects=[{**CAUSE, "ci_lo": -0.1}])) == 3
    assert len(offered(three, effects=[{**CAUSE, "series_id": "world:juniper_messages_late"}])) == 3  # exact ids only
    [first, *_] = offered(three, edges=[edge("bus:made:up(+2 copies)", "world:juniper_messages"), edge("bus:other", "bus:thing")])
    assert first.label.endswith("Cause not known; moves together with bus:made:up.")


def test_leads_that_are_one_thing_seen_twice_or_were_never_scored_are_left_out():
    me = "world:juniper_messages"
    edges = [edge("a", me, link="same_trail"), edge("b", me, bh_q=None), edge("c", me, bh_q=0.5), edge(me, "d", strength=-0.9), edge("e", me)]
    assert un.leads("juniper_message", edges) == ["d", "e"] and un.leads("promise", edges) == []
    assert un.why_words("juniper_message", [], None) == "cause not known; what moves together with it could not be read"
    assert un.why_words("juniper_message", [CAUSE], None) == "an experiment showed that lamp:on moves this"


def test_a_long_thing_still_fits_and_an_old_offer_is_not_sent_again():
    rows = [miss(n, "topic:thing:" + "k" * 270, item_text="k" * 400, act_id="a1") for n in range(3)]
    got = offered(rows)
    assert len(got) == 3 and all(len(f.label) <= 300 for f in got) and got[0].evidence_refs == ["expectation_result:exp_0", "act:a1"]
    assert offered(rows, since=T + 48 * H) == []


@pytest.mark.parametrize("family,words", [("topic:thing:tea-pot", "the topic tea pot"), ("promise", "keeping a promise"), ("new_kind", "new kind")])
def test_the_family_in_words(family, words):
    assert un.family_words(family) == words


def test_what_moves_with_the_office_is_read_from_the_camera_that_looks_at_it():
    edge = lambda camera: {"source_id": "bus:made:up", "target_id": f"world:vision:{camera}:person_presence", "strength": 0.4, "bh_q": 0.01, "link": "none"}  # noqa: E731
    assert un.leads("office_session", [edge("carbon")]) == ["bus:made:up"] and un.leads("office_session", [edge("cam0")]) == []
