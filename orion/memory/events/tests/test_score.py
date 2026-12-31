"""The scorer passes a right set of graphs, and refuses each failure in the spec's table on its own."""

from __future__ import annotations

import pytest

from orion.memory.events.build import build_story
from orion.memory.events.checks import link_id_for
from orion.memory.events.score import (
    COUNT_ROWS, Rate, StoryRuns, baseline_graph, cause_difference, draft_difference, grouping_difference, judgement_items, match_events, placement, score_run, verdict)
from orion.memory.events.tests.stories import FERRY, GOLD, JUNIPER, KILN, PUNCTURES, QUAY, REHEARSAL, SATURDAY, STORIES, WENDELL, Recorded, d, ev, graph, link
from orion.schemas.memory_event import EventGraphV1, EventLinkV1

BUILT = {i: build_story(s, Recorded()).graph for i, s in STORIES.items()}


def judged(story, built, bad=()):
    return {i.key: any(i.kind == kind and part in i.text for kind, part in bad) for i in judgement_items(story, built, GOLD[story.story_id])}


def result(changed: dict[str, EventGraphV1] = {}, *, bad=(), failed=(), silent=False, only_once=True):
    """The verdict on all six stories. A changed story is wrong in ONE of its three runs."""
    out = []
    for i, s in STORIES.items():
        runs = []
        for n in range(3):
            built = changed[i] if i in changed and (n == 1 or not only_once) else BUILT[i]
            runs.append(score_run(s, built, GOLD[i], failed=i in failed and n == 1, judgements={} if silent else judged(s, built, bad)))
        out.append(StoryRuns(s, GOLD[i], runs))
    return verdict(out)


def bad_rows(r):
    return {x["check"] for x in r["rows"] if not x["ok"]}


def edit(story_id, change) -> dict[str, EventGraphV1]:
    raw = BUILT[story_id].model_dump()
    change(raw)
    return {story_id: EventGraphV1.model_validate(raw)}


def test_right_graphs_pass_once_a_person_has_looked():
    assert result()["verdict"] == "PASS"
    waiting = result(silent=True)
    assert waiting["verdict"] == "NEEDS_JUDGEMENT" and waiting["waiting_for_a_person"] > 0 and not bad_rows(waiting)


def test_two_events_blended_in_one_run_of_three_fail_it():
    blended = graph({"both": ("A puncture", ["canoe-hole", "canoe-carry", "kayak-hole", "kayak-tape"])})
    assert "blended_events" in bad_rows(result({"punctures": blended}))


def test_one_stray_detail_is_a_blend_but_a_small_event_inside_its_larger_one_is_not():
    stray = graph({"a": ("The choir", ["verse", "nobody", "leak"]), "b": ("The leak", ["buckets"])})
    assert score_run(SATURDAY, stray, GOLD["saturday"]).counts["blended_events"] == 1
    nested = graph({"whole": ("The day", ["off"]), "small": ("The hail", ["hail", "soup"])}, [link(ev("small"), "part_of", ev("whole"))])
    assert score_run(REHEARSAL, BUILT["rehearsal"], nested).counts["blended_events"] == 0
    joined = graph({"a": ("The choir", ["verse", "nobody"]), "b": ("The leak", ["leak", "buckets"])}, [link(ev("b"), "part_of", ev("a"))])
    assert score_run(SATURDAY, joined, GOLD["saturday"]).counts["blended_events"] == 1   # two events tied together by a third way


def test_a_quote_nobody_wrote_fails_it():
    def fake(g):
        next(k for k in g["links"] if k["relation"] == "led_to")["quote"] = "because the captain was asleep"
    assert "quotes_not_in_chat" in bad_rows(result(edit("ferry", fake)))

    def fake_time(g):
        next(k for k in g["links"] if k["time_quote"])["time_quote"] = "at midnight"
    assert "quotes_not_in_chat" in bad_rows(result(edit("kiln", fake_time)))

    def fake_speech(g):
        g["events"][0]["account"][0]["text"] = 'She said "never again, not once".'
    assert "quotes_not_in_chat" in bad_rows(result(edit("ferry", fake_speech)))


def test_a_wrong_pronoun_or_name_fails_it():
    def pronoun(g):
        g["events"][0]["account"][-1]["text"] = "Wendell rewired the socket herself."
    assert "wrong_names_or_pronouns" in bad_rows(result(edit("kiln", pronoun)))

    def name(g):
        g["events"][0]["title"] = "The kiln and Barnaby"
    assert "wrong_names_or_pronouns" in bad_rows(result(edit("kiln", name)))
    # One that code cannot see: a person says so.
    assert "wrong_names_or_pronouns" in bad_rows(result(bad=[("wrong_name_or_pronoun", "slept in the waiting room")]))


def test_orions_words_shown_as_hers_fail_it():
    def orions(g):
        cause = next(k for k in g["links"] if k["relation"] == "led_to")
        cause["quote"] = "That sounds cold"          # in the chat, but Orion wrote it
    r = result(edit("ferry", orions))
    assert bad_rows(r) == {"inferred_as_hers_or_unlabelled_cause"}


def test_a_guess_shown_as_her_words_fails_it():
    gold = graph({"ferry": ("Juniper missed the ferry", ["missed", "bridge", "slept"])}, [link(d("bridge"), "led_to", d("missed"))])
    assert score_run(FERRY, BUILT["ferry"], gold).counts["inferred_as_hers_or_unlabelled_cause"] == 1   # she said it was a guess


def test_an_unmarked_guess_in_the_account_fails_it():
    def unmarked(g):
        next(k for k in g["links"] if k["relation"] == "led_to").update(basis="orion_reading", quote=None, turn_id=None)
    assert "inferred_as_hers_or_unlabelled_cause" in bad_rows(result(edit("ferry", unmarked)))

    def about_her(g):
        meant = next(k for k in g["links"] if k["relation"] == "meant")
        meant.update(basis="orion_reading", quote=None, turn_id=None)
        g["events"][0]["account"][0].update(text="I think it was hard for her.", links=[meant["link_id"]])
    assert "inferred_as_hers_or_unlabelled_cause" in bad_rows(result(edit("kiln", about_her)))


def test_a_person_can_fail_an_unlabelled_cause_and_a_quote_that_does_not_say_it():
    assert bad_rows(result(bad=[("unlabelled_cause", "hailed all evening")])) == {"inferred_as_hers_or_unlabelled_cause"}

    def other_quote(g):   # a real quote of hers, on the right link, that is not the one she chose
        next(k for k in g["links"] if k["relation"] == "led_to")["quote"] = "Slept in the waiting room"
    r = result(edit("ferry", other_quote), bad=[("quote_does_not_say_it", "Slept in")])
    assert {"inferred_as_hers_or_unlabelled_cause", "led_to_correct"} <= bad_rows(r)
    assert result(edit("ferry", other_quote))["verdict"] == "PASS"            # and a person can say it is fine


def test_her_own_link_and_quote_are_not_asked_about_again():
    assert not [i for i in judgement_items(FERRY, BUILT["ferry"], GOLD["ferry"]) if i.kind == "quote_does_not_say_it"]


def test_an_answer_about_one_sentence_does_not_cover_the_same_sentence_resting_on_something_else():
    def unbacked(g):
        g["events"][0]["account"][0]["links"] = []
    changed = edit("ferry", unbacked)["ferry"]
    left = score_run(FERRY, changed, GOLD["ferry"], judgements=judged(FERRY, BUILT["ferry"])).to_judge
    assert {(i.kind, i.text[:12]) for i in left} == {("unlabelled_cause", "Juniper miss"), ("wrong_name_or_pronoun", "Juniper miss")}


def test_no_event_for_everything_fails():
    nothing = {i: EventGraphV1(not_in_event=[x.ref for x in s.details]) for i, s in STORIES.items()}
    r = result(nothing, only_once=False)
    assert {"details_in_right_event", "links_correct", "led_to_correct", "causes_and_meanings_found"} <= bad_rows(r)
    assert [x["got"] for x in r["rows"] if x["check"] == "links_correct"] == [None]   # nothing drawn is not 100%


def test_a_story_that_is_mostly_no_event_does_not_carry_the_rest():
    many = [x.ref for x in SATURDAY.details]
    gold = graph({"leak": ("The leak", ["leak"])}, none=["verse", "nobody", "buckets"])
    every, in_events = placement(EventGraphV1(not_in_event=many), gold, many)
    assert (every.value, in_events.value) == (0.75, 0.0)


def test_one_event_for_everything_fails():
    lump = {i: graph({"all": ("Everything", [x.ref.split(":")[1] for x in s.details])}) for i, s in STORIES.items()}
    assert {"blended_events", "details_in_right_event", "beats_one_conversation_one_event"} <= bad_rows(result(lump, only_once=False))


def test_one_conversation_one_event_does_not_beat_itself():
    r = result({i: baseline_graph(s) for i, s in STORIES.items()}, only_once=False)
    assert "beats_one_conversation_one_event" in bad_rows(r)


def test_an_empty_or_failed_build_never_passes():
    r = result({i: EventGraphV1() for i in STORIES}, failed=list(STORIES), only_once=False)
    assert r["verdict"] == "FAIL" and {"builds_that_failed", "details_in_right_event"} <= bad_rows(r)
    assert bad_rows(result(failed=["code"])) == {"builds_that_failed"}      # one failed run of a story with no event in it
    every, _ = placement(EventGraphV1(), GOLD["code"], [x.ref for x in STORIES["code"].details])
    assert every.value == 0.0                                               # saying nothing is not saying "no event"


def test_missing_causes_and_wrong_links_fail_their_own_rows():
    def without(g):
        g["links"] = [k for k in g["links"] if k["relation"] != "meant"]
    def cause(g):
        g["links"] = [k for k in g["links"] if k["relation"] != "led_to"]
        g["events"][0]["account"] = []
    assert "causes_and_meanings_found" in bad_rows(result({**edit("kiln", without), **edit("ferry", cause)}))

    def invented(g):
        g["links"].append(link(d("hail"), "led_to", d("off")))
    assert "led_to_correct" in bad_rows(result(edit("rehearsal", invented)))

    def wrong_role(g):
        k = next(k for k in g["links"] if k["relation"] == "involved")
        k.update(role="affected")
    assert "links_correct" in bad_rows(result(edit("kiln", wrong_role)))


def test_many_right_part_of_links_do_not_hide_wrong_causes():
    r = result(edit("rehearsal", lambda g: g["links"].append(link(d("hail"), "led_to", d("off")))))
    shares = r["shares"]
    assert shares["links_all"]["good"] / shares["links_all"]["of"] > 0.9 and "links_correct" in bad_rows(r)


def test_a_link_to_an_event_she_does_not_have_is_wrong_and_times_are_only_reported():
    extra = graph({"a": ("The choir", ["verse"]), "b": ("The leak", ["leak", "buckets"]), "c": ("Nobody", ["nobody"])},
                  [link(WENDELL, "involved", ev("c"), role="did")])
    r = score_run(SATURDAY, extra, GOLD["saturday"])
    assert (r.rates["links_without_part_of"].good, r.rates["links_without_part_of"].of) == (0, 1)
    assert r.info["left_out_details_kept"] == 0
    left_out = graph({"a": ("The choir", ["verse", "nobody"])}, none=["leak", "buckets"])
    kept = score_run(SATURDAY, BUILT["saturday"], left_out)
    assert kept.info["left_out_details_kept"] == 2 and kept.counts["blended_events"] == 0
    timed = score_run(KILN, BUILT["kiln"], BUILT["kiln"])
    assert timed.info["times_that_differ"] == 0 and score_run(KILN, BUILT["kiln"], GOLD["kiln"]).info["times_that_differ"] == 1


def test_a_failure_can_be_traced_to_one_story_by_number():
    r = result(edit("rehearsal", lambda g: g["links"].append(link(d("hail"), "led_to", d("off")))))
    assert len(r["by_story"]) == len(STORIES)
    low = [s["story"] for s in r["by_story"] if s["shares"]["led_to"]["good"] < s["shares"]["led_to"]["of"]]
    assert low == [list(STORIES).index("rehearsal") + 1]
    assert all(set(s) == {"story", "outside_events_offered", "links_to_another_story", "builds_that_failed", "shares", *COUNT_ROWS} for s in r["by_story"])
    texts = sum(len(g.events) + sum(len(e.account) for e in g.events) for g in BUILT.values())
    assert sum(r["pronouns_decided_by"].values()) == 3 * texts


def test_events_are_matched_one_to_one_for_the_most_details():
    built = graph({"x": ("x", ["verse", "nobody", "leak"]), "y": ("y", ["buckets"])})
    assert match_events(built, GOLD["saturday"]) == {ev("x"): ev("choir"), ev("y"): ev("leak")}
    halves = graph({"x": ("x", ["canoe-hole"]), "y": ("y", ["canoe-carry"]), "z": ("z", ["kayak-hole", "kayak-tape"])})
    assert len(match_events(halves, GOLD["punctures"])) == 2                 # one of the halves has no counterpart


def test_three_runs_or_no_verdict():
    runs = [score_run(FERRY, BUILT["ferry"], GOLD["ferry"])]
    with pytest.raises(ValueError):
        verdict([StoryRuns(FERRY, GOLD["ferry"], runs)])
    with pytest.raises(ValueError):
        verdict([])


def test_the_public_result_has_totals_and_no_story_text():
    text = str(result(silent=True)).lower()
    for s in STORIES.values():
        for t in s.turns:
            assert t.prompt.lower() not in text
        for x in s.details:
            assert x.statement.lower() not in text and x.ref not in text
    assert set(COUNT_ROWS) <= {x["check"] for x in result()["rows"]}


def test_her_first_grouping_is_compared_with_her_corrections():
    same = {d("verse"): "A", d("nobody"): "A", d("leak"): "B", d("buckets"): "B"}
    assert grouping_difference(same, GOLD["saturday"])["share"] == 0.0
    other = {**same, d("leak"): "A", d("buckets"): None}
    got = grouping_difference(other, GOLD["saturday"])
    assert (got["pairs_that_differ"], got["in_or_out_differs"], got["drafts_may_be_steering"]) == (3, 1, True)


def test_link_ids_follow_content():
    a = EventLinkV1(**link(WENDELL, "involved", ev("a"), role="did"))
    assert a.link_id == link_id_for(a.model_dump()) != link_id_for({**a.model_dump(), "role": "present"})
    assert KILN.juniper.ref == JUNIPER and QUAY in {t.ref for t in PUNCTURES.things}


def with_rates(row, *per_story):
    """Right runs, with one row's share replaced: a (good, of) for each run of the first stories."""
    out = []
    for i, (name, s) in enumerate(STORIES.items()):
        runs = [score_run(s, BUILT[name], GOLD[name], judgements=judged(s, BUILT[name])) for _ in range(3)]
        for r, share in zip(runs, per_story[i] if i < len(per_story) else [(0, 0)] * 3):
            r.rates[row] = Rate(*share)
        out.append(StoryRuns(s, GOLD[name], runs))
    return verdict(out)


@pytest.mark.parametrize("relation, fails", [("led_to", 1), ("meant", 1), ("involved", 0), ("at", 0)])
def test_only_a_cause_or_a_meaning_drawn_to_another_story_is_a_blend(relation, fails):
    r = score_run(SATURDAY, BUILT["saturday"], GOLD["saturday"], outside_linked={relation: 1})
    assert r.counts["blended_events"] == fails and r.info["links_to_another_story"] == 1
    assert r.rates["links_all"].of - r.rates["links_all"].good >= 1   # and it is a wrong link either way


@pytest.mark.parametrize("row", ["links_all", "links_without_part_of", "led_to"])
def test_a_run_that_drew_little_does_not_hide_a_larger_bad_one(row):
    # Story one: a bad large run (15 of 18), and a small one with a lower share (1 of 2). Story two is right.
    r = with_rates(row, [(15, 18), (1, 2), (18, 18)], [(8, 8)] * 3)
    share = r["shares"][row]
    assert (share["good"], share["of"]) == (23, 26) and r["verdict"] == "FAIL"


@pytest.mark.parametrize("row, check, need", [("links_all", "links_correct", 90), ("led_to", "led_to_correct", 90), ("found", "causes_and_meanings_found", 60),
                                              ("placed_all", "details_in_right_event", 85)])
def test_the_needed_shares_are_the_specs(row, check, need):
    for good, ok in ((need, True), (need - 1, False)):
        assert (check in bad_rows(with_rates(row, [(good, 100)] * 3))) is not ok


def test_a_verdict_counts_its_stories():
    runs = [score_run(FERRY, BUILT["ferry"], GOLD["ferry"])] * 3
    with pytest.raises(ValueError, match="exactly 6 stories"):
        verdict([StoryRuns(FERRY, GOLD["ferry"], runs)], stories_needed=6)


def test_what_she_changed_in_the_drafts_is_counted():
    assert draft_difference([(GOLD["kiln"], GOLD["kiln"])]) == {
        "drafts": 1, "links_drafted": 2, "links_kept": 2, "links_she_added": 0, "details_moved": 0}
    bare = graph({"ferry": ("The ferry", ["missed", "bridge"])}, none=["slept"])
    assert draft_difference([(bare, GOLD["ferry"])]) == {
        "drafts": 1, "links_drafted": 0, "links_kept": 0, "links_she_added": 1, "details_moved": 1}
    no_event = graph({}, none=["missed", "bridge", "slept"])
    for draft, gold in ((GOLD["ferry"], no_event), (no_event, GOLD["ferry"])):
        assert draft_difference([(draft, gold)])["details_moved"] == 3


def test_an_event_made_in_a_story_with_none_fails_it():
    invented = graph({"talk": ("Juniper talked about tabs", ["tabs"])}, none=["names"])
    r = score_run(STORIES["code"], invented, GOLD["code"])
    assert r.counts["events_in_a_story_with_none"] == 1 and r.info["left_out_details_kept"] == 1
    kept = graph({"kiln": ("The kiln broke", ["kiln-died", "batch-ruined", "batch-meant", "rewired", "shelf"])})
    r = score_run(STORIES["kiln"], kept, GOLD["kiln"])            # she has an event there: only reported
    assert r.counts["events_in_a_story_with_none"] == 0 and r.info["left_out_details_kept"] == 1


def test_her_causes_from_before_the_draft_are_compared_with_after():
    groups = {d("missed"): "Event A", d("bridge"): "Event A", d("slept"): "Event B"}
    corrected = graph({"ferry": ("Juniper missed the ferry", ["missed", "bridge"]), "night": ("A cold night", ["slept"])}, [
        link(d("bridge"), "led_to", d("missed")), link(ev("ferry"), "led_to", ev("night"))])
    draft = graph({"ferry": ("Juniper missed the ferry", ["missed", "bridge", "slept"])}, [link(d("missed"), "led_to", d("slept"))])
    first = [(d("bridge"), "led_to", "Event A"), (d("slept"), "meant", "Event A")]
    assert cause_difference(groups, first, corrected, draft) == {
        "causes_before_the_draft": 2, "causes_in_her_version": 2, "causes_kept": 1, "kept_only_by_a_shared_detail": 1, "causes_only_after_the_draft": 1, "of_those_in_the_draft": 1}
