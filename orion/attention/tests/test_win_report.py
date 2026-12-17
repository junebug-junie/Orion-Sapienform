"""The rules that read the attention winner test (issue #5221). Every row here is made up."""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import pytest

from orion.attention import win_offers as wo
from orion.attention import win_report as wr

T = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
M, H = timedelta(minutes=1), timedelta(hours=1)
SOURCES = ["node:prediction.room", "node:substrate.perception", "world:hub", "node:substrate.street"]


def a_win(i, arm="offered", at=None, source=None, **kw):
    offered = arm == "offered"
    return {"win_id": f"w{i}", "source": source or SOURCES[i % 4], "loop_id": f"loop{i}", "won_at": at or T + 6 * i * H,
            "what_happened": f"thing number {i} happened in the house", "salience": 0.95, "counted": arm is not None, "why_not": None,
            "arm": arm, "proof": False, "offered_at": (at or T + 6 * i * H) + M if offered else None,
            "market_outcome": "funded" if offered else None, "market_reason": "net_positive" if offered else None, **kw}


def a_thought(n, at, note="woke: x | concerns +0 -0 kept 1 | no move"):
    return {"act_id": f"t-act{n}", "thought_id": f"t{n}", "at": at, "note": note}


def woke(n, at, ref=None, did=True, loop=None, refs=()):
    return {"thought_id": f"t{n}", "thought_at": at, "woke_ref": ref, "line_loop_id": loop, "line_label": None,
            "line_absent": None if loop else "none", "did_something": did, "event_refs": list(refs)}


def ask(n, at, parent=None):
    return {"act_id": f"m{n}", "parent_act_id": parent, "verb": "ask", "object_ref": f"curiosity_focus:f{n}", "at": at}


def facts(wins=(), acts=(), thoughts=(), woke=(), **kw):
    return wr.Facts(test_id="t", started_at=T - H, ended_at=T + 30 * 24 * H, wins=list(wins), acts=list(acts), thoughts=list(thoughts),
                    woke=list(woke), **kw)


# --- question 1 ------------------------------------------------------------------------------

def test_the_interval_is_newcombes():
    """His own worked example (1998, method 10): 56 of 70 against 48 of 80 gives 0.0524 to 0.3339."""
    d, lo, hi = wr.newcombe(56, 70, 48, 80)
    assert (round(d, 4), round(lo, 4), round(hi, 4)) == (0.2, 0.0524, 0.3339)


@pytest.mark.parametrize("offered, held, verdict", [
    ((34, 83), (17, 83), "pass"),      # 41% against 21%: the whole interval is above 0
    ((17, 83), (17, 83), "fail"),      # no difference, and +20 points is ruled out
    ((10, 83), (30, 83), "fail"),      # offers made it worse
    ((25, 83), (17, 83), "unclear"),   # neither 0 nor +20 points is ruled out
    ((4, 10), (2, 10), "unclear"),     # too few wins
    ((5, 10), (0, 0), "unclear"),      # an empty half is not a result
])
def test_question_1_is_decided_by_the_two_counts(offered, held, verdict):
    assert wr.question1(*offered, *held)["verdict"] == verdict


def test_the_chance_bar_is_the_one_the_design_wrote_down():
    assert wr.above_chance(8, 17) and not wr.above_chance(7, 17)
    assert wr.above_chance(14, 34) and not wr.above_chance(13, 34)


# --- question 2 ------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, clean, held, verdict, word", [
    ((12, 20), (11, 20), (5, 20), "pass", "match their own win"),
    ((12, 20), (6, 20), (5, 20), "unclear", "repeats the offer"),
    ((6, 20), (5, 20), (5, 20), "fail", "do not match"),
    ((12, 20), (12, 20), (12, 20), "unclear", "guessing from something else"),
    ((0, 0), (0, 0), (5, 20), "unclear", "no move after an offer"),
    ((12, 20), (12, 20), (0, 0), "unclear", "could not be checked"),
])
def test_question_2_needs_both_gradings_and_a_clean_check(raw, clean, held, verdict, word):
    got = wr.question2(raw, clean, held, held)
    assert got["verdict"] == verdict and word in got["why"]


def test_either_half_of_the_held_back_check_can_spoil_question_2():
    good, chance = (12, 20), (5, 20)
    for held, held_no_echo in ((good, chance), (chance, good)):
        assert "guessing from something else" in wr.question2(good, good, held, held_no_echo)["why"]


def test_the_decision_follows_the_design():
    assert wr.decision("pass", "pass").startswith("KEEP IT, with 10%")
    assert wr.decision("fail", "pass").startswith("DELETE")
    assert wr.decision("unclear", "pass").startswith("TURN THE FLAG OFF")
    for q2 in ("fail", "unclear"):
        said = wr.decision("pass", q2)
        assert said.startswith("TURN THE FLAG OFF") and "A wake leads to acts" in said and "steered" not in said


# --- the grader's text -----------------------------------------------------------------------

def test_the_grader_sees_no_id_ref_woke_note_or_source_label():
    win = "0c1f2a3b-1111-5222-8333-944455556666"
    dirty = (f"woke: need:event attention_win:{win} | Why did node:prediction.room_joint jump at 12:30? Room camera scene change. "
             f"See act_110b48042ac8600171d087a0, {win}, concern a2a027f4fde33461, the attention.win want, harness_turn_trace:41fc#promise. "
             "office temp: it was 22.5 and PR 5222")
    clean = wr.scrub(dirty, ["Room camera scene change"])
    for gone in (win, "attention", "woke", "node:", "Room camera", "act_110b", "a2a027f4", "harness_turn_trace", "promise"):
        assert gone not in clean, (gone, clean)
    assert "jump at 12:30?" in clean and "office temp: it was 22.5 and PR 5222" in clean


def test_a_whole_prompt_is_scrubbed_too():
    wins = [a_win(i, what_happened=f"it saw thing {i}, vision_events:{i}abc") for i in range(4)]
    f = facts(wins, [ask(1, T + 5 * M)], focus={"f1": {"question": "What about world:hub?", "why": "attention_win:w0 woke me"}})
    draw = wr.draw_choices(wins[0], wins, random.Random(1))
    [item], skipped = wr.grading_items(f, {"w0": draw}, ["thing label"])
    assert not skipped
    for p in (item.prompt, item.prompt_no_echo):
        assert p and not any(x in p for x in ("w0", "attention_win", "world:hub", "vision_events", "loop0"))


def test_runs_of_four_shared_words_are_removed_and_shorter_ones_stay():
    offer = ["office temp: I forecast 20.0 °C 5 min ahead and it was 22.0 °C"]
    assert wr.without_echo("Why was it that I forecast 20.0 °C 5 min ahead, badly?", offer) == "Why was it that , badly?"
    assert wr.without_echo("the office temp is odd", offer) == "the office temp is odd"
    assert wr.without_echo("I FORECAST 20.0 °C 5 min", offer) == ""


def test_orions_own_sentence_about_waking_is_not_a_woke_note():
    said = "What woke: the camera or Juniper? I want to know about the red chair"
    assert wr.scrub(said) == said
    assert wr.scrub("It woke: need:horizon reading:0cdb8b78 and then?") == "It and then?"


def test_held_back_matches_are_split_by_whether_primes_line_had_named_the_win():
    wins = [a_win(i, "held_back", loop_id=f"l{i}") for i in range(4)]
    f = facts(wins, [ask(1, T + 5 * M), ask(2, wins[1]["won_at"] + 5 * M)], woke=[woke(1, T + 2 * M, loop="l0"), woke(2, T, loop="l1")],
              focus={"f1": {"question": "one", "why": ""}, "f2": {"question": "two", "why": ""}})
    items, _ = wr.grading_items(f, {w["win_id"]: wr.draw_choices(w, wins) for w in wins[:2]})
    assert [i.named for i in items] == [True, False]
    q2 = wr.score(items, {p: items[0].answer if p in (items[0].prompt, items[0].prompt_no_echo) else None
                          for i in items for p in (i.prompt, i.prompt_no_echo)})
    assert q2["held_by_line"] == {"named": (1, 1), "not_named": (0, 1)}
    text = wr.render(wr.build(f, q2, grader="none", skipped={}))
    assert "had named the win: 1 of 1 (100%); where it had not: 0 of 1 (0%)" in text


def test_a_match_without_an_offer_is_not_called_a_grader_fault():
    why = wr.question2((12, 20), (12, 20), (12, 20), (12, 20))["why"]
    assert "acts on winners without an offer" in why and "cannot tell which" in why


def test_the_echo_is_taken_out_against_all_four_descriptions():
    wins = [a_win(i, what_happened=f"unlike the rest number {'abcd'[i]} {'wxyz'[i]} did it") for i in range(4)]
    f = facts(wins, [ask(1, T + 5 * M)], focus={"f1": {"question": " ".join(w["what_happened"] + " ok" for w in wins), "why": ""}})
    [item], _ = wr.grading_items(f, {"w0": wr.draw_choices(wins[0], wins, random.Random(3))})
    assert item.prompt.startswith("A short text:\nunlike the rest") and item.prompt_no_echo.startswith("A short text:\nok ok ok ok\n")


def test_the_daily_letter_is_never_sent_to_the_grader():
    wins = [a_win(i) for i in range(4)]
    letter = {"act_id": "l", "parent_act_id": None, "verb": "make", "object_ref": "orion_day_letter:2026-12-16", "at": T + M}
    items, skipped = wr.grading_items(facts(wins, [letter]), {"w0": wr.draw_choices(wins[0], wins)})
    assert items == [] and skipped == {"the daily letter, which a clock opens": 1}


def test_the_moves_words_come_from_the_stored_question_or_the_thoughts_note():
    note = "woke: x | concerns +0 -0 kept 3 | move curiosity_focus \"What's the state of it?\" refs act:act_1 | proposed 1"
    take = "woke: y | concerns +0 -0 kept 3 | move take_on 3f0f7a59a32ff0cf not before 18:00: 'The game is fading'"
    f = facts(thoughts=[a_thought(1, T, note), a_thought(2, T + H, take)], focus={"f9": {"question": "Q?", "why": "because"}})
    assert wr.move_text(ask(9, T), f) == "Q? because"
    assert wr.move_text(ask(1, T, parent="t-act1"), f) == "What's the state of it?"  # held back by Prime's own coin: no stored row
    make = {"act_id": "m", "parent_act_id": None, "verb": "make", "at": T + H + 2 * M}
    assert wr.move_text({**make, "object_ref": "intention:3f0f7a59a32ff0cf"}, f) == "The game is fading"
    assert wr.move_text({**make, "object_ref": "intention:ffff"}, f) is None
    assert wr.move_text({**make, "object_ref": "orion_day_letter:2026-12-16"}, f) is None


def test_the_four_descriptions_are_the_wins_own_and_three_other_sources_within_7_days():
    far = a_win(30, at=T + 8 * 24 * H, source="far")
    uncounted = a_win(31, arm=None, at=T + H, source="uncounted")
    wins = [a_win(i) for i in range(8)] + [far, uncounted]
    for seed in range(30):
        got = wr.draw_choices(wins[0], wins, random.Random(seed))
        picked = [next(w for w in wins if w["win_id"] == c["win_id"]) for c in got["choices"]]
        assert picked[got["answer"]] is wins[0]
        assert len({w["source"] for w in picked}) == 4 and far not in picked and uncounted not in picked
    assert {wr.draw_choices(wins[0], wins, random.Random(s))["answer"] for s in range(30)} == {0, 1, 2, 3}
    assert wr.draw_choices(wins[0], wins[:3]) is None  # only two other sources


@pytest.mark.parametrize("reply, pick", [("3", 2), (" 1.\n", 0), ("**4**", 3), ("5", None), ("2 or 3", None), ("", None), (None, None)])
def test_only_one_number_is_an_answer(reply, pick):
    assert wr.parse_answer(reply) == pick


def test_scoring_counts_no_number_and_nothing_left_as_wrong_and_refuses_an_ungraded_set():
    items = [wr.Item("a", "offered", 0, "p1", ""), wr.Item("b", "offered", 1, "p2", "p3"), wr.Item("c", "held_back", 2, "p4", "p5"),
             wr.Item("d", "offered", 1, "p6", "p6")]
    got = wr.score(items, {"p1": 0, "p2": 1, "p3": 3, "p4": 2, "p5": 0, "p6": None})
    assert got["offered"] == (2, 3) and got["offered_no_echo"] == (0, 3)
    assert got["held_back"] == (1, 1) and got["held_back_no_echo"] == (0, 1)
    with pytest.raises(ValueError):
        wr.score(items, {"p1": 0})


# --- counting --------------------------------------------------------------------------------

NO_Q2 = {"verdict": "unclear", "why": "not graded", "offered": (0, 0), "offered_no_echo": (0, 0), "held_back": (0, 0),
         "held_back_no_echo": (0, 0)}


def built(f):
    r = wr.build(f, NO_Q2, grader="none", skipped={})
    return r, wr.render(r)


def test_a_move_counts_within_two_hours_by_the_arm_assigned_even_when_the_market_refused():
    wins = [a_win(0), a_win(1, "held_back"), a_win(2, market_outcome="deferred", market_reason="capacity"), a_win(3, "held_back")]
    acts = [ask(1, T + 2 * H), ask(2, T + 6 * H + 121 * M), ask(3, T + 12 * H + M), ask(4, T + 18 * H),
            {"act_id": "x", "parent_act_id": None, "verb": "infer", "object_ref": "prime_thought:x", "at": T + 18 * H + M}]
    r, _ = built(facts(wins, acts))
    assert r["q1"]["offered"] == (2, 2) and r["q1"]["held_back"] == (0, 2)  # 121 min is late; a move at the win itself came before it
    assert r["no_wake"] == {"deferred: capacity": 1, "funded, but no thought saw it": 1} and r["market"] == {"funded": 1, "deferred": 1}


def test_an_offer_seen_in_a_thought_something_else_woke_is_not_called_unseen():
    f = facts([a_win(0)], woke=[woke(1, T + 5 * M, "intention:x", refs=[wo.offer_ref("w0")])])
    assert built(f)[0]["no_wake"] == {"funded, and seen in a thought something else woke": 1}


def test_a_split_has_the_sign_of_offered_minus_held_back():
    wins = [a_win(0), a_win(4), a_win(8, "held_back"), a_win(12, "held_back")]
    r, text = built(facts(wins, [ask(1, T + M), ask(2, T + 24 * H + M)]))
    [row] = r["by_source"].values()
    assert row["diff"] == 1.0 and row["offered"] == (2, 2) and row["held_back"] == (0, 2) and "+100 points" in text


def test_the_daily_letter_is_shown_apart_and_refusals_beside_the_main_number():
    letter = {"act_id": "l", "parent_act_id": None, "verb": "make", "object_ref": "orion_day_letter:2026-12-16", "at": T + M}
    refused = a_thought(1, T + 6 * H + M, "woke: x | concerns +0 -0 kept 3 | move refused: curiosity already has a focus waiting")
    r, text = built(facts([a_win(0), a_win(1, "held_back")], [letter], [refused]))
    assert r["q1"]["offered"] == (1, 1) and r["without_letter"]["offered"] == (0, 1)
    assert r["refused"] == {"offered": 0, "held_back": 1} and r["moved_or_refused"]["held_back"] == (1, 1)
    assert r["moves_per_thought"] == {"offered": (1, 0), "held_back": (0, 1)} and "Without the daily letter" in text


def test_the_splits_put_each_win_in_the_right_group():
    wins = [a_win(0), a_win(1, "held_back", at=T + 3 * H), a_win(2, "held_back", at=T + 20 * H), a_win(3, "held_back", at=T + 60 * H)]
    f = facts(wins, [ask(1, T + 4 * H)], woke=[woke(1, T + 2 * M, wo.offer_ref("w0")), woke(2, T + 3 * H + M, loop="loop1"),
                                                woke(3, T + 20 * H + M, loop="other")], looked=[T + 61 * H])
    r, _ = built(f)
    assert {k: v["held_back"] for k, v in r["since_offer"].items()} == {
        "1. under 6 h": (1, 1), "2. 6 to 24 h": (0, 1), "3. over 24 h, or none before": (0, 1)}
    assert r["line"]["named this winner"]["held_back"] == (1, 1) and r["line"]["named another winner"]["held_back"] == (0, 1)
    assert r["line"]["line was absent"]["offered"] == (0, 1) and r["line"]["no thought stored in the window"]["held_back"] == (0, 1)
    assert r["held_after"] == {"the win before was held back": (0, 2), "the win before was offered": (1, 1)}
    assert r["looked"]["a step shows a read of a table of the test"]["held_back"] == (0, 1)
    assert r["woken_only"]["offered"] == (0, 1) and r["woken_only"]["held_back"] == (1, 3)


def test_what_was_lost_is_counted_by_source_and_shouts_past_ten_percent():
    def lost(i, why):
        return a_win(i, arm=None, why_not=why)
    ok = [a_win(i, "held_back") for i in range(9)]
    quiet_report = built(facts([*ok, lost(20, "nothing_found"), lost(21, "seen_late"), lost(22, "prime_budget")]))
    assert quiet_report[0]["nothing_found"] == (1, 10) and "WARNING" not in quiet_report[1]  # seen_late never reached that check
    loud = built(facts([*ok, lost(20, "nothing_found"), lost(24, "nothing_found"), lost(21, "no_lookup")]))
    assert loud[0]["nothing_found"] == (2, 12) and "WARNING: 2 of 12" in loud[1]
    assert loud[0]["lost"]["node:prediction.room"] == {"nothing_found": 2} and loud[0]["lost"][SOURCES[1]] == {"no_lookup": 1}
    assert loud[0]["lost_by_day"][("2026-12-21", "node:prediction.room", "nothing_found")] == 1
    assert "| 2026-12-21 | node:prediction.room | nothing_found | 1 |" in loud[1]


def test_the_daily_table_gives_dose_and_the_hour_the_ceiling_first_kept_a_win_out():
    late = [a_win(30 + n, arm=None, at=T + n * H, why_not="prime_budget") for n in (5, 3)]
    late.sort(key=lambda w: w["won_at"])
    f = facts([a_win(0), *late], thoughts=[a_thought(1, T + M), a_thought(2, T + H)], woke=[woke(1, T + M, wo.offer_ref("w0"))])
    day = built(f)[0]["days"]["2026-12-16"]
    assert (day["thoughts"], day["woken_by_offer"], day["funded_offers"], day["wins"], day["counted"]) == (2, 1, 1, 3, 1)
    assert day["kept_out_by_ceiling"] == 2 and day["first_stop"] == "15:00Z"


def test_a_quiet_source_names_the_thought_and_the_wins_it_cost():
    again = a_win(8, arm=None, at=T + 10 * H, source=SOURCES[0], why_not="source_quiet")
    f = facts([a_win(0), again], woke=[woke(1, T + 2 * M, wo.offer_ref("w0"), did=False)])
    [q] = built(f)[0]["quiet"]
    assert q["thought"] == "t1" and q["wins_lost"] == 1 and q["source"] == SOURCES[0]
    unknown = facts([a_win(0)], woke=[woke(1, T + 2 * M, wo.offer_ref("w0"), did=None)])
    assert built(unknown)[0]["quiet"] == []


def test_double_wakes_and_overlapping_wants_are_counted():
    f = facts([a_win(0)], woke=[woke(1, T + M, wo.offer_ref("w0")), woke(2, T + H, wo.offer_ref("w0")), woke(3, T, "need:a"),
                                woke(4, T + 25 * H, "need:a")],
              other_wants=[{"family": "vision.ask", "opens": T - H, "closes": T + M}, {"family": "vision.ask", "opens": T - H, "closes": T},
                           {"family": "hub.world_pulse_read", "opens": T + 3 * H, "closes": None}])
    r, _ = built(f)
    assert r["woke_twice"] == {"an offer": 1} and r["overlap"] == {"vision.ask": 1}


def test_the_report_says_what_it_compares_and_what_it_cannot_show():
    _, text = built(facts([a_win(0), a_win(1, "held_back")]))
    for said in ("on top of everything else", "not about attention in general", "PR #5222", "The blind is partial",
                 "An offer adds a thought", "TURN THE FLAG OFF"):
        assert said in text, said


def test_the_chances_are_the_ones_the_design_wrote_down():
    none, full = wr.chances(83, 83, 0.0), wr.chances(83, 83, 0.20)
    assert none == pytest.approx({"fail": 0.89, "unclear": 0.09, "pass": 0.02}, abs=0.01)
    assert full == pytest.approx({"pass": 0.81, "unclear": 0.17, "fail": 0.03}, abs=0.01)
    assert sum(full.values()) == pytest.approx(1.0)


def test_a_small_test_says_at_the_top_that_it_could_not_tell():
    wins = [a_win(i, "offered" if i % 2 else "held_back") for i in range(20)]
    _, text = built(facts(wins))
    assert text.index("This test was too small to count on") < text.index("## Question 1")
    _, big = built(facts([a_win(i, "offered" if i % 2 else "held_back") for i in range(166)]))
    assert "too small" not in big and "if offers add 20 points, pass 81%" in big


def test_the_held_back_check_says_how_often_it_would_notice():
    assert [round(wr.chance_noticed(n, 0.40), 2) for n in (17, 20, 34)] == [0.36, 0.40, 0.51] and wr.chance_noticed(0, 0.4) == 0
    f = facts([a_win(0), a_win(1, "held_back")])
    r = wr.build(f, wr.question2((8, 17), (8, 17), (4, 20), (4, 20)), grader="none", skipped={})
    assert "would notice in only 40% of tests" in " ".join(wr.render(r).split())


def test_the_size_line_also_uses_the_share_the_test_really_had():
    wins = [a_win(i, "offered" if i % 2 else "held_back") for i in range(166)]
    acts = [ask(i, wins[i]["won_at"] + M) for i in range(0, 22, 2)]   # 11 of 83 held-back wins: 13%
    r, text = built(facts(wins, acts))
    assert "really had (11 of 83 (13%)) instead of 21%" in text and r["could_see_measured"]["pass"] > r["could_see"][0.20]["pass"]
    everyone, _ = built(facts(wins[:2], [ask(1, wins[0]["won_at"] + M)]))
    assert everyone["could_see_measured"] == {}


def test_the_report_counts_the_different_moves_behind_the_shares():
    wins = [a_win(0), a_win(1, "held_back"), a_win(2)]
    _, text = built(facts(wins, [ask(1, T + M), ask(2, T + 2 * M), ask(3, T + 6 * H + M)]))
    assert "3 different moves, after 2 wins" in text and "(times a move fell in a window: 3)" in text


def test_an_empty_test_still_renders_and_is_unclear():
    r, text = built(facts())
    assert r["q1"]["verdict"] == "unclear" and "one half is empty" in text


# --- one Prime (issue #5334) -------------------------------------------------------------------

def test_the_report_says_yes_to_one_prime_only_when_every_thought_recorded_it():
    assert wr.one_prime(facts()).startswith("**Not known: no thought")
    assert wr.one_prime(facts(reads_before=["A"], reads_from=T)).startswith("Yes: all thoughts")
    early = wr.one_prime(facts(wins=[{"win_id": "w", "counted": True, "won_at": T - M, "why_not": None}], reads_before=["A"],
                               reads_from=T, unrecorded=7))
    assert "Yes" not in early and "7 thoughts" in early and "1 counted wins are from before" in early


def test_a_change_nobody_recorded_but_somebody_wrote_down_is_named():
    said = wr.one_prime(facts(reads_before=["A"], reads_from=T, known_changes=["2026-12-17: a section came in."]))
    assert said.startswith("**No. Prime changed") and "a section came in" in said and "Yes" not in said


def test_two_models_behind_prime_are_said_to_be_mixed():
    m = {"model": "q", "n": 3, "opens": T, "closes": T + H}
    assert wr.answered_by(facts()) == "not known." and "mixes" not in wr.answered_by(facts(models=[m]))
    assert "mixes them" in wr.answered_by(facts(models=[m, {**m, "model": "r"}]))


def test_calls_that_got_no_answer_are_counted_so_an_outage_is_not_prime_passing_it_by():
    calls = [{"at": T, "answered": False}, {"at": T + H, "answered": True}, {"at": T + 9 * H, "answered": False}]
    assert wr.unanswered(facts(calls=calls)).startswith("2 of 3; 1 of them")


def test_no_stored_call_is_not_known_and_not_calm():
    assert wr.unanswered(facts()).startswith("not known")


@pytest.mark.parametrize("answers, said", [
    ([False, False], "funded, but Prime's model answered no call"),
    ([True, False], "funded, no thought saw it, and Prime's model answered some calls and not others"),
    ([True], "funded, but no thought saw it"),
])
def test_only_a_window_with_no_answer_at_all_is_called_an_outage(answers, said):
    f = facts([a_win(0)], calls=[{"at": T + (i + 1) * M, "answered": a} for i, a in enumerate(answers)])
    assert built(f)[0]["no_wake"] == {said: 1}
