"""The removal check reads what the switches store (scripts/analysis/mind_reactions_and_feeling.py)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.feeling.shift import Shift, Spell, understanding_arm
from scripts.analysis import mind_reactions_and_feeling as mod

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
MIN = timedelta(minutes=1)
OPEN = "arousal_transition:open"
SHIFT = Shift(Spell("strained", T0, T0 + 60 * MIN, OPEN), 600.0, 25)


def cand(source, band, eligible=True, **more):
    return {"source_id": source, "band": band, "eligible": eligible, **more}


def test_the_replay_uses_the_live_rule_and_only_while_the_feeling_lasts():
    contest = {"winner": "node:body", "candidates": [cand("node:body", "high"), cand("world:reading", "unusual"), cand("x", "quiet", False)]}
    rows = [{"at": (T0 + m * MIN).isoformat(), "contest": contest} for m in (5, 20, 70)]
    assert mod.replayed_ticks(rows, [SHIFT]) == [(None, "node:body", "node:body"), (OPEN, "world:reading", "node:body"),
                                                 (None, "node:body", "node:body")]


def test_a_stored_tick_is_read_from_what_the_contest_wrote():
    from orion.attention.world_first import WorldFirstRanking
    from orion.feeling.shift import FeelingNow, apply_to_ranking

    def contest(feeling):
        ranking = WorldFirstRanking()
        return {"at": "x", "contest": {**ranking.trace(), "feeling": apply_to_ranking(ranking, feeling)}}
    rows = [contest(FeelingNow(SHIFT, "strained for longer than usual")), contest(FeelingNow(None, "why")), {"at": "x", "contest": {}}]
    assert mod.stored_ticks(rows) == [(OPEN, None, None), (None, None, None)]


def test_the_attention_verdict_needs_separate_spells_and_removes_what_is_always_on_or_changes_nothing():
    def ticks(n, *, moved=0, spells=10):
        return [(f"s{i % spells}", "b" if i < moved else "a", "a") for i in range(n)]
    off = (None, "a", "a")
    say = lambda t: mod.attention_verdict(t)["verdict"]
    assert say(ticks(50)).startswith("not enough") and say(ticks(500, spells=9)).startswith("not enough: 500 ticks in 9 spells")
    assert say(ticks(100, moved=9) + [off] * 50).startswith("remove it: it is on for half")
    assert say(ticks(100) + [off] * 900) == "remove it: it never changed the winner"
    assert say(ticks(100, moved=1) + [off] * 900) == "it changes who wins"


def test_each_level_is_judged_by_itself():
    """Engaged is another name for Juniper writing. Its spells must not carry strained over the line, nor the other way."""
    ticks = [(OPEN, None, "a")] * 3 + [("e", "b", "a")] * 2 + [(None, "a", "a")] * 5
    got = mod.by_level(ticks, {OPEN: "strained", "e": "engaged"})
    assert {k: (v["ticks"], v["on"], v["winner_changed"], v["to_nobody"]) for k, v in got.items()} == {"strained": (10, 3, 3, 3), "engaged": (10, 2, 2, 0)}
    felt = {"on": True, "event_id": "cut-later", "level": "strained", "winner_without": "a"}  # in no list of shifts
    rows = [{"at": "x", "contest": {"winner": None, "feeling": felt}}, {"at": "x", "contest": {"winner": "a", "feeling": {"on": False, "winner_without": "a"}}}]
    assert mod.by_level(mod.stored_ticks(rows), mod.stored_levels(rows))["strained"]["on"] == 1


def test_the_joint_replay_lets_a_reaction_win_once_and_yields_to_chat():
    from orion.attention.reactions import Cited, build_reactions

    at = T0 + 20 * MIN  # the feeling is on
    found = build_reactions([Cited("reverie", "reverie_question:1", at - MIN, "Does the fan rattle?", "attention_row:a", "attention_row", "fan")])
    body, chat = cand("node:body", "high", rank_score=0.95), cand("world:chat", "unusual", rank_score=0.5)
    def tick(m, *cands):
        return {"at": (at + m * MIN).isoformat(), "contest": {"winner": cands[0]["source_id"] if cands else None, "candidates": list(cands)}}
    got = mod.joint_replay([tick(-10, body), tick(0, chat, body), tick(0.1, body), tick(0.5, body)], [SHIFT], found)
    assert got == {"contests": 4, "left_out_feeling_was_on": 0, "nothing_to_bring": 1, "with_a_reaction": 3, "it_had_won_already": 1, "behind_chat": 1,
                   "with_a_reaction_and_the_feeling_on": 3, "held_by_the_feeling": 0, "won_over": {"nobody": 1}, "wins": {"reactions_alone": 1, "both": 1}}
    first = mod.joint_replay([tick(0.1, cand("node:body", "unusual", rank_score=1.0))], [SHIFT], found)
    assert first["wins"] == {"reactions_alone": 0, "both": 0}
    judged = tick(0.1)
    judged["contest"]["feeling"] = {"on": True}
    assert mod.joint_replay([judged], [SHIFT], found)["left_out_feeling_was_on"] == 1


def runs_of(n, cites, *, version=lambda i: True):
    """One spell and one run for each hour. ``cites(i, arm)``: whether run i cited it."""
    shifts = {f"e{i}": Shift(Spell("strained", T0 + i * 60 * MIN, None, f"e{i}"), 600.0, 25) for i in range(n)}
    runs = [{"at": (T0 - MIN).isoformat(), "version": True, "trigger_ref": "first", "cited": None, "seats": 0}]
    for i in range(n):
        arm = understanding_arm(f"chat_turn:{i}")
        runs.append({"at": (T0 + (i * 60 + 30) * MIN).isoformat(), "version": version(i), "trigger_ref": f"chat_turn:{i}",
                     "cited": [f"e{i}"] if cites(i, arm) and version(i) else None, "seats": 1})
    return runs, shifts


def test_the_picture_is_judged_once_on_the_first_runs_of_each_half():
    runs, shifts = runs_of(140, lambda i, arm: arm == "shown")
    got = mod.understanding_verdict(runs, shifts, since=T0 - 2 * MIN)
    assert got["shown"] == {"runs": 40, "cited_it": 40, "other_events_cited": 0.0} and got["held_back"]["cited_it"] == 0 and got["verdict"] == "the picture uses it"
    more, all_shifts = runs_of(400, lambda i, arm: arm == "shown" and i < 140)  # later runs change nothing
    assert mod.understanding_verdict(more, all_shifts, since=T0 - 2 * MIN) == got
    runs, shifts = runs_of(140, lambda i, arm: False)
    assert mod.understanding_verdict(runs, shifts, since=T0 - 2 * MIN)["verdict"].startswith("remove it: no use shown")
    few = mod.understanding_verdict(*runs_of(50, lambda i, arm: arm == "shown"), since=T0 - 2 * MIN)
    assert few["verdict"].startswith("not enough") and "p" not in few


def test_what_a_run_cited_besides_the_spell_is_counted_for_each_half():
    """The spell's seat can cost another event its own. The number is printed and is no part of the verdict."""
    runs, shifts = runs_of(140, lambda i, arm: arm == "shown")
    for r in runs[1:]:
        r["cited"] = [*(r["cited"] or []), "x", *([] if r["cited"] else ["y"])]
    got = mod.understanding_verdict(runs, shifts, since=T0 - 2 * MIN)
    assert (got["shown"]["other_events_cited"], got["held_back"]["other_events_cited"]) == (1.0, 2.0) and got["verdict"] == "the picture uses it"


def test_the_reactions_verdict_removes_a_lane_that_never_wins_or_whose_wins_nobody_uses():
    day, now = timedelta(days=1), T0 + 60 * timedelta(days=1)
    cited = {"at": T0, "reaction": False, "used_by": ["chat"]}  # another winner of those days was used, so there was a way to be used
    def win(d, by=None, reaction=True):
        return {"at": T0 + d * day, "reaction": reaction, "used_by": by}
    def say(winners, days=5, at=now):
        return mod.reactions_verdict([cited, *winners], days=[(T0 + i * day).date() for i in range(days)], now=at)
    assert say([win(i) for i in range(9)])["verdict"].startswith("not enough: 9 wins") and say([])["verdict"].startswith("not enough: 0 wins")
    assert say([], days=28)["verdict"] == say([win(40, ["dream"])], days=41)["verdict"] == "remove it: no reaction won in 28 days on"
    assert say([win(i) for i in range(10)])["verdict"] == "remove it: nobody used any of the first 10 reactions that won"
    assert say([win(1), win(2)], days=28)["verdict"] == "remove it: nobody used any of the first 2 reactions that won"
    got = say([win(i, ["dream"] if i == 3 else None) for i in range(10)])
    assert (got["verdict"], got["used"], got["used_by"]) == ("its wins are used", 1, {"dream": 1})
    # The sample is the first ten: an eleventh that is used changes nothing.
    assert say([*(win(i) for i in range(10)), win(11, ["dream"])])["verdict"].startswith("remove it: nobody used any of the first 10")
    assert say([win(1, reaction=False), win(2, ["chat"], reaction=False)])["other_winners"] == {"judged": 3, "used": 2}


def test_while_nothing_cites_any_winner_the_reactions_can_not_be_judged_and_are_not_told_to_go():
    """0 of every other winner used is today's state (2026-12-25). Then a zero says nothing about this lane."""
    day, now = timedelta(days=1), T0 + 60 * timedelta(days=1)
    def say(*others, wins=10, used=None, first_cite=None):
        ours = [{"at": T0 + i * day, "reaction": True, "used_by": used if i == 3 else None} for i in range(wins)]
        return mod.reactions_verdict([*ours, *others], days=[(T0 + i * day).date() for i in range(28)], now=now, first_cite=first_cite)
    other = lambda d, by=None: {"at": T0 + d * day, "reaction": False, "used_by": by}
    for got in (say(), say(other(1), other(2))):
        assert got["other_winners"]["used"] == 0 and got["verdict"].startswith("can not be judged: no winner of this contest up to ")
        assert "remove" not in got["verdict"] and "Nothing cites one yet" in got["verdict"]
    assert say(other(1, ["chat"]))["verdict"].startswith("remove it: nobody used any of the first 10")
    # A winner cited after the last win judged says nothing of the days before, and asking again gives the same answer.
    late = say(other(12, ["chat"]), first_cite=T0 + 12 * day)["verdict"]
    assert late.split(". ")[0] == say()["verdict"].split(". ")[0] and "remove" not in late
    # But it is the moment to judge again, so it is said.
    assert f"Something does since {(T0 + 12 * day).isoformat()}: judge again" in late and "Nothing cites" not in late
    assert say(used=["dream"])["verdict"] == "its wins are used"  # a use of its own proves the way
    assert say(wins=0)["verdict"] == "remove it: no reaction won in 28 days on"  # that needs nobody to cite anything


def test_the_reactions_verdict_waits_for_every_win_of_its_sample_and_does_not_turn_round():
    day = timedelta(days=1)
    wins = [{"at": T0 + 5 * day, "reaction": True, "used_by": None}, {"at": T0 + 25 * day, "reaction": True, "used_by": ["dream"]},
            {"at": T0 + 30 * day, "reaction": True, "used_by": None}]
    def say(d, winners=wins):
        return mod.reactions_verdict([w for w in winners if w["at"] <= T0 + d * day], days=[(T0 + i * day).date() for i in range(d)], now=T0 + d * day)["verdict"]
    assert say(28) == say(31) == "not enough: 1 of the 2 wins are not a week old yet"
    assert {say(d) for d in range(33, 45)} == {"its wins are used"}  # and the win of day 30 is no part of it
    ten = [{"at": T0 + i * day, "reaction": True, "used_by": None} for i in range(10)]
    assert say(12, ten) == "not enough: 4 of the 10 wins are not a week old yet"


def test_the_last_day_counts_only_once_it_is_over():
    """A win in the evening of day 28 belongs to the sample, so the morning of that day may not decide without it."""
    day = timedelta(days=1)
    start = T0.replace(hour=0, minute=0)
    days = [(start + i * day).date() for i in range(28)]
    evening = {"at": start + 27 * day + timedelta(hours=20), "reaction": True, "used_by": None}
    def say(winners, at):
        return mod.reactions_verdict(winners, days=days, now=at)["verdict"]
    assert say([], start + 27 * day + timedelta(hours=8)).startswith("not enough: 0 wins and 28 days on")
    assert say([evening], start + 28 * day) == "not enough: 1 of the 1 wins are not a week old yet"
    assert say([], start + 28 * day) == "remove it: no reaction won in 28 days on"


def test_a_day_on_is_one_on_which_the_lane_stood_in_a_stored_contest_and_could_be_read():
    lane = lambda absent=False: {"candidates": [{"source_id": "thought:reaction", "absent": absent}]}
    rows = [{"at": (T0 + h * 60 * MIN).isoformat(), "contest": c} for h, c in (
        (-1, lane()), (1, lane()), (2, lane()), (25, lane(True)), (49, {"candidates": [{"source_id": "world:chat"}]}), (50, None), (73, lane()))]
    assert mod.days_on(rows, T0) == [T0.date(), (T0 + 73 * 60 * MIN).date()]


def test_the_funnel_tells_no_rows_from_rows_that_are_no_reaction():
    reply = {"event_id": "replica_thought:1", "at": T0, "verdict": None, "related_refs": [],
             "label": "woke: Prime's new focus f1 (act act_1) | answered Prime's focus f1: support, delivered"}
    link = {"organ": "chat", "reaction_ref": "thought_decision:1", "at": T0, "words": None, "parent_ref": "attention_row:a", "parent_kind": "attention_row",
            "parent_label": "the fan", "attended_id": "loop1", "stored": False}
    got = mod.funnel([link], [reply], since=T0 - MIN)
    assert (got["replica_thoughts"], got["replica_replies"], got["replica_objections_delivered"], got["found"]) == (1, 1, 0, {})
    assert got["cites"] == {"chat": 1} and got["left_out"] == {"no_stored_event": 1}
    none = mod.funnel([link], [reply], since=T0)
    assert (none["replica_thoughts"], none["cites"], none["left_out"]) == (0, {}, {})


def test_a_miss_counts_and_the_same_spell_never_counts_twice():
    runs, shifts = runs_of(140, lambda i, arm: True, version=lambda i: i % 2 == 0)
    got = mod.understanding_verdict(runs, shifts, since=T0 - 2 * MIN)
    assert got["shown"]["runs"] == got["held_back"]["runs"] == 40
    assert 0 < got["shown"]["cited_it"] < 40  # the misses are there, as runs that did not cite it


def test_a_shown_run_without_the_seat_was_not_shown_it_and_does_not_count():
    runs, shifts = runs_of(200, lambda i, arm: False)
    shown = [r for r in runs[1:] if understanding_arm(r["trigger_ref"]) == "shown"]
    held = [r for r in runs[1:] if understanding_arm(r["trigger_ref"]) == "held_back"]
    shown[0]["seats"] = shown[1]["seats"] = held[0]["seats"] = 0  # a held-back run never had one to lose
    got = mod.understanding_verdict(runs, shifts, since=T0 - 2 * MIN)
    assert got["not_seated"] == 2 and got["shown"]["runs"] == got["held_back"]["runs"] == 40
    few = mod.understanding_verdict([runs[0], *shown[:3]], shifts, since=T0 - 2 * MIN)
    assert few["shown"]["runs"] == 1


def test_the_sample_finds_what_the_script_says_it_finds():
    from scipy.stats import binom, fisher_exact

    n = mod.RUNS_AN_ARM
    found = lambda share: sum(binom.pmf(k, n, share) for k in range(n + 1)
                              if fisher_exact([[k, n - k], [0, n]], alternative="greater")[1] < 0.05)
    assert round(found(0.25), 2) == 0.98 and round(found(0.20), 2) == 0.92


def test_a_reaction_that_won_for_many_ticks_is_one_line():
    e = {"kind": "reaction", "reaction_ref": "reverie_question:1", "organ": "reverie", "depth": 1, "parent_ref": "attention_row:a", "root_ref": "attention_row:a"}
    assert mod.reaction_wins([{"at": "t1", "evidence": e}, {"at": "t2", "evidence": e}, {"at": "t3", "evidence": {"kind": "chat"}}]) == [
        {"won_at": "t1", "reaction_ref": "reverie_question:1", "organ": "reverie", "depth": 1, "parent_ref": "attention_row:a", "root_ref": "attention_row:a"}]
