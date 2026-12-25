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
    assert got["shown"] == {"runs": 40, "cited_it": 40} and got["held_back"]["cited_it"] == 0 and got["verdict"] == "the picture uses it"
    more, all_shifts = runs_of(400, lambda i, arm: arm == "shown" and i < 140)  # later runs change nothing
    assert mod.understanding_verdict(more, all_shifts, since=T0 - 2 * MIN) == got
    runs, shifts = runs_of(140, lambda i, arm: False)
    assert mod.understanding_verdict(runs, shifts, since=T0 - 2 * MIN)["verdict"].startswith("remove it: no use shown")
    few = mod.understanding_verdict(*runs_of(50, lambda i, arm: arm == "shown"), since=T0 - 2 * MIN)
    assert few["verdict"].startswith("not enough") and "p" not in few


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
