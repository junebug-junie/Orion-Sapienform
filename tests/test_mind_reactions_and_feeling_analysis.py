"""The removal check reads what the switches store (scripts/analysis/mind_reactions_and_feeling.py)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.feeling.shift import Shift, Spell, understanding_arm
from scripts.analysis import mind_reactions_and_feeling as mod

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
MIN = timedelta(minutes=1)
SHIFT = Shift(Spell("strained", T0, T0 + 60 * MIN, "arousal_transition:open"), 600.0, 25)


def cand(source, band, eligible=True, **more):
    return {"source_id": source, "band": band, "eligible": eligible, **more}


def test_the_replay_uses_the_live_rule_and_only_while_the_feeling_lasts():
    contest = {"winner": "node:body", "candidates": [cand("node:body", "high"), cand("world:reading", "unusual"), cand("x", "quiet", False)]}
    rows = [{"at": (T0 + m * MIN).isoformat(), "contest": contest} for m in (5, 20, 70)]
    assert mod.replayed_ticks(rows, [SHIFT]) == [(False, "node:body", "node:body"), (True, "world:reading", "node:body"),
                                                 (False, "node:body", "node:body")]


def test_a_stored_tick_is_read_from_what_the_contest_wrote():
    from orion.attention.world_first import WorldFirstRanking
    from orion.feeling.shift import FeelingNow, apply_to_ranking

    ranking = WorldFirstRanking()
    felt = apply_to_ranking(ranking, FeelingNow(SHIFT, "strained for longer than usual"))
    assert mod.stored_ticks([{"at": "x", "contest": {**ranking.trace(), "feeling": felt}}, {"at": "x", "contest": ranking.trace()}]) == [
        (True, None, None)]


def test_the_verdict_removes_what_is_always_on_and_what_changes_nothing():
    on, moved, off = (True, "a", "a"), (True, "b", "a"), (False, "a", "a")
    assert mod.attention_verdict([on] * 5)["verdict"].startswith("not enough")
    assert mod.attention_verdict([moved] * 100 + [off] * 50)["verdict"].startswith("remove it: it is on for half")
    assert mod.attention_verdict([on] * 100 + [off] * 900)["verdict"] == "remove it: it never changed the winner"
    assert mod.attention_verdict([on] * 99 + [moved] + [off] * 900)["verdict"] == "it changes who wins"


def test_the_picture_is_judged_by_arm_and_only_where_there_was_something_to_show():
    def version(i, cites):
        return {"at": (T0 + 12 * MIN).isoformat(), "before": (T0 + 5 * MIN).isoformat(), "trigger_ref": f"chat_turn:{i}",
                "cited": ["arousal_transition:open"] if cites else None}
    shifts = {"arousal_transition:open": SHIFT}
    used = [version(i, understanding_arm(f"chat_turn:{i}") == "shown") for i in range(100)]
    got = mod.understanding_verdict(used, shifts, since=T0)
    assert got["held_back"]["cited_it"] == 0 and got["verdict"] == "the picture uses it"
    assert mod.understanding_verdict([version(i, False) for i in range(100)], shifts, since=T0)["verdict"].startswith("remove it")
    late = [{**v, "before": (T0 + 11 * MIN).isoformat()} for v in used]
    assert mod.understanding_verdict(late, shifts, since=T0)["shown"]["runs"] == 0


def test_a_reaction_that_won_for_many_ticks_is_one_line():
    e = {"kind": "reaction", "reaction_ref": "reverie_question:1", "organ": "reverie", "depth": 1, "parent_ref": "attention_row:a", "root_ref": "attention_row:a"}
    assert mod.reaction_wins([{"at": "t1", "evidence": e}, {"at": "t2", "evidence": e}, {"at": "t3", "evidence": {"kind": "chat"}}]) == [
        {"won_at": "t1", "reaction_ref": "reverie_question:1", "organ": "reverie", "depth": 1, "parent_ref": "attention_row:a", "root_ref": "attention_row:a"}]
