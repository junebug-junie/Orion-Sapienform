"""Reactions rise (orion/attention/reactions.py): what counts as one, the echo guards, and the way back to the first thought."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.attention import reactions as rx
from orion.attention.world_first import judge_candidate, rank_candidates
from orion.substrate.attention.scoring import open_loop_id
from orion.substrate.attention_broadcast import build_substrate_attention_frame

T0 = datetime(2026, 12, 20, tzinfo=timezone.utc)
MIN = timedelta(minutes=1)


def cited(organ, ref, parent, label="Juniper asked about the fan", *, at=T0, words="Does the fan rattle at night?", kind="attention_row", about=None):
    return rx.Cited(organ, ref, at, words, parent, kind, label, about)


def test_a_chain_is_followed_and_ends_at_two():
    first = cited("reverie", "reverie_question:1", "attention_row:a")
    second = cited("curiosity", "curiosity_run:2", "reverie_question:1", None, at=T0 + MIN, kind="reverie_question")
    third = cited("dream", "dream_day:3", "curiosity_run:2", None, at=T0 + 2 * MIN, kind="curiosity_run")
    got = rx.build_reactions([third, second, first])
    assert [(r.reaction_ref, r.depth, r.parent_ref, r.root_ref) for r in got.found] == [
        ("reverie_question:1", 1, "attention_row:a", "attention_row:a"), ("curiosity_run:2", 2, "reverie_question:1", "attention_row:a")]
    assert got.left_out == {"too_deep": 1}


def test_a_later_winner_that_was_a_reaction_is_traced_through_its_label():
    first = rx.build_reactions([cited("reverie", "reverie_question:1", "attention_row:a")]).found[0]
    answer = cited("curiosity", "curiosity_run:2", "attention_row:b", first.label, at=T0 + MIN)
    again = cited("reverie", "reverie_question:9", "attention_row:b", first.label, at=T0 + 2 * MIN)
    got = rx.build_reactions([cited("reverie", "reverie_question:1", "attention_row:a"), answer, again])
    assert (got.found[1].depth, got.found[1].root_ref) == (2, "attention_row:a")
    assert got.left_out == {"same_organ_again": 1}


def test_an_organ_speaks_once_about_a_thought_and_naming_the_first_one_too_starts_no_new_chain():
    many = [cited("reverie", f"reverie_question:{i}", "attention_row:a", at=T0 + i * MIN) for i in range(3)]
    got = rx.build_reactions(many)
    assert [r.reaction_ref for r in got.found] == ["reverie_question:0"] and got.left_out == {"same_organ_again": 2}
    dream = cited("dream", "dream_day:1", "reverie_question:0", None, at=T0 + 5 * MIN, kind="reverie_question")
    both = [cited("reading", "reading_turn:1", parent, label, at=T0 + 6 * MIN) for parent, label in (("dream_day:1", None), ("attention_row:a", "fan"))]
    got = rx.build_reactions([many[0], dream, *both])
    assert [r.depth for r in got.found] == [1, 2] and got.left_out == {"too_deep": 1}
    other = rx.build_reactions([many[0], cited("reverie", "reverie_question:7", "attention_row:b", at=T0 + MIN)])
    assert len(other.found) == 2  # another thought is another chain


def test_one_thought_in_many_rows_is_one_thought_for_two_hours():
    """The same loop wins in row after row, and is raised as an event of its own too. Another organ may still speak."""
    hour = timedelta(minutes=30)
    many = [cited("reverie", "reverie_question:0", "attention_row:a", about="loop1"),
            cited("reverie", "reverie_question:1", "attention_row:b", at=T0 + hour, about="loop1"),
            cited("reverie", "reverie_question:2", "attention_loop_raised:c", at=T0 + 3.9 * hour, kind="attention_loop_raised", about="loop1"),
            cited("dream", "dream_day:1", "attention_row:b", at=T0 + 2 * hour, about="loop1"),
            cited("dream", "dream_day:2", "reverie_question:0", None, at=T0 + 3 * hour, kind="reverie_question"),
            cited("reverie", "reverie_question:3", "attention_row:x", at=T0 + 4 * hour, about="loop2")]
    got = rx.build_reactions(many)
    assert [r.reaction_ref for r in got.found] == ["reverie_question:0", "dream_day:1", "reverie_question:3"]
    assert got.left_out == {"same_organ_again": 3}
    later = rx.build_reactions([*many, cited("reverie", "reverie_question:4", "attention_row:d", at=T0 + rx.ONE_THOUGHT_FOR, about="loop1")])
    assert later.found[-1].reaction_ref == "reverie_question:4" and later.found[-1].root_ref == "attention_row:d"


def test_chat_in_the_morning_and_chat_in_the_evening_are_two_thoughts():
    """Every chat win has the same attended_id, because its label is fixed."""
    from orion.attention.world_first import chat_candidate

    now = T0 + timedelta(days=8)
    label = lambda at: chat_candidate([at - MIN], now=at).label
    assert label(now) == label(now + timedelta(hours=11))
    same = open_loop_id(label(now))
    got = rx.build_reactions([cited("reverie", "reverie_question:am", "attention_row:am", at=now, about=same),
                              cited("reverie", "reverie_question:pm", "attention_row:pm", at=now + timedelta(hours=11), about=same)])
    assert len(got.found) == 2 and got.left_out == {}


@pytest.mark.parametrize("bad, why", [
    (cited("prime", "prime_thought:1", "attention_row:a"), "prime"),
    (cited("reverie", "r:1", "chat_turn:x", None), "cites_no_winner"),
    (cited("reverie", "r:1", "attention_row:b", "x [reaction 00000000]"), "cites_no_winner"),
    (cited("reverie", "r:1", "attention_row:a", words=" 12 "), "no_words")])
def test_what_is_not_a_reaction_is_counted_with_the_reason(bad, why):
    assert rx.build_reactions([bad]) == rx.Reactions((), {why: 1})


def test_only_a_delivered_objection_of_a_replicant_counts():
    def pair(n, stance, delivered):
        said = f"{stance}: the evidence is one day old. | focus f{n} | recorded"
        note = f"(act act_{n}) x answered Prime's focus f{n}: {stance}{', delivered' if delivered else ''}"
        return [{"event_id": f"replica_thought:{n}", "at": T0, "label": said, "verdict": stance, "related_refs": [f"focus:f{n}", f"act:mine{n}"]},
                {"event_id": f"replica_thought:{n}r", "at": T0, "label": note, "verdict": None, "related_refs": []}]
    rows = pair(1, "challenge", True) + pair(2, "support", True) + pair(3, "refuse", False)
    [r] = rx.build_reactions(rx.replica_objections(rows)).found
    assert (r.reaction_ref, r.parent_ref, r.organ, r.words) == ("replica_thought:1", "act:act_1", "curiosity.replica",
                                                               "challenge: the evidence is one day old.")


def test_a_citing_output_that_is_no_event_is_counted_and_not_passed_over():
    """A chat decision has no words to bring back. Dropped by the read alone, it would look as if nobody had answered."""
    said = {"organ": "chat", "reaction_ref": "thought_decision:1", "at": T0, "words": None, "parent_ref": "attention_row:a",
            "parent_kind": "attention_row", "parent_label": "the fan", "attended_id": "loop1", "stored": False}
    elsewhere = {**said, "reaction_ref": "thought_decision:2", "parent_label": None, "attended_id": None}
    assert rx.build_reactions(rx.cited_from_rows([said, elsewhere])) == rx.Reactions((), {"no_stored_event": 1, "cites_no_winner": 1})


def test_a_reply_sentence_nobody_can_read_is_counted_so_a_blind_lane_is_not_a_silent_one():
    woke = "woke: Prime's new focus f1 (act act_1) | "
    known = [{"label": woke + f"answered Prime's focus f1: {said}"} for said in ("support, delivered", "refuse", "no answer made (see notes)")]
    known.append({"label": woke + "failed: empty_llm_response"})
    answer = {"label": "challenge: the evidence is one day old. | focus f1 | recorded"}
    changed = {"label": woke + "replied to Prime on focus f1 with a challenge (sent)"}
    assert rx.replies_unread([*known, answer]) == 0 and rx.replies_unread([*known, answer, changed]) == 1
    assert rx.build_reactions([], unread=1).left_out == {"replica_reply_unread": 1}


def test_a_reaction_that_an_attention_row_says_has_won_does_not_win_again_after_a_restart():
    now = T0 + timedelta(days=8)
    links = [cited("reverie", "reverie_question:1", "attention_row:a", at=now - MIN)]
    [r] = rx.build_reactions(links).found
    assert judge_candidate(rx.reaction_candidate(rx.build_reactions(links), now=now)).eligible
    after = rx.reaction_candidate(rx.build_reactions(links, won=[r.short, None]), now=now)  # won is empty: a new process
    assert not judge_candidate(after).eligible and after.not_eligible_reason.startswith("each new reaction has won once: read ")


def test_how_often_reactions_may_come_before_a_long_spell_holds_them_back():
    """Both attention switches judge the same rate. A rare reaction is "unusual" and passes. From about 20 a week it is only "high"."""
    from orion.feeling.shift import held_back

    now = T0 + timedelta(days=8)

    def held(earlier):
        links = [cited("reverie", f"reverie_question:{i}", f"attention_row:{i}", at=now - timedelta(hours=6 * (i + 1))) for i in range(earlier)]
        v = judge_candidate(rx.reaction_candidate(rx.build_reactions([*links, cited("reverie", "reverie_question:now", "attention_row:now", at=now - MIN)]), now=now))
        assert v.eligible
        return held_back(rx.REACTION_SOURCE_ID, v.band, v.candidate.hunger)
    assert not held(0) and not held(4) and not held(15) and held(25)


def test_the_whole_ladder_of_the_reaction_source():
    """How many reactions a week put a fresh one in which band. Only "high" can be held back by a long spell. Evenly spread: an
    overlap of two in five minutes moves the lines a little."""
    now = T0 + timedelta(days=8)

    def verdict(n, *, fresh=True):
        step = timedelta(days=7) / (n + 1)
        ats = [now - step * (i + 1) for i in range(n - fresh)] + [now - MIN] * fresh
        links = [cited("reverie", f"reverie_question:{i}", f"attention_row:{i}", at=t) for i, t in enumerate(ats)]
        return judge_candidate(rx.reaction_candidate(rx.build_reactions(links), now=now))
    assert [(verdict(n).band, verdict(n).eligible) for n in (1, 20, 21, 202, 203)] == [
        ("unusual", True), ("unusual", True), ("high", True), ("high", True), ("usual", False)]
    for quiet in (verdict(5, fresh=False), judge_candidate(rx.reaction_candidate(rx.build_reactions([]), now=now))):
        assert (quiet.band, quiet.eligible, quiet.score) == ("quiet", False, 0.0) and quiet.reason.startswith("no new reaction: read nothing")


def test_the_candidate_wins_once_fades_and_adds_nothing_to_its_parent():
    now = T0 + timedelta(days=8)
    found = rx.build_reactions([cited("reverie", "reverie_question:old", "attention_row:o", at=T0 + timedelta(days=1)),
                                cited("reverie", "reverie_question:1", "attention_row:a", at=now - MIN)])
    c = rx.reaction_candidate(found, now=now)
    assert judge_candidate(c).eligible and c.evidence["root_ref"] == "attention_row:a" and c.evidence["words"] == "Does the fan rattle at night?"
    assert c.evidence_refs == [rx.REACTION_SOURCE_ID] and "attention_row" not in c.label
    spent = rx.reaction_candidate(found, now=now, won=["reverie_question:1"])
    assert not judge_candidate(spent).eligible and spent.evidence is None
    assert not judge_candidate(rx.reaction_candidate(found, now=now + 6 * MIN)).eligible
    unread = rx.reaction_candidate(None, now=now)
    assert unread.absent and unread.absent_reason == "reactions could not be read"
    assert not judge_candidate(rx.reaction_candidate(rx.Reactions(), now=now)).eligible


def test_the_winning_loop_carries_the_way_back_and_other_candidates_score_as_before():
    from orion.attention.world_first import reading_candidate

    now = T0 + timedelta(days=8)
    found = rx.build_reactions([cited("reverie", "reverie_question:1", "attention_row:a", at=now - MIN)])
    other = reading_candidate([], now=now)
    alone, both = rank_candidates([other]), rank_candidates([other, rx.reaction_candidate(found, now=now)])
    assert next(c for c in both.trace()["candidates"] if c["source_id"] == other.source_id) == alone.trace()["candidates"][0]
    frame = build_substrate_attention_frame(nodes=[], now=now, world_first=True, external_candidates=[other, rx.reaction_candidate(found, now=now)])
    [loop] = [x for x in frame.open_loops if x.id == frame.selected_action.open_loop_id]
    assert loop.provenance["world_evidence"]["parent_ref"] == "attention_row:a" and loop.id == open_loop_id(found.found[0].label)
