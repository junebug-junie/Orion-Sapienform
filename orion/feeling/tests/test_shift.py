"""One feeling from one sensor (orion/feeling/shift.py): when it is on, what it holds back, what it says, and that no run sees
it twice."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.feeling import shift as sh

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
MIN = timedelta(minutes=1)


def row(level, at, event_id=None):
    return {"event_id": event_id or f"arousal_transition:{level}:{at.isoformat()}", "occurred_at": at, "level": level}


def history(n=25, level="strained", minutes=lambda i: 10 + i % 10, then_after=30):
    """``n`` closed spells of ``level`` with idle between them, and where the next one may begin."""
    rows, at = [], T0
    for i in range(n):
        rows += [row(level, at), row("idle", at + minutes(i) * MIN)]
        at += (minutes(i) + then_after) * MIN
    return rows, at


def test_a_spell_is_a_feeling_only_past_its_usual_length_and_only_while_it_lasts():
    rows, start = history()
    rows.append(row("strained", start, "open"))
    [shift] = [s for s in map(lambda x: sh.shift_of(x, sh.spells(rows))[0], sh.spells(rows)) if s and s.spell.event_id == "open"]
    assert shift.usual_sec == 18 * 60 and shift.earlier_spells == 25  # nine in ten had ended by 18 minutes
    now = lambda m, level="strained": sh.feeling_now(rows, live_level=level, now=start + m * MIN)
    assert now(17).shift is None and now(17).why == "strained for no longer than usual"
    assert now(18).shift == shift
    # The stored rows alone never make a feeling: the reading must be fresh and agree.
    assert now(60, None).shift is None and now(60, "idle").shift is None
    rows.append(row("idle", start + 30 * MIN))
    assert sh.feeling_now(rows, live_level="strained", now=start + 40 * MIN).shift is None


def test_too_little_history_is_no_feeling_and_says_so():
    rows, start = history(n=19)
    found = sh.feeling_now([*rows, row("strained", start)], live_level="strained", now=start + 600 * MIN)
    assert found.shift is None and found.why == "19 earlier strained spells in 30 days, 20 needed"


def test_a_row_that_says_it_goes_on_starts_nothing_and_unknown_ends_a_spell():
    rows = [row("strained", T0, "a"), row("strained", T0 + MIN, "arousal_transition:strained:at:1"),
            row("unknown", T0 + 3 * MIN), row("strained", T0 + 4 * MIN, "c")]
    assert [(s.event_id, s.until, s.cut) for s in sh.spells(rows)] == [("a", T0 + 3 * MIN, False), ("c", None, False)]


@pytest.mark.parametrize("back", ["strained", "idle"])
def test_an_outage_cuts_a_spell_and_the_time_without_readings_is_nobodys_length(back):
    """The readings stop 5 minutes in and come back 10 hours later, at the same level or at another."""
    rows, start = history()
    late = start + 600 * MIN
    rows += [row("strained", start, "before"), row(back, late, "after") | {"after_gap": True}]
    before, after = sh.spells(rows)[-2:]
    assert (before.event_id, before.cut, after.event_id, after.since, after.until) == ("before", True, "after", late, None)
    # Nobody saw it cross its line, and its ten hours are no part of what is usual.
    assert "before" not in sh.shifts_by_event(rows, now=late + 600 * MIN)
    rows += [row("unknown", late + MIN), row("strained", late + 2 * MIN, "next")]
    assert sh.shift_of(sh.spells(rows)[-1], sh.spells(rows))[0].usual_sec == 18 * 60
    if back == "strained":  # the new spell counts from when the readings came back
        now = lambda m: sh.feeling_now(rows[:-2], live_level="strained", now=late + m * MIN).shift
        assert now(17) is None and now(18).spell.event_id == "after"


def test_the_line_and_the_words_never_change_once_a_spell_has_begun():
    rows, start = history()
    rows.append(row("strained", start, "open"))
    at_line = sh.shifts_by_event(rows, now=start + 18 * MIN)["open"]
    more, _ = history(n=30, minutes=lambda i: 90)
    later = rows + [row("idle", start + 40 * MIN)] + [{**r, "occurred_at": r["occurred_at"] + (start - T0) + 60 * MIN,
                                                      "event_id": r["event_id"] + "x"} for r in more]
    after = sh.shifts_by_event(later, now=start + timedelta(days=20))["open"]
    assert sh.shift_words(at_line) == sh.shift_words(after) == (
        "strained went on for more than 18 min; nine in ten of the 25 earlier strained spells in the 30 days before had ended by then")


def test_each_crossing_is_new_to_exactly_one_window():
    rows, start = history()
    shift = sh.shifts_by_event([*rows, row("strained", start, "open")], now=start + timedelta(hours=9))["open"]
    edges = [start + i * 6 * MIN for i in range(8)]
    seen = [sh.crossed_between([shift], a, b) for a, b in zip(edges, edges[1:])]
    assert [bool(s) for s in seen] == [False, False, True, False, False, False, False]


def _verdict(source, band, hunger=None):
    from orion.attention.world_first import CandidateVerdict
    return CandidateVerdict(SimpleNamespace(source_id=source, hunger=hunger, absent=False), True, "in", 0.95, band)


@pytest.mark.parametrize("level, held", [("strained", True), ("engaged", True), ("idle", False)])
def test_it_only_holds_back_what_is_merely_high_and_names_the_winner_without_it(level, held):
    from orion.attention.world_first import WorldFirstRanking
    from orion.prediction.alarm_nodes import ALARM_NODE_IDS

    alarm = sorted(ALARM_NODE_IDS)[0]
    rows, start = history(level=level) if level != "idle" else history(level="idle")
    if level == "idle":
        rows = [r | {"level": "engaged"} if i % 2 else r for i, r in enumerate(rows)]
    feeling = sh.feeling_now([*rows, row(level, start, "open")], live_level=level, now=start + 500 * MIN)
    assert feeling.shift is not None
    ranking = WorldFirstRanking(eligible=[_verdict("node:body", "high"), _verdict("world:reading", "unusual"), _verdict("world:chat", "high"),
                                          _verdict(alarm, "high"), _verdict("world:play", "high", hunger=0.4)])
    trace = sh.apply_to_ranking(ranking, feeling)
    left = [v.candidate.source_id for v in ranking.eligible]
    assert trace["winner_without"] == "node:body" and trace["on"] is held
    assert left == (["world:reading", "world:chat", alarm, "world:play"] if held else ["node:body", "world:reading", "world:chat", alarm, "world:play"])
    if held:
        [out] = ranking.ineligible
        assert not out.eligible and out.reason == f"held back: {level} for longer than usual, and this is only high for itself"


def test_a_camera_let_in_by_its_own_floor_is_not_held():
    from orion.schemas.attention_candidate import ATTENTION_MIN_BAND_BY_NODE_ID

    assert not any(sh.held_back(source, "high", None) for source in ATTENTION_MIN_BAND_BY_NODE_ID) and sh.held_back("node:body", "high", None)


def test_the_arms_are_near_even():
    arms = [sh.understanding_arm(f"chat_turn:{i}") for i in range(2000)]
    assert 0.45 < arms.count("shown") / 2000 < 0.55 and arms[7] == sh.understanding_arm("chat_turn:7")


def test_what_a_claim_was_told_is_read_back_from_its_own_label():
    """Through the real evidence text and the label's real limit, at the longest the words can be."""
    from orion.schemas.understanding import CITATION_LABEL_MAX
    from orion.understanding.evidence import evidence_text

    event = {"event_id": "e", "source_kind": "arousal_transition", "label": "strained", "verdict": None, "payload_json": {"to": "strained"}}
    words = sh.shift_words(sh.Shift(sh.Spell("strained", T0, None, "e"), 400 * 3600.0, 1234567))
    text = evidence_text(event, {"shift": words}).text
    assert len(text) <= CITATION_LABEL_MAX
    claim = lambda label, kind="arousal_transition": SimpleNamespace(citations=[SimpleNamespace(event_id="e", source_kind=kind, label=label)])
    assert sh.said_in_labels([claim(text)]) == {"e": words}
    assert sh.said_in_labels([claim(evidence_text(event).text), claim("a | b", "chat_turn"), claim(None)]) == {}
    assert sh.with_words({"b": {"prompt": "y"}}, {"e": words}) == {"b": {"prompt": "y"}, "e": {"shift": words}}


def test_nothing_here_scores_a_feeling_as_good_or_bad():
    import inspect

    source = inspect.getsource(sh).lower()
    assert not any(word in source for word in ("valence", "core_affect", "orion.schemas.feeling", "orion.feeling.reducer"))
