"""Prime's catch-up, pure (orion/temporal_self/catchup.py; design 2026-12-11-prime-wake-nod, patch 1)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import get_args

from orion.schemas.temporal_self import CATCHUP_FRAME_BEATS, TemporalSourceKind
from orion.temporal_self import catchup as C

T0 = datetime(2026, 12, 11, 21, 15, tzinfo=timezone.utc)
SINCE, AS_OF = T0 - timedelta(minutes=1), T0 + timedelta(seconds=15)


def row(eid, sec, kind="memory_episode", *, stored=None, closed=False, **payload):
    at = T0 + timedelta(seconds=sec)
    return {"event_id": eid, "source_kind": kind, "occurred_at": at, "closed": closed,
            "ingested_at": T0 + timedelta(seconds=sec if stored is None else stored), "payload": payload,
            "label": eid, "verdict": None, "source_ref": f"ref-{eid}"}


def build(rows, counts=None, *, lived_shown=None, as_of=AS_OF):
    plan = C.plan_stretch(rows, lived_shown=lived_shown)
    return C.build_catchup(plan, {r["event_id"]: r for r in rows}, counts or {}, since=SINCE, as_of=as_of)


def test_every_source_kind_is_in_exactly_one_list():
    """A new kind must be sorted on purpose: unlisted never quietly becomes a number."""
    for kind in get_args(TemporalSourceKind):
        homes = [n for n, s in (("episode", C.EPISODE_KINDS), ("sensing", C.SENSING_KINDS),
                                ("excluded", C.EXCLUDED_KINDS)) if kind in s]
        assert len(homes) == 1, f"{kind} is in {homes or 'no list'}; sort it in orion/temporal_self/catchup.py"
    assert C.EPISODE_KINDS | C.SENSING_KINDS | C.EXCLUDED_KINDS <= set(get_args(TemporalSourceKind))


def test_a_curiosity_run_is_a_beat_only_when_it_moved_or_formed_something():
    assert C.is_episode(row("a", 0, "curiosity_run", n_moved=1, n_formed=0))
    assert not C.is_episode(row("b", 0, "curiosity_run", n_moved=0, n_formed=0))
    assert not C.is_episode(row("c", 0, "curiosity_run"))
    assert not C.is_episode(row("d", 0, "vision_percept"))


def test_the_fifteen_second_stretch_comes_back_in_order_with_its_holes():
    """Juniper's test: the oven, the blow, the rug, the dog, then five seconds with only camera rows."""
    rows = [row("rug", 3), row("dog", 5, "embodied_action"), row("oven", 0), row("blow", 1, "embodied_body_event")]
    last = (T0 + timedelta(seconds=5), AS_OF)
    page = build(rows, {last: {"sensing": {"vision_percept": 14, "attention_row": 3}, "already_read": 0,
                               "last_sensing": T0 + timedelta(seconds=10)}})
    assert [e.episode_id for e in page.episodes] == ["oven", "blow", "rug", "dog"]
    assert [(g.seconds, g.sensing) for g in page.gaps] == [
        (1, {}), (2, {}), (2, {}), (5, {"attention_row": 3, "vision_percept": 14})]
    assert page.remaining == 0 and page.latest.episode_id == "dog" and not any(e.late for e in page.episodes)


def test_a_quiet_tick_adds_no_trailing_gap():
    assert build([row("a", 0)]).gaps == []
    empty = build([])
    assert empty.episodes == [] and empty.gaps == [] and empty.latest is None


def test_a_beat_stored_after_a_later_lived_one_is_marked_late_and_keeps_its_lived_place():
    page = build([row("b", 5, stored=6), row("a", 1, stored=9)])
    assert [(e.episode_id, e.late) for e in page.episodes] == [("a", True), ("b", False)]
    # Late against what an earlier thought was shown, too.
    page = build([row("a", 1, stored=9)], lived_shown=T0 + timedelta(seconds=4))
    assert page.episodes[0].late


def test_a_revised_beat_says_revised_not_late():
    page = build([row("drive", 1, "embodied_action", stored=9, supersedes=[{"label": "old"}]), row("b", 5)])
    e = page.episodes[0]
    assert e.revised and not e.late and e.text.startswith("revised:")


def test_two_beats_of_one_organ_both_stay_and_the_thirteenth_waits():
    rows = [row(f"e{i:02d}", i) for i in range(13)]
    page = build(rows)
    assert len(page.episodes) == CATCHUP_FRAME_BEATS == 12 and page.remaining == 1
    assert page.latest.episode_id == "e12"  # the count names the latest, listed or not
    # No gap after the last one shown: the next unread beat is there, and gets it.
    assert page.gaps[-1].to_at == page.episodes[-1].at


def test_the_gap_since_the_last_thing_read_is_told():
    page = build([row("a", 600)], lived_shown=T0, as_of=T0 + timedelta(seconds=601))
    assert [(g.from_at, g.seconds) for g in page.gaps] == [(T0, 600)]


def test_review_rounds_collapse_over_read_and_unread_together():
    r1 = row("rb:1", 0, "body_change_review", pr_number=7, round_index=1)
    r2 = row("rb:2", 5, "body_change_review", pr_number=7, round_index=2)
    assert [e.episode_id for e in build([r1, r2]).episodes] == ["rb:2"]
    # Once the later round was read, the earlier one does not come back as a new beat.
    assert build([r1, {**r2, "closed": True}]).episodes == []
    # A later round after the earlier was read is a new beat.
    assert [e.episode_id for e in build([{**r1, "closed": True}, r2]).episodes] == ["rb:2"]


def test_a_reader_gets_only_the_newer_kinds_it_says_it_knows():
    assert C.ASKED_FOR_KINDS <= C.EPISODE_KINDS
    assert C.kinds_for(None) == C.kinds_for("") == C.kinds_for("nonsense") == C.EPISODE_KINDS - C.ASKED_FOR_KINDS
    knows = ",".join(C.ASKED_FOR_KINDS)
    assert C.kinds_for(knows) == C.EPISODE_KINDS - {"feeling_noticed"}
    assert C.kinds_for(knows, feelings_noticed=True) == C.EPISODE_KINDS - {"feeling_transition"}


def test_one_feeling_gives_one_line_and_the_switch_says_which():
    """Off: the change is the line, as before. On: it is counted, and only a noticed feeling that somebody met is the line."""
    for on in (False, True):
        episodes, counted = C.kinds_for("feeling_noticed", feelings_noticed=on), C.sensing_for(feelings_noticed=on)
        assert not episodes & counted
        assert ("feeling_noticed" in episodes, "feeling_transition" in episodes, "feeling_transition" in counted) == (on, not on, on)
    # An older orion-mind loses no page over it.
    assert "feeling_noticed" not in C.kinds_for("", feelings_noticed=True)
    met = row("feeling_noticed:a", 1, "feeling_noticed", reached=[{"where": "run", "turn_id": "t"}])
    missed = row("feeling_noticed:b", 2, "feeling_noticed", reached=[])
    page = build([met, missed])
    assert [e.episode_id for e in page.episodes] == ["feeling_noticed:a"] and page.remaining == 0


def test_switched_off_the_changes_of_the_days_it_was_on_stay_out():
    """They were stored without a daily limit, to be counted: a month of them would fill the list."""
    late_evening = datetime(2026, 12, 12, 5, 0, tzinfo=timezone.utc)    # still the 11th in Denver
    rows = [{**row("on", 0, "feeling_transition"), "occurred_at": late_evening}, row("other", 0),
            {**row("off", 0, "feeling_transition"), "occurred_at": late_evening + timedelta(hours=4)}]
    assert [r["event_id"] for r in C.without_uncounted_days(rows, {"2026-12-11"}, "America/Denver")] == ["other", "off"]
    assert C.without_uncounted_days(rows, set(), "America/Denver") == rows
