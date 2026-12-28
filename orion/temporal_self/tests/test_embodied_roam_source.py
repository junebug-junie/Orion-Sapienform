"""embodied_roam: one Temporal Self event per ended free roam, built from its stored segments and decisions."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import get_args

import pytest

from orion.embodiment.roam.experience import ROAM_CUT_REASONS
from orion.schemas.physical_body_roam import RoamEndReason
from orion.schemas.temporal_self import LABEL_MAX, TemporalNowItemV1, TemporalSourceKind
from orion.temporal_self import sources as S
from orion.temporal_self.arcs import AVAILABLE_AT_KINDS, CONTEXT_KINDS, event_available_at
from orion.temporal_self.catchup import EPISODE_KINDS
from orion.temporal_self.now import MAGNITUDE_RULES, magnitude, now_label

T = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def _seg(seq, *, last=None, stuck=0, share=0.8, **over):
    start = T + timedelta(seconds=20 * seq)
    row = {"segment_id": f"seg-{seq}", "roam_id": "roam-1", "lease_id": "window:juniper:1", "seq_no": seq,
           "started_by": "orion", "intent": "find the door", "why": "I want to see the hall",
           "correlation_id": "corr-1", "started_at": start.isoformat(), "ended_at": (start + timedelta(seconds=20)).isoformat(),
           "trace": [[0, 150, 150, 80, 30, 1], [1000, 150, 150, 60, 30, 1], [2000, 0, 0, 60, 0, 1]], "events": [],
           "driven_share": share, "shift_px_total": 40.0, "stuck_count": stuck, "escapes": stuck,
           "roam_ended_reason": last}
    row.update(over)
    return row


def _dec(n, *, by="kev", chosen="left", outcome="chose", place="p1", new=False, things=("door",)):
    return {"decision_id": f"brd-{n}", "decided_at": (T + timedelta(seconds=3 * n)).isoformat(), "chosen_by": by,
            "chosen": chosen if by == "kev" else None, "outcome": outcome, "place_id": place, "place_is_new": new,
            "timings_ms": {"save_place": 4.0} if place else {},
            "options": [{"option_id": "left", "things": list(things)}, {"option_id": "hold", "things": []}]}


def _row(segments, decisions, stored=T + timedelta(seconds=45)):
    return {"roam_id": "roam-1", "stored_at": stored, "segments": segments, "decisions": decisions}


def test_one_event_carries_the_roams_numbers_and_ids():
    ev = S.embodied_roam(_row([_seg(1, last="time_up", stuck=1), _seg(0)],
                              [_dec(1, new=True), _dec(2), _dec(3, by="reflex_only", outcome="kev_down", place=None)]))
    assert ev is not None and ev.source_kind == "embodied_roam" and ev.event_id == "embodied_roam:roam-1"
    assert (ev.source_table, ev.source_ref, ev.correlation_id, ev.verdict) == ("embodied_roam_segment", "roam-1", "corr-1", "time_up")
    assert ev.occurred_at == T and ev.ended_at == T + timedelta(seconds=40)
    p = ev.payload
    assert p["segment_ids"] == ["seg-0", "seg-1"] and p["decision_ids"] == ["brd-1", "brd-2", "brd-3"]
    assert (p["duration_s"], p["stuck_count"], p["escapes"], p["ended_reason"]) == (40.0, 1, 1, "time_up")
    assert p["kev_choices"] == {"left": 2} and p["reflex_only"] == {"kev_down": 1}
    assert p["places_new"] == ["p1"] and p["things_seen"] == ["door"] and p["segments_missing"] == 0
    assert p["available_at"] == (T + timedelta(seconds=45)).isoformat()
    # Every clause of the label is one of those numbers or words.
    assert ev.label == ("I chose to roam for 40 s (find the door); ended: time up; motors on 80% of the time, camera shift 80 px; "
                        "stuck 1 time, 1 escape; the car steered itself: 3 looks, Kev picked the way 2 times; 1 new place, 0 known; saw door")
    assert len(ev.label) <= LABEL_MAX
    TemporalNowItemV1.model_fields  # the kind is a legal now item kind
    assert "embodied_roam" in get_args(TemporalSourceKind)


def test_steers_the_car_refused_are_told_beside_the_choices():
    refused = [[500, "steer_refused", -4.2], [900, "steer_applied", [0.3, "slow"]], [1500, "steer_refused", 3.4]]
    ev = S.embodied_roam(_row([_seg(0), _seg(1, last="time_up", events=refused)], [_dec(1), _dec(2), _dec(3)]))
    assert ev.payload["steers_refused"] == 2
    assert "3 looks, Kev picked the way 3 times; the car refused 2 steers;" in ev.label


def test_the_database_hands_json_text_or_lists_alike():
    as_lists = S.embodied_roam(_row([_seg(0, last="stuck")], [_dec(1)]))
    as_text = S.embodied_roam(_row(json.dumps([_seg(0, last="stuck")]), json.dumps([_dec(1)])))
    assert as_lists is not None and as_text is not None and as_lists.label == as_text.label


def test_a_roam_with_no_planner_rows_says_so_and_invents_nothing():
    ev = S.embodied_roam(_row([_seg(0, last="stopped_by_juniper", started_by="juniper")], []))
    assert "the planner stored no looks" in ev.label and ev.label.startswith("Juniper started a roam of my car")
    assert ev.payload["decision_ids"] == [] and ev.payload["things_seen"] == [] and ev.payload["places_new"] == []
    assert "saw" not in ev.label and "place" not in ev.label


def test_no_segments_no_event():
    assert S.embodied_roam(_row([], [_dec(1)])) is None
    assert S.embodied_roam(_row(None, None)) is None


def test_a_pi_clock_ahead_of_athena_is_clamped_to_stored_at():
    stored = T - timedelta(seconds=5)
    ev = S.embodied_roam(_row([_seg(0, last="time_up")], [], stored=stored))
    assert ev.occurred_at == stored and ev.ended_at == stored


def test_kind_is_registered_where_a_context_kind_must_be():
    assert "embodied_roam" not in CONTEXT_KINDS and "embodied_roam" in AVAILABLE_AT_KINDS
    assert "embodied_roam" in EPISODE_KINDS and "embodied_roam" in S.ADAPTERS
    assert "embodied_roam" not in S.EXPERIENCE_ONLY_KINDS
    ev = S.embodied_roam(_row([_seg(0, last="time_up")], [], stored=T + timedelta(hours=2)))
    assert ev.subject_ref == "roam:window:juniper:1"
    assert event_available_at(ev) == T + timedelta(hours=2)  # read in the window it was stored in


def test_magnitude_rule():
    assert "roam_magnitude" in MAGNITUDE_RULES

    def mag(**p):
        return magnitude("roam_magnitude", {"payload": p})

    assert mag(ended_reason="fault", driven_share=0.5) == 3.0
    assert mag(ended_reason="time_up", stuck_count=2, driven_share=0.5) == 2.0
    assert mag(ended_reason="time_up", stuck_count=0, driven_share=0.5) == 1.0
    assert mag(ended_reason="stopped_by_juniper", stuck_count=0, driven_share=0.0) is None
    assert mag() is None


def test_cut_reasons_are_real_end_reasons():
    assert ROAM_CUT_REASONS <= set(get_args(RoamEndReason))


def test_fallback_now_label_says_only_how_it_ended():
    assert now_label("embodied_roam", None, None, {"ended_reason": "time_up"}) == "car roam ended: time up"
    assert now_label("embodied_roam", None, None, {}) == "car roam with no end recorded"
