"""experience.py: the one-roam summary. Every number is worked out by hand from the rows below."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from orion.embodiment.roam.experience import roam_label, roam_summary

T0 = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def seg(n, *, dur=20, share=1.0, shift=10.0, stuck=0, escapes=0, ended=None, **over):
    row = dict(segment_id=f"seg-{n}", roam_id="roam-1", lease_id="window:juniper:1", seq_no=n, started_by="orion",
               intent="find the door", why="I want to see the hall", correlation_id="c1",
               started_at=T0 + timedelta(seconds=20 * n), ended_at=T0 + timedelta(seconds=20 * n + dur),
               trace=[[0, 150, 150, 80, 10, 0], [250, 150, 150, 40, 10, 0], [500, 150, 150, 40, 10, 0]], events=[],
               driven_share=share, shift_px_total=shift, stuck_count=stuck, escapes=escapes,
               roam_ended_reason=ended)
    row.update(over)
    return row


def dec(n, *, by="kev", chosen="left", outcome="chose", place="p1", new=False, things=("door",)):
    return dict(decision_id=f"d{n}", roam_id="roam-1", decided_at=(T0 + timedelta(seconds=3 * n)).isoformat(),
                chosen_by=by, chosen=chosen if by == "kev" else None, outcome=outcome, place_id=place,
                place_is_new=new, timings_ms={"fetch": 90.0, "save_place": 4.0} if place else {"fetch": 90.0},
                options=[{"option_id": "left", "summary": "x", "things": list(things)},
                         {"option_id": "hold", "summary": "y", "things": []}])


def test_summary_of_three_segments_and_four_decisions():
    segments = [seg(1, share=0.5, shift=20.5, stuck=1, escapes=1), seg(0),
                seg(2, dur=10, share=0.0, shift=0.0, ended="stuck", stuck=2, escapes=2)]
    decisions = [dec(1, new=True), dec(2, chosen="ahead", things=("chair", "door")),
                 dec(3, by="reflex_only", outcome="kev_down", place=None, things=()),
                 dec(4, place="p2", new=True, things=("plant",))]
    s = roam_summary(segments, decisions)
    assert s["roam_id"] == "roam-1" and s["started_by"] == "orion" and s["intent"] == "find the door"
    assert s["segment_ids"] == ["seg-0", "seg-1", "seg-2"] and s["segments_missing"] == 0
    assert s["decision_ids"] == ["d1", "d2", "d3", "d4"]
    # First start T0, last end T0 + 40 + 10.
    assert s["duration_s"] == 50.0
    # Driven: 20*1.0 + 20*0.5 + 10*0.0 = 30 s of 50 s.
    assert s["driven_share"] == 0.6
    assert s["shift_px_total"] == 30.5 and s["stuck_count"] == 3 and s["escapes"] == 3
    # Each trace: 0.25 s at 0.8 then 0.25 s at 0.4 -> mean 0.6.
    assert s["free_ahead_mean"] == 0.6
    assert s["ended_reason"] == "stuck"
    assert s["kev_choices"] == {"left": 2, "ahead": 1} and s["reflex_only"] == {"kev_down": 1}
    assert s["places_new"] == 2 and s["places_known"] == 0 and "p1" not in str(s)
    assert s["things_seen"] == ["door", "chair", "plant"]
    label = roam_label(s)
    assert label == ("I chose to roam for 50 s (find the door); ended: stuck; motors on 60% of the time, camera shift 30.5 px; "
                     "stuck 3 times, 3 escapes; the car steered itself: 4 looks, Kev picked the way 3 times; 2 new places, 0 known; "
                     "saw door, chair, plant")
    assert "moved" not in label and "drove" not in label


def test_the_free_floor_mean_leaves_out_samples_with_no_fresh_frame():
    trace = [[0, 150, 150, 80, 10, 0], [250, 150, 150, -1, 10, 0], [500, 150, 150, 40, 10, 0], [750, 0, 0, 0, 0, 3]]
    assert roam_summary([seg(0, trace=trace)])["free_ahead_mean"] == 0.6
    blind = [[0, 150, 150, -1, 10, 0], [250, 150, 150, -1, 10, 0]]
    assert roam_summary([seg(0, trace=blind)])["free_ahead_mean"] is None


def test_a_place_seen_before_is_known_not_new():
    s = roam_summary([seg(0, ended="time_up")], [dec(1, place="p9", new=False), dec(2, place="p9", new=False)])
    assert s["places_new"] == 0 and s["places_known"] == 1


def test_a_roam_with_no_decisions_says_so_and_invents_nothing():
    s = roam_summary([seg(0, ended="rc_takeover", started_by="juniper", why=None)], [])
    assert s["decision_ids"] == [] and s["kev_choices"] == {} and s["things_seen"] == [] and s["places_new"] == 0
    label = roam_label(s)
    assert label.startswith("Juniper started a roam of my car for 20 s (find the door)")
    assert "the planner stored no looks" in label and "; ended: rc takeover; motors" in label


def test_a_missing_segment_is_counted_and_a_missing_end_is_said():
    s = roam_summary([seg(0), seg(2)], [])
    assert s["segments_missing"] == 1 and s["ended_reason"] is None
    assert "; no end recorded; " in roam_label(s)
    assert "; 1 stretch of it not stored when this was written; motors on" in roam_label(s)
    assert "not stored" not in roam_label(roam_summary([seg(0), seg(1)]))


def test_nothing_new_and_a_place_memory_that_was_down_read_differently():
    known = roam_summary([seg(0, ended="time_up")], [dec(1, place="p9")])
    assert known["places_unsaved"] == 0 and "0 new places, 1 known; saw" in roam_label(known)
    lost = roam_summary([seg(0, ended="time_up")], [dict(dec(1, new=True), timings_ms={"fetch": 90.0}), dec(2)])
    assert lost["places_unsaved"] == 1
    assert "1 new place, 0 known; place memory not confirmed saved on 1 look; saw" in roam_label(lost)
    blind = roam_summary([seg(0, ended="time_up")], [dec(1, by="reflex_only", outcome="vision_down", place=None, things=())])
    assert blind["reflex_only"] == {"vision_down": 1} and "Kev picked the way 0 times; no place was read" in roam_label(blind)


def test_every_intent_wording_is_kept_in_order():
    s = roam_summary([seg(0), seg(1, intent="go back to Juniper", ended="stopped_by_orion")], [])
    assert s["intent"] == "find the door" and s["intents"] == ["find the door", "go back to Juniper"]


def test_rows_from_the_database_as_json_text_work_too():
    row = seg(0, ended="time_up")
    row["trace"], row["events"] = json.dumps(row["trace"]), json.dumps(row["events"])
    row["started_at"], row["ended_at"] = row["started_at"].isoformat(), row["ended_at"].isoformat()
    d = dec(1)
    d["options"] = json.dumps(d["options"])
    s = roam_summary([row], [d])
    assert s["duration_s"] == 20.0 and s["free_ahead_mean"] == 0.6 and s["things_seen"] == ["door"]


def test_no_segments_is_no_summary():
    assert roam_summary([], [dec(1)]) is None


def test_a_roam_cut_by_a_crash_says_its_end_was_not_seen():
    """The closing segment the Pi writes at its next start: no time, no trace, end_not_observed."""
    def closing(n):
        return seg(n, dur=0, share=0.0, shift=0.0, ended="runtime_restart", trace=[],
                   events=[[0, "end_not_observed", "the runtime restarted during the roam"]])
    later = roam_summary([seg(0), closing(1)])
    assert later["end_observed"] is False and later["duration_s"] == 20.0 and later["driven_share"] == 1.0
    assert roam_label(later).startswith("I chose to roam for at least 20 s (find the door); the end was not seen: ")
    assert "the end was not seen: the car's program stopped in the middle of the roam; motors on 100%" in roam_label(later)
    first = roam_label(roam_summary([closing(0)]))
    assert first.startswith("I chose to roam for an unknown time") and "motor time not recorded" in first
    assert "0 s" not in first
    assert roam_summary([seg(0, ended="stuck")])["end_observed"] is True


def test_a_camera_shift_nobody_measured_is_not_told_as_zero():
    unmeasured = [[0, 150, 150, 80, -1, 0], [250, 150, 150, 80, -1, 0]]
    s = roam_summary([seg(0, shift=0.0, ended="camera_blind", trace=unmeasured)])
    assert s["shift_px_total"] is None and "camera shift not measured" in roam_label(s)
    still = roam_summary([seg(0, shift=0.0, ended="stuck", trace=[[0, 150, 150, 80, 0, 0], [250, 150, 150, 80, 0, 0]])])
    assert still["shift_px_total"] == 0.0 and "camera shift 0 px" in roam_label(still)


def test_a_long_busy_roam_still_says_how_it_ended():
    from orion.schemas.temporal_self import LABEL_MAX

    things = ("person", "door", "screen", "laptop", "keyboard", "whiteboard", "backpack", "guitar")
    refused = [[n, "steer_refused", 3.4] for n in range(3)]
    segments = [seg(0, intent="see what is behind the desk", stuck=2, escapes=2),
                seg(15, intent="see what is behind the desk", ended="stopped_by_orion", events=refused)]
    decisions = [dict(dec(n, place=f"p{n}", new=n < 14, things=things), timings_ms={}) for n in range(90)]
    label = roam_label(roam_summary(segments, decisions))
    assert "ended: stopped by orion" in label[:LABEL_MAX]


# ------------------------------------------------------------------ the house map
def sure(n, value, **over):
    return dict(dec(n), place_sure=value, **over)


def said(decisions):
    return roam_label(roam_summary([seg(0, ended="time_up")], decisions))


def test_being_lost_is_told_from_three_looks_on_and_being_found_once():
    two = [sure(1, True), sure(2, False), sure(3, False), sure(4, True), sure(5, False)]
    assert roam_summary([seg(0)], two)["lost"] == [] and "did not know" not in said(two)
    # A row that does not say (the camera was down) stands between two unsure looks and ends nothing.
    looks = [sure(1, True), sure(2, False), sure(3, False), dec(4, by="reflex_only", outcome="vision_down", place=None),
             sure(5, False), sure(6, True), sure(7, True)]
    assert roam_summary([seg(0)], looks)["lost"] == [
        {"looks": 3, "from_decision_id": "d2", "found_decision_id": "d6"}]
    assert "; the car did not know where it was for 3 looks, then knew again; " in said(looks)
    assert "for 4 looks, and did not find out" in said([sure(n, False) for n in range(4)])
    twice = [sure(n, n in (3, 7)) for n in range(8)]
    assert "for 6 looks (2 times), then knew again" in said(twice) and said(twice).count("did not know") == 1


def test_a_refused_place_is_counted_and_not_named():
    refused = dict(dec(2, place=None, things=()), place_refused=True, place_sure=None)
    assert roam_summary([seg(0)], [refused])["looks_in_refused_places"] == 1
    assert "; 1 look in a place I refused, not described" in said([refused])
    assert "no place was read" not in said([refused])
    assert "0 new places, 1 known; 1 look in a place I refused" in said([dec(1), refused])


def test_the_end_of_the_map_is_told_on_the_roam_that_found_it_only():
    line = "my house map stopped: its time ran out and no verdict was made"
    assert line in said([dict(dec(1), map_state="ended_now"), dict(dec(2), map_state="ended_now")])
    assert line not in said([dict(dec(1), map_state="ended")]) and line not in said([dict(dec(1), map_state="writing")])


def test_a_roam_older_than_the_map_reads_as_before():
    old = [dec(1, new=True), dec(2)]
    empty = [dict(d, place_sure=None, place_refused=None, map_state=None) for d in old]
    assert said(old) == said(empty) == (
        "I chose to roam for 20 s (find the door); ended: time up; motors on 100% of the time, camera shift 10 px; "
        "the car steered itself: 2 looks, Kev picked the way 2 times; 1 new place, 0 known; saw door")
    assert roam_summary([seg(0)], empty)["lost"] is None


def test_being_lost_and_the_end_of_the_map_survive_the_cut_of_a_long_line():
    from orion.schemas.temporal_self import LABEL_MAX

    looks = [dict(sure(n, False), map_state="ended_now") for n in range(90)]
    label = roam_label(roam_summary([seg(0, intent="see what is behind the desk", stuck=2, escapes=2),
                                     seg(15, intent="see what is behind the desk", ended="stopped_by_orion")], looks))
    assert "my house map stopped" in label[:LABEL_MAX - 1] and "and did not find out" in label[:LABEL_MAX - 1]
