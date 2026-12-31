"""Free roam through the real loop: Runtime.step + the REAL firmware core (obp_sim) + a fake clock + a fake
Retina. No hardware, no network, no bus.

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime

import pytest

from app import roam as roam_mod
from app.roam import Inbox, RoamConfig, RoamDriver
from app.session import SessionConfig
from app.store import BodyStore
from orion.schemas.physical_body_roam import (
    PhysicalBodyOperatorReplyV1, PhysicalBodyRoamSegmentV1, PhysicalBodyRoamStatusV1,
)
from p6 import Rig
from sim import SimTransport, build_sim


@pytest.fixture(scope="session")
def sim_exe(tmp_path_factory):
    return build_sim(tmp_path_factory.mktemp("sim_roam"))


@pytest.fixture
def rig(sim_exe):
    r = Rig(sim_exe)
    yield r
    r.kill()


class V20Sim(SimTransport):
    """A car that still runs firmware v2.0: the boot and hello lines say so."""

    def read_lines(self, timeout_s: float) -> list[str]:
        return [line.replace("fw=v2.2", "fw=v2.0").replace("orion-body-uno v2.2", "orion-body-uno v2.0")
                for line in super().read_lines(timeout_s)]


def seqs(rig) -> list[int]:
    return [int(line.split()[2]) for line in rig.motor_lines()]


def speeds(rig) -> list[tuple[int, int]]:
    return [(int(line.split()[4]), int(line.split()[5])) for line in rig.motor_lines()]


def assert_ended(rig, reason: str, *, link_up: bool = True, status: bool = True) -> list[dict]:
    """Every end: motors told to stop, the roam gone, the last segment carries the reason, a status says
    phase ended, and no motor line follows by itself."""
    drv = rig.rt.roam
    assert drv.run is None and drv.ended is not None and drv.ended.reason == reason, drv.ended
    assert rig.rt.tracker.active is None
    segs = rig.segments()
    assert segs, "the last segment is always queued"
    for seg in segs:
        PhysicalBodyRoamSegmentV1.model_validate(seg)
    assert [s["roam_ended_reason"] for s in segs] == [None] * (len(segs) - 1) + [reason]
    assert segs[-1]["events"][-1][1] == "ended"
    if status:
        ended = [s for s in rig.statuses() if s["phase"] == "ended"]
        assert ended and ended[-1]["ended_reason"] == reason and (ended[-1]["left"], ended[-1]["right"]) == (0, 0)
    raw = rig.tr.raw_written
    if link_up and rig.motor_lines():
        last_m = max(i for i, line in enumerate(raw) if line.startswith("m "))
        assert "stop" in raw[last_m + 1:], "a stop line follows the last motor line"
        n = len(rig.motor_lines())
        rig.run(1.5)
        assert len(rig.motor_lines()) == n, "an ended roam never sends another motor line by itself"
    return segs


# ------------------------------------------------------------------ the window
def test_no_motor_line_with_the_window_closed(rig):
    """Acceptance check 1: window closed -> a roam start is refused with a reason, nothing reaches the Uno."""
    rig.boot()
    st = rig.roam_req("start", lease_id="window:juniper:0000", intent="look around", why="curious")
    assert st["accepted"] is False and st["refuse_reason"] == "no_window" and st["phase"] == "idle"
    jog = rig.operator("jog", left=150, right=150, duration_ms=500)
    assert jog["ok"] is False and jog["reason"] == "no_window"
    rig.run(2.0)
    assert rig.motor_lines() == []
    assert rig.rt.roam.run is None and rig.rt.lease is None


def test_open_window_mints_a_live_lease_with_no_rc_proof(rig):
    rig.boot()
    rep = rig.operator("open_window", minutes=45, speed_ceiling=180)
    PhysicalBodyOperatorReplyV1.model_validate(rep)
    assert rep["ok"] and rep["lease_id"].startswith("window:juniper:")
    assert rep["detail"]["speed_ceiling"] == 180 and rep["detail"]["speed_cap"] == 255
    # The fitted fast (160) is under this window's ceiling, so nothing is cut; the ceiling still bites
    # slow and cruise if a window opens below them.
    assert rep["detail"]["paces"] == {"slow": 110, "cruise": 150, "fast": 160}
    ls = rig.rt.lease
    assert ls.status == "live" and ls.is_window and ls.speed_ceiling == 180 and ls.last_rc_mono is None
    rig.run(0.3)
    sess = rig.states()[-1]["orion_session"]
    assert sess["lease_id"] == rep["lease_id"] and sess["status"] == "live" and sess["live_at"] is not None
    assert rig.store.lease(rep["lease_id"])["status"] == "live", "kept in the Pi store like a session lease"
    # One window at a time. A second open, and an arm at the car, are refused.
    again = rig.operator("open_window", minutes=5)
    assert again["ok"] is False and again["reason"] == "window_already_open"
    assert rig.arm()["reason"] == "session_already_armed"
    assert rig.motor_lines() == []


def test_close_window_ends_the_lease_and_it_is_stored(rig):
    lease_id = rig.open_window()
    rep = rig.operator("close_window")
    assert rep["ok"] and rep["lease_id"] == lease_id
    assert rig.rt.lease.status == "ended" and rig.rt.lease.ended_reason == "window_closed"
    rows = rig.session_ended_rows()
    assert len(rows) == 1 and rows[0]["change_to"] == "window_closed"
    assert rig.operator("close_window")["reason"] == "no_window"
    # The old lease id is useless: a start that names it is refused.
    st = rig.roam_req("start", lease_id=lease_id, intent="x", why="y")
    assert st["accepted"] is False and st["refuse_reason"] == "no_window"


def test_a_window_does_not_idle_out_and_ends_expired_at_its_time(sim_exe):
    r = Rig(sim_exe, cfg=SessionConfig(idle_s=2.0))
    try:
        r.open_window(minutes=1)
        r.run(10.0, dt=0.25)
        assert r.rt.lease.status == "live", "the budget is the window's time, not activity"
        r.run(51.0, dt=0.25)
        assert r.rt.lease.status == "ended" and r.rt.lease.ended_reason == "expired"
    finally:
        r.kill()


def test_the_switch_off_refuses_the_window_and_the_roam(sim_exe):
    r = Rig(sim_exe, roam_cfg=RoamConfig(enabled=False))
    try:
        r.boot()
        rep = r.operator("open_window", minutes=10)
        assert rep["ok"] is False and rep["reason"] == "roam_disabled" and r.rt.lease is None
        st = r.roam_req("start", lease_id="window:juniper:1", intent="x", why="y")
        assert st["accepted"] is False and st["refuse_reason"] == "roam_disabled"
        assert r.operator("jog", left=120, right=120, duration_ms=300)["reason"] == "roam_disabled"
        assert r.motor_lines() == []
    finally:
        r.kill()
    assert RoamConfig.from_env({}) == RoamConfig(enabled=True), "ships on"
    assert RoamConfig.from_env({"ORION_BODY_ROAM_ENABLED": "0"}).enabled is False


def test_a_session_armed_at_the_car_keeps_phase6_and_refuses_a_roam(rig):
    ls = rig.go_live()
    assert ls.lease_id.startswith("session:") and not ls.is_window
    st = rig.roam_req("start", lease_id=ls.lease_id, intent="look around", why="curious")
    assert st["accepted"] is False and st["refuse_reason"] == "session_lease_no_roam"
    rep = rig.operator("open_window", minutes=10)
    assert rep["ok"] is False and rep["reason"] == "session_already_armed"
    assert rig.operator("jog", left=120, right=120, duration_ms=300)["reason"] == "no_window"
    rig.run(1.0)
    assert rig.motor_lines() == [] and rig.rt.lease.status == "live"


def test_orion_single_moves_in_a_window_need_no_rc_and_a_one_second_gap(rig):
    lease_id = rig.open_window()
    verdict, a1 = rig.ask(lease_id)                      # no stick was ever moved
    assert verdict == "admitted" and rig.motor_lines()[-1].endswith(" 110 110 300")
    rig.run(0.8)                                         # 300 ms move + settle: it has ended
    assert rig.rt.pending is None
    verdict, a2 = rig.ask(lease_id)
    assert verdict == "admission:too_soon"
    assert 0 < rig.outcomes(a2)[0]["retry_after_s"] <= 1.0
    rig.run(1.0)
    verdict, _ = rig.ask(lease_id, effort="medium", motion="spin_left")
    assert verdict == "admitted", "in a window the speed ceiling is the limit, not the witness calibration"
    assert rig.motor_lines()[-1].endswith(" -150 150 300")
    rig.finish_move()
    assert rig.rt.lease.status == "live" and rig.rt.lease.moves_used == 2
    assert rig.outcomes(a1)[-1]["orion_session_id"] == lease_id


def test_a_table_speed_above_the_window_ceiling_is_refused(rig):
    lease_id = rig.open_window(speed_ceiling=120)
    verdict, action_id = rig.ask(lease_id, effort="medium")
    assert verdict == "admission:above_speed_ceiling" and rig.motor_lines() == []
    assert rig.ask(lease_id, effort="low")[0] == "admitted"


def test_rc_in_a_window_is_recorded_and_the_window_stays_open(rig):
    lease_id = rig.open_window()
    rig.rc_drive(0.3)
    assert rig.rt.wait_witnesses(5.0)
    demos = [o for o in rig.outcomes() if o["source"] == "rc"]
    assert demos and demos[-1]["orion_session_id"] == lease_id and demos[-1]["demo_kind"] == "drive"
    assert rig.rt.lease.status == "live"
    # 3 s after a mode=rc line no Orion move starts (the RC drive's after frame is still being taken).
    assert rig.ask(lease_id)[0] == "admission:too_soon"


# ------------------------------------------------------------------ the roam loop
def test_roam_sends_motor_lines_with_rising_seq_and_no_stop_between(rig):
    """Acceptance check 2: the status stream shows cruising and the motors are told speeds above 100."""
    roam_id = rig.start_roam()
    rig.run(3.0)
    lines = rig.motor_lines()
    assert 9 <= len(lines) <= 13, "about four a second"
    s = seqs(rig)
    assert s == sorted(set(s)) and all(b > a for a, b in zip(s, s[1:])), "seq strictly increases"
    assert all(line.startswith("m ") for line in rig.written_since_first_motor_line()), \
        "no stop between two motor lines: the new line replaces the old one in the firmware"
    assert set(speeds(rig)) == {(150, 150)}, "open floor, no steer: cruise, straight on"
    assert all(line.split()[-1] == "600" for line in lines), "each line lives 600 ms"
    t = rig.rt.tracker.telemetry
    assert (t.mode, t.left, t.right) == ("pi", 150, 150), "the firmware applied it"
    st = rig.statuses()[-1]
    PhysicalBodyRoamStatusV1.model_validate(st)
    assert st["phase"] == "cruising" and st["roam_id"] == roam_id and (st["left"], st["right"]) == (150, 150)
    assert st["free"] == [1.0] * 9 and st["shift_px"] == 3.0 and st["frame_age_ms"] <= 500
    assert st["started_by"] == "juniper" and st["intent"] == "see the room"
    # While it roams the body state says who drives.
    snap = rig.rt.tracker.snapshot(rig.clock.wall(), rig.clock.mono())
    assert (snap.control_mode, snap.command_owner, snap.active_action_id) == ("ORION_AUTONOMOUS", "orion_cortex", roam_id)
    assert "note" not in snap.provenance, "no fault note: the tracker knows a roam is driving"
    assert rig.rt.pending is None, "a roam is not one long pending command"


def test_the_motor_line_ttl_stops_the_car_when_the_loop_stalls(rig):
    rig.start_roam()
    rig.run(1.0)
    assert rig.rt.tracker.telemetry.mode == "pi"
    n = len(rig.motor_lines())
    # The runtime hangs: no step runs. Only the Uno's own clock moves.
    rig.clock.advance(0.7)
    line = [x for x in rig.tr.read_lines(0) if x.startswith("t ")][-1]
    assert "mode=stop" in line and "left=0 right=0" in line, line
    assert len(rig.motor_lines()) == n


def test_a_roam_started_by_orion_is_stored_as_orions(rig):
    rig.start_roam(chooser="orion", intent="find the door", why="I heard it open")
    rig.run(1.0)
    rig.roam_req("stop", chooser="orion", roam_id=rig.rt.roam.run.roam_id)
    segs = assert_ended(rig, "stopped_by_orion")
    assert segs[-1]["started_by"] == "orion" and segs[-1]["intent"] == "find the door"
    assert segs[-1]["why"] == "I heard it open"


def test_one_roam_at_a_time_and_a_single_move_waits(rig):
    lease_id = rig.open_window()
    rig.start_roam(lease_id)
    st = rig.roam_req("start", lease_id=lease_id, intent="again", why="y")
    assert st["accepted"] is False and st["refuse_reason"] == "roam_running"
    verdict, _ = rig.ask(lease_id)
    assert verdict == "gate:busy", "a running roam owns the motors"
    assert rig.operator("jog", left=120, right=120, duration_ms=300)["reason"] == "roam_running"


def test_start_refusals_name_the_reason(rig):
    lease_id = rig.open_window()
    rig.run(0.2)
    base = dict(intent="look", why="curious")
    assert rig.roam_req("start", lease_id="window:juniper:other", **base)["refuse_reason"] == "lease_mismatch"
    assert rig.roam_req("start", lease_id=lease_id, age_s=6.0, **base)["refuse_reason"] == "request_stale"
    rig.fake.nav_floor_seen = False
    rig.run(0.2)
    assert rig.roam_req("start", lease_id=lease_id, **base)["refuse_reason"] == "camera_not_fresh"
    rig.fake.nav_floor_seen = True
    rig.run(0.2)
    rig.tr.set_rc(0, 60)
    rig.run(0.2)
    assert rig.roam_req("start", lease_id=lease_id, **base)["refuse_reason"] == "rc_active"
    rig.tr.set_rc(0, 0)
    rig.run(0.3)
    assert rig.roam_req("start", lease_id=lease_id, **base)["refuse_reason"] == "rc_active", "3 s after the sticks"
    rig.run(3.5)
    rig.pub.up = False
    rig.run(11.0, dt=0.25)
    rig.pub.up = True
    assert rig.roam_req("start", lease_id=lease_id, **base)["refuse_reason"] == "bus_down"
    assert rig.motor_lines() == [] and rig.rt.roam.run is None
    st = rig.roam_req("start", lease_id=lease_id, **base)   # the refusal above reached the bus: it is back
    assert st["accepted"] is True


def test_an_obstacle_ahead_stops_forward_motion_and_turns_away(rig):
    """Acceptance check 3, in the sim: the free floor ahead drops, the car slows, then turns in place."""
    rig.start_roam()
    rig.run(1.0)
    rig.fake.nav_free = [0.9, 0.9, 0.8, 0.45, 0.45, 0.45, 0.2, 0.2, 0.2]
    rig.run(0.6)
    left, right = speeds(rig)[-1]
    # Worked by hand: ahead 0.45 -> 110 + 40 * (0.45 - 0.25) / 0.45 = 128 for the outer wheel. The freest
    # sector is hard left (turn -0.6), so the inner (left) wheel runs 128 * (1 - 0.8 * 0.6) = 66.
    assert (left, right) == (66, 128), "slower than cruise, and turning to the freer left"
    rig.fake.nav_free = [0.9, 0.9, 0.8, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2]
    rig.run(0.6)
    assert speeds(rig)[-1] == (-110, 110), "no forward motion: turn in place to the left"
    assert rig.statuses()[-1]["phase"] == "avoiding"
    assert any(s["phase"] == "avoiding" for s in rig.statuses())
    rig.fake.nav_free = [1.0] * 9
    rig.run(0.6)
    assert speeds(rig)[-1] == (150, 150) and rig.statuses()[-1]["phase"] == "cruising"


# ------------------------------------------------------------------ every end
def test_end_rc_takeover_and_the_window_stays(rig):
    """Acceptance check 5: the sticks end the roam within one telemetry line. It never resumes."""
    lease_id = rig.start_roam and rig.open_window()
    rig.start_roam(lease_id)
    rig.run(1.0)
    n = len(rig.motor_lines())
    rig.tr.set_rc(0, 60)
    rig.run(0.1)
    assert rig.rt.roam.run is None and rig.rt.roam.ended.reason == "rc_takeover"
    assert len(rig.motor_lines()) <= n + 1
    rig.tr.set_rc(0, 0)
    rig.run(0.2)
    assert_ended(rig, "rc_takeover")
    assert rig.rt.lease.status == "live", "the window stays: she restarts a roam from the panel"


def test_end_stopped_by_juniper_and_the_window_stays(rig):
    """Acceptance check 6: STOP -> motors at zero, roam ended stopped_by_juniper."""
    rig.start_roam()
    rig.run(1.0)
    rep = rig.operator("stop")
    assert rep["ok"] and rep["detail"]["roam_ended"]
    assert rig.tr.raw_written[-1] == "stop"
    rig.run(0.2)
    t = rig.rt.tracker.telemetry
    assert (t.mode, t.left, t.right) == ("stop", 0, 0)
    assert_ended(rig, "stopped_by_juniper")
    assert rig.rt.lease.status == "live"
    # A stop with nothing running is still answered ok, and still writes a stop line.
    n = len(rig.tr.raw_written)
    assert rig.operator("stop")["ok"] and rig.tr.raw_written[n:] == ["stop"]


def test_end_window_closed(rig):
    rig.start_roam()
    rig.run(1.0)
    assert rig.operator("close_window")["ok"]
    assert_ended(rig, "window_closed")
    assert rig.rt.lease.ended_reason == "window_closed"


def test_end_window_expired(rig):
    lease_id = rig.open_window(minutes=1)
    rig.start_roam(lease_id, max_seconds=3600)
    rig.run(61.0)
    assert_ended(rig, "window_expired")
    assert rig.rt.lease.ended_reason == "expired"


def test_end_time_up(rig):
    rig.start_roam(max_seconds=10)
    rig.run(9.0)
    assert rig.rt.roam.run is not None
    rig.run(1.5)
    assert_ended(rig, "time_up")
    assert rig.rt.lease.status == "live"


def test_end_stuck_after_three_escapes(rig):
    """Acceptance check 4: the car against a wall. escaping shows within 2 s; after three escapes the roam
    ends stuck. The window ceiling is the slow speed here, so there is no faster speed to try first."""
    lease_id = rig.open_window(speed_ceiling=110)
    rig.fake.nav_shift = 0.0
    rig.start_roam(lease_id)
    rig.run(2.2)
    assert rig.rt.roam.run.phase == "escaping" and speeds(rig)[-1] == (-110, -110), "back up first"
    assert any(s["phase"] == "escaping" for s in rig.statuses())
    rig.run(12.0)
    segs = assert_ended(rig, "stuck")
    words = [e[1] for seg in segs for e in seg["events"]]
    assert words.count("stuck") == 3 and words.count("escape") == 3
    assert sum(s["stuck_count"] for s in segs) == 3 and sum(s["escapes"] for s in segs) == 3
    assert (1, -1) in {(l // 110, r // 110) for l, r in speeds(rig)} or (-1, 1) in {
        (l // 110, r // 110) for l, r in speeds(rig)}, "each escape spins after backing up"


# ------------------------------------------------------------------ the car's own sensors

def about_senses(seg: dict) -> dict:
    found = [e[2] for e in seg["events"] if e[1] == "senses"]
    assert len(found) == 1
    return found[0]


def test_every_sensor_reading_of_a_roam_is_stored_with_its_segment(rig):
    """Through the real firmware core: the "s" line it prints is what the segment holds."""
    rig.boot()
    assert rig.rt.senses is None and rig.rt.senses_view() is None
    rig.tr._send_raw("#sense 42 610 598 -1 1 12 -30 1004 1 -2 35 700")
    rig.start_roam()
    rig.run(2.0)
    rig.tr._send_raw("#sense -1 610 598 604 0 0 0 0 0 0 0 698")     # beyond 2 m, and the motion chip gone
    rig.run(1.0)
    view = rig.rt.senses_view()
    assert view["dist_cm"] == -1 and view["acc_mg"] is None and view["age_s"] == 0.0
    assert rig.rt.roam.run.phase == "cruising", "42 cm and nothing within 2 m are both room enough to drive"
    rig.operator("stop")
    seg = assert_ended(rig, "stopped_by_juniper")[0]
    rows = seg["sense_trace"]
    assert about_senses(seg) == {"firmware": "v2.2", "kept": len(rows), "cut": 0, "damaged": 0}
    assert 55 <= len(rows) <= 62, "every reading, one per firmware step"
    assert rows[0][1:] == [42, 610, 598, None, 12, -30, 1004, 1, -2, 35, 700]
    assert rows[-1][1:] == [-1, 610, 598, 604, None, None, None, None, None, None, 698]
    assert [r[0] for r in rows] == sorted(r[0] for r in rows) and 0 <= rows[0][0] <= 100


def test_a_car_without_the_sensor_firmware_stores_an_empty_sense_trace(rig):
    rig.eyes = False
    rig.start_roam()
    rig.run(1.0)
    rig.operator("stop")
    seg = assert_ended(rig, "stopped_by_juniper")[0]
    assert "sense_trace" not in seg, "left out, so a sql-writer that does not know the field yet still stores the row"
    assert about_senses(seg)["kept"] == 0 and about_senses(seg)["firmware"], "an empty one says which firmware ran"


def test_sensor_readings_past_the_cap_are_left_out_and_the_segment_is_still_stored(rig, monkeypatch):
    monkeypatch.setattr(roam_mod, "ROAM_SENSE_TRACE_MAX_ROWS", 5)
    rig.boot()
    rig.tr._send_raw("#sense 42 1 2 3 0 0 0 0 0 0 0 700")
    rig.start_roam()
    rig.run(1.0)
    rig.operator("stop")
    seg = assert_ended(rig, "stopped_by_juniper")[0]
    assert len(seg["sense_trace"]) == 5
    assert about_senses(seg)["kept"] == 5 and about_senses(seg)["cut"] >= 10, "a cut segment says so"


def test_every_segment_says_which_firmware_sent_its_readings_and_how_many_were_damaged(rig):
    rig.boot()
    rig.tr._send_raw("#sense 206 1023 1023 1023 1 -2000 -2000 -2000 -500 -500 -500 1023")   # the widest numbers
    rig.start_roam()
    rig.run(1.0)
    rig.rt._on_line("s dist=42 line=1,2,3 acc=nf gyr=nf volt=7")     # cut on the wire
    rig.run(31.0)
    rig.operator("stop")
    first, second = assert_ended(rig, "stopped_by_juniper")
    assert (about_senses(first)["damaged"], about_senses(second)["damaged"]) == (1, 0)
    assert about_senses(first)["firmware"] == about_senses(second)["firmware"] == "v2.2"
    assert about_senses(second)["kept"] == len(second["sense_trace"]) > 0
    assert first["sense_trace"][0][1:] == [206, 1023, 1023, 1023, -2000, -2000, -2000, -500, -500, -500, 1023]


# ------------------------------------------------------------------ which decision led into trouble
def steered(rig, roam_id, decision_id):
    st = rig.roam_req("steer", chooser="planner", roam_id=roam_id, bias=0.0, pace="cruise", steer_ttl_s=6.0,
                      decision_id=decision_id)
    assert st["accepted"], st


def test_an_escape_names_the_decision_in_force_when_the_view_went_still(rig):
    lease_id = rig.open_window(speed_ceiling=110)     # no faster speed to try first
    roam_id = rig.start_roam(lease_id)
    rig.run(0.6)
    steered(rig, roam_id, "d-into-the-box")
    rig.run(1.0)
    assert all("stuck_decision_ids" not in s for s in rig.statuses()), "left out until there is one"
    rig.fake.nav_shift = 0.0
    rig.run(0.8)
    steered(rig, roam_id, "d-too-late")               # chosen while the car already stood still
    rig.run(1.7)
    st = rig.statuses()[-1]
    assert st["escapes"] == 1 and st["stuck_decision_ids"] == ["d-into-the-box"]
    rig.operator("stop")
    assert [e[2] for seg in rig.segments() for e in seg["events"] if e[1] == "stuck_choice"] == ["d-into-the-box"]


def test_an_escape_from_turning_in_place_names_the_decision_that_led_there(rig):
    roam_id = rig.start_roam()
    rig.run(0.6)
    steered(rig, roam_id, "d-into-the-corner")
    rig.run(0.6)
    rig.fake.nav_free = [0.1] * 9                     # boxed in: the turn opens nothing
    rig.run(1.0)
    assert rig.rt.roam.run.phase == "avoiding"
    steered(rig, roam_id, "d-too-late")
    rig.run(4.0)
    assert rig.statuses()[-1]["stuck_decision_ids"] == ["d-into-the-corner"]


def boxed_in(rig, decision_id="d-into-the-corner") -> str:
    roam_id = rig.start_roam()
    rig.run(0.6)
    steered(rig, roam_id, decision_id)
    rig.run(0.6)
    rig.fake.nav_free = [0.1] * 9
    rig.run(1.0)
    assert rig.rt.roam.run.phase == "avoiding"
    return roam_id


def test_a_hold_in_the_middle_of_the_trouble_does_not_move_the_blame(rig):
    roam_id = boxed_in(rig)
    st = rig.roam_req("steer", chooser="planner", roam_id=roam_id, bias=0.0, pace="hold", steer_ttl_s=6.0,
                      decision_id="d-hold")
    assert st["accepted"]
    rig.run(1.0)
    assert rig.rt.roam.run.phase == "holding"
    steered(rig, roam_id, "d-after")
    rig.run(5.0)
    assert rig.rt.roam.run.escapes == 1 and rig.statuses()[-1]["stuck_decision_ids"] == ["d-into-the-corner"]


def test_a_dark_flicker_in_the_middle_of_the_trouble_does_not_move_the_blame(rig):
    roam_id = boxed_in(rig)
    steered(rig, roam_id, "d-too-late")
    rig.fake.nav_floor_seen = False
    rig.run(0.4)
    assert rig.rt.roam.run.phase == "holding"
    rig.fake.nav_floor_seen = True
    rig.run(5.0)
    assert rig.rt.roam.run.escapes == 1 and rig.statuses()[-1]["stuck_decision_ids"] == ["d-into-the-corner"]


def test_a_choice_that_came_during_an_escape_is_not_blamed_for_the_same_box(rig):
    roam_id = boxed_in(rig)
    while rig.rt.roam.run.phase != "escaping":
        rig.run(0.1)
    steered(rig, roam_id, "d-in-the-escape")
    rig.run(6.0)
    assert rig.rt.roam.run.escapes == 2 and rig.statuses()[-1]["stuck_decision_ids"] == ["d-into-the-corner"]


def test_a_turn_that_opened_the_floor_ends_the_trouble(rig):
    lease_id = rig.open_window(speed_ceiling=110)
    roam_id = rig.start_roam(lease_id)
    rig.run(0.6)
    steered(rig, roam_id, "d-first")
    rig.run(0.6)
    free = rig.fake.nav_free
    rig.fake.nav_free = [0.1] * 9
    rig.run(1.0)
    assert rig.rt.roam.run.phase == "avoiding"
    rig.fake.nav_free, rig.fake.nav_shift = free, None      # floor again, and the shift not measured for a moment
    rig.run(0.8)
    steered(rig, roam_id, "d-second")
    rig.run(0.6)
    rig.fake.nav_shift = 0.0
    rig.run(2.5)
    assert rig.rt.roam.run.escapes == 1 and rig.statuses()[-1]["stuck_decision_ids"] == ["d-second"]


def test_a_choice_that_expired_before_the_trouble_is_not_blamed(rig):
    lease_id = rig.open_window(speed_ceiling=110)
    roam_id = rig.start_roam(lease_id)
    rig.run(0.6)
    steered(rig, roam_id, "d-long-ago")
    rig.run(8.0)
    rig.fake.nav_shift = 0.0
    rig.run(2.5)
    assert rig.rt.roam.run.escapes == 1 and "stuck_decision_ids" not in rig.statuses()[-1]


def test_an_escape_with_no_steer_before_it_names_none(rig):
    lease_id = rig.open_window(speed_ceiling=110)
    rig.fake.nav_shift = 0.0
    rig.start_roam(lease_id)
    rig.run(2.2)
    assert rig.rt.roam.run.escapes == 1 and "stuck_decision_ids" not in rig.statuses()[-1]


def test_end_camera_blind_holds_first(rig):
    rig.start_roam()
    rig.run(1.0)
    rig.fake.nav_down = True          # Retina stops answering: the last frame only gets older
    rig.run(1.0)
    assert rig.rt.roam.run.phase == "holding" and rig.tr.raw_written[-1] == "stop"
    held = rig.statuses()[-1]
    assert held["phase"] == "holding" and held["free"] is None and (held["left"], held["right"]) == (0, 0)
    n = len(rig.motor_lines())
    rig.run(3.0)
    assert rig.rt.roam.run is not None and len(rig.motor_lines()) == n, "blind: no motor line"
    rig.run(2.0)
    segs = assert_ended(rig, "camera_blind")
    assert "blind" in [e[1] for seg in segs for e in seg["events"]]


def test_a_dark_frame_holds_and_a_fresh_frame_resumes(rig):
    rig.start_roam()
    rig.run(1.0)
    rig.fake.nav_floor_seen = False   # too dark to tell floor from not floor
    rig.run(0.6)
    assert rig.rt.roam.run.phase == "holding"
    rig.fake.nav_floor_seen = True
    rig.run(0.6)
    assert rig.rt.roam.run.phase == "cruising" and speeds(rig)[-1] == (150, 150)
    assert ["blind", "resume"] == [e[1] for e in rig.rt.roam.run.seg.events if e[1] in ("blind", "resume")]


def test_end_bus_lost(rig):
    rig.start_roam()
    rig.run(1.0)
    rig.pub.up = False                # STOP from the panel could not arrive any more
    rig.run(9.0)
    assert rig.rt.roam.run is not None
    rig.run(2.5)
    assert rig.rt.roam.run is None and rig.rt.roam.ended.reason == "bus_lost"
    rig.pub.up = True                 # the segment waited in the outbox and goes out now
    assert_ended(rig, "bus_lost", status=False)


def test_end_link_lost(rig):
    rig.start_roam()
    rig.run(1.0)
    rig.tr.unplug()
    rig.run(0.2)
    assert_ended(rig, "link_lost", link_up=False)
    assert rig.rt.lease.ended_reason == "link_lost"


def test_end_uno_session_changed(rig):
    rig.start_roam()
    rig.run(1.0)
    rig.tr._send_raw("#reboot 52aa0001")      # the Uno reset: new session, boot line
    rig.run(0.5)
    assert_ended(rig, "uno_session_changed")
    assert rig.rt.lease.ended_reason == "uno_session_changed"


def test_end_estop(sim_exe):
    r = Rig(sim_exe, fitted=True)
    try:
        r.start_roam()
        r.run(1.0)
        r.tr.set_estop(True)
        r.run(0.3)
        assert_ended(r, "estop")
        assert r.rt.lease.ended_reason == "estop"
    finally:
        r.kill()


def test_end_fault(rig):
    rig.start_roam()
    rig.run(1.0)
    rig.tr.write(("x" * 100 + "\n").encode())     # a line too long for the Uno: it sets a fault bit
    rig.run(0.3)
    assert rig.rt.tracker.telemetry.fault != 0
    segs = assert_ended(rig, "fault")
    assert segs[-1]["events"][-1][2].startswith("uno_fault:")


def test_end_fault_on_a_refused_motor_line(rig):
    rig.start_roam()
    rig.run(1.0)
    rig.rt.next_seq = 1                           # the next line replays an old seq: the Uno refuses it
    rig.run(0.6)
    segs = assert_ended(rig, "fault")
    assert segs[-1]["events"][-1][2] == "uno_nak:replay"


def test_end_runtime_restart(rig):
    rig.start_roam()
    rig.run(1.0)
    rig.rt.shutdown()
    assert_ended(rig, "runtime_restart", link_up=False)
    assert rig.tr.raw_written[-1] == "stop"


def test_every_end_reason_in_the_contract_is_one_the_driver_can_give():
    from typing import get_args

    from orion.schemas.physical_body_roam import RoamEndReason

    tested = {"rc_takeover", "stopped_by_orion", "stopped_by_juniper", "window_closed", "window_expired",
              "time_up", "stuck", "camera_blind", "eyes_lost", "bus_lost", "link_lost", "uno_session_changed", "estop",
              "fault", "runtime_restart"}
    assert tested == set(get_args(RoamEndReason)), "a new end reason needs a test above"
    assert set(roam_mod._LEASE_END_TO_ROAM_END.values()) <= tested


# ------------------------------------------------------------------ steer and the inbox
def steer(rig, roam_id, **kw):
    kw.setdefault("steer_ttl_s", 5.0)
    return rig.roam_wire("steer", chooser="planner", roam_id=roam_id, **kw)


def test_steer_leans_the_car_and_the_newest_wins(rig):
    roam_id = rig.start_roam()
    rig.run(0.6)
    # Two steers arrive before the loop looks: only the newest is used.
    rig.rt.roam.inbox.put("roam", steer(rig, roam_id, bias=-1.0, pace="slow", decision_id="d-old"))
    rig.rt.roam.inbox.put("roam", steer(rig, roam_id, bias=1.0, pace="fast", decision_id="d-new"))
    assert rig.rt.roam.inbox.steers_replaced == 1
    rig.run(0.6)
    st = rig.statuses()[-1]
    assert st["steer"]["bias"] == 1.0 and st["steer"]["pace"] == "fast" and st["steer"]["decision_id"] == "d-new"
    left, right = speeds(rig)[-1]
    assert left > right > 0 and left == 160, "hard right at the fast pace: the fitted fast (160) is under the 200 ceiling, so the pace is what caps the outer wheel"
    answered = [s for s in rig.statuses() if s["accepted"] is not None and s["steer"]]
    assert len(answered) == 1 and answered[0]["accepted"] is True, "the replaced steer was never answered"
    assert rig.rt.roam.run.seg.decision_ids == ["d-new"]


def test_a_steer_expires_and_the_car_goes_back_to_its_own_reflex(rig):
    roam_id = rig.start_roam()
    rig.run(0.6)
    rig.roam_req("steer", chooser="planner", roam_id=roam_id, bias=-1.0, pace="slow", steer_ttl_s=2.0)
    rig.run(1.0)
    left, right = speeds(rig)[-1]
    # Worked by hand: lean -1 gives turn -0.6. Outer wheel at the slow pace (110), inner 110 * (1 - 0.8 * 0.6) = 57.
    assert (left, right) == (57, 110), "leaning left at the slow pace"
    assert rig.statuses()[-1]["steer"] is not None
    rig.run(1.6)
    assert speeds(rig)[-1] == (150, 150) and rig.statuses()[-1]["steer"] is None
    assert "steer_expired" in [e[1] for e in rig.rt.roam.run.seg.events]


def test_a_steer_held_up_on_the_bus_is_refused_and_the_one_in_force_stays(rig):
    roam_id = rig.start_roam()
    rig.run(0.3)
    base = dict(chooser="planner", roam_id=roam_id, steer_ttl_s=6.0)
    assert rig.roam_req("steer", bias=-0.5, pace="slow", decision_id="d1", age_s=2.0, **base)["accepted"] is True
    for age in (3.5, -3.5):
        late = rig.roam_req("steer", bias=1.0, pace="fast", decision_id="d2", age_s=age, **base)
        assert late["accepted"] is False and late["refuse_reason"] == "request_stale"
        assert late["steer"]["decision_id"] == "d1"
    assert rig.rt.roam.run.seg.decision_ids == ["d1"]
    rig.operator("stop")
    refused = [e[2] for seg in rig.segments() for e in seg["events"] if e[1] == "steer_refused"]
    assert refused == [3.5, -3.5], "the stored roam says the car did not take them, and which clock was off"


def test_the_first_stored_event_says_what_each_pace_meant_and_what_was_learned(rig):
    rig.boot()
    rig.rt.roam.floors["cruise"] = 180
    rig.start_roam()
    rig.run(0.3)
    rig.operator("stop")
    first = rig.segments()[0]["events"][0]
    assert first[:2] == [0, "paces"]
    assert (first[2]["slow"], first[2]["cruise"], first[2]["learned_floors"]) == (110, 180, {"cruise": 180})
    assert first[2]["firmware"]


def test_a_steer_for_another_roam_is_refused(rig):
    rig.start_roam()
    st = rig.roam_req("steer", chooser="planner", roam_id="roam-gone", bias=0.5, pace="cruise", steer_ttl_s=5)
    assert st["accepted"] is False and st["refuse_reason"] == "no_such_roam" and st["steer"] is None


def test_set_intent_changes_what_the_roam_is_for(rig):
    roam_id = rig.start_roam(chooser="orion")
    st = rig.roam_req("set_intent", chooser="orion", roam_id=roam_id, intent="find the window")
    assert st["accepted"] is True and st["intent"] == "find the window"
    rig.operator("stop")
    assert rig.segments()[-1]["intent"] == "find the window"


def test_a_stop_is_never_dropped_by_a_flood(rig):
    roam_id = rig.start_roam()
    rig.run(0.6)
    box = rig.rt.roam.inbox
    for _ in range(40):
        box.put("operator", rig.operator_wire("label", action_id="nope", label="moved"))
    for _ in range(40):
        box.put("roam", rig.roam_wire("set_intent", roam_id=roam_id, intent="spam"))
    box.put("operator", rig.operator_wire("stop"))
    assert box.dropped == 80 - Inbox.MAX_WAITING, "the flood is dropped past 16 waiting"
    rig.run(0.1)
    assert rig.rt.roam.run is None and rig.rt.roam.ended.reason == "stopped_by_juniper"
    assert_ended(rig, "stopped_by_juniper")


def test_inbox_lanes():
    box = Inbox()

    def env(op):
        return json.dumps({"payload": {"op": op}}).encode()

    for _ in range(Inbox.MAX_WAITING + 5):
        box.put("operator", env("label"))
    box.put("roam", env("steer"))
    box.put("roam", env("steer"))
    box.put("roam", env("stop"))
    box.put("operator", env("close_window"))
    box.put("operator", b"not json")              # unreadable: it waits in the queue and the loop logs it
    got = box.take()
    assert [json.loads(raw)["payload"]["op"] for _k, raw in got[:2]] == ["stop", "close_window"], "stops first"
    assert len(got) == 2 + Inbox.MAX_WAITING + 1 and box.dropped == 6 and box.steers_replaced == 1
    assert json.loads(got[-1][1])["payload"]["op"] == "steer", "one steer, last"
    assert box.take() == [] and box.take_cancelled() == []


def test_inbox_a_stop_cancels_what_was_waiting_to_start_motion():
    box = Inbox()

    def env(op):
        return json.dumps({"payload": {"op": op}}).encode()

    for op in ("start", "label", "jog", "open_window", "set_intent"):
        box.put("roam" if op in ("start", "set_intent") else "operator", env(op))
    box.put("operator", env("stop"))
    box.put("roam", env("start"))                 # sent after the stop: it runs
    ops = [json.loads(raw)["payload"]["op"] for _k, raw in box.take()]
    assert ops == ["stop", "label", "set_intent", "start"]
    assert [json.loads(raw)["payload"]["op"] for _k, raw in box.take_cancelled()] == ["start", "jog", "open_window"]
    assert box.take_cancelled() == []


def test_a_stop_pressed_after_a_start_wins_when_both_wait_for_the_loop(rig):
    """The loop takes stops first. A start that arrived before the stop must not then run after it."""
    lease_id = rig.open_window()
    rig.run(0.2)
    box = rig.rt.roam.inbox
    box.put("roam", rig.roam_wire("start", lease_id=lease_id, intent="go", why="test", request_id="rr-early"))
    box.put("operator", rig.operator_wire("jog", left=150, right=150, duration_ms=500, request_id="op-early"))
    box.put("operator", rig.operator_wire("stop"))
    rig.run(1.0)
    assert rig.rt.roam.run is None and rig.rt.pending is None and rig.motor_lines() == []
    refused = [s for s in rig.statuses() if s["request_id"] == "rr-early"]
    assert len(refused) == 1 and refused[0]["accepted"] is False and refused[0]["refuse_reason"] == "stop_arrived_first"
    jog = [r for r in rig.replies() if r["request_id"] == "op-early"]
    assert len(jog) == 1 and jog[0]["ok"] is False and jog[0]["reason"] == "stop_arrived_first"
    # A start she sends after the stop runs.
    box.put("operator", rig.operator_wire("stop"))
    box.put("roam", rig.roam_wire("start", lease_id=lease_id, intent="go", why="test"))
    rig.run(0.6)
    assert rig.rt.roam.run is not None and rig.motor_lines()


def _odd(wire: bytes) -> bytes:
    """The same request from a newer Hub: one field this Pi does not know (the shapes forbid extras)."""
    env = json.loads(wire)
    env["payload"]["a_field_from_the_future"] = 1
    return json.dumps(env).encode()


@pytest.mark.parametrize("kind", ["operator_stop", "operator_close", "roam_stop"])
def test_a_stop_this_pi_cannot_read_still_stops_the_car(rig, kind):
    roam_id = rig.start_roam()
    rig.run(1.0)
    box = rig.rt.roam.inbox
    if kind == "operator_stop":
        box.put("operator", _odd(rig.operator_wire("stop")))
    elif kind == "operator_close":
        box.put("operator", _odd(rig.operator_wire("close_window")))
    else:
        box.put("roam", _odd(rig.roam_wire("stop", roam_id=roam_id)))
    rig.run(0.1)
    assert rig.rt.roam.run is None and rig.tr.raw_written[-1] == "stop"
    segs = assert_ended(rig, "stopped_by_juniper")
    assert segs[-1]["events"][-1][2] == "stop_request_invalid"


def test_a_stop_whose_handling_raises_still_stops_the_car(rig):
    rig.start_roam()
    rig.run(1.0)

    def boom(raw):
        raise RuntimeError("handler broke")

    rig.rt.roam.handle_operator = boom
    rig.rt.roam.inbox.put("operator", rig.operator_wire("stop"))
    rig.run(0.1)
    segs = assert_ended(rig, "stopped_by_juniper")
    assert segs[-1]["events"][-1][2] == "stop_request_raised"


def test_junipers_roam_stop_ends_the_roam_whatever_id_her_panel_shows(rig):
    roam_id = rig.start_roam()
    rig.run(0.6)
    st = rig.roam_req("stop", chooser="orion", roam_id="roam-someotherone")
    assert st["accepted"] is False and st["refuse_reason"] == "no_such_roam" and rig.rt.roam.run is not None
    st = rig.roam_req("stop", roam_id="roam-someotherone")
    assert st["accepted"] and rig.rt.roam.run is None and rig.rt.roam.ended.run.roam_id == roam_id
    assert_ended(rig, "stopped_by_juniper")


def test_motors_on_with_no_measured_shift_ends_the_roam(rig):
    """The stuck rule reads the camera shift. When the shift cannot be measured (blur, a weak match) the
    rule is blind, so a car pushing a wall would push until time_up. It ends after 3 s instead."""
    rig.fake.nav_shift = None
    rig.start_roam()
    rig.run(2.5)
    assert rig.rt.roam.run is not None and rig.motor_lines()
    rig.fake.nav_shift = 3.0                      # one measured frame starts the clock again
    rig.run(0.5)
    rig.fake.nav_shift = None
    rig.run(2.5)
    assert rig.rt.roam.run is not None
    rig.run(1.5)
    segs = assert_ended(rig, "camera_blind")
    assert segs[-1]["events"][-1][2] == "shift_unmeasured"


# ------------------------------------------------------------------ her hand holds Orion
def orion_start(rig, lease_id):
    return rig.roam_req("start", chooser="orion", lease_id=lease_id, intent="see the hall", why="I want to")


def test_after_the_remote_or_stop_orion_does_not_start_the_next_roam(rig):
    """No E_STOP is fitted: the remote and STOP are the stops Juniper has. A roam she stopped by hand is
    not followed by one Orion starts. The next start is hers."""
    lease_id = rig.open_window()
    rig.run(0.2)
    assert orion_start(rig, lease_id)["accepted"]
    rig.run(1.0)
    rig.tr.set_rc(0, 60)
    rig.run(0.1)
    rig.tr.set_rc(0, 0)
    rig.run(4.0)                                  # well past the 3 s rc_active gap
    assert rig.rt.roam.ended.reason == "rc_takeover" and rig.rt.lease.orion_hold == "rc_takeover"
    n = len(rig.motor_lines())
    st = orion_start(rig, lease_id)
    assert st["accepted"] is False and st["refuse_reason"] == "held_after_rc_takeover"
    rig.run(1.0)
    assert len(rig.motor_lines()) == n and rig.rt.roam.run is None
    # Her start clears it. A roam Orion stops themself holds nothing.
    st = rig.roam_req("start", lease_id=lease_id, intent="go on", why="it is fine")
    assert st["accepted"] and rig.rt.lease.orion_hold is None
    rig.run(0.6)
    assert rig.roam_req("stop", chooser="orion", roam_id=st["roam_id"])["accepted"]
    assert rig.rt.roam.ended.reason == "stopped_by_orion"
    rig.run(0.3)
    again = orion_start(rig, lease_id)
    assert again["accepted"], again
    # STOP from the panel holds too.
    rig.run(0.6)
    assert rig.operator("stop")["ok"]
    st = orion_start(rig, lease_id)
    assert st["accepted"] is False and st["refuse_reason"] == "held_after_stopped_by_juniper"
    # A new window starts clean.
    assert rig.operator("close_window")["ok"]
    lease_2 = rig.open_window()
    rig.run(0.2)
    assert orion_start(rig, lease_2)["accepted"]


def test_orions_single_moves_are_held_too_after_stop_or_the_remote(rig):
    lease_id = rig.open_window()
    assert rig.ask(lease_id)[0] == "admitted"
    rig.finish_move()
    rig.run(1.1)
    assert rig.operator("stop")["ok"]                       # STOP with nothing running still holds
    verdict, a = rig.ask(lease_id)
    assert verdict == "admission:held_after_stopped_by_juniper"
    assert rig.outcomes(a)[-1]["status"] == "rejected"
    n = len(rig.motor_lines())
    rig.run(1.0)
    assert len(rig.motor_lines()) == n
    # Her jog frees Orion's moves.
    assert rig.operator("jog", left=150, right=150, duration_ms=300)["ok"]
    assert rig.rt.lease.orion_hold is None
    rig.finish_move()
    rig.run(1.1)
    verdict, _ = rig.ask(lease_id, duration_ms=1000)
    assert verdict == "admitted"
    # The remote takes that move: the next one waits for her.
    rig.run(0.3)
    rig.tr.set_rc(0, 60)
    rig.run(0.2)
    rig.tr.set_rc(0, 0)
    rig.run(4.0)
    assert rig.rt.pending is None and rig.rt.lease.status == "live" and rig.rt.lease.orion_hold == "rc_takeover"
    assert rig.ask(lease_id)[0] == "admission:held_after_rc_takeover"
    st = orion_start(rig, lease_id)
    assert st["accepted"] is False and st["refuse_reason"] == "held_after_rc_takeover"
    # Her roam start frees both.
    rig.run(0.2)
    st = rig.roam_req("start", lease_id=lease_id, intent="go on", why="fine")
    assert st["accepted"] and rig.rt.lease.orion_hold is None
    assert rig.operator("close_window")["ok"]
    lease_2 = rig.open_window()
    rig.run(1.1)
    assert rig.ask(lease_2)[0] == "admitted", "a new window starts clean"


# ------------------------------------------------------------------ the listeners that carry STOP
class FakeListener:
    def __init__(self):
        self.connected = True


def test_a_roam_ends_when_the_listener_that_carries_stop_is_off_the_bus(rig):
    from app.bus import RequestListener

    assert RequestListener("redis://nowhere", lambda raw: None).connected is False, "not until it subscribed"
    ear = FakeListener()
    rig.rt.roam_listeners = [FakeListener(), ear]
    lease_id = rig.open_window()
    rig.run(0.2)
    ear.connected = False
    st = rig.roam_req("start", lease_id=lease_id, intent="x", why="y")
    assert st["accepted"] is False and st["refuse_reason"] == "bus_down"
    ear.connected = True
    rig.start_roam(lease_id)
    rig.run(1.0)
    ear.connected = False                         # a short gap (a Redis reconnect) is ridden out
    rig.run(1.5)
    ear.connected = True
    rig.run(3.0)
    assert rig.rt.roam.run is not None
    ear.connected = False                         # publishing still works: _bus_ok alone would not see this
    rig.run(2.5)
    assert rig.rt.roam.run is not None
    rig.run(1.0)
    segs = assert_ended(rig, "bus_lost")
    assert segs[-1]["events"][-1][2] == "request_listener_down"


def test_the_roam_tick_checks_the_window_clock_itself(rig):
    """The runtime's housekeeping ends an expired window. If that check is ever skipped, the roam loop
    still ends the window and the roam at the window's time."""
    lease_id = rig.open_window(minutes=1)
    rig.start_roam(lease_id, max_seconds=3600)
    rig.rt._session_housekeeping = lambda: None
    rig.run(61.0)
    assert rig.rt.lease.status == "ended" and rig.rt.lease.ended_reason == "expired"
    assert_ended(rig, "window_expired")


def test_an_end_whose_status_line_cannot_be_built_still_stops_the_car(rig):
    rig.start_roam()
    rig.run(1.0)
    drv = rig.rt.roam

    def boom(**_kw):
        raise ValueError("status could not be built")

    drv.publish_status = boom
    assert drv.end("fault", detail="test") is True
    assert drv.run is None and rig.rt.tracker.active is None and rig.tr.raw_written[-1] == "stop"
    assert rig.segments()[-1]["roam_ended_reason"] == "fault"


def test_requests_that_cannot_be_read_do_not_leave_the_loop(rig):
    rig.open_window()
    box = rig.rt.roam.inbox
    box.put("operator", b"\xff\xfe not json")
    box.put("roam", json.dumps({"payload": {"request_id": "r-bad", "op": "start"}}).encode())
    box.put("operator", json.dumps({"payload": {"request_id": "o-bad", "op": "jog"}}).encode())
    box.put("operator", json.dumps({"payload": {"request_id": "o-odd", "op": "fly"}}).encode())
    rig.run(0.2)
    bad = [s for s in rig.statuses() if s["request_id"] == "r-bad"]
    assert bad and bad[0]["accepted"] is False and bad[0]["refuse_reason"] == "request_invalid"
    rep = [r for r in rig.replies() if r["request_id"] == "o-bad"]
    assert rep and rep[0]["ok"] is False and rep[0]["reason"] == "request_invalid"
    assert not [r for r in rig.replies() if r["request_id"] == "o-odd"], "an unknown op has no reply shape"
    assert rig.rt.lease.status == "live" and rig.motor_lines() == []


# ------------------------------------------------------------------ firmware v2.0
def test_a_v20_uno_never_gets_a_speed_above_120(sim_exe):
    r = Rig(sim_exe, transport_cls=V20Sim)
    try:
        r.boot()
        assert r.rt.tracker.hello.fw == "v2.0" and r.rt.speed_cap() == 120
        rep = r.operator("open_window", minutes=10, speed_ceiling=200)
        assert rep["ok"] is False and rep["reason"] == "ceiling_above_firmware_cap"
        assert rep["detail"] == {"speed_cap": 120, "firmware": "v2.0"}
        lease_id = r.open_window()                   # no ceiling named: the firmware cap
        assert r.rt.lease.speed_ceiling == 120
        jog = r.operator("jog", left=150, right=150, duration_ms=400)
        assert jog["ok"] is False and jog["reason"] == "above_speed_ceiling" and r.motor_lines() == []
        assert r.ask(lease_id, effort="medium")[0] == "admission:above_speed_ceiling"
        assert r.operator("jog", left=120, right=-120, duration_ms=400)["ok"] is True
        r.run(1.2)
        r.start_roam(lease_id)
        r.run(3.0)
        assert r.motor_lines() and all(max(abs(l), abs(v)) <= 120 for l, v in speeds(r))
        assert set(speeds(r)[1:]) == {(110, 110)}, "v2.0 reads no eyes, so the car goes at its slow pace"
    finally:
        r.kill()


def test_full_rc_stick_is_180_on_v21_its_own_number_below_the_pi_cap(rig):
    """v2.0 gave 120 at full stick and Juniper said the car barely moved. v2.1 gives 180 (RC_MAX_SPEED),
    a constant of its own: the Pi's cap (MAX_SPEED, 255) is not the stick scale."""
    rig.boot()
    rig.tr.set_rc(0, 180)
    rig.run(0.2)
    t = rig.rt.tracker.telemetry
    assert (t.mode, t.left, t.right) == ("rc", 180, 180)
    rig.tr.set_rc(180, 180)                      # full throttle and full steer: the mix is cut at 180
    rig.run(0.2)
    t = rig.rt.tracker.telemetry
    assert (t.mode, t.left, t.right) == ("rc", 180, 0)
    rig.tr.set_rc(0, 255)                        # more than full stick can give: still cut at 180
    rig.run(0.2)
    t = rig.rt.tracker.telemetry
    assert (t.mode, t.left, t.right) == ("rc", 180, 180)
    assert rig.rt.speed_cap() == 255, "the Pi's cap is a different number"


# ------------------------------------------------------------------ segments
def test_segments_are_at_most_30_s_valid_and_acked(sim_exe):
    r = Rig(sim_exe, require_durable_ack=True)
    try:
        roam_id = r.start_roam(max_seconds=100, correlation_id="6b6f5a0e-5f0b-4f0e-9a51-0b0d1e5a7c42")
        r.run(65.0)
        r.operator("stop")
        segs = r.segments()
        assert len(segs) == 3 and [s["seq_no"] for s in segs] == [0, 1, 2]
        for seg in segs:
            row = PhysicalBodyRoamSegmentV1.model_validate(seg)
            assert (row.ended_at - row.started_at).total_seconds() <= 30.5
            assert 0 < len(row.trace) <= 240 and row.roam_id == roam_id and row.lease_id == r.rt.lease.lease_id
            assert row.speed_ceiling == 200 and row.uno_session == "1a2b3c4d"
        full = segs[0]
        assert 100 <= len(full["trace"]) <= 125, "about four samples a second"
        t_ms, left, right, ahead_pct, shift_x10, phase = full["trace"][5]
        assert (left, right, ahead_pct, shift_x10, phase) == (150, 150, 100, 30, 0)
        assert full["driven_share"] > 0.95 and full["shift_px_total"] > 100
        assert segs[-1]["roam_ended_reason"] == "stopped_by_juniper"
        # One outbox row per segment, id pbr-<segment_id>, carried in the envelope trace for the ack.
        envs = [json.loads(b) for ch, b in r.pub.sent if ch == roam_mod.ROAM_SEGMENT_CHANNEL]
        ids = [e["trace"]["outbox_event_id"] for e in envs]
        assert ids == [f"pbr-{s['segment_id']}" for s in segs] and all(re.fullmatch(r"pbr-roam-[0-9a-f]{16}-\d{4}", i)
                                                                      for i in ids)
        assert envs[0]["kind"] == "physical_body.roam_segment.v1"
        assert envs[0]["correlation_id"] == "6b6f5a0e-5f0b-4f0e-9a51-0b0d1e5a7c42"
        assert all(r.store.is_acked(i) is False for i in ids), "sent, not done: each waits for sql-writer"
        before = r.store.unacked_count()
        r.rt.on_stored_ack({"event_ids": ids[:2], "rejected": {}})
        assert [r.store.is_acked(i) for i in ids] == [True, True, False]
        assert r.store.unacked_count() == before - 2
    finally:
        r.kill()


def test_status_goes_out_about_once_a_second_while_a_window_is_open_and_not_before(rig):
    rig.boot()
    rig.run(3.0)
    assert rig.statuses() == [], "no window: no status stream"
    rig.open_window()
    n = len(rig.statuses())
    rig.run(5.0)
    got = len(rig.statuses()) - n
    assert 4 <= got <= 6
    idle = rig.statuses()[-1]
    assert idle["phase"] == "idle" and idle["lease_id"].startswith("window:") and idle["speed_ceiling"] == 200
    assert idle["free"] == [1.0] * 9, "the camera reflex shows in the panel before any roam"
    rig.operator("close_window")
    rig.run(0.2)
    last = rig.statuses()[-1]
    assert last["lease_id"] is None and last["phase"] == "idle"
    n = len(rig.statuses())
    rig.run(3.0)
    assert len(rig.statuses()) == n
    # Status lines never enter the durable outbox.
    assert not [1 for _eid, body in rig.store.outcome_rows("x")] and "roam:status" not in "".join(
        row.channel for row in rig.store.pending(500))


def test_a_status_says_ended_for_a_few_seconds_then_idle(rig):
    rig.start_roam()
    rig.run(1.0)
    rig.operator("stop")
    rig.run(2.0)
    assert rig.statuses()[-1]["phase"] == "ended" and rig.statuses()[-1]["ended_reason"] == "stopped_by_juniper"
    rig.run(5.0)
    assert rig.statuses()[-1]["phase"] == "idle" and rig.statuses()[-1]["roam_id"] is None


# ------------------------------------------------------------------ learning
def test_the_pi_learns_the_speed_that_moves_the_car_and_keeps_it(sim_exe):
    store = BodyStore(":memory:")
    r = Rig(sim_exe, store=store)
    try:
        r.fake.nav_shift = 0.0                      # open floor, motors on, the view does not move
        r.start_roam()
        r.run(1.8)
        assert r.rt.roam.run.trial == {"slow": 140, "cruise": 165}, "150 did not move it: one step up"
        assert speeds(r)[-1] == (165, 165)
        r.run(1.6)
        assert speeds(r)[-1] == (180, 180), "still no shift a second later: one more step"
        assert r.rt.roam.floors == {} and store.roam_floors() == {}, "nothing is stored before the car moved"
        r.fake.nav_shift = 2.5                      # a hand passes the camera: two ticks of shift prove nothing
        r.run(0.5)
        r.fake.nav_shift = 0.0
        r.run(0.3)
        assert r.rt.roam.floors == {} and store.roam_floors() == {}
        r.fake.nav_shift = 2.5                      # 180 moves the car: learning stops here
        r.run(4.0)
        assert r.rt.roam.run.trial == {}
        assert r.rt.roam.floors == {"slow": 140, "cruise": 180} and speeds(r)[-1] == (180, 180)
        assert store.roam_floors() == {"slow": 140, "cruise": 180}, "kept in the Pi store"
        r.operator("stop")
        learned = [e for seg in r.segments() for e in seg["events"] if e[1] == "learned"]
        assert [e[2] for e in learned] == [["cruise", 165], ["cruise", 180]]
        # A new driver on the same store (a restart) starts from what was learned.
        again = RoamDriver(r.rt)
        assert again.floors == {"slow": 140, "cruise": 180}
        p = again.paces(200)
        # fast has no learned floor of its own, and a pace is never slower than the one before it: the
        # fitted fast (160) follows the learned cruise up to 180 rather than running past it.
        assert (p.speed("slow"), p.speed("cruise"), p.speed("fast")) == (140, 180, 180)
        assert r.rt.roam.control({"do": "forget", "pace": "warp"}) == {"status": "rejected", "reason": "unknown_pace"}
        assert r.rt.roam.control({"do": "forget", "pace": "cruise"}) == {"status": "ok", "cleared": 1}
        assert store.roam_floors() == {"slow": 140} and r.rt.roam.floors == {"slow": 140}, "one pace, not the others"
        assert r.rt.roam.control({"do": "forget"}) == {"status": "ok", "cleared": 1}
        assert store.roam_floors() == {} and r.rt.roam.floors == {}
    finally:
        r.kill()


def test_learning_stops_at_the_window_ceiling_then_the_car_is_stuck(rig):
    lease_id = rig.open_window(speed_ceiling=170)
    rig.fake.nav_shift = 0.0
    rig.start_roam(lease_id)
    rig.run(6.0)
    assert max(max(abs(l), abs(v)) for l, v in speeds(rig)) == 170, "never above the ceiling"
    assert rig.rt.roam.run.trial == {"slow": 140, "cruise": 170}, "slow keeps its own two-step limit"
    words = [e[1] for e in rig.rt.roam.run.seg.events]
    assert "stuck" in words and "escape" in words


def test_a_car_held_off_the_floor_teaches_nothing(sim_exe):
    """Wheels turning in the air, or a car pinned against a thing: the view never moves at any speed. The
    floors rise for that roam only. Nothing is stored, so the next roam starts from the table again."""
    store = BodyStore(":memory:")
    r = Rig(sim_exe, store=store)
    try:
        r.fake.nav_shift = 0.0
        r.start_roam()
        r.run(30.0)
        assert r.rt.roam.ended is not None and r.rt.roam.ended.reason == "stuck"
        learned = [e for seg in r.segments() for e in seg["events"] if e[1] == "learned"]
        assert learned, "the floors did rise while it ran"
        assert max(max(abs(a), abs(b)) for a, b in speeds(r)) == 180, \
            "two steps above the stored 150, not the window ceiling of 200: a wedged car is not driven flat out"
        assert r.rt.roam.floors == {} and store.roam_floors() == {}
        p = r.rt.roam.paces(200)
        assert (p.speed("slow"), p.speed("cruise"), p.speed("fast")) == (110, 150, 160)
        assert RoamDriver(r.rt).floors == {}
    finally:
        r.kill()


# ------------------------------------------------------------------ jog and label
def test_jog_runs_its_whole_length_as_one_labelable_move(rig):
    lease_id = rig.open_window()
    rep = rig.operator("jog", left=200, right=180, duration_ms=2500, who="juniper")
    assert rep["ok"] and rep["action_id"].startswith("jog-")
    action_id = rep["action_id"]
    rig.run(0.3)
    snap = rig.rt.tracker.snapshot(rig.clock.wall(), rig.clock.mono())
    assert (snap.control_mode, snap.command_owner) == ("HUB_MANUAL", "hub_lease")
    rig.run(1.9)                                   # 2.2 s in: still driving
    t = rig.rt.tracker.telemetry
    assert (t.mode, t.left, t.right) == ("pi", 200, 180)
    rig.run(1.3)                                   # 3.5 s in: over
    assert rig.rt.tracker.telemetry.mode == "stop" and rig.rt.pending is None
    lines = rig.motor_lines()
    assert 3 <= len(lines) <= 5 and all(" 200 180 " in line for line in lines)
    assert len({line.split()[3] for line in lines}) == 1, "one command id"
    s = seqs(rig)
    assert all(b > a for a, b in zip(s, s[1:]))
    raw = rig.written_since_first_motor_line()
    assert raw[:len(lines)] == lines and raw[len(lines)] == "stop", "no stop until the jog is over"
    outs = rig.outcomes(action_id)
    assert [o["status"] for o in outs] == ["accepted", "applied", "completed", "completed"], \
        "one accepted row, however many lines; the fourth is the camera witness follow-up"
    done = outs[2]
    assert (done["source"], done["who"], done["orion_session_id"]) == ("attended_operator", "juniper", lease_id)
    assert (done["requested_left"], done["requested_right"], done["requested_ttl_ms"]) == (200, 180, 2500)
    assert "via:roam_window" in done["evidence_refs"] and done["human_label"] is None
    assert (done["applied_left"], done["applied_right"]) == (200, 180)

    # Her label, after the fact, reaches the stored move.
    lab = rig.operator("label", action_id=action_id, label="moved", who="juniper")
    assert lab["ok"] and lab["action_id"] == action_id
    relabeled = rig.outcomes(action_id)[-1]
    assert (relabeled["human_label"], relabeled["label_by"]) == ("moved", "juniper")
    assert (relabeled["status"], relabeled["observed_at"]) == (done["status"], done["observed_at"]), \
        "same row for sql-writer: same action, status and time"
    env = [json.loads(b) for ch, b in rig.pub.sent if json.loads(b)["payload"].get("human_label") == "moved"][-1]
    assert re.fullmatch(rf"pbo-{action_id}-completed-label-[0-9a-f]{{8}}", env["trace"]["outbox_event_id"])
    missing = rig.operator("label", action_id="jog-never-happened", label="not_moved")
    assert missing["ok"] is False and missing["reason"] == "action_not_found"


def test_jog_refusals(rig):
    rig.open_window()
    late = rig.operator("jog", left=150, right=150, duration_ms=500, age_s=6.0)
    assert late["ok"] is False and late["reason"] == "request_stale"
    rig.tr.set_rc(0, 60)
    rig.run(0.2)
    busy = rig.operator("jog", left=150, right=150, duration_ms=500)
    assert busy["ok"] is False and busy["reason"] == "gate:rc_owns_motors" and busy["action_id"]
    assert rig.motor_lines() == []


def test_a_jog_above_the_window_ceiling_is_refused(rig):
    rig.open_window(speed_ceiling=150)
    rep = rig.operator("jog", left=200, right=-100, duration_ms=500)
    assert rep["ok"] is False and rep["reason"] == "above_speed_ceiling" and rep["detail"] == {"speed_ceiling": 150}
    rep = rig.operator("jog", left=100, right=-151, duration_ms=500)
    assert rep["ok"] is False and rep["reason"] == "above_speed_ceiling"
    rig.run(1.0)
    assert rig.motor_lines() == []
    assert rig.operator("jog", left=150, right=-150, duration_ms=500)["ok"]
    rig.run(0.3)
    assert speeds(rig) == [(150, -150)]


def test_a_jog_does_not_outlive_the_window(rig):
    rig.open_window(minutes=1)
    rig.run(57.0)
    action_id = rig.operator("jog", left=200, right=200, duration_ms=5000)["action_id"]
    rig.run(2.0)
    assert rig.rt.tracker.telemetry.mode == "pi" and rig.rt.lease.status == "live"
    rig.run(1.5)                                   # the window's minute is over, 1.5 s before the jog would end
    assert rig.rt.lease.ended_reason == "expired" and rig.rt.pending is None
    assert rig.tr.raw_written[-1] == "stop" and rig.rt.tracker.telemetry.mode == "stop"
    n = len(rig.motor_lines())
    rig.run(3.0)
    assert len(rig.motor_lines()) == n, "no line after the window"
    final = rig.outcomes(action_id)[-1]
    assert final["status"] == "failed" and final["reason"] == "window_expired"


def test_stop_ends_a_jog_now(rig):
    rig.open_window()
    action_id = rig.operator("jog", left=200, right=200, duration_ms=5000)["action_id"]
    rig.run(1.5)
    rep = rig.operator("stop")
    assert rep["detail"]["command_stopped"] == action_id and rig.tr.raw_written[-1] == "stop"
    rig.run(0.2)
    assert rig.rt.tracker.telemetry.mode == "stop" and rig.rt.pending is None
    n = len(rig.motor_lines())
    rig.run(4.0)
    assert len(rig.motor_lines()) == n, "no more lines after a stop"
    final = rig.outcomes(action_id)[-1]
    assert final["status"] == "failed" and final["reason"] == "stopped_by_operator"


# ------------------------------------------------------------------ talk
def test_talk_is_refused_until_its_switch_is_on(rig, monkeypatch):
    monkeypatch.delenv("ORION_BODY_TALK_ENABLED", raising=False)
    rig.boot()
    assert rig.operator("talk", talk_seconds=3)["reason"] == "no_window"
    rig.open_window()
    rep = rig.operator("talk", talk_seconds=3)
    assert rep["ok"] is False and rep["reason"] == "talk_disabled"
    monkeypatch.setenv("ORION_BODY_TALK_ENABLED", "true")
    monkeypatch.delenv("ORION_BODY_HUB_WS_URL", raising=False)
    assert rig.operator("talk", talk_seconds=3)["reason"] == "talk_no_hub_url"


def test_talk_records_sends_and_answers_from_its_own_thread(rig, monkeypatch):
    from app import talk_once

    seen = {}

    def fake_record(seconds):
        seen["seconds"] = seconds
        return "UklGRg==", {"capture_device": "card1 (C920)"}, 12.5

    async def fake_send(url, lease_id, clip, meta, *, ended_at, on_sent, lease_live):
        seen.update(url=url, lease_id=lease_id, clip=clip, meta=meta, ended_at=ended_at)
        on_sent()

    monkeypatch.setenv("ORION_BODY_TALK_ENABLED", "true")
    monkeypatch.setenv("ORION_BODY_HUB_WS_URL", "ws://hub.test/ws")
    real = talk_once.talk
    monkeypatch.setattr(talk_once, "talk", lambda s, lease, **kw: real(s, lease, record=fake_record, send=fake_send, **kw))
    lease_id = rig.open_window()
    assert rig.operator("talk", talk_seconds=4, request_id="talk-1") is None, "the answer comes from the talk thread"
    rig.rt.roam._talk.join(5.0)
    rep = [r for r in rig.replies() if r["request_id"] == "talk-1"]
    assert len(rep) == 1 and rep[0]["ok"] is True and rep[0]["op"] == "talk"
    assert rep[0]["detail"]["sent"] is True and rep[0]["detail"]["capture_device"] == "card1 (C920)"
    assert seen == {"seconds": 4.0, "url": "ws://hub.test/ws", "lease_id": lease_id, "clip": "UklGRg==",
                    "meta": {"capture_device": "card1 (C920)"}, "ended_at": 12.5}
    assert rig.motor_lines() == [], "talk never moves the car"


def test_talk_can_be_pressed_again_while_the_first_answer_is_on_its_way(rig, monkeypatch):
    import threading

    from app import talk_once

    mic, answer, live, calls = threading.Event(), threading.Event(), [], []

    def talk(seconds, lease_id, *, on_result, lease_live):
        calls.append(lease_id)
        mic.wait(5)
        on_result({"sent": True, "reason": None})
        answer.wait(5)
        live.append(lease_live())
        return {"sent": True, "listen_ended": "answer_played"}

    monkeypatch.setenv("ORION_BODY_TALK_ENABLED", "true")
    monkeypatch.setenv("ORION_BODY_HUB_WS_URL", "ws://hub.test/ws")
    monkeypatch.setattr(talk_once, "talk", talk)
    lease_id = rig.open_window()
    assert rig.operator("talk", talk_seconds=3, request_id="one") is None
    assert rig.operator("talk", talk_seconds=3, request_id="too-soon")["reason"] == "talk_busy", "the mic is still hers"
    mic.set()
    until = time.time() + 5
    while not [r for r in rig.replies() if r["request_id"] == "one"] and time.time() < until:
        time.sleep(0.01)
    first = rig.rt.roam._talk
    assert first.is_alive(), "still listening for its answer"
    assert rig.operator("talk", talk_seconds=3, request_id="two") is None
    second = rig.rt.roam._talk
    assert second is not first and first.is_alive()
    until = time.time() + 5
    while not [r for r in rig.replies() if r["request_id"] == "two"] and time.time() < until:
        time.sleep(0.01)
    assert calls == [lease_id, lease_id]
    mic.clear()
    assert rig.operator("talk", talk_seconds=3, request_id="three") is None
    answer.set()
    first.join(5)
    second.join(5)  # the same answer ends it too; left running, it could write into `live` after the clear below
    answer.clear()
    assert rig.operator("talk", talk_seconds=3, request_id="four")["reason"] == "talk_busy", "the first answer ended, not her clip"
    mic.set()
    third = rig.rt.roam._talk
    live.clear()
    assert rig.operator("close_window")["ok"] is True
    assert rig.open_window() != lease_id
    answer.set()
    second.join(5)
    third.join(5)
    assert not second.is_alive() and live == [False], "their window closed, so both stop listening; a new one is not theirs"


def test_talk_once_says_why_nothing_was_sent():
    from app import talk_once

    def no_mic(seconds):
        raise RuntimeError("ORION_BODY_AUDIO_MIC is unset")

    async def never(*a, **kw):
        raise AssertionError("nothing to send")

    res = talk_once.talk(2, "window:j:1", env={}, record=no_mic, send=never)
    assert res["sent"] is False and res["reason"] == "mic_failed" and "AUDIO_MIC" in res["error"]
    res = talk_once.talk(2, "window:j:1", env={}, record=lambda s: (None, None, None), send=never)
    assert res["sent"] is False and res["reason"] == "no_audio_captured"

    async def hub_down(*a, **kw):
        raise ConnectionRefusedError("hub not listening")

    told = []
    res = talk_once.talk(2, "window:j:1", env={}, record=lambda s: ("UklGRg==", None, None), send=hub_down,
                         on_result=told.append)
    assert res["sent"] is False and res["reason"] == "hub_unreachable" and len(told) == 1


def test_record_clip_opens_the_mic_only_for_the_seconds_asked(monkeypatch):
    from app import talk_once

    class Proc:
        returncode = 0
        terminated = False

        def terminate(self):
            self.terminated = True

        def communicate(self, timeout=None):
            return b"RIFF" + b"\0" * 200, b""

    proc, slept = Proc(), []
    before = time.monotonic()
    clip, _meta, ended_at = talk_once.record_clip(3.0, spawn=lambda: proc, sleep=slept.append)
    assert slept == [3.0] and proc.terminated and clip.startswith("UklGR")
    assert before <= ended_at <= time.monotonic(), "the moment the recording stopped"


# ------------------------------------------------------------------ the Pi CLI and its socket ops
def test_control_socket_roam_ops(rig):
    rig.boot()
    ctl = rig.rt.roam.control
    assert ctl({"do": "start", "intent": "look", "why": "test"})["reason"] == "no_window"
    opened = ctl({"do": "window_open", "who": "juniper", "minutes": 20, "speed_ceiling": 190})
    assert opened["status"] == "ok" and opened["lease_id"].startswith("window:juniper:")
    assert ctl({"do": "window_open", "who": "juniper", "minutes": 0})["reason"] == "window_already_open"
    rig.run(0.2)
    started = ctl({"do": "start", "intent": "look around", "why": "started at the Pi", "max_seconds": 30})
    assert started["status"] == "ok" and started["roam_id"].startswith("roam-")
    rig.run(1.0)
    st = ctl({"do": "status"})
    assert st["roam"]["phase"] == "cruising" and st["speed_cap"] == 255 and st["roam_enabled"] is True
    # This window's 190 ceiling no longer bites: the fitted fast is 160.
    assert st["paces"] == {"slow": 110, "cruise": 150, "fast": 160} and st["nav"]["free"] == [1.0] * 9
    assert ctl({"do": "stop"})["status"] == "ok" and rig.rt.roam.ended.reason == "stopped_by_juniper"
    assert ctl({"do": "window_close"})["status"] == "ok"
    assert ctl({"do": "window_open", "minutes": 999})["reason"] == "minutes_out_of_range"
    assert ctl({"do": "nonsense"}) == {"status": "rejected", "reason": "unknown_op"}
    assert ctl({"do": "start", "intent": "", "why": "x"}) == {"status": "rejected", "reason": "bad_request"}


def test_cli_words_become_control_socket_requests(monkeypatch, capsys):
    from app import cli

    sent = []
    monkeypatch.setenv("ORION_BODY_OPERATOR", "juniper")
    monkeypatch.setattr(cli, "control_call", lambda req, timeout=5.0: sent.append(req) or {"status": "ok"})
    assert cli.main(["window", "open", "--minutes", "40", "--ceiling", "180"]) == 0
    assert cli.main(["roam", "start", "--intent", "find the door", "--why", "bored", "--seconds", "120"]) == 0
    assert cli.main(["roam-status"]) == 0
    assert cli.main(["roam", "stop"]) == 0
    assert cli.main(["window", "close"]) == 0
    assert sent == [
        {"op": "roam", "do": "window_open", "who": "juniper", "minutes": 40, "speed_ceiling": 180},
        {"op": "roam", "do": "start", "who": "juniper", "intent": "find the door", "why": "bored", "max_seconds": 120},
        {"op": "roam", "do": "status"},
        {"op": "roam", "do": "stop", "who": "juniper"},
        {"op": "roam", "do": "window_close", "who": "juniper"},
    ]
    monkeypatch.setattr(cli, "control_call", lambda req, timeout=5.0: {"status": "rejected", "reason": "no_window"})
    assert cli.main(["roam", "start"]) == 1
    capsys.readouterr()


# ------------------------------------------------------------------ the nav link
def test_nav_link_counts_each_frame_once_and_keeps_the_last_good_answer(rig):
    link, fake = rig.link, rig.fake
    assert link.nav() is None and link.take_shift() == (None, 0.0)
    fake.nav_shift = 2.0
    link.poll_nav_once()
    link.poll_nav_once()                      # the same frame again (the clock did not move)
    assert link.take_shift() == (2.0, 2.0), "one frame, one shift"
    rig.clock.advance(0.1)
    fake.nav_shift = 0.5
    link.poll_nav_once()
    rig.clock.advance(0.1)
    fake.nav_shift = 4.0
    link.poll_nav_once()
    assert link.take_shift() == (4.0, 4.5) and link.take_shift() == (None, 0.0)
    good = link.nav()
    fake.nav_free = [1.0] * 8                 # a malformed answer
    rig.clock.advance(0.1)
    link.poll_nav_once()
    assert link.nav() == good and "nine numbers" in link.last_nav_error
    fake.nav_free = [1.0] * 8 + [1.5]
    link.poll_nav_once()
    assert link.nav() == good
    fake.nav_down = True
    link.poll_nav_once()
    assert link.nav() == good and "ConnectionRefusedError" in link.last_nav_error
    assert link.nav_wanted is False, "polled only while a window is open"
    rig.open_window()
    assert link.nav_wanted is True
    rig.operator("close_window")
    assert link.nav_wanted is False


# ------------------------------------------------------------------ a roam cut by a restart
def crash(sim_exe, path, seconds: float):
    """A roam runs, then the process dies: no shutdown, no last segment. Returns (roam_id, lease_id)."""
    r = Rig(sim_exe, store=BodyStore(path))
    try:
        lease_id = r.open_window(speed_ceiling=180)
        roam_id = r.start_roam(lease_id, chooser="orion", intent="find the door", why="I heard it open")
        r.run(seconds)
        assert r.rt.roam.active
        assert all(s["roam_ended_reason"] is None for s in r.segments())
        r.store.close()
    finally:
        r.kill()
    return roam_id, lease_id


def outbox_segments(store) -> list[dict]:
    rows = store._db.execute("SELECT body FROM outbox WHERE channel = ? ORDER BY id",
                             (roam_mod.ROAM_SEGMENT_CHANNEL,)).fetchall()
    return [json.loads(b)["payload"] for (b,) in rows]


@pytest.mark.parametrize("seconds,seq_no", [(2.0, 0), (32.0, 1)])
def test_a_roam_cut_by_a_crash_is_closed_once_at_the_next_start(sim_exe, tmp_path, seconds, seq_no):
    path = tmp_path / "body.sqlite"
    roam_id, lease_id = crash(sim_exe, path, seconds)
    for start in range(3):                       # the daemon starts three times
        r = Rig(sim_exe, store=BodyStore(path), require_durable_ack=True)
        try:
            closing = [s for s in outbox_segments(r.store) if s["roam_ended_reason"]]
            assert len(closing) == 1, f"start {start}: one ending, never two"
            seg = closing[0]
            PhysicalBodyRoamSegmentV1.model_validate(seg)
            assert r.store.open_roam() is None
            assert r.store.is_acked(f"pbr-{seg['segment_id']}") is False, "it waits for its durable ack"
            assert (seg["roam_id"], seg["lease_id"], seg["seq_no"]) == (roam_id, lease_id, seq_no)
            assert seg["segment_id"] == f"{roam_id}-{seq_no:04d}" and seg["roam_ended_reason"] == "runtime_restart"
            assert (seg["started_by"], seg["intent"], seg["why"]) == ("orion", "find the door", "I heard it open")
            assert seg["speed_ceiling"] == 180 and seg["uno_session"]
            assert seg["trace"] == [] and seg["driven_share"] == 0.0 and seg["shift_px_total"] == 0.0
            assert seg["started_at"] == seg["ended_at"], "no time is claimed after the last stored moment"
            assert [e[1] for e in seg["events"]] == ["end_not_observed"]
            if seq_no:
                before = [s for s in outbox_segments(r.store) if s["seq_no"] == seq_no - 1]
                assert before[0]["ended_at"] == seg["started_at"], "it follows the last stored segment"
            r.store.close()
        finally:
            r.kill()


def test_a_crash_between_queueing_and_clearing_leaves_the_roam_open_and_queues_it_once(sim_exe, tmp_path, monkeypatch):
    path = tmp_path / "body.sqlite"
    crash(sim_exe, path, 1.0)
    real = BodyStore._set_open_roam

    def dies(self, record):
        raise RuntimeError("power cut")

    monkeypatch.setattr(BodyStore, "_set_open_roam", dies)
    r = Rig(sim_exe, store=BodyStore(path))      # the daemon still starts
    try:
        assert outbox_segments(r.store) == [] and r.store.open_roam() is not None, "both or neither"
        r.store.close()
    finally:
        r.kill()
    monkeypatch.setattr(BodyStore, "_set_open_roam", real)
    r = Rig(sim_exe, store=BodyStore(path))
    try:
        assert len(outbox_segments(r.store)) == 1 and r.store.open_roam() is None
    finally:
        r.kill()


@pytest.mark.parametrize("how", ["stop", "shutdown"])
def test_a_roam_that_ended_normally_is_not_closed_again(sim_exe, tmp_path, how):
    path = tmp_path / "body.sqlite"
    r = Rig(sim_exe, store=BodyStore(path))
    try:
        r.start_roam()
        r.run(1.0)
        assert r.store.open_roam() is not None
        r.operator("stop") if how == "stop" else r.rt.shutdown()
        assert r.store.open_roam() is None
        ended = outbox_segments(r.store)
        r.store.close()
    finally:
        r.kill()
    r = Rig(sim_exe, store=BodyStore(path))
    try:
        assert outbox_segments(r.store) == ended and len(ended) == 1
    finally:
        r.kill()


def test_an_ending_that_could_not_be_queued_is_not_called_a_restart_later(rig, monkeypatch):
    rig.start_roam()
    rig.run(1.0)

    def full(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(rig.store, "enqueue_segment", full)
    assert rig.operator("stop")["ok"]
    assert rig.store.open_roam() is None


def test_an_unreadable_open_roam_record_does_not_stop_the_daemon(sim_exe, tmp_path):
    store = BodyStore(tmp_path / "body.sqlite")
    store.save_open_roam('{"roam_id": "roam-1"}')
    r = Rig(sim_exe, store=store)
    try:
        r.boot()
        assert store.open_roam() is None and outbox_segments(store) == []
    finally:
        r.kill()


def test_the_open_roam_is_written_once_at_the_start_and_once_per_segment(rig, monkeypatch):
    writes = []
    real = BodyStore._set_open_roam
    monkeypatch.setattr(BodyStore, "_set_open_roam", lambda self, rec: (writes.append(rec), real(self, rec))[1])
    rig.start_roam()
    rig.run(65.0)
    assert rig.rt.roam.active and len(writes) == 1 + len(rig.segments()) == 3


# ------------------------------------------------------------------ what the motors were last told
def test_status_shows_the_speeds_of_a_jog_and_of_a_single_move(rig):
    lease_id = rig.open_window()
    n = len(rig.statuses())
    assert rig.operator("jog", left=140, right=-120, duration_ms=600)["ok"]
    rig.run(0.1)
    st = rig.statuses()[n]
    assert (st["left"], st["right"], st["phase"]) == (140, -120, "idle"), "said at once, not at the next second"
    assert (rig.rt.roam.status().left, rig.rt.roam.status().right) == (140, -120)
    rig.run(1.2)
    assert rig.rt.pending is None and (rig.statuses()[-1]["left"], rig.statuses()[-1]["right"]) == (0, 0)
    assert rig.ask(lease_id)[0] == "admitted"
    rig.run(0.1)
    assert (rig.statuses()[-1]["left"], rig.statuses()[-1]["right"]) == (110, 110)


# ------------------------------------------------------------------ labels, close, repeated stop
def test_a_label_carries_the_time_juniper_asked_for_it(rig):
    rig.open_window()
    action_id = rig.operator("jog", left=150, right=150, duration_ms=300)["action_id"]
    rig.finish_move()
    # The second request was made first and arrives last.
    assert rig.operator("label", action_id=action_id, label="moved")["ok"]
    asked = rig.clock.wall()
    assert rig.operator("label", action_id=action_id, label="not_moved", age_s=30.0)["ok"]
    outs = rig.outcomes(action_id)
    a, b = outs[-2:]
    assert (a["human_label"], b["human_label"]) == ("moved", "not_moved") and a["observed_at"] == b["observed_at"]
    ta, tb = (datetime.fromisoformat(o["labelled_at"]) for o in (a, b))
    assert ta.timestamp() == pytest.approx(asked) and (ta - tb).total_seconds() == pytest.approx(30.0)
    # An outcome with no label does not name the field: a reader built before it still accepts the row.
    assert all("labelled_at" not in o for o in outs[:-2])


@pytest.mark.parametrize("live", [True, False])
def test_close_window_ends_a_session_armed_at_the_car(rig, live):
    if live:
        ls = rig.go_live()
        assert rig.ask(ls.lease_id)[0] == "admitted"
        rig.run(0.1)
    else:
        rig.boot()
        rig.arm()
        ls = rig.rt.lease
        assert ls.status == "pending_rc_proof"
    n = len(rig.tr.raw_written)
    seen = []
    real = rig.rt.end_session
    rig.rt.end_session = lambda reason: (seen.append(rig.tr.raw_written[n:]), real(reason))[1]
    rep = rig.operator("close_window")
    assert rep["ok"] and rep["lease_id"] == ls.lease_id and rep["detail"]["ended_reason"] == "ended_by_operator"
    assert seen[0] == ["stop"], "the motors stop before the lease ends"
    assert ls.status == "ended" and ls.ended_reason == "ended_by_operator" and rig.rt.pending is None
    rows = rig.session_ended_rows()
    assert len(rows) == 1 and rows[0]["change_to"] == "ended_by_operator"
    lines = len(rig.motor_lines())
    rig.run(1.0)
    assert len(rig.motor_lines()) == lines and rig.rt.tracker.telemetry.mode == "stop"
    assert rig.operator("close_window")["reason"] == "no_window"


def test_close_window_with_no_lease_is_no_window(rig):
    rig.boot()
    rep = rig.operator("close_window")
    assert rep["ok"] is False and rep["reason"] == "no_window"


def test_a_stop_repeated_under_one_request_id_is_harmless(rig):
    """The panel sends STOP every 0.5 s until it is answered. Each copy: one more reply, one more stop line."""
    rig.start_roam()
    rig.run(1.0)
    wire = rig.operator_wire("stop", request_id="op-stop-1")
    n = len(rig.tr.raw_written)
    for _ in range(3):
        rig.rt.roam.inbox.put("operator", wire)
    rig.run(0.05)
    rig.rt.roam.inbox.put("operator", wire)      # one more, later
    rig.run(0.05)
    reps = [x for x in rig.replies() if x["request_id"] == "op-stop-1"]
    assert len(reps) == 4 and all(x["ok"] for x in reps)
    # The first writes two (the roam's own end, then STOP is STOP); every copy after it writes one.
    assert rig.tr.raw_written[n:] == ["stop"] * 5
    assert rig.rt.lease.status == "live", "the window stays open"
    assert_ended(rig, "stopped_by_juniper")
