"""The car's front distance sensor ("the eyes") and the blurred close-up, in the roam reflex and through the real loop.

The readings below were taken on the car on 2026-12-31 (docs/hardware/orion-body-wiring.md).
"""

from __future__ import annotations

import pytest

from app import roam
from app.roam import Paces, Reflex, Seen, paces_from, range_free, reflex
from app.serial_protocol import DIST_FAR
from p6 import Rig
from sim import build_sim
from test_roam import V20Sim, speeds

OPEN = (1.0,) * 9
P = paces_from({}, 200)
CRUISING = Reflex(phase="cruising", hold_why=None)


@pytest.fixture(scope="session")
def sim_exe(tmp_path_factory):
    return build_sim(tmp_path_factory.mktemp("sim_eyes"))


@pytest.fixture
def rig(sim_exe):
    r = Rig(sim_exe)
    yield r
    r.kill()


def tick(state=CRUISING, **kw):
    return reflex(state, Seen(**{"now": 0.0, "free": OPEN, "shift_px": 3.0, "last_left": 150, "last_right": 150, **kw}), P)


def events(rig, word) -> list:
    return [e[2] for s in rig.segments() for e in s["events"] if e[1] == word]


def events_now(rig) -> list:
    return [e for e in rig.rt.roam.run.seg.events if e[1] == "learned"]


# ------------------------------------------------------------------ the scale
def test_a_distance_reads_on_the_camera_scale():
    assert range_free(None) is None and range_free(DIST_FAR) == 1.0
    # The nose is 1 cm ahead of the eyes, so 31 cm is 30 cm of room.
    assert range_free(31) == pytest.approx(roam.STOP_LINE) and range_free(41) == pytest.approx(roam.CLEAR_LINE)
    assert range_free(81) == 1.0 and range_free(1) == 0.0 and range_free(0) == 0.0
    # By hand: 61 cm is 60 cm of room, halfway from 40 to 80, so halfway from 0.40 to 0.70.
    assert range_free(61) == pytest.approx(0.55)
    vals = [range_free(cm) for cm in range(0, 201)]
    assert vals == sorted(vals), "more room never reads as less"


@pytest.mark.parametrize("read, drives_on", [(8, False), (9, False), (20, False), (21, False), (50, True), (51, True),
                                             (100, True), (102, True)])
def test_what_the_eyes_read_on_the_car_stops_it_near_and_not_far(read, drives_on):
    _, d = tick(range_cm=read)
    assert (d.left > 0 and d.right > 0) is drives_on, (read, d)


# ------------------------------------------------------------------ the rules
def test_the_eyes_stop_a_car_whose_camera_calls_the_floor_open():
    """The fault of 2026-12-30: a surface at the nose read as open floor to the horizon."""
    state, d = tick(range_cm=20)
    assert d.phase == "avoiding" and d.left == -d.right, "no forward motion: a turn in place"
    assert [e[0] for e in d.events] == ["near", "avoid"] and d.events[0] == ("near", 20)
    # The turn goes on at 35 cm (between stop and clear) and ends with more than 40 cm of room.
    state, d = tick(state, now=0.25, range_cm=35)
    assert d.phase == "avoiding" and d.events == ()
    state, d = tick(state, now=0.5, range_cm=45)
    assert d.phase == "cruising" and d.left > 0 and d.right > 0


def test_far_eyes_never_open_a_way_the_camera_calls_blocked():
    _, d = tick(free=(0.1,) * 9, range_cm=DIST_FAR)
    assert d.phase == "avoiding" and [e[0] for e in d.events] == ["avoid"], "the camera stopped it, so no near event"


def test_a_thing_at_middle_distance_slows_the_car_and_turns_it_to_an_open_side():
    _, clear = tick(range_cm=DIST_FAR)
    _, d = tick(range_cm=50)
    assert (clear.left, clear.right) == (150, 150)
    assert d.phase == "cruising" and max(d.left, d.right) < 150 and d.left != d.right


def test_lost_eyes_mean_the_slow_pace_whatever_was_asked():
    for pace in ("cruise", "fast"):
        _, d = tick(pace=pace, eyes_lost=True)
        assert (d.left, d.right) == (110, 110), pace
    _, d = tick(pace="hold", eyes_lost=True)
    assert (d.left, d.right) == (0, 0), "hold stays hold"


# ------------------------------------------------------------------ through the real loop
def test_one_missed_ping_does_not_open_the_way(rig):
    rig.start_roam()
    rig.run(1.0)
    rig.see(12)
    rig.run(0.5)
    assert speeds(rig)[-1] in ((-110, 110), (110, -110))
    n = len(speeds(rig))
    rig.see(-1)                       # "nothing within 2 m" for 0.3 s, as the sensor did on the car with a hand near it
    rig.run(0.2)
    rig.see(12)
    rig.run(0.5)
    assert all(l == -r for l, r in speeds(rig)[n:]), "no forward line in between"
    rig.see(-1)
    rig.run(1.0)
    assert speeds(rig)[-1] == (150, 150), "and it does go on once the way stays open"
    rig.operator("stop")
    assert events(rig, "near")[0] == 12


def test_eyes_that_stop_answering_slow_the_car_and_the_segment_says_so(rig):
    rig.start_roam()
    rig.run(1.0)
    assert speeds(rig)[-1] == (150, 150)
    rig.see(-2)                       # the dead sensor of 2026-12-30: it never answers
    rig.run(1.0)
    assert speeds(rig)[-1] == (110, 110)
    rig.see(-1)
    rig.run(0.6)
    assert speeds(rig)[-1] == (150, 150)
    rig.operator("stop")
    assert events(rig, "eyes") == ["lost", "back"]


def test_eyes_that_answered_and_then_stay_silent_end_the_roam(rig):
    rig.start_roam()
    rig.run(1.0)
    rig.see(-2)
    rig.run(roam.EYES_FRESH_S + roam.EYES_END_S - 0.5)
    assert rig.rt.roam.run is not None and speeds(rig)[-1] == (110, 110), "slow first"
    rig.run(1.0)
    assert rig.rt.roam.run is None and rig.rt.roam.ended.reason == "eyes_lost"
    assert rig.tr.raw_written[-1] == "stop"
    rig.run(0.5)
    assert rig.segments()[-1]["roam_ended_reason"] == "eyes_lost" and events(rig, "eyes") == ["lost"]
    assert rig.statuses()[-1]["phase"] == "ended"


def test_eyes_that_come_back_start_the_count_again(rig):
    rig.start_roam()
    rig.run(1.0)
    for _ in range(3):
        rig.see(-2)
        rig.run(roam.EYES_FRESH_S + roam.EYES_END_S - 0.5)
        rig.see(-1)
        rig.run(0.5)
    assert rig.rt.roam.run is not None


def test_eyes_that_never_answered_leave_the_roam_running_slowly(rig):
    rig.boot()
    rig.see(-2)
    rig.run(1.0)
    rig.start_roam()
    rig.run(roam.EYES_FRESH_S + roam.EYES_END_S + 2.0)
    assert rig.rt.roam.run is not None and speeds(rig)[-1] == (110, 110)


def test_a_reading_older_than_half_a_second_is_no_reading(rig):
    rig.start_roam()
    rig.run(0.5)
    t = rig.clock.mono()
    rig.rt.roam._ranges.clear()
    rig.rt.roam._ranges.append((t - 0.4, 15))
    assert rig.rt.roam._range(t) == (15, False)
    assert rig.rt.roam._range(t + 0.2) == (None, True)


def test_a_blurred_close_up_turns_the_car_away_and_a_dark_frame_still_holds_it(rig):
    rig.start_roam()
    rig.run(1.0)
    rig.fake.nav_free, rig.fake.nav_floor_seen, rig.fake.nav_close_up = [0.0] * 9, False, True
    rig.run(0.6)
    left, right = speeds(rig)[-1]
    assert left == -right != 0 and rig.rt.roam.run.phase == "avoiding"
    rig.fake.nav_close_up = False     # too dark to tell: blind, as before
    rig.run(0.6)
    assert rig.rt.roam.run.phase == "holding"
    rig.operator("stop")
    assert events(rig, "close_up") == [None]


def test_one_false_close_up_costs_a_moment_and_not_the_roam(rig):
    rig.start_roam()
    rig.run(1.0)
    rig.fake.nav_free, rig.fake.nav_floor_seen, rig.fake.nav_close_up = [0.0] * 9, False, True
    rig.run(0.25)
    rig.fake.nav_free, rig.fake.nav_floor_seen, rig.fake.nav_close_up = [1.0] * 9, True, False
    rig.run(0.6)
    assert speeds(rig)[-1] == (150, 150) and rig.rt.roam.run.escapes == 0


def test_a_close_up_with_no_measured_shift_still_ends_the_roam(rig):
    """Turning against a thing with a picture that shows no motion: nothing says the car moves, so it stops itself."""
    rig.start_roam()
    rig.run(1.0)
    rig.fake.nav_free, rig.fake.nav_floor_seen, rig.fake.nav_close_up = [0.0] * 9, False, True
    rig.fake.nav_shift = None
    rig.run(roam.UNMEASURED_END_S + 1.0)
    assert rig.rt.roam.ended is not None and rig.rt.roam.ended.reason == "camera_blind"


def test_firmware_without_the_sensors_drives_at_the_slow_pace(sim_exe):
    r = Rig(sim_exe, transport_cls=V20Sim)
    try:
        r.start_roam()
        r.run(1.0)
        assert speeds(r)[-1] == (110, 110)
    finally:
        r.kill()


@pytest.mark.parametrize("cm, stored", [(20, {}), (-1, {"slow": 125})])
def test_a_raise_made_against_a_thing_is_never_stored(rig, cm, stored):
    """Held by a box the car shows no motion at any speed. Coming free at 125 does not prove 110 was too slow."""
    rig.start_roam()
    rig.run(1.0)
    rig.see(cm)
    rig.fake.nav_free = [0.1] * 9
    rig.fake.nav_shift = 0.0
    rig.run(2.0)
    assert events_now(rig) and rig.rt.roam.run.trial.get("slow") == 125
    rig.fake.nav_shift = 3.0
    rig.run(2.0)
    assert rig.rt.store.roam_floors() == stored


def test_a_pace_already_at_its_limit_teaches_nothing_when_a_tick_was_told_one_less():
    """The roam of 2026-12-27 07:07Z: cruise 150 under a ceiling of 150, view still, one tick told 149."""
    paces = paces_from({"slow": 125}, 150)
    held = Reflex(phase="cruising", hold_why=None, still_since=0.0)
    _, d = reflex(held, Seen(now=1.2, free=OPEN, shift_px=0.0, last_left=113, last_right=149), paces)
    assert d.learned is None and not [e for e in d.events if e[0] == "learned"]


def test_slowing_down_and_turning_in_place_go_to_the_same_side():
    _, near_wall = tick(range_cm=60)
    _, at_wall = tick(range_cm=20)
    assert near_wall.left < near_wall.right and at_wall.left < at_wall.right


# ------------------------------------------------------------------ a wall the camera does not see
def drive_at_a_wall(rig, cm_per_s: float, delay_s: float = 0.0) -> float:
    """A car 150 cm from a wall the camera calls open floor. It rolls at cm_per_s whenever both wheels turn forward,
    and delay_s longer (what the motors and the wheels take to stop). Returns the least room it had."""
    rig.boot()
    rig.see(150)
    rig.start_roam()
    room, least, forward_until, dt = 150.0, 150.0, -1.0, 0.05
    for _ in range(int(8.0 / dt)):
        t = rig.rt.tracker.telemetry
        if t is not None and t.left > 0 and t.right > 0:
            forward_until = rig.clock.mono() + delay_s
        if rig.clock.mono() <= forward_until:
            room -= cm_per_s * dt
        least = min(least, room)
        rig.tr._send_raw(f"#sense {max(2, int(room))} 610 598 604 0 0 0 0 0 0 0 698")
        rig.run(dt)
    return least


@pytest.mark.parametrize("cm_per_s, rolls_on_s", [(20, 0.1), (40, 0.1), (60, 0.1), (40, 0.3), (60, 0.3)])
def test_the_car_stops_short_of_a_wall_the_camera_calls_open(rig, cm_per_s, rolls_on_s):
    """The last pair needs the tick that a near reading asks for at once: waiting for the next one hits the wall."""
    least = drive_at_a_wall(rig, cm_per_s, delay_s=rolls_on_s)
    assert 3.0 < least < 31.0, least


def test_without_the_eyes_the_same_car_drives_into_the_wall(rig, monkeypatch):
    monkeypatch.setattr(roam.RoamDriver, "_range", lambda self, now: (None, False))
    assert drive_at_a_wall(rig, 40) < 0.0
