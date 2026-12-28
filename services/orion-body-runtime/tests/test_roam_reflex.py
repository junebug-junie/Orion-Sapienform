"""The roam reflex is a pure function (app/roam.py reflex). These tests need no hardware, no clock and no
camera: nine free-floor numbers and a shift go in, two motor speeds and a phase come out.

Free roam spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md
"""

from __future__ import annotations

from app import roam
from app.roam import Drive, Paces, Reflex, Seen, paces_from, reflex

OPEN = (1.0,) * 9
P = paces_from({}, 200)


def step(state, **kw):
    kw.setdefault("free", OPEN)
    kw.setdefault("shift_px", 3.0)
    return reflex(state, Seen(**kw), kw.pop("paces", None) or P)


def cruising(left=150, right=150):
    return Reflex(phase="cruising", hold_why=None), dict(last_left=left, last_right=right)


def test_pace_table_and_ceiling():
    # Fitted numbers (orion/embodiment/roam/pace_policy.py): fast came down to 160 because no stored
    # segment has ever recorded a speed above 160, so 200 had no receipt for it.
    assert (P.speed("slow"), P.speed("cruise"), P.speed("fast")) == (110, 150, 160)
    low = paces_from({}, 120)
    assert (low.speed("slow"), low.speed("cruise"), low.speed("fast")) == (110, 120, 120), "never above the ceiling"
    # A learned floor lifts that pace, and a pace is never slower than the one before it.
    up = paces_from({"slow": 170}, 200)
    assert (up.speed("slow"), up.speed("cruise"), up.speed("fast")) == (170, 170, 170)


def test_open_floor_drives_straight_at_the_cruise_speed():
    state, d = step(Reflex(), now=0.0)
    assert (d.left, d.right, d.phase) == (150, 150, "cruising") and d.events == () and d.end is None
    assert state.phase == "cruising"


def test_the_pace_word_sets_the_speed_and_no_number_is_taken_from_the_steer():
    for pace, want in (("slow", 110), ("cruise", 150), ("fast", 160)):
        _, d = step(Reflex(), now=0.0, pace=pace)
        assert (d.left, d.right) == (want, want), pace


def test_forward_speed_shrinks_with_the_free_floor_ahead():
    # Worked by hand: ahead 0.475 is halfway from the stop line (0.25) to the full line (0.70), so the
    # speed is halfway from slow (110) to cruise (150) = 130. Sides equal: no turn.
    free = (0.475,) * 9
    _, d = step(Reflex(), now=0.0, free=free)
    assert (d.left, d.right, d.phase) == (130, 130, "cruising")
    _, d = step(Reflex(), now=0.0, free=(0.26,) * 9)
    assert d.left == d.right and 110 <= d.left <= 112


def test_a_block_on_the_left_turns_the_car_right_and_the_other_way_round():
    left_blocked = (0.1, 0.1, 0.2, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0)
    _, d = step(Reflex(), now=0.0, free=left_blocked)
    assert d.phase == "cruising" and d.left > d.right > 0, "turn right: the left wheel runs faster"
    _, d = step(Reflex(), now=0.0, free=tuple(reversed(left_blocked)))
    assert d.phase == "cruising" and d.right > d.left > 0


def test_a_steer_leans_the_turn_and_never_lifts_a_wheel_above_the_ceiling():
    _, right = step(Reflex(), now=0.0, bias=1.0)
    _, left = step(Reflex(), now=0.0, bias=-1.0)
    assert right.left > right.right and left.right > left.left
    for d in (right, left):
        assert max(abs(d.left), abs(d.right)) <= 200
    _, capped = reflex(Reflex(), Seen(now=0.0, free=OPEN, bias=1.0, pace="fast"), paces_from({}, 130))
    assert max(capped.left, capped.right) <= 130


def test_below_the_stop_line_there_is_no_forward_motion():
    # A wall ahead, more room on the right: turn in place to the right.
    wall = (0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.5, 0.6, 0.6)
    state, d = step(Reflex(), now=0.0, free=wall)
    assert d.phase == "avoiding" and (d.left, d.right) == (110, -110) and ("avoid", "right") in d.events
    # More room on the left: the other way.
    _, d2 = step(Reflex(), now=0.0, free=tuple(reversed(wall)))
    assert (d2.left, d2.right) == (-110, 110) and ("avoid", "left") in d2.events
    # It keeps turning the same way until the floor ahead is past the clear line (0.40), so it cannot
    # flip left and right in front of a corner.
    flip = (0.6, 0.6, 0.5, 0.3, 0.3, 0.3, 0.1, 0.1, 0.1)   # ahead 0.3: above stop, below clear
    state, d3 = step(state, now=0.25, free=flip, last_left=110, last_right=-110)
    assert d3.phase == "avoiding" and (d3.left, d3.right) == (110, -110) and d3.events == ()
    state, d4 = step(state, now=0.5, free=(0.5,) * 9, last_left=110, last_right=-110)
    assert d4.phase == "cruising" and d4.left > 0 and d4.right > 0


def test_a_strong_lean_picks_the_side_of_a_turn_in_place():
    wall = (0.1,) * 6 + (0.5, 0.6, 0.6)    # the freer side is the right
    _, d = step(Reflex(), now=0.0, free=wall, bias=-0.8)
    assert (d.left, d.right) == (-110, 110), "the planner said left"
    _, d = step(Reflex(), now=0.0, free=wall, bias=-0.1)
    assert (d.left, d.right) == (110, -110), "a weak lean does not"


def test_no_fresh_frame_holds_and_a_fresh_one_resumes():
    state, kw = cruising()
    state, d = step(state, now=1.0, free=None, **kw)
    assert (d.left, d.right, d.phase) == (0, 0, "holding") and d.events == (("blind", None),)
    state, d = step(state, now=1.25, free=None)
    assert (d.left, d.right, d.phase) == (0, 0, "holding") and d.events == (), "said once"
    state, d = step(state, now=1.5)
    assert d.phase == "cruising" and d.left == 150 and ("resume", "blind") in d.events


def test_pace_hold_stops_the_car():
    state, kw = cruising()
    state, d = step(state, now=1.0, pace="hold", **kw)
    assert (d.left, d.right, d.phase) == (0, 0, "holding") and d.events == (("hold", "pace"),)


def test_the_stall_threshold_is_the_fitted_one_and_clears_the_camera_noise():
    """What the motion fit said about this number, and what changes on the car.

    The old 0.5 px/tick sat AT the camera's own shift with the motors off: the fit's stopped bin
    measures 1.99 px/s = 0.50 px per 0.25 s tick over 163 samples. A stopped car's jitter roughly
    half the time looked like motion and reset the stuck clock. The fitted 1.42 px/tick is 2.8x
    that noise floor and 2.8x under the slowest speed the fit says moves (5.01 px/tick), so a shift
    of 1.2 px now counts as still and 4.0 px still counts as moving."""
    from orion.embodiment.roam import pace_policy

    assert roam.STALL_SHIFT_PX == pace_policy.STALL_SHIFT_PX == 1.42

    state, kw = cruising()
    for i in range(1, 5):   # over the old 0.5, under the fitted 1.42: this is a stopped car's noise
        state, d = step(state, now=0.25 * i, shift_px=1.2, **kw)
        assert d.learned is None and state.still_since == 0.25, i
    state, d = step(state, now=1.25, shift_px=1.2, **kw)
    assert d.learned == ("cruise", 165), "the clock survived the noise and fired"

    moved, dm = step(Reflex(phase="cruising", hold_why=None), now=1.25, shift_px=4.0, **kw)
    assert moved.still_since is None and dm.events == () and dm.learned is None, "4 px/tick is motion"


def test_a_speed_that_shows_no_shift_on_open_floor_raises_its_pace_floor():
    state, kw = cruising()
    for i in range(1, 5):   # 0.25 s ticks: still since 0.25, one second later is 1.25
        state, d = step(state, now=0.25 * i, shift_px=0.0, **kw)
        assert d.phase == "cruising" and d.learned is None, i
    state, d = step(state, now=1.25, shift_px=0.0, **kw)
    assert d.learned == ("cruise", 165) and ("learned", ["cruise", 165]) in d.events and d.phase == "cruising"
    assert state.still_since is None, "the clock starts again for the new speed"
    # At the ceiling there is nothing to raise: the same stillness becomes "stuck" instead.
    top = paces_from({}, 150)
    state, kw = cruising()
    for i in range(1, 7):
        state, d = reflex(state, Seen(now=0.25 * i, free=OPEN, shift_px=0.0, **kw), top)
        assert d.learned is None
    assert d.phase == "cruising"
    state, d = reflex(state, Seen(now=1.75, free=OPEN, shift_px=0.0, **kw), top)
    assert d.phase == "escaping" and d.learned is None


def test_no_learning_near_a_wall_or_from_an_unmeasured_shift():
    # Free floor ahead below the full line: the car may be pushing on something. Not a speed lesson.
    state, kw = cruising(130, 130)
    for i in range(1, 6):
        state, d = step(state, now=0.25 * i, free=(0.5,) * 9, shift_px=0.0, **kw)
        assert d.learned is None
    # shift None = not measured: no evidence either way, the stillness clock does not start.
    state, kw = cruising()
    for i in range(1, 12):
        state, d = step(state, now=0.25 * i, shift_px=None, **kw)
        assert d.learned is None and d.phase == "cruising"
    assert state.still_since is None


def test_a_turn_in_place_that_does_not_turn_raises_the_slow_floor():
    wall = (0.1,) * 9
    state, d = step(Reflex(), now=0.0, free=wall)
    assert d.phase == "avoiding"
    for i in range(1, 5):   # still since 0.25
        state, d = step(state, now=0.25 * i, free=wall, shift_px=0.0, last_left=110, last_right=-110)
        assert d.learned is None
    state, d = step(state, now=1.25, free=wall, shift_px=0.0, last_left=110, last_right=-110)
    assert d.learned == ("slow", 125) and d.phase == "avoiding"


def _stuck_then_escape(state, t0, paces):
    """Hold the view still at the ceiling until the reflex escapes. Returns (state, time, events)."""
    events, t = [], t0
    kw = dict(last_left=paces.ceiling, last_right=paces.ceiling)
    while True:
        t += 0.25
        state, d = reflex(state, Seen(now=t, free=OPEN, shift_px=0.0, **kw), paces)
        events += list(d.events)
        if d.phase == "escaping":
            return state, t, events, d
        assert t - t0 < 3.0, "never escaped"


def test_stuck_escape_back_then_spin_then_cruise_and_three_escapes_end_the_roam():
    top = paces_from({}, 110)        # ceiling = slow: nothing to learn, so stillness is stuck
    state = Reflex(phase="cruising", hold_why=None)
    state, t, events, d = _stuck_then_escape(state, 0.0, top)
    assert 1.5 <= t <= 2.0 and (d.left, d.right) == (-110, -110), "back up first"
    assert [e[0] for e in events] == ["stuck", "escape"]
    # Back for 0.6 s, then a spin, then cruising again.
    state, d = reflex(state, Seen(now=t + 0.5, free=OPEN, shift_px=0.0, last_left=-110, last_right=-110), top)
    assert (d.left, d.right, d.phase) == (-110, -110, "escaping")
    state, d = reflex(state, Seen(now=t + 0.75, free=OPEN, shift_px=0.0, last_left=-110, last_right=-110), top)
    assert d.phase == "escaping" and d.left == -d.right != 0, "spin in place"
    state, d = reflex(state, Seen(now=t + 1.25, free=OPEN, shift_px=3.0, last_left=110, last_right=-110), top)
    assert d.phase == "cruising" and d.end is None, "one escape does not end the roam"
    # Two more inside the minute: after the third escape runs out, the roam ends "stuck".
    for n in (2, 3):
        state, t, _ev, d = _stuck_then_escape(state, t + 1.25, top)
        state, d = reflex(state, Seen(now=t + 1.25, free=OPEN, shift_px=0.0, last_left=110, last_right=-110), top)
        assert (d.end == "stuck") is (n == 3), n
    assert (d.left, d.right) == (0, 0)


def test_escapes_more_than_a_minute_apart_do_not_end_the_roam():
    top = paces_from({}, 110)
    state, t = Reflex(phase="cruising", hold_why=None), 0.0
    for _ in range(4):
        state, t, _ev, d = _stuck_then_escape(state, t, top)
        state, d = reflex(state, Seen(now=t + 1.25, free=OPEN, shift_px=3.0, last_left=110, last_right=-110), top)
        assert d.end is None and d.phase == "cruising"
        t += 40.0     # at most two escapes ever fall inside one minute


def test_the_escape_spins_toward_the_freer_side():
    top = paces_from({}, 110)
    free = (1.0, 1.0, 1.0, 0.8, 0.8, 0.8, 0.3, 0.3, 0.3)     # more room on the left
    state, t = Reflex(phase="cruising", hold_why=None), 0.0
    while True:
        t += 0.25
        state, d = reflex(state, Seen(now=t, free=free, shift_px=0.0, last_left=110, last_right=110), top)
        if d.phase == "escaping":
            break
    assert ("escape", "left") in d.events
    _, spin = reflex(state, Seen(now=t + 0.75, free=free, shift_px=0.0, last_left=-110, last_right=-110), top)
    assert (spin.left, spin.right) == (-110, 110)


def test_reflex_is_pure():
    state, kw = cruising()
    seen = Seen(now=3.0, free=(0.3, 0.5, 0.7, 0.9, 1.0, 0.9, 0.2, 0.2, 0.1), shift_px=1.0, bias=0.2, **kw)
    assert reflex(state, seen, P) == reflex(state, seen, P)
    assert isinstance(reflex(state, seen, P)[1], Drive) and isinstance(P, Paces)
    assert roam.TICK_S * 1000 < roam.MOTOR_TTL_MS, "a motor line outlives two ticks, so one late tick does not stop the car"


def test_a_turn_in_place_that_opens_no_floor_for_four_seconds_counts_as_an_escape():
    """Boxed in: the car turns, the view moves, and the floor ahead never rises. Without a limit it would
    spin until time_up. Four seconds of that is one escape, counted with the others."""
    wall = (0.1,) * 9
    state, d = step(Reflex(), now=0.0, free=wall)
    assert d.phase == "avoiding"
    t = 0.0
    while t < 3.75:
        t += 0.25
        state, d = step(state, now=t, free=wall, shift_px=3.0, last_left=110, last_right=-110)
        assert d.phase == "avoiding", t
    state, d = step(state, now=4.0, free=wall, shift_px=3.0, last_left=110, last_right=-110)
    assert d.phase == "escaping" and (d.left, d.right) == (-110, -110)
    assert [w for w, _ in d.events] == ["stuck", "escape"] and state.escape_times == (4.0,)


def test_a_turn_in_place_that_keeps_opening_the_floor_is_not_cut_short():
    state, d = step(Reflex(), now=0.0, free=(0.1,) * 9)
    t, ahead = 0.0, 0.10
    for _ in range(4):                      # every 3 s the floor ahead rises by 0.06: the turn is working
        for _ in range(12):
            t += 0.25
            state, d = step(state, now=t, free=(ahead,) * 9, shift_px=3.0, last_left=110, last_right=-110)
            assert d.phase == "avoiding", (t, ahead)
        ahead += 0.06
    # Three such turns inside a minute end the roam like any three escapes.
    state, t = Reflex(), 0.0
    state, d = step(state, now=t, free=(0.1,) * 9)
    ends = []
    for _ in range(200):
        t += 0.25
        tell = (d.left, d.right)
        state, d = step(state, now=t, free=(0.1,) * 9, shift_px=3.0, last_left=tell[0], last_right=tell[1])
        if d.end:
            ends.append((d.end, len(state.escape_times)))
            break
    assert ends == [("stuck", 3)] and t < 60.0


def test_inside_one_roam_a_floor_rises_at_most_two_steps_then_stillness_is_stuck():
    """A wedged car shows no shift at any speed. Its floor is not ramped to the window ceiling: two steps
    above the stored value, then the stuck rule runs."""
    from app.roam import learn_limits

    assert learn_limits({}) == {"slow": 140, "cruise": 180, "fast": 190}
    assert learn_limits({"cruise": 180}) == {"slow": 140, "cruise": 210, "fast": 190}
    open_floor = (1.0,) * 9
    two_up = paces_from({"slow": 140, "cruise": 180}, 255, stored={})     # this roam already tried two steps
    assert two_up.learn_limit("cruise") == 180 and two_up.speed("cruise") == 180
    state = Reflex(phase="cruising", hold_why=None)
    seen_learn = []
    t = 0.0
    for _ in range(8):
        t += 0.25
        state, d = reflex(state, Seen(now=t, free=open_floor, shift_px=0.0, last_left=180, last_right=180), two_up)
        seen_learn.append(d.learned)
        if d.phase == "escaping":
            break
    assert seen_learn == [None] * len(seen_learn), "no third step"
    assert d.phase == "escaping" and t <= 2.0
    # One step below the limit it still learns, and never past the limit.
    one_up = paces_from({"slow": 140, "cruise": 165}, 255, stored={})
    state = Reflex(phase="cruising", hold_why=None)
    for i in range(1, 6):
        state, d = reflex(state, Seen(now=0.25 * i, free=open_floor, shift_px=0.0, last_left=165, last_right=165), one_up)
    assert d.learned == ("cruise", 180)
    # The ceiling still wins when it is lower.
    assert paces_from({}, 170).learn_limit("cruise") == 170
