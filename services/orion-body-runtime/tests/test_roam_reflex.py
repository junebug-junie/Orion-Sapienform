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
    assert (P.speed("slow"), P.speed("cruise"), P.speed("fast")) == (110, 150, 200)
    low = paces_from({}, 120)
    assert (low.speed("slow"), low.speed("cruise"), low.speed("fast")) == (110, 120, 120), "never above the ceiling"
    # A learned floor lifts that pace, and a pace is never slower than the one before it.
    up = paces_from({"slow": 170}, 200)
    assert (up.speed("slow"), up.speed("cruise"), up.speed("fast")) == (170, 170, 200)


def test_open_floor_drives_straight_at_the_cruise_speed():
    state, d = step(Reflex(), now=0.0)
    assert (d.left, d.right, d.phase) == (150, 150, "cruising") and d.events == () and d.end is None
    assert state.phase == "cruising"


def test_the_pace_word_sets_the_speed_and_no_number_is_taken_from_the_steer():
    for pace, want in (("slow", 110), ("cruise", 150), ("fast", 200)):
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
    # Back for 1.0 s, then a spin of 0.7 s, then cruising again.
    state, d = reflex(state, Seen(now=t + 0.75, free=OPEN, shift_px=0.0, last_left=-110, last_right=-110), top)
    assert (d.left, d.right, d.phase) == (-110, -110, "escaping")
    state, d = reflex(state, Seen(now=t + 1.0, free=OPEN, shift_px=0.0, last_left=-110, last_right=-110), top)
    assert d.phase == "escaping" and d.left == -d.right != 0, "spin in place"
    state, d = reflex(state, Seen(now=t + 1.75, free=OPEN, shift_px=3.0, last_left=110, last_right=-110), top)
    assert d.phase == "cruising" and d.end is None, "one escape does not end the roam"
    # Two more inside the minute. The third gets its chance: the car may drive on after it.
    for n in (2, 3):
        state, t, _ev, d = _stuck_then_escape(state, t + 1.75, top)
        state, d = reflex(state, Seen(now=t + 3.25, free=OPEN, shift_px=3.0, last_left=110, last_right=-110), top)
        assert d.end is None and d.phase == "cruising", n
        t += 1.5
    # Still stuck after it: a fourth is not tried, the roam ends.
    while d.end is None:
        t += 0.25
        state, d = reflex(state, Seen(now=t + 1.75, free=OPEN, shift_px=0.0, last_left=110, last_right=110), top)
    assert d.end == "stuck" and (d.left, d.right) == (0, 0) and len(state.escape_times) == 3
    assert [w for w, _ in d.events] == ["stuck"], "stuck a fourth time, and no fourth escape"


def test_each_escape_goes_further_and_the_second_is_faster_and_the_other_way():
    paces = paces_from({}, 200, stored={"slow": 200, "cruise": 200})
    state, t = Reflex(phase="cruising", hold_why=None), 0.0
    seen_runs = []
    for _ in range(3):
        # Still on a middling floor (no learning there) until the escape starts.
        while True:
            t += 0.25
            state, d = reflex(state, Seen(now=t, free=(0.5,) * 9, shift_px=0.0, last_left=110, last_right=110), paces)
            if d.phase == "escaping":
                break
        back = spin = 0
        speed, way = abs(d.left), None
        while d.phase == "escaping":
            if d.left == d.right:
                back += 1
            else:
                spin, way = spin + 1, "right" if d.left > 0 else "left"
            t += 0.05
            state, d = reflex(state, Seen(now=t, free=(0.5,) * 9, shift_px=3.0, last_left=d.left, last_right=d.right), paces)
        seen_runs.append((round(back * 0.05, 1), round(spin * 0.05, 1), speed, way))
    for (back_s, spin_s, _v, _w), (want_back, want_spin) in zip(seen_runs, [(1.0, 0.7), (1.4, 1.0), (1.8, 1.3)]):
        assert abs(back_s - want_back) < 0.11 and abs(spin_s - want_spin) < 0.11, seen_runs   # 0.05 s steps
    assert [v for _b, _s, v, _w in seen_runs] == [110, 150, 150], "slow first, then the cruise speed"
    assert [w for *_x, w in seen_runs] == ["right", "left", "right"], "the last side did not work: try the other"


def test_a_later_escape_goes_to_the_freer_side_again():
    top = paces_from({}, 110)
    state = Reflex(phase="cruising", hold_why=None, last_dir=1, escape_times=(0.0,))
    state, t, events, _d = _stuck_then_escape(state, 25.0, top)
    assert ("escape", "right") in events, "25 s later: a new place, so the freer side counts (equal: right)"


# ------------------------------------------------------------------ a thing at the nose
def _nose(state, now, **kw):
    return reflex(state, Seen(now=now, free=None, floor_hidden=True, shift_px=kw.pop("shift_px", 0.0), **kw), P)


def test_a_fresh_frame_with_no_floor_right_after_driving_backs_the_car_out():
    left_open = (1.0, 1.0, 1.0, 0.8, 0.8, 0.8, 0.3, 0.3, 0.3)
    state, kw = cruising()
    state, d = step(state, now=1.0, free=left_open, **kw)
    state, d = _nose(state, 1.25, **kw)
    assert (d.left, d.right, d.phase) == (0, 0, "holding") and d.events == (("blind", None),), "hold first"
    state, d = _nose(state, 1.5)
    assert d.phase == "holding" and d.events == ()
    state, d = _nose(state, 1.75)
    assert d.phase == "escaping" and (d.left, d.right) == (-110, -110)
    assert d.events == (("nose", 0.5), ("escape", "left")), "the side that was freer in the last frame with floor"
    # It runs to its end while the camera still sees no floor.
    state, d = _nose(state, 2.75, last_left=-110, last_right=-110)
    assert (d.left, d.right) == (-110, 110)
    # Floor again: drive on.
    state, d = step(state, now=3.5, last_left=-110, last_right=110)
    assert d.phase == "cruising" and d.left > 0 and d.right > 0 and state.nose_since is None


def test_a_stale_frame_still_holds_also_in_an_escape():
    state, kw = cruising()
    state, d = step(state, now=1.0, **kw)
    for i in range(12):
        state, d = step(state, now=1.25 + 0.25 * i, free=None)
        assert (d.left, d.right, d.phase) == (0, 0, "holding"), i
    state = Reflex(phase="escaping", hold_why=None, escape_started=5.0, escape_dir=1, escape_times=(5.0,))
    state, d = step(state, now=5.25, free=None, last_left=-110, last_right=-110)
    assert (d.left, d.right, d.phase) == (0, 0, "holding")


def test_no_floor_without_driving_before_it_is_only_a_dark_view():
    state = Reflex()
    for i in range(20):
        state, d = _nose(state, 0.25 * i)
        assert (d.left, d.right, d.phase) == (0, 0, "holding"), "a car that stood still has nothing at its nose to leave"


def test_a_hold_from_the_planner_wins_over_the_nose():
    state, kw = cruising()
    state, d = step(state, now=1.0, **kw)
    for i in range(6):
        state, d = _nose(state, 1.25 + 0.25 * i, pace="hold", **(kw if i == 0 else {}))
        assert (d.left, d.right, d.phase) == (0, 0, "holding")


def test_a_nose_that_stays_hidden_gets_one_escape_and_then_holds():
    state, kw = cruising()
    state, d = step(state, now=0.0, **kw)
    t, phases = 0.0, []
    while t < 12.0:
        t += 0.25
        state, d = _nose(state, t, last_left=d.left, last_right=d.right)
        assert d.end is None
        phases.append(d.phase)
    assert len(state.escape_times) == 1 and phases[-1] == "holding"
    # One frame of floor is a flicker in a dark room: the car may drive on it, but not escape blind again.
    state, d = step(state, now=12.25)
    for i in range(1, 9):
        state, d = _nose(state, 12.25 + 0.25 * i, last_left=d.left, last_right=d.right)
        assert (d.left, d.right, d.phase) == (0, 0, "holding")
    # Floor for a second, then hidden again after driving: that is a new thing at the nose.
    for i in range(5):
        state, d = step(state, now=15.0 + 0.25 * i, last_left=d.left, last_right=d.right)
    assert d.phase == "cruising" and not state.nose_tried
    for i in range(1, 4):
        state, d = _nose(state, 16.0 + 0.25 * i, last_left=d.left, last_right=d.right)
    assert d.phase == "escaping" and len(state.escape_times) == 2


def test_escapes_more_than_a_minute_apart_do_not_end_the_roam():
    top = paces_from({}, 110)
    state, t = Reflex(phase="cruising", hold_why=None), 0.0
    for _ in range(4):
        state, t, _ev, d = _stuck_then_escape(state, t, top)
        state, d = reflex(state, Seen(now=t + 2.5, free=OPEN, shift_px=3.0, last_left=110, last_right=-110), top)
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
    _, spin = reflex(state, Seen(now=t + 1.25, free=free, shift_px=0.0, last_left=-110, last_right=-110), top)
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

    assert learn_limits({}) == {"slow": 140, "cruise": 180, "fast": 230}
    assert learn_limits({"cruise": 180}) == {"slow": 140, "cruise": 210, "fast": 230}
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
