"""Clock-skew guard on the body-ring witness path (bug filed 2026-12-29).

Frame timestamps are stamped by this process; applied_at / ended_at / at arrive
over HTTP in the runtime's clock. These tests put a deliberate offset between the
two fake clocks and check that a window too skewed to trust answers late_pair
with a null — never "witnessed" with motion_observed false for a move that
happened, and never a shifted window that reads a pre-move frame as the after
frame.
"""

from __future__ import annotations

import numpy as np

from app.body_ring import (AFTER_DELAY_S, BodyRingService, CLOCK_SKEW_LIMIT_S,
                           CLOCK_SKEW_TRUST_S, FrameRing, SKEW_SAMPLE_WINDOW)


def _scene(seed: int = 1, h: int = 540, w: int = 700) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.normal(size=(h, w)))
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    f *= 1.0 / (1.0 + (np.hypot(kx, ky) / 0.02) ** 2)
    s = np.real(np.fft.ifft2(f))
    s = (s - s.min()) / (s.max() - s.min())
    return (20.0 + 120.0 * s).astype(np.uint8)


BIG = _scene()
STILL = np.dstack([BIG[30:510, 30:670]] * 3)   # 640x480 BGR
MOVED = np.dstack([BIG[30:510, 46:686]] * 3)   # the view shifted 16 px (4 px at 160x120)

STEP = 0.2
FPS = 5.0
TEST_THRESHOLD = 0.3


class Rig:
    """A camera on OUR fake clock. run_to(t) pushes one frame every 0.2 s up to
    t and sets the clock to t; the scene shows STILL until `moved_from`, MOVED
    after. The runtime's clock is OURS minus `skew`: a positive skew means our
    clock runs ahead of the runtime's, so a runtime timestamp `x` lands at
    `x + skew` on this clock."""

    def __init__(self, start: float = 999.0, *, skew: float = 0.0,
                 threshold=None, moved_from: float = float("inf")):
        self.t = start
        self.skew = float(skew)
        self.k = 0
        self.start = start
        self.moved_from = moved_from
        self.ring = FrameRing(seconds=3.0, fps=FPS)
        self.svc = BodyRingService(enabled=True, ring=self.ring, strength_threshold=threshold,
                                   clock=lambda: self.t, sleep=self._sleep)
        self.ring.push(start, STILL)

    def _sleep(self, s: float) -> None:
        self.t += s

    def run_to(self, t: float) -> "Rig":
        while True:
            ts = round(self.start + (self.k + 1) * STEP, 6)
            if ts > t + 1e-9:
                break
            self.k += 1
            self.ring.push(ts, MOVED if ts >= self.moved_from else STILL)
        self.t = t
        return self

    def pin(self, action_id: str, runtime_at: float, kind: str = "orion", duration_ms=None) -> dict:
        """POST /witness/pin as the runtime sends it: `at` is in THEIR clock."""
        return self.svc.pin(action_id, runtime_at, kind, duration_ms)

    def witness(self, action_id: str, runtime_applied: float, runtime_ended: float):
        """POST /witness: both stamps are in the runtime's clock."""
        return self.svc.witness(action_id, runtime_applied, runtime_ended)


def test_a_pin_call_measures_the_offset_and_health_shows_it():
    rig = Rig()
    rig.run_to(1000.5)
    # The runtime says the command applied at 1000.0 on ITS clock; our clock reads
    # 1000.5 as the call lands: we run 0.5 s ahead.
    assert rig.pin("a-1", 1000.0, duration_ms=500)["pinned"] is True
    h = rig.svc.health()
    assert h["clock_skew_s"] == 0.5
    assert h["clock_skew_age_s"] == 0.0


def test_an_offset_bigger_than_the_after_delay_refuses_the_pinned_pair():
    # Our clock runs 0.5 s ahead (> AFTER_DELAY_S). The move occupies runtime
    # 1000.0-1000.5, i.e. OUR 1000.5-1001.0; the scene only shows MOVED from
    # 1001.2. Without the guard, due = ended_at + 0.3 = 1000.8 in our clock picks
    # a frame captured BEFORE the move ended and the pair reads witnessed/false
    # for a move that happened. With it: late_pair, null, no frames uploaded.
    rig = Rig(skew=0.5, threshold=TEST_THRESHOLD, moved_from=1001.2)
    rig.run_to(1000.5)
    assert rig.pin("a-1", 1000.0, duration_ms=500)["pinned"] is True
    rig.run_to(1001.6)
    answer, frames = rig.witness("a-1", 1000.0, 1000.5)
    assert answer["witness_reason"] == "late_pair"
    assert answer["missing"] == "clock_skew"
    assert answer["motion_observed"] is None
    assert answer["clock_skew_s"] == 0.5
    assert frames == []


def test_a_fresh_sibling_estimate_refuses_the_ring_path_too():
    # The witness call itself carries no estimate, but a pin from 1 s ago does.
    rig = Rig(skew=0.5, threshold=TEST_THRESHOLD, moved_from=1001.2)
    rig.run_to(1000.5)
    assert rig.pin("a-1", 1000.0, duration_ms=500)["pinned"] is True
    rig.run_to(1001.6)
    answer, frames = rig.witness("b-unpinned", 1000.0, 1000.5)
    assert answer["witness_reason"] == "late_pair"
    assert answer["missing"] == "clock_skew"
    assert frames == []


def test_a_small_offset_is_corrected_and_rescues_a_move_the_raw_window_would_miss():
    # Our clock runs 0.2 s ahead (<= AFTER_DELAY_S, trusted). The move occupies
    # runtime 1000.0-1000.5, i.e. OUR 1000.2-1000.7; the scene settles to MOVED
    # at 1001.0. Corrected due = 1000.5 + 0.2 + 0.3 = 1001.0 -> the MOVED frame,
    # motion_observed true. Uncorrected due = 1000.8 would land on a STILL frame
    # and claim the body did not move.
    rig = Rig(skew=0.2, threshold=TEST_THRESHOLD, moved_from=1001.0)
    rig.run_to(1000.2)
    assert rig.pin("a-1", 1000.0, duration_ms=500)["pinned"] is True
    rig.run_to(1001.6)
    answer, frames = rig.witness("a-1", 1000.0, 1000.5)
    assert answer["witness_reason"] == "witnessed"
    assert answer["motion_observed"] is True
    assert answer["after_ts"] == 1001.0
    assert answer["clock_skew_s"] == 0.2
    assert len(frames) == 2
    # A witness that answers is not a refusal: the guard counter stays empty.
    assert rig.svc.health()["clock_refusals"] == {}


def test_an_arrival_below_ended_at_proves_lag_and_refuses_without_any_pin():
    # The call is sent after the drive ends, so if our clock stamps its arrival
    # below ended_at, our clock provably runs behind theirs by at least that.
    # The ring is fresh (frames to 1002.0), so this is the lag refusal firing,
    # not device_down or a missing frame.
    rig = Rig(threshold=TEST_THRESHOLD)
    rig.run_to(1002.0)
    answer, frames = rig.witness("a-1", 1000.0, 1002.5)   # ended_at is 0.5 s in OUR future
    assert answer["witness_reason"] == "late_pair"
    assert answer["missing"] == "clock_lag"
    assert answer["clock_lag_s"] == -0.5     # arrival minus ended_at: a lower bound on the lag
    assert answer["motion_observed"] is None
    assert frames == []


def test_a_sibling_estimate_from_an_earlier_drive_is_not_applied_and_the_pair_is_refused():
    # The 0.5 s estimate was measured at OUR 1000.5, long before this drive's
    # start (applied_at 1057.0), yet only 58 s old — inside the trust window.
    # It is still not used: an estimate from an earlier drive cannot bracket this
    # one, and a clock step between drives would shift the window unmeasured.
    # With no estimate for THIS drive the selected pair is refused outright
    # (missing=no_estimate): running the window uncorrected was the one path
    # that could answer "witnessed false" for a drive that really moved (the
    # move here is ours 1057.5-1058.0; due = 1057.8 lands on a pre-end frame),
    # and an ahead retina clock is undetectable from timestamps alone when
    # nothing measured it. Refuse rather than guess — motion_observed stays null
    # and no frames are uploaded.
    rig = Rig(skew=0.5, threshold=TEST_THRESHOLD, moved_from=1058.2)
    rig.run_to(1000.5)
    assert rig.pin("a-1", 1000.0, duration_ms=500)["pinned"] is True
    rig.run_to(1058.5)
    answer, frames = rig.witness("b-later", 1057.0, 1057.5)
    assert answer["witness_reason"] == "late_pair"
    assert answer["missing"] == "no_estimate"
    assert answer["motion_observed"] is None
    assert frames == []


def test_a_lagging_sibling_estimate_refuses_a_ring_before_frame_that_postdates_the_start():
    # Our clock runs 0.2 s BEHIND the runtime's (est -0.2, trusted), supplied by a
    # sibling pin taken during this drive. newest_before(applied_at) hands back our
    # frame at 1000.6 — captured in the runtime's domain at 1000.8, AFTER this drive
    # started (applied_at 1000.7). The pinned path has before_order for exactly this;
    # the ring path refuses it the same way instead of comparing a post-motion frame
    # as if it were pre-move. Without the guard this pair answers false for a real move.
    rig = Rig(skew=-0.2, threshold=TEST_THRESHOLD)
    rig.run_to(1000.6)
    assert rig.pin("c-sibling", 1000.8, kind="rc")["pinned"] is True   # est = 1000.6 - 1000.8
    rig.run_to(1001.6)
    answer, frames = rig.witness("b-ring", 1000.7, 1001.2)
    assert answer["witness_reason"] == "late_pair"
    assert answer["missing"] == "before_order"
    assert answer["before_ts"] == 1000.6
    assert frames == []


def test_arrival_below_ended_at_refuses_even_when_a_trusted_estimate_exists():
    # A fresh sibling estimate says +0.2 (trusted, brackets the drive). Yet the
    # witness call arrives 0.4 s BELOW ended_at — direct proof our clock lags by
    # >= 0.4 at witness time, contradicting the estimate (stale, or the clock
    # stepped). The direct reading wins: missing=clock_lag, not a corrected
    # window answering missing=after. With consistent clocks this cannot fire:
    # |est| <= the limit keeps arrival above ended_at for a post-drive call.
    rig = Rig(threshold=TEST_THRESHOLD)          # fake clocks identical; skew comes from the pin
    rig.run_to(1000.5)
    assert rig.pin("c-sibling", 1000.3, kind="rc")["pinned"] is True   # est = +0.2
    rig.run_to(1002.0)
    answer, frames = rig.witness("b-ring", 1000.0, 1002.4)
    assert answer["witness_reason"] == "late_pair"
    assert answer["missing"] == "clock_lag"
    assert answer["clock_lag_s"] == -0.4
    assert frames == []


def test_a_sibling_estimate_taken_during_this_drive_is_applied():
    # The sibling pin lands at OUR 1001.2 carrying runtime `at` 1000.7 (est 0.5),
    # so in the RUNTIME's domain the measurement sits at 1000.7 — at or after this
    # drive's start (applied_at 1000.5). It brackets the drive and is trusted: the
    # over-limit offset refuses the pair instead of running an uncorrected window.
    rig = Rig(skew=0.5, threshold=TEST_THRESHOLD, moved_from=1002.2)
    rig.run_to(1001.2)
    assert rig.pin("c-sibling", 1000.7, duration_ms=500)["pinned"] is True
    rig.run_to(1002.6)
    answer, frames = rig.witness("b-sibling", 1000.5, 1001.0)
    assert answer["witness_reason"] == "late_pair"
    assert answer["missing"] == "clock_skew"
    assert frames == []


def test_a_pinned_before_frame_that_does_not_predate_the_drive_is_refused():
    # The pin arrived with an `at` later than the applied_at this action witnesses
    # against: the held frame can already show post-motion scene. Refuse on order,
    # never compare it as if it were pre-move.
    rig = Rig(threshold=TEST_THRESHOLD)
    rig.run_to(1000.5)
    assert rig.pin("a-1", 1000.5, duration_ms=500)["pinned"] is True   # holds frame at 1000.4
    rig.run_to(1001.6)
    answer, frames = rig.witness("a-1", 1000.0, 1000.5)                # drive started before the pin's at
    assert answer["witness_reason"] == "late_pair"
    assert answer["missing"] == "before_order"
    assert frames == []


def test_a_refused_pin_leaves_no_estimate_behind():
    # no_before_frame: `at` sits 1.5 s past our newest frame, so no frame of ours
    # brackets it and its estimate is suspect — it must not poison the shared lane.
    rig = Rig(threshold=TEST_THRESHOLD)
    answer = rig.pin("a-1", 1000.5, duration_ms=500)     # clock and newest frame at 999.0
    assert answer["pinned"] is False
    assert answer["reason"] == "no_before_frame"
    assert rig.svc.health()["clock_skew_s"] is None


def test_an_after_frame_from_before_the_move_start_is_refused_on_order():
    # Malformed input (ended_at before applied_at): refused on order before any
    # clock logic or selection, never a verdict.
    rig = Rig(threshold=TEST_THRESHOLD)
    rig.run_to(1001.0)
    answer, frames = rig.witness("a-1", 1000.5, 999.5)
    assert answer["witness_reason"] == "late_pair"
    assert answer["missing"] == "pair_order"
    assert answer["window"] == "ended_before_applied"
    assert frames == []


def test_the_skew_limit_is_the_after_delay_it_trusts():
    assert CLOCK_SKEW_LIMIT_S == AFTER_DELAY_S


# ------------------------------------------------- slow pin versus a real offset
# The estimate is one-way: (true clock offset + request latency), so it bounds the
# offset from above and a merely SLOW pin call on aligned clocks reads over the
# limit too. One sample cannot tell those apart. A window of recent samples can,
# because request latency varies from call to call and a clock offset does not.


def test_a_slow_pin_leaves_a_floor_in_the_window_that_a_standing_offset_cannot():
    # Fake clocks identical; the pins are slow, which is what queueing does to this
    # measurement (the runtime sends `at` late). The fastest recent pin still says
    # "no offset", so the window reads congestion rather than a skewed clock.
    rig = Rig()
    rig.run_to(1000.5)
    for i, latency in enumerate((0.05, 0.5, 0.08)):
        assert rig.pin(f"slow-{i}", 1000.5 - latency, kind="rc")["pinned"] is True
    health = rig.svc.health()
    assert health["clock_skew_samples_s"] == [0.05, 0.5, 0.08]
    assert health["clock_skew_min_abs_s"] == 0.05
    assert health["clock_skew_max_abs_s"] == 0.5
    assert health["clock_skew_min_abs_s"] <= CLOCK_SKEW_LIMIT_S < health["clock_skew_max_abs_s"]


def test_a_standing_offset_keeps_every_sample_in_the_window_over_the_limit():
    # The other shape: no recent pin came in fast, and the samples cluster. Nothing
    # in the window says "aligned", so this reads as clocks that disagree, not jam.
    rig = Rig()
    rig.run_to(1000.5)
    for i, at in enumerate((1000.05, 1000.0, 1000.02)):
        assert rig.pin(f"off-{i}", at, kind="rc")["pinned"] is True
    health = rig.svc.health()
    assert health["clock_skew_min_abs_s"] == 0.45 > CLOCK_SKEW_LIMIT_S
    assert health["clock_skew_max_abs_s"] == 0.5


def test_a_sample_older_than_the_trust_window_stops_anchoring_the_floor():
    # The newest estimate is still reported, with its age. Past the trust window it
    # stops being a bound a new drive could believe, so the window empties and the
    # floor reads null instead of a stale limit.
    rig = Rig()
    rig.run_to(1000.5)
    assert rig.pin("old-1", 1000.45, kind="rc")["pinned"] is True      # est +0.05
    assert rig.svc.skew_samples.maxlen == SKEW_SAMPLE_WINDOW
    rig.run_to(1000.5 + CLOCK_SKEW_TRUST_S + 0.5)
    health = rig.svc.health()
    assert health["clock_skew_s"] == 0.05
    assert health["clock_skew_age_s"] > CLOCK_SKEW_TRUST_S
    assert health["clock_skew_samples_s"] == []
    assert health["clock_skew_min_abs_s"] is None


def test_clock_guard_refusals_are_counted_by_reason():
    # From inside the motion record a guard that refuses every drive looks exactly
    # like a car that never moved, so the refusal needs a number a reader can see
    # without reading a log. Both clock refusals for one skewed drive count; an
    # empty dict is the healthy answer.
    rig = Rig(skew=0.5, threshold=TEST_THRESHOLD, moved_from=1001.2)
    assert rig.svc.health()["clock_refusals"] == {}
    rig.run_to(1000.5)
    assert rig.pin("a-1", 1000.0, duration_ms=500)["pinned"] is True   # est +0.5
    rig.run_to(1001.6)
    pinned, frames = rig.witness("a-1", 1000.0, 1000.5)
    assert pinned["missing"] == "clock_skew" and frames == []
    assert rig.svc.health()["clock_refusals"] == {"clock_skew": 1}
    ring, frames = rig.witness("b-unpinned", 1000.0, 1000.5)           # same estimate, ring path
    assert ring["missing"] == "clock_skew" and frames == []
    assert rig.svc.health()["clock_refusals"] == {"clock_skew": 2}


def test_a_no_estimate_refusal_counts_too():
    rig = Rig(skew=0.5, threshold=TEST_THRESHOLD, moved_from=1058.2)
    rig.run_to(1000.5)
    assert rig.pin("a-1", 1000.0, duration_ms=500)["pinned"] is True
    rig.run_to(1058.5)
    answer, frames = rig.witness("b-later", 1057.0, 1057.5)
    assert answer["missing"] == "no_estimate" and frames == []
    assert rig.svc.health()["clock_refusals"] == {"no_estimate": 1}
