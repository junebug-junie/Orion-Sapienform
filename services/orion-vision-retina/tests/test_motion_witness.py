"""Motion witness fixtures (body car Phase 3 spec §3.3, acceptance check 1).

Synthetic scenes: low-pass noise (edges at many scales, like a room) with a
little sensor noise per frame. TEST_THRESHOLD is a test calibration only;
the live threshold comes from the labeled attended pairs (issue #4744) and
until then the witness gives no verdict ("uncalibrated").

Probe numbers on these fixtures (peak shift px, peak strength):
identical 0/0.94, 4 px shift 4/0.93, person 0/0.51, lamp x1.6+20 0/0.93,
half-frame step 0/0.88, unrelated scene 5.7/0.04.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.motion_witness import prepare, witness_pair

TEST_THRESHOLD = 0.3


def _scene(seed: int, h: int = 540, w: int = 700) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.normal(size=(h, w)))
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    f *= 1.0 / (1.0 + (np.hypot(kx, ky) / 0.02) ** 2)
    s = np.real(np.fft.ifft2(f))
    s = (s - s.min()) / (s.max() - s.min())
    return 20.0 + 120.0 * s


def _noisy(a: np.ndarray, seed: int) -> np.ndarray:
    return np.clip(a + np.random.default_rng(seed).normal(scale=2.0, size=a.shape), 0, 255)


BIG = _scene(1)
VIEW = BIG[30:510, 30:670]  # 640x480, the C920 capture size
BEFORE = _noisy(VIEW, 10)


def _w(after: np.ndarray):
    return witness_pair(BEFORE, after, strength_threshold=TEST_THRESHOLD)


def test_identical_is_not_moved():
    w = _w(_noisy(VIEW, 11))
    assert (w.peak_dx, w.peak_dy) == (0, 0) and w.moved is False and w.reason == "witnessed"


def test_whole_frame_shift_4px_is_moved():
    # 16 px at 640x480 is 4 px at the 160x120 witness size.
    w = _w(_noisy(BIG[30:510, 46:686], 12))
    assert (w.peak_dx, w.peak_dy) == (-4, 0)
    assert w.peak_shift_px == pytest.approx(4.0)
    assert w.peak_strength >= TEST_THRESHOLD and w.moved is True


def test_shift_sign_follows_the_scene():
    w = _w(np.roll(BEFORE, 16, axis=1))
    assert (w.peak_dx, w.peak_dy) == (4, 0) and w.moved is True


def test_local_person_sized_change_is_not_moved():
    after = VIEW.copy()
    after[120:400, 250:350] = _scene(7)[0:280, 0:100]
    w = _w(_noisy(after, 13))
    assert (w.peak_dx, w.peak_dy) == (0, 0) and w.moved is False


def test_global_brightness_gain_and_offset_is_not_moved():
    w = _w(np.clip(_noisy(VIEW, 14) * 1.6 + 20, 0, 255))
    assert (w.peak_dx, w.peak_dy) == (0, 0) and w.moved is False


def test_half_frame_brightness_step_is_not_moved():
    after = VIEW.copy()
    after[:, 320:] = np.clip(after[:, 320:] * 1.5 + 40, 0, 255)
    w = _w(_noisy(after, 15))
    assert (w.peak_dx, w.peak_dy) == (0, 0) and w.moved is False


def test_unrelated_scene_has_a_weak_peak_and_gives_no_verdict():
    w = _w(_noisy(_scene(99)[30:510, 30:670], 16))
    # A weak peak is doubt, not "no motion": no verdict either way.
    assert w.peak_strength < TEST_THRESHOLD and w.moved is None and w.reason == "weak_pair"


def test_unconfigured_threshold_gives_no_verdict():
    w = witness_pair(BEFORE, _noisy(BIG[30:510, 46:686], 12))
    assert w.moved is None and w.reason == "uncalibrated" and w.threshold is None
    # The numbers are still reported, for labeling pairs.
    assert w.peak_shift_px == pytest.approx(4.0) and w.peak_strength > 0.5
    d = w.as_dict()
    assert set(d) >= {"peak_dx", "peak_dy", "peak_shift_px", "peak_strength", "moved", "reason"}


def test_color_input_and_size_are_normalized():
    rgb = np.stack([BEFORE] * 3, axis=2)
    assert prepare(rgb).shape == (120, 160)
    assert abs(float(prepare(rgb).mean())) < 1e-9
    with pytest.raises(ValueError):
        prepare(np.zeros((60, 80)))


def test_the_verdict_is_made_on_the_stored_rounded_strength(monkeypatch):
    """A raw strength within 0.000001 under the threshold rounds up to it. The stored score then equals the
    threshold, so the verdict must be "witnessed": the calibration script re-reads the stored score and must
    reach the same verdict the witness gave."""
    from app import motion_witness as mw

    monkeypatch.setattr(mw, "phase_correlation", lambda b, a: (3, 0, 0.4999996))
    w = mw.witness_pair(BEFORE, BEFORE, strength_threshold=0.5)
    assert w.peak_strength == 0.5 and w.reason == "witnessed" and w.moved is True
    monkeypatch.setattr(mw, "phase_correlation", lambda b, a: (3, 0, 0.4999994))
    w = mw.witness_pair(BEFORE, BEFORE, strength_threshold=0.5)
    assert w.peak_strength == 0.499999 and w.reason == "weak_pair" and w.moved is None
