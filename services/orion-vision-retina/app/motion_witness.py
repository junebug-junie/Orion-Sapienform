"""Motion witness for one drive: did the car's camera view shift between a
before frame and an after frame? (body car Phase 3 spec §3.3.)

Pure function, numpy only (FFT phase correlation, Kuglin & Hines 1975). No
GPU, no OpenCV, no I/O. It runs on Hermes next to the camera ring.

How it works, in order:
1. Both frames become grayscale 160x120 (area average), minus their mean.
2. A Hann window tapers the borders, so the image edge is not read as a
   feature that "did not move".
3. Cross-power spectrum F_after * conj(F_before), divided by its magnitude:
   only phase is kept. A global brightness gain cancels in this division and
   the mean subtraction removes an offset, so a lamp switching on does not
   move the peak.
4. The inverse FFT has one sharp peak at the shift between the frames. The
   car moving shifts the whole scene, so the peak leaves (0, 0) and stays
   strong. A person walking past changes one region: the peak stays at
   (0, 0).

Verdict, only for a strong peak (strength >= a threshold learned from
labeled attended pairs, issue #4744): moved = peak shift >= 2 px (at
160x120), not moved = peak near (0, 0). A weak peak gives no verdict
(reason "weak_pair"). Until that
threshold is configured the verdict is None with reason "uncalibrated":
the numbers are reported, but no motion claim is made either way.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Optional

import numpy as np

WITNESS_WIDTH = 160
WITNESS_HEIGHT = 120
MIN_SHIFT_PX = 2.0
_EPS = 1e-9

WitnessVerdictReason = Literal["witnessed", "uncalibrated", "weak_pair"]


@dataclass(frozen=True)
class MotionWitness:
    peak_dx: int
    peak_dy: int
    peak_shift_px: float
    peak_strength: float
    # None unless a strength threshold is configured (reason "uncalibrated").
    moved: Optional[bool]
    reason: WitnessVerdictReason
    threshold: Optional[float]
    width: int = WITNESS_WIDTH
    height: int = WITNESS_HEIGHT
    method: str = "phase_correlation_hann_160x120"

    def as_dict(self) -> dict:
        return asdict(self)


def _to_gray(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        if a.shape[2] >= 3:
            # BGR or RGB both fine for this purpose: equal-ish weights keep
            # the result independent of channel order.
            a = a[..., :3].mean(axis=2)
        else:
            a = a[..., 0]
    if a.ndim != 2:
        raise ValueError(f"expected a 2D grayscale or HxWxC image, got shape {np.shape(img)}")
    return a


def _area_resize(a: np.ndarray, width: int, height: int) -> np.ndarray:
    """Area-average resize with numpy only (np.add.reduceat over bins)."""
    h, w = a.shape
    if h < height or w < width:
        raise ValueError(f"frame {w}x{h} is smaller than the {width}x{height} witness size")
    if (h, w) == (height, width):
        return a.copy()
    rows = np.linspace(0, h, height + 1).astype(int)
    cols = np.linspace(0, w, width + 1).astype(int)
    summed = np.add.reduceat(np.add.reduceat(a, rows[:-1], axis=0), cols[:-1], axis=1)
    counts = np.outer(np.diff(rows), np.diff(cols))
    return summed / counts


def prepare(img: np.ndarray, width: int = WITNESS_WIDTH, height: int = WITNESS_HEIGHT) -> np.ndarray:
    """Grayscale, 160x120, zero mean."""
    small = _area_resize(_to_gray(img), width, height)
    return small - small.mean()


def phase_correlation(before: np.ndarray, after: np.ndarray) -> tuple[int, int, float]:
    """(dx, dy, strength) of the shift of `after` relative to `before`.

    Inputs are already-prepared same-shape arrays. strength is the peak of
    the inverse-transformed normalized cross-power: about 1 for identical
    frames, near 0 for unrelated ones.
    """
    if before.shape != after.shape:
        raise ValueError(f"shape mismatch {before.shape} vs {after.shape}")
    h, w = before.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    fa = np.fft.fft2(after * window)
    fb = np.fft.fft2(before * window)
    cross = fa * np.conj(fb)
    r = np.real(np.fft.ifft2(cross / (np.abs(cross) + _EPS)))
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    dy = iy - h if iy > h // 2 else iy
    dx = ix - w if ix > w // 2 else ix
    return int(dx), int(dy), float(r[iy, ix])


def witness_pair(
    before: np.ndarray,
    after: np.ndarray,
    *,
    strength_threshold: Optional[float] = None,
    min_shift_px: float = MIN_SHIFT_PX,
) -> MotionWitness:
    """Witness one before/after pair. strength_threshold None -> moved None
    ("uncalibrated"); the peak numbers are still returned for labeling."""

    dx, dy, strength = phase_correlation(prepare(before), prepare(after))
    # Round first, then judge: the verdict is made on the same numbers that are stored. The calibration
    # script (scripts/body_witness_calibrate.py) re-reads the stored scores, so a pair judged on the raw
    # float could read one way here and the other way there when it sits within 0.000001 of the threshold.
    strength = round(strength, 6)
    shift = round(float(np.hypot(dx, dy)), 3)
    if strength_threshold is None:
        moved: Optional[bool] = None
        reason: WitnessVerdictReason = "uncalibrated"
    elif strength < float(strength_threshold):
        # A weak peak means the frames barely correlate (blur, a dark room, an
        # unrelated scene). That is doubt, not proof the car stood still.
        moved = None
        reason = "weak_pair"
    else:
        # Strong peak: its position is trusted. Off (0, 0) by >= 2 px = moved;
        # at (0, 0) = the view did not shift.
        moved = bool(shift >= float(min_shift_px))
        reason = "witnessed"
    return MotionWitness(
        peak_dx=dx,
        peak_dy=dy,
        peak_shift_px=shift,
        peak_strength=strength,
        moved=moved,
        reason=reason,
        threshold=strength_threshold,
    )
