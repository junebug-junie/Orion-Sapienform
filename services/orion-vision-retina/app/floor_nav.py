"""Camera reflex for the body car: where is the floor free, and did the view move?

Free roam spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md
("The Pi reflex"). Pure numpy at 160x120. No GPU, no OpenCV, no model, no I/O.

Free floor is appearance-based obstacle detection (Ulrich and Nourbakhsh, 2000,
"Appearance-Based Obstacle Detection with Monocular Color Vision"):

1. The strip of image just ahead of the bumper is taken to be floor.
2. Its colours become the floor model: a hue histogram and an intensity
   histogram. A few recent models are kept, so a floor that changes shade
   under the car (a rug edge, a shadow) is still floor for a moment.
3. Every pixel is floor when both its hue bin and its intensity bin are in a
   model. A pixel too grey or too dark to have a hue is judged on intensity,
   and only when the strip itself held such pixels.
4. The image is cut into nine sectors, left to right. In each, the free run
   is counted from the bottom row up to the first rows that are not floor.
   The answer per sector is that run as a share of the way to the horizon:
   0.0 is blocked at the bumper, 1.0 is free to the horizon.

What this cannot see (the spec says so too): a drop that looks like floor,
glass, a wall the same colour as the floor, anything in a dark room. A frame
that is too dark, or one flat surface from edge to edge (a covered lens, the
nose against a plain wall), says floor_seen false: the car holds. A lit frame
that is one blurred surface says close_up true, with every sector 0: something
is at the nose, and the car turns away. When the car's nose is against a thing
with some pattern on it, that thing fills the strip and reads as floor. The roam driver's stuck rule (motors on, view
still) is the backstop for that.

The view shift is FFT phase correlation between this frame and the one
before (the same maths as app/motion_witness.py), once on the whole frame and
once on the lower half, where the floor streams past when the car drives
forward. The larger of the two is reported. A weak peak (blur, a dark frame)
is reported as not measured, never as zero.

The constants are first guesses for a C920 on this car. They are UNVERIFIED
until a real roam is looked at next to its frames.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .motion_witness import _area_resize, phase_correlation

NAV_WIDTH = 160
NAV_HEIGHT = 120
SECTORS = 9
HUE_BINS = 24
INTENSITY_BINS = 16
# The strip taken as floor: these rows at the bottom, the middle third of the width. Kept small on
# purpose: whatever is inside it is believed to be floor.
STRIP_ROWS = 8
STRIP_SKIP_BOTTOM = 2           # the very bottom rows can show the bumper
STRIP_COLS = (0.35, 0.65)
# A histogram bin is "floor" when it holds at least this share of the strip's pixels.
BIN_MIN_SHARE = 0.05
# Below these a pixel has no usable hue.
SAT_MIN = 0.12
VAL_MIN = 0.10
# A frame, or a strip, darker than this on average cannot tell floor from not floor.
DARK_MEAN = 0.08
# A frame whose grey levels spread less than this (standard deviation, 0..1 scale) shows one flat
# surface and nothing else: the lens is covered, or the nose is against a wall. Every pixel would
# match the strip and read "floor to the horizon". Camera noise on a flat surface is about 0.015
# (the test scenes use that); a floor with a wall above it is above 0.1. UNVERIFIED on the car.
UNIFORM_STD = 0.03
# A lit frame whose sharpest edges are softer than this is one blurred surface: the camera can not focus that near, so
# something is at the nose. Its colours fill the strip and would read "floor to the horizon". Measured is the 99th
# percentile of the brightness step per pixel (160 x 120, 0..1 scale): the sharpest edges and not the mean, because a
# bare room has little detail too, but still a sharp line where the wall meets the floor. On the 131 looks of the roams
# of 2026-12-30 the 16 softest are at 0.0343 or less (9 of them too dark or flat anyway), two looks into a shaggy rug
# at 0.038 and 0.040, and every other view at 0.052 or more. Chosen on those same looks, so UNVERIFIED on other
# roams. A smooth steel door is not caught (0.14: its reflections are sharp). The car's distance sensor is for that.
CLOSE_UP_SHARPEST = 0.036
# ... and softer than this share of the mean brightness. Less light makes every step smaller, so the line above alone
# would call a dim room blurred. On the same looks: close-ups 0.111 or less.
CLOSE_UP_SHARE = 0.12
MODELS_KEPT = 6                 # recent floor models ...
MODEL_EVERY_S = 0.5             # ... one kept every half second: about 3 s of memory
ROW_FLOOR_SHARE = 0.6           # a sector row is free when this share of its pixels is floor
GAP_ROWS = 2                    # this many rows in a row that are not floor end the free run
HORIZON_FRAC = 0.5              # free run of this share of the image height reads 1.0
# A correlation peak weaker than this is not a measurement. Two unrelated noise frames peak at up to
# 0.074 at this size (40 pairs measured), so the line sits above that.
SHIFT_MIN_STRENGTH = 0.10


def small_rgb(frame: np.ndarray) -> np.ndarray:
    """A camera frame (H x W x 3, uint8) as 120 x 160 x 3 floats from 0 to 1."""
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError(f"expected an H x W x 3 frame, got shape {a.shape}")
    h, w = a.shape[:2]
    if h < NAV_HEIGHT or w < NAV_WIDTH:
        raise ValueError(f"frame {w}x{h} is smaller than {NAV_WIDTH}x{NAV_HEIGHT}")
    a = a[..., :3]
    if h % NAV_HEIGHT == 0 and w % NAV_WIDTH == 0:
        # Four samples per cell, not every pixel. A full area average of 640x480 costs about ten times
        # more than everything else here together, and the Pi pays it on every frame.
        fy, fx = h // NAV_HEIGHT, w // NAV_WIDTH
        oy, ox = (0, fy // 2), (0, fx // 2)
        small = np.zeros((NAV_HEIGHT, NAV_WIDTH, 3), dtype=np.float32)
        for y0 in oy:
            for x0 in ox:
                small += a[y0::fy, x0::fx]
        small /= 4.0
    else:
        small = np.dstack([_area_resize(a[..., c].astype(np.float64), NAV_WIDTH, NAV_HEIGHT) for c in range(3)])
    return np.asarray(small, dtype=np.float32) / 255.0


def hue_sat_val(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(hue 0..1, saturation 0..1, value 0..1) per pixel. The channel order does not matter here: the
    floor model and the pixels it judges go through the same function."""
    c0, c1, c2 = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    v = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    d = v - mn
    safe = np.where(d > 1e-6, d, 1.0)
    hue = np.where(v == c0, ((c1 - c2) / safe) % 6.0,
                   np.where(v == c1, (c2 - c0) / safe + 2.0, (c0 - c1) / safe + 4.0)) / 6.0
    hue = np.where(d > 1e-6, hue, 0.0)
    sat = np.where(v > 1e-6, d / np.where(v > 1e-6, v, 1.0), 0.0)
    return hue, sat, v


@dataclass(frozen=True)
class FloorModel:
    """What floor looks like, from one strip."""

    hue_ok: np.ndarray        # bool per hue bin
    intensity_ok: np.ndarray  # bool per intensity bin
    grey_ok: bool             # the strip held pixels with no usable hue


def sharpest(gray: np.ndarray) -> float:
    """How hard the sharpest edges of a 120 x 160 grey frame are: the brightness step that 1 pixel in 100 exceeds."""
    gy, gx = np.gradient(gray)
    return float(np.percentile(np.hypot(gx, gy), 99))


def _bins(x: np.ndarray, n: int) -> np.ndarray:
    return np.minimum((x * n).astype(np.int32), n - 1)


def _strip(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    return a[h - STRIP_SKIP_BOTTOM - STRIP_ROWS:h - STRIP_SKIP_BOTTOM, int(w * STRIP_COLS[0]):int(w * STRIP_COLS[1])]


def model_from_strip(hue: np.ndarray, sat: np.ndarray, val: np.ndarray) -> FloorModel:
    """The floor model of one frame: the hue and intensity bins its bumper strip fills."""
    h, s, v = _strip(hue).ravel(), _strip(sat).ravel(), _strip(val).ravel()
    n = float(v.size)
    has_hue = (s >= SAT_MIN) & (v >= VAL_MIN)
    ih = np.bincount(_bins(v, INTENSITY_BINS), minlength=INTENSITY_BINS).astype(np.float64)
    hh = np.bincount(_bins(h[has_hue], HUE_BINS), minlength=HUE_BINS).astype(np.float64)
    # Smooth over the neighbour bins so a colour on a bin edge is not split in two thin halves.
    ih = ih + 0.5 * (np.roll(ih, 1) + np.roll(ih, -1))
    ih[0] -= 0.5 * np.bincount(_bins(v, INTENSITY_BINS), minlength=INTENSITY_BINS)[-1]   # intensity does not wrap
    ih[-1] -= 0.5 * np.bincount(_bins(v, INTENSITY_BINS), minlength=INTENSITY_BINS)[0]
    hh = hh + 0.5 * (np.roll(hh, 1) + np.roll(hh, -1))                                   # hue is a circle
    need = BIN_MIN_SHARE * n
    return FloorModel(hue_ok=hh >= need, intensity_ok=ih >= need,
                      grey_ok=bool((~has_hue).sum() >= need))


def floor_mask(hue: np.ndarray, sat: np.ndarray, val: np.ndarray, models: list[FloorModel]) -> np.ndarray:
    """True where a pixel looks like floor under any of the models."""
    hb, ib = _bins(hue, HUE_BINS), _bins(val, INTENSITY_BINS)
    has_hue = (sat >= SAT_MIN) & (val >= VAL_MIN)
    out = np.zeros(val.shape, dtype=bool)
    for m in models:
        out |= m.intensity_ok[ib] & np.where(has_hue, m.hue_ok[hb], m.grey_ok)
    return out


def free_runs(mask: np.ndarray, sectors: int = SECTORS) -> list[float]:
    """Per sector, left to right: how far the floor runs up from the bottom row, as a share of the way
    to the horizon (0.0 to 1.0)."""
    h, w = mask.shape
    horizon_rows = max(1.0, h * HORIZON_FRAC)
    out: list[float] = []
    for cols in np.array_split(np.arange(w), sectors):
        free_row = mask[:, cols].mean(axis=1) >= ROW_FLOOR_SHARE     # top row first
        run, gap = 0, 0
        for is_free in free_row[::-1]:                               # bottom row first
            if is_free:
                run += 1 + gap      # a single odd row inside the floor is still floor
                gap = 0
            else:
                gap += 1
                if gap >= GAP_ROWS:
                    break
        out.append(round(min(1.0, run / horizon_rows), 3))
    return out


def view_shift(prev_gray: np.ndarray, gray: np.ndarray) -> tuple[Optional[float], float, int, int]:
    """(shift in pixels or None, peak strength, dx, dy) between two 120 x 160 zero-mean grey frames.
    The whole frame and the lower half are both tried; the larger shift with a usable peak wins."""
    best: tuple[Optional[float], float, int, int] = (None, 0.0, 0, 0)
    half = gray.shape[0] // 2
    for a, b in ((prev_gray, gray), (prev_gray[half:], gray[half:])):
        dx, dy, strength = phase_correlation(a - a.mean(), b - b.mean())
        if strength < SHIFT_MIN_STRENGTH:
            best = (best[0], max(best[1], strength), best[2], best[3])
            continue
        shift = float(np.hypot(dx, dy))
        if best[0] is None or shift > best[0]:
            best = (shift, max(best[1], strength), dx, dy)
    return best


class FloorNav:
    """Keeps the newest reflex answer. update() runs on the capture thread, once per frame; the HTTP
    route only reads latest()."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: deque[FloorModel] = deque(maxlen=MODELS_KEPT)
        self._model_ts: Optional[float] = None
        self._prev_gray: Optional[np.ndarray] = None
        self._latest: Optional[dict[str, Any]] = None
        self.frames = 0
        self.last_error: Optional[str] = None

    def update(self, ts: float, frame: np.ndarray) -> dict[str, Any]:
        """One camera frame in, one answer out (and kept). ts is the frame's wall-clock time."""
        started = time.perf_counter()
        rgb = small_rgb(frame)
        hue, sat, val = hue_sat_val(rgb)
        gray = rgb.mean(axis=2, dtype=np.float64)
        floor_seen = bool(val.mean() >= DARK_MEAN and _strip(val).mean() >= DARK_MEAN
                          and float(gray.std()) >= UNIFORM_STD)
        # Lit, not flat, and no sharp edge anywhere: a blurred surface at the nose. Not floor, and not blind either.
        edge = sharpest(gray)
        close_up = floor_seen and edge < CLOSE_UP_SHARPEST and edge < CLOSE_UP_SHARE * float(gray.mean())
        floor_seen = floor_seen and not close_up
        if floor_seen:
            now_model = model_from_strip(hue, sat, val)
            free = free_runs(floor_mask(hue, sat, val, [now_model, *self._models]))
            if self._model_ts is None or ts - self._model_ts >= MODEL_EVERY_S or ts < self._model_ts:
                self._models.append(now_model)
                self._model_ts = ts
        else:
            free = [0.0] * SECTORS       # nothing is known to be floor
        shift: Optional[float] = None
        strength, dx, dy = 0.0, 0, 0
        if self._prev_gray is not None:
            shift, strength, dx, dy = view_shift(self._prev_gray, gray)
        self._prev_gray = gray
        out = {"ts": float(ts), "free": free, "shift_px": None if shift is None else round(shift, 2),
               "floor_seen": floor_seen, "close_up": close_up, "sharpest": round(edge, 4),
               "shift_strength": round(float(strength), 4), "shift_dx": int(dx),
               "shift_dy": int(dy), "compute_ms": round((time.perf_counter() - started) * 1000.0, 2)}
        with self._lock:
            self._latest = out
            self.frames += 1
        return out

    def latest(self) -> Optional[dict[str, Any]]:
        with self._lock:
            return None if self._latest is None else dict(self._latest)
