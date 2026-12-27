"""Read the samples of one stored roam segment (embodied_roam_segment.trace).

A trace row is [t_ms, left, right, free_ahead_pct, shift_px_x10, phase_code],
about four a second (orion/schemas/physical_body_roam.py). This module turns
rows into samples that say how long each lasted and whether the car got stuck
soon after. learn.py and the world-model car adapter both read these, so the
two cannot disagree about what a sample is.

Units. shift_px is the camera shift the Pi reported at the sample, in pixels
at reflex resolution. shift_per_s divides it by the time to the next sample.
The Pi writes -1 for "no fresh frame" (free_ahead_pct) and "shift not
measured" (shift_px_x10). Those are None here, never 0: a reader leaves such a
sample out of its sums and out of the seconds it divides by.

shift_per_s is a rate in "pixels per sample-second", good for comparing speeds with
each other. It is not metres and not a calibrated pixel rate. UNVERIFIED
against real segments: none existed when this was written (2026-12-25).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence

PHASE_CRUISING, PHASE_AVOIDING, PHASE_ESCAPING, PHASE_HOLDING = 0, 1, 2, 3
# "Stuck soon after" looks this far ahead of a sample.
STUCK_LOOKAHEAD_MS = 2000
# A gap longer than this between two rows is a hole in the trace, not one long sample.
MAX_SAMPLE_GAP_MS = 2000


@dataclass(frozen=True)
class TraceSample:
    t_ms: int
    left: int
    right: int
    free_ahead: Optional[float]  # 0..1. None: no fresh frame
    shift_px: Optional[float]  # pixels at reflex resolution. None: not measured
    phase: int
    dt_s: float                # seconds to the next row
    stuck_within_2s: bool

    @property
    def speed(self) -> float:
        """Mean absolute motor value, 0..255."""
        return (abs(self.left) + abs(self.right)) / 2.0

    @property
    def driven(self) -> bool:
        return self.left != 0 or self.right != 0

    @property
    def shift_per_s(self) -> Optional[float]:
        return None if self.shift_px is None else self.shift_px / self.dt_s


def _rows(trace: Any) -> list[list[int]]:
    out: list[list[int]] = []
    for row in trace or []:
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != 6:
            continue
        try:
            out.append([int(v) for v in row])
        except (TypeError, ValueError):
            continue
    out.sort(key=lambda r: r[0])
    return out


def stuck_times_ms(trace: Any, events: Any) -> list[int]:
    """Times the car was found stuck: each "stuck" event, and each row where the
    phase turns to escaping (the Pi escapes only after it found itself stuck, or something hid the
    floor right at its nose)."""
    times: list[int] = []
    for ev in events or []:
        if isinstance(ev, Sequence) and not isinstance(ev, (str, bytes)) and len(ev) == 3 and ev[1] == "stuck":
            try:
                times.append(int(ev[0]))
            except (TypeError, ValueError):
                continue
    prev: Optional[int] = None
    for row in _rows(trace):
        if row[5] == PHASE_ESCAPING and prev != PHASE_ESCAPING:
            times.append(row[0])
        prev = row[5]
    return sorted(set(times))


def samples(trace: Any, events: Any = None) -> list[TraceSample]:
    """One sample per trace row that has a next row. The last row has no
    duration, so it is not a sample. A row before a hole in the trace is dropped."""
    rows = _rows(trace)
    stuck = stuck_times_ms(trace, events)
    out: list[TraceSample] = []
    for cur, nxt in zip(rows, rows[1:]):
        dt_ms = nxt[0] - cur[0]
        if dt_ms <= 0 or dt_ms > MAX_SAMPLE_GAP_MS:
            continue
        t = cur[0]
        out.append(TraceSample(
            t_ms=t, left=cur[1], right=cur[2], free_ahead=None if cur[3] < 0 else min(1.0, cur[3] / 100.0),
            shift_px=None if cur[4] < 0 else cur[4] / 10.0, phase=cur[5], dt_s=dt_ms / 1000.0,
            stuck_within_2s=any(t < s <= t + STUCK_LOOKAHEAD_MS for s in stuck),
        ))
    return out


def segment_samples(segment: Mapping[str, Any]) -> list[TraceSample]:
    """samples() for a row of embodied_roam_segment (or the message dict)."""
    return samples(segment.get("trace"), segment.get("events"))


def all_samples(segments: Iterable[Mapping[str, Any]]) -> list[TraceSample]:
    out: list[TraceSample] = []
    for seg in segments:
        out.extend(segment_samples(seg))
    return out
