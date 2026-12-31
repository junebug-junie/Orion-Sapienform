"""What a fitted motion model says the pace table and the stillness threshold should be.

`learn.py` fits, per speed bin, how much camera shift one second of driving gives and how often a
sample in that bin is followed by "stuck", and stores one JSON row in `body_roam_motion_model`.
Until this module existed nothing read that row back: the pace table
(`orion/embodiment/body_motion_table.py:ROAM_PACE_SPEEDS`) and the stillness threshold
(`services/orion-body-runtime/app/roam.py:STALL_SHIFT_PX`) were hand-picked constants, and both
said so in their own comments ("UNVERIFIED", "nobody has yet labeled a run that shows which speed
first moves the car"). This module turns a stored fit into those numbers and names the ones the fit
refuses to set.

Pure: stdlib only, no database and no network, so the Pi runtime image (pydantic + redis only) can
load it. Nothing here chooses a speed at run time. The numbers that reach the body are the ones
checked into `pace_policy.py`; `scripts/check_body_roam_pace_policy.py` re-derives them from the
newest stored fit and prints the diff, so a checked-in number that stops matching the fit goes red.

What a fit can set, and what it cannot
--------------------------------------
A fit row has one entry per speed bin: `speed_lo/hi`, `samples`, `seconds`, `shift_per_s`,
`stuck_share`, and (added with this change) `shift_p50_per_s` / `shift_p95_per_s`.

* The motors-off bin's shift is the camera's own noise floor: what the view reads as having moved
  when nothing drove. A stillness threshold sitting at or under that number cannot tell "stopped"
  from "noise", which is what the old 0.5 px did (the live fit's noise floor is 0.498 px per tick).
* A bin that moves at all, with enough samples, is a speed the body has receipts for. A pace word
  landing in a bin with no data is a speed the body has never measured, so the fit replaces it with
  the fastest edge it does have receipts for.
* `stuck_share` is per sample, not per distance: a speed that barely moves looks safe on a time
  clock and costs a lot per metre travelled. Nothing here divides by distance it did not measure.
* Nothing in a fit row measures the free floor, so no number in `kev.py` (the free-floor cut lines)
  or `roam.py` (STOP_LINE / CLEAR_LINE / FULL_LINE) comes from here. Those stay constants, and stay
  marked as such.

The units: `shift_per_s` is pixels per second at reflex resolution (160x120); the reflex compares one
tick's `seen.shift_px` against `STALL_SHIFT_PX`. Every per-tick number below is `shift_per_s * tick_s`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence

# The pace words, slowest first. A test pins this to body_motion_table.ROAM_PACE_ORDER so the two
# can never drift apart (importing that table here would be a cycle: it reads pace_policy).
PACE_ORDER: tuple[str, ...] = ("slow", "cruise", "fast")

# The reflex tick. Kept as a parameter everywhere it matters, and recorded in pace_policy.py, so a
# per-tick number can always be re-derived from the fit it came from.
DEFAULT_TICK_S = 0.25

# A bin this thin describes nothing. The live fit's 65-96 bin has 23 samples and a 34.8% stuck share;
# quoting it as a finding is how a starting point nobody reached gets a number.
MIN_BIN_SAMPLES = 30
# A bin counts as moving only at this multiple of the camera's own noise floor.
MOVE_MIN_OVER_NOISE = 2.0
# A stillness threshold sits at least this far over the noise floor ...
STALL_MIN_OVER_NOISE = 2.0
# ... and no higher than this share of the slowest mover, so a speed that does move is never
# mistaken for a car that is stuck.
STALL_MAX_SHARE_OF_SLOWEST = 0.5
# What to use when there is no fit to read. This is the hand-picked value the fit is meant to replace.
FALLBACK_STALL_SHIFT_PX = 0.5
FALLBACK_PACE_SPEEDS: dict[str, int] = {"slow": 110, "cruise": 150, "fast": 200}

P50 = "shift_p50_per_s"
P95 = "shift_p95_per_s"


@dataclass(frozen=True)
class Bin:
    """One speed bin of a stored fit, and the two numbers this module reads from it."""

    lo: int
    hi: int
    samples: int
    seconds: float
    shift_per_s: Optional[float]
    stuck_share: Optional[float] = None
    shift_p95_per_s: Optional[float] = None

    @property
    def name(self) -> str:
        return "stopped" if self.stopped else f"{self.lo}-{self.hi}"

    @property
    def stopped(self) -> bool:
        return self.hi == 0

    @property
    def enough(self) -> bool:
        return self.samples >= MIN_BIN_SAMPLES

    def per_tick(self, tick_s: float, *, noisy: bool = False) -> Optional[float]:
        """This bin's camera shift in one tick. `noisy=True` requires the p95 spread (`shift_p95_per_s`):
        a stillness threshold has to clear the spread, not the average, so pre-percentile rows without
        `shift_p95_per_s` return None rather than falling back to the mean."""
        if noisy:
            return None if self.shift_p95_per_s is None else self.shift_p95_per_s * tick_s
        return None if self.shift_per_s is None else self.shift_per_s * tick_s


def bins_of(fit: Any) -> list[Bin]:
    """The bins of a stored fit row. Accepts the row's jsonb, a parsed dict, or a bare bin list."""
    raw = fit.get("bins") if isinstance(fit, Mapping) else fit
    out: list[Bin] = []
    for b in raw or []:
        if not isinstance(b, Mapping):
            continue
        lo, hi = b.get("speed_lo"), b.get("speed_hi")
        if not isinstance(lo, int) or not isinstance(hi, int):
            continue

        def num(key: str) -> Optional[float]:
            v = b.get(key)
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

        out.append(Bin(lo=lo, hi=hi, samples=int(b.get("samples") or 0), seconds=num("seconds") or 0.0,
                       shift_per_s=num("shift_per_s"), stuck_share=num("stuck_share"),
                       shift_p95_per_s=num(P95)))
    out.sort(key=lambda b: b.hi)
    return out


def noise_per_tick(bins: Sequence[Bin], tick_s: float) -> Optional[float]:
    """The camera's own shift per tick with the motors off. None when the fit has no stopped bin."""
    for b in bins:
        if b.stopped and b.samples > 0:
            return b.per_tick(tick_s, noisy=True)
    return None


def endorsed_bins(bins: Sequence[Bin], tick_s: float) -> tuple[list[Bin], list[str]]:
    """Bins whose speed the body has receipts for, and why each other bin was refused."""
    noise = noise_per_tick(bins, tick_s)
    keep: list[Bin] = []
    notes: list[str] = []
    for b in bins:
        if b.stopped:
            continue
        per_tick = b.per_tick(tick_s)
        if per_tick is None or per_tick <= 0:
            notes.append(f"{b.name}: no camera shift measured, sets nothing")
            continue
        if not b.enough:
            notes.append(f"{b.name}: {b.samples} samples is under {MIN_BIN_SAMPLES}, sets nothing")
            continue
        if noise is not None and per_tick < MOVE_MIN_OVER_NOISE * noise:
            notes.append(f"{b.name}: {per_tick:.2f}px/tick is not {MOVE_MIN_OVER_NOISE}x the noise "
                         f"floor {noise:.2f}px, sets nothing")
            continue
        keep.append(b)
    return keep, notes


def stall_shift_px(bins: Sequence[Bin], tick_s: float) -> tuple[Optional[float], str]:
    """The per-tick shift below which "the view did not move" is a claim the fit supports.

    The geometric mean of the noise floor and the slowest mover: the point that is the largest
    multiple away from both at once, so it cannot be noise and cannot be a car that is moving.
    Clamped to at least STALL_MIN_OVER_NOISE x noise and at most STALL_MAX_SHARE_OF_SLOWEST x the
    slowest mover, so a fit with a tiny gap between the two cannot push the threshold onto either.
    """
    noise = noise_per_tick(bins, tick_s)
    keep, _ = endorsed_bins(bins, tick_s)
    movers = [b.per_tick(tick_s) for b in keep]
    movers = [m for m in movers if m is not None]
    if noise is None or not movers:
        return None, "no stopped bin with shift_p95_per_s or no endorsed mover: the fit sets no stillness threshold"
    if noise <= 0:
        return None, ("noise floor is 0.00px/tick (quantized zero): the fit sets no new stillness "
                      "threshold, so the standing fallback stands")
    slowest = min(movers)
    lo, hi = STALL_MIN_OVER_NOISE * noise, STALL_MAX_SHARE_OF_SLOWEST * slowest
    if lo > hi:
        return None, (f"noise floor {noise:.2f}px/tick and slowest mover {slowest:.2f}px/tick leave no "
                      f"room: a threshold would sit on one of them")
    value = min(max(math.sqrt(noise * slowest), lo), hi)
    return round(value, 2), (f"fitted: noise floor {noise:.2f}px/tick (motors off), slowest mover "
                             f"{slowest:.2f}px/tick ({[b.name for b in keep if b.per_tick(tick_s) == slowest][0]}); "
                             f"threshold {value:.2f}px/tick is {value / noise:.1f}x noise and "
                             f"{slowest / value:.1f}x under the slowest mover")


def pace_speeds(bins: Sequence[Bin], table: Mapping[str, int], *, tick_s: float = DEFAULT_TICK_S,
                ceiling: Optional[int] = None) -> tuple[dict[str, int], tuple[str, ...]]:
    """The starting speed for each pace word, chosen against the fit.

    A table value stays when it lands inside an endorsed bin: the fit measured that speed and the
    car moved. A value in a bin the fit has no receipts for is replaced by the fastest edge the fit
    does endorse: the body never commands a speed it has never seen itself drive. Nothing here
    invents an interior number inside a bin, because a bin cannot resolve one.
    """
    keep, notes = endorsed_bins(bins, tick_s)
    top = keep[-1] if keep else None
    out: dict[str, int] = {}
    why: list[str] = list(notes)
    for word in PACE_ORDER:
        want = int(table.get(word, 0))
        home = next((b for b in keep if b.lo <= want <= b.hi), None)
        if home is not None:
            out[word] = want
            why.append(f"{word} {want}: measured in the {home.name} bin "
                       f"({home.samples} samples, {home.per_tick(tick_s):.2f}px/tick, "
                       f"stuck_share {(home.stuck_share or 0) * 100:.1f}%)")
            continue
        if top is None:
            out[word] = want
            why.append(f"{word} {want}: the fit endorses no bin, the table value stands")
            continue
        got = top.hi
        if ceiling is not None:
            got = min(got, int(ceiling))
        out[word] = got
        why.append(f"{word} {want} -> {got}: no endorsed bin covers {want}, so the fit has no receipt "
                   f"for that speed; the fastest edge it does have receipts for is {top.name} at {top.hi}")
    for slower, faster in zip(PACE_ORDER, PACE_ORDER[1:]):
        if out[faster] < out[slower]:
            out[faster] = out[slower]
            why.append(f"{faster} raised to {out[slower]}: a pace is never slower than the one before it")
    return out, tuple(why)


@dataclass(frozen=True)
class Policy:
    """The two numbers a fit supports, and the receipts under each."""

    tick_s: float
    pace_speeds: dict[str, int]
    stall_shift_px: float
    noise_per_tick: Optional[float]
    endorsed: tuple[str, ...]
    refused: tuple[str, ...]
    notes: tuple[str, ...]
    fallback: bool

    def diff_against(self, table: Mapping[str, int], stall: float) -> tuple[str, ...]:
        """What changes from the numbers the body runs on today. Empty means the fit agrees with them."""
        out = [f"{w}: {table.get(w)} -> {self.pace_speeds[w]}" for w in PACE_ORDER
               if table.get(w) != self.pace_speeds.get(w)]
        if round(float(stall), 2) != round(self.stall_shift_px, 2):
            out.append(f"stall_shift_px: {stall} -> {self.stall_shift_px}")
        return tuple(out)


def policy_from_fit(fit: Any, *, tick_s: float = DEFAULT_TICK_S, table: Optional[Mapping[str, int]] = None,
                    fallback_stall_px: float = FALLBACK_STALL_SHIFT_PX, ceiling: Optional[int] = None) -> Policy:
    """The policy a stored fit supports, or the hand values with `fallback=True` when it supports none."""
    bins = bins_of(fit)
    speeds, why = pace_speeds(bins, table or FALLBACK_PACE_SPEEDS, tick_s=tick_s, ceiling=ceiling)
    stall, stall_note = stall_shift_px(bins, tick_s)
    keep, refused = endorsed_bins(bins, tick_s)
    notes = (stall_note,) + tuple(why)
    return Policy(tick_s=tick_s, pace_speeds=speeds, stall_shift_px=stall if stall is not None else fallback_stall_px,
                  noise_per_tick=noise_per_tick(bins, tick_s), endorsed=tuple(b.name for b in keep),
                  refused=tuple(refused), notes=notes, fallback=stall is None)


def format_policy(p: Policy, *, fit_id: str = "", fitted_at: str = "") -> str:
    head = " ".join(x for x in (f"policy from {fit_id}".strip(), fitted_at) if x)
    lines = [head or "policy", f"tick {p.tick_s}s, noise floor "
                               f"{'-' if p.noise_per_tick is None else f'{p.noise_per_tick:.3f}'}px/tick"]
    lines.append(f"pace speeds: " + " ".join(f"{w}={p.pace_speeds[w]}" for w in PACE_ORDER))
    lines.append(f"stall_shift_px: {p.stall_shift_px}")
    lines.append(f"endorsed bins: {', '.join(p.endorsed) or 'none'}")
    for n in p.notes:
        lines.append(f"  - {n}")
    return "\n".join(lines)


def iter_rate_percentiles(samples: Iterable[float]) -> tuple[Optional[float], Optional[float]]:
    """(p50, p95) of per-sample shift rates, nearest-rank. None when there is nothing to rank.

    learn.py needs this for the stopped bin: the noise floor's *spread* is what a stillness threshold
    has to clear, and its mean is not enough to know that.
    """
    vals = sorted(float(v) for v in samples)
    if not vals:
        return None, None

    def rank(frac: float) -> float:
        return vals[min(len(vals) - 1, math.ceil(frac * len(vals)) - 1)]

    return round(rank(0.50), 4), round(rank(0.95), 4)
