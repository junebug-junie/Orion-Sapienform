"""Does Orion act as one system? Organs as the parts (issue #3296, step B2).

Spec: docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md (rev 7). Pure numpy, no
I/O. The loader and the command line are in scripts/integration_rung_replay.py; the simulated
controls are in orion/substrate/integration_rung_controls.py.

The number is a **cut cost**: how much worse, in bits per step on held-out days, each part's next step
is forecast when the parts are split into groups that only see themselves. The weakest cut is the
result. It is a structural measurement. It is not evidence of sentience, and it is not called Phi*.

How one score is made, in order:

1. Count each part's rows per step, take log(1 + count).
2. Shift each part by a whole number of days (0 for the real data).
3. Fit each part's time-of-day profile, and in pass 3 the shared causes, on training days only, and
   subtract them. A part and its causes shift together, so this equals "take out first, then shift",
   and no held-out day is ever seen by the fit, in the real data or in a shifted copy.
4. Forecast every part's next step from all parts, and from its own group, for every way to cut.

Why not demon.linear_cut_bits: that one is scored on its own training rows. The spec asks for bits lost
on held-out days, so this module has its own held-out linear score.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import Counter, OrderedDict
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np

from orion.substrate import demon

SPEC_REVISION = "2026-12-22-integration-over-now-organs-design rev 7"
# What rev 7 changed from rev 6. All found on simulated data while building patch 1, before any real score.
DEPARTURES = (
    "the GPU queue is taken out over the last twelve hours too, like Juniper's turns",
    "every shared cause is taken out with its square as well, so one shape of response is not assumed",
    "3b takes out the other jobs' waits and all waits as separate causes",
    "a pass that also takes out weekends and slow drift is printed, and named in the sentence when the link goes with it",
    "controls 4 and 6 have two more versions, parts answering one after another and hours apart; control 7 is new (weekend, level change)",
    "an hour in which a service the parts need sent no health message for five minutes is marked missing, where the record can say",
    "control 5 also has short unmarked outages, as long as that record leaves room for, of all parts, one part and two, and the sentence carries the worst rate",
    "control 8 is new: a shared cause that reaches two parts only",
    "a pass that cannot see a link of the size the parts leave room for is not measured, and is not scored",
    "the real score is compared with every whole-day arrangement, not a sample of 200",
)
WINDOW_START = "2026-11-25T00:00:00+00:00"
WINDOW_END = "2026-12-22T00:00:00+00:00"
WINDOW_HOURS = 648
DENVER = ZoneInfo("America/Denver")
LEAD_IN_HOURS = 24  # causes are read this far before the window, for the 12-hour look back

GRAINS = (1.0, 0.5, 3.0)  # hours; the first is the main one
SPAN_DAYS = 6
BLOCK_DAYS = 3
N_NULL = 200
EVERY_SHIFT = 2520  # the real score: at least every arrangement of up to five parts, so nothing is sampled
ABOVE = 0.975
MIN_ACTIVE = 0.25
CLOCK_CV = 0.35

PARTS: dict[str, tuple[str, ...]] = {
    "prime": ("prime_thought",),
    "inquiry": ("curiosity_run", "reading_turn"),
    "imagining": ("reverie_question", "visual_run", "dream_cycle", "dream_day", "dream_hypothesis"),
    "seeing": ("vision_percept", "presence_transition", "street_event", "office_session"),
}
OUTREACH = "outreach"
# Written inside curiosity's own run: a copy by the parts rule, with no shared id.
OUTREACH_COPY_SOURCES = ("curiosity_outreach",)
# Kinds that record Juniper being in the house. Held out of seeing in pass 3.
PRESENCE_KINDS = ("presence_transition", "office_session")
MEASURE_KIND = "integration_measure"

_DERIVED = "written because another part did something"
_LATE = "started partway through the window"
_RARE = "too rare"
LEFT_OUT: dict[str, str] = {
    "chat_turn": "Juniper's turns and Orion's messages mixed; outreach is in the second version only",
    "attention_loop_raised": "raised by a chat turn; every row shares its id",
    "attention_loop_verdict": "the same loops closing, with no id to join on",
    "faculty_status_changed": "computed from other organs' bets",
    "attention_row": _DERIVED, "action_outcome": _DERIVED, "personality_choice": _DERIVED, "goal_episode": _DERIVED,
    "memory_episode": "talk recorded again", "consolidation_window_close": "closes over a list of chat turns",
    "metacog_observation": "says how other parts' jobs went",
    "gpu_wait": "a job waiting for a GPU; used in pass 3 instead",
    "body_binding": "written when other parts' jobs fill a lane, or by a timer",
    "arousal_transition": "written when Juniper talks or the GPU queue is long",
    "prediction_surprise": "computed from other channels", "field_dominance_run": "computed from other channels",
    "hub_browse": _LATE, "exploration_finding": _LATE, "finding_bet": _LATE, "orion_want": _LATE,
    "body_change_review": _LATE, "intention_close": _LATE, "rhythm_measure": _LATE, "replica_thought": _LATE,
    "rest_transition": _LATE,
    "retro_play": _RARE, "retro_look": _RARE, "day_letter": _RARE, "visual_deferral": _RARE,
    "embodied_body_event": _RARE, "project_step": _RARE, "feeling_transition": _RARE, "room_arrival": _RARE,
    "experiment_result": _RARE, "embodied_action": _RARE,
    MEASURE_KIND: "this test's own result; it never measures itself",
}


def parts_hash() -> str:
    """Fingerprint of everything that decides which rows are in which part. Frozen by a test from P1 on."""
    frozen = {
        "parts": {k: list(v) for k, v in PARTS.items()}, "left_out": sorted(LEFT_OUT),
        "outreach_copies": list(OUTREACH_COPY_SOURCES), "presence": list(PRESENCE_KINDS),
        "window": [WINDOW_START, WINDOW_END], "min_active": MIN_ACTIVE, "clock_cv": CLOCK_CV,
        "score": [list(GRAINS), SPAN_DAYS, BLOCK_DAYS, N_NULL, EVERY_SHIFT, ABOVE], "passes": list(PASSES), "departures": list(DEPARTURES),
    }
    return hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()[:16]


# --- Rows ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """One experience. ``at`` is hours since the window start, from occurred_at, never ingested_at."""

    kind: str
    at: float
    ref: str = ""
    cid: str | None = None  # correlation_id
    names: tuple[str, ...] = ()  # related_refs and, for a Prime thought, what woke it
    speaker: str = ""  # chat_turn only: juniper | orion_outreach | orion
    source: str = ""  # chat_turn only: client_meta source
    person: bool = False  # vision_percept only: a person is in the frame
    woke: bool = False  # prime_thought only: what woke it was stored
    part: str = ""


class UnlistedKind(ValueError):
    """A kind with rows in the window is in neither a part nor the left-out list."""


def census(kind_counts: Mapping[str, int]) -> dict[str, dict]:
    """Every kind in the window, with where it went. Refuses a kind nobody has decided about."""
    owner = {k: p for p, kinds in PARTS.items() for k in kinds}
    unknown = sorted(k for k in kind_counts if k not in owner and k not in LEFT_OUT)
    if unknown:
        raise UnlistedKind(f"kinds in neither a part nor the left-out list: {', '.join(unknown)}")
    return {k: {"rows": int(n), "part": owner.get(k), "left_out": LEFT_OUT.get(k)}
            for k, n in sorted(kind_counts.items(), key=lambda kv: -kv[1])}


def names_a_measure(row: Row) -> bool:
    """Any form a citation takes: the event id, ``experience:`` before it, the run id, or ``durable_run:`` before that."""
    return row.kind == MEASURE_KIND or any(
        piece == MEASURE_KIND or piece.startswith("integration-measure-") for n in row.names for piece in n.split(":"))


def assign(rows: Iterable[Row], *, outreach: bool = False) -> tuple[list[Row], dict[str, int]]:
    """Give each row its part, dropping the rest. Counts what the self-measure guard dropped."""
    owner = {k: p for p, kinds in PARTS.items() for k in kinds}
    out, dropped = [], Counter()
    for r in rows:
        part = owner.get(r.kind)
        if part is None and outreach and r.kind == "chat_turn" and r.speaker == "orion_outreach":
            if r.source in OUTREACH_COPY_SOURCES:
                dropped["outreach_written_inside_a_curiosity_run"] += 1
                continue
            part = OUTREACH
        if part is None:
            continue
        if names_a_measure(r):
            dropped["names_an_integration_measure"] += 1
            continue
        out.append(replace(r, part=part))
    return out, dict(dropped)


def part_names(outreach: bool = False) -> tuple[str, ...]:
    return tuple(PARTS) + ((OUTREACH,) if outreach else ())


def drop_copies(rows: Sequence[Row]) -> tuple[list[Row], dict]:
    """Pass 2: one job written down by two parts counts once, as its earliest row.

    Same correlation_id only, and one step only: ids are never followed from row to row. A row that
    merely names or was prompted by another part's row stays.
    """
    by_id: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        if r.cid:
            by_id.setdefault(r.cid, []).append(i)
    gone: set[int] = set()
    pairs: Counter = Counter()
    shared = 0
    for idx in by_id.values():
        parts = sorted({rows[i].part for i in idx})
        if len(parts) < 2:
            continue
        shared += 1
        for a in range(len(parts)):
            for b in range(a + 1, len(parts)):
                pairs[f"{parts[a]}+{parts[b]}"] += 1
        first = min(idx, key=lambda i: (rows[i].at, i))
        gone.update(i for i in idx if i != first)
    kept = [r for i, r in enumerate(rows) if i not in gone]
    return kept, {"shared_job_ids": shared, "rows_removed": len(gone), "ids_by_pair": dict(pairs)}


def drop_presence(rows: Sequence[Row]) -> list[Row]:
    """Pass 3: seeing without the rows that record a person in the house."""
    return [r for r in rows if r.kind not in PRESENCE_KINDS and not (r.kind == "vision_percept" and r.person)]


def handed_on(rows: Sequence[Row]) -> set[int]:
    """Side check: rows that name, or were woken by, a row of another part (indices into rows)."""
    owner: dict[str, str] = {}
    for r in rows:
        if r.ref:
            owner[r.ref] = r.part
            owner[f"{r.kind}:{r.ref}"] = r.part
    def part_of(name: str) -> str | None:  # a name is a bare ref, kind:ref or source_table:ref
        return owner.get(name) or owner.get(name.split(":", 1)[-1])

    return {i for i, r in enumerate(rows) if any((part_of(n) or r.part) != r.part for n in r.names)}


# --- Steps and shared causes --------------------------------------------------------------------


@dataclass(frozen=True)
class Grid:
    hours: float  # length of one step
    n: int
    start_hour: int = 0  # hour of day (UTC) at step 0
    start: str = WINDOW_START  # when step 0 is; only weekends read it

    @property
    def per_day(self) -> int:
        return int(round(24 / self.hours))

    @property
    def starts(self) -> np.ndarray:
        return np.arange(self.n) * self.hours


def window_grid(hours: float, total_hours: float = WINDOW_HOURS, start: str = WINDOW_START) -> Grid:
    return Grid(hours=hours, n=int(round(total_hours / hours)), start=start)


def between(times: np.ndarray, lo: np.ndarray, hi: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Sum of weights (or count) of times in [lo, hi), per element of lo and hi."""
    times = np.asarray(times, dtype=float)
    order = np.argsort(times, kind="stable")
    w = np.ones(len(times)) if weights is None else np.asarray(weights, dtype=float)
    cs = np.concatenate([[0.0], np.cumsum(w[order])])
    t = times[order]
    return cs[np.searchsorted(t, hi, side="left")] - cs[np.searchsorted(t, lo, side="left")]


def count_rows(rows: Sequence[Row], names: Sequence[str], grid: Grid) -> np.ndarray:
    """(steps, parts) row counts."""
    s = grid.starts
    return np.stack([between(np.array([r.at for r in rows if r.part == p]), s, s + grid.hours) for p in names], axis=1)


def _this_and_three_before(times, grid: Grid, weights=None) -> list[np.ndarray]:
    s = grid.starts
    cols = [between(times, s, s + grid.hours, weights)]
    cols += [between(times, s - k, s - k + 1, weights) for k in (1, 2, 3)]
    return [np.log1p(c) for c in cols]


def _curved(cols: list[np.ndarray]) -> list[np.ndarray]:
    """Each cause and its square, so taking it out does not assume one shape of response.

    Not in rev 6, which had log(1 + x) alone. With that alone a strong queue still read as integration in
    simulation, because parts did not follow it in a straight line (found in patch 1, before any real score).
    """
    return cols + [(c - c.mean()) ** 2 for c in cols]


def juniper_causes(turns: np.ndarray, seen: np.ndarray, grid: Grid) -> np.ndarray:
    """Her turns this step, in each of the three hours before, over the last twelve, and seen in the house."""
    s = grid.starts
    cols = _this_and_three_before(turns, grid)
    cols.append(np.log1p(between(turns, s - 12, s)))
    cols = _curved(cols)
    cols.append((between(seen, s, s + grid.hours) > 0).astype(float))
    return np.stack(cols, axis=1)


def queue_causes(waits: np.ndarray, waited_ms: np.ndarray, grid: Grid) -> np.ndarray:
    """Number of GPU waits and total time waited: this step, each of the three hours before, and the last twelve.

    The twelve-hour columns are not in rev 6, which stopped at three hours. Control 6 asks for a slow
    twelve-hour version, and without these columns it failed: a slow queue read as integration in most
    simulated windows (found while building patch 1, before any real score). Her turns already had one.
    """
    s = grid.starts
    slow = [np.log1p(between(waits, s - 12, s)), np.log1p(between(waits, s - 12, s, waited_ms))]
    return np.stack(_curved(_this_and_three_before(waits, grid) + _this_and_three_before(waits, grid, waited_ms) + slow), axis=1)


def slow_causes(grid: Grid) -> np.ndarray:
    """Weekend in Denver, and a smooth drift over the window. No part's rows are used.

    The null moves each part by one to six days, so a weekly rhythm or a lasting change that all parts share
    never survives it, and would read as a link.
    """
    zero = datetime.fromisoformat(grid.start)
    weekend = np.array([(zero + timedelta(hours=float(s))).astimezone(DENVER).weekday() >= 5 for s in grid.starts], dtype=float)
    t = np.linspace(-1, 1, grid.n)
    return np.stack([weekend, t, t ** 2, t ** 3], axis=1)


def sitting_causes(began: np.ndarray, ended: np.ndarray, grid: Grid) -> np.ndarray:
    """1 where a game sitting is open in the step (the version with outreach, pass 3)."""
    s = grid.starts
    open_ = np.zeros(grid.n, dtype=bool)
    for a, b in zip(began, ended):
        open_ |= (s < b) & (s + grid.hours > a)
    return open_.astype(float)[:, None]


# --- The score ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Prepared:
    """Residuals per part, whole-day offset and held-out block; the frame is what every draw is scored on."""

    resid: np.ndarray  # (parts, offsets, folds, frame)
    fold: np.ndarray  # (frame,) held-out block of each step
    per_day: int

    @property
    def n(self) -> int:
        return self.resid.shape[0]


def frame_length(n_steps: int, per_day: int, span_days: int = SPAN_DAYS) -> int:
    return n_steps - span_days * per_day


def fold_of(frame: int, per_day: int, block_days: int = BLOCK_DAYS) -> np.ndarray:
    return (np.arange(frame) // per_day) // block_days


def take_out(y: np.ndarray, causes: np.ndarray, train: np.ndarray) -> np.ndarray:
    """y (one part, or complete parts side by side) minus its least-squares fit on the causes, with weights
    from the training rows only."""
    use = train & np.isfinite(y if y.ndim == 1 else y.sum(axis=1))
    X = causes[use]
    # A cause that never happens on the training days has no weight, not a wild one.
    beta, *_ = np.linalg.lstsq(X, y[use], rcond=1e-8)
    return y - causes @ beta


_FITS: OrderedDict[bytes, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = OrderedDict()
_FITS_KEPT = 8


def _complete_fits(X: np.ndarray, fold: np.ndarray, per_day: int, span_days: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """For complete data: per offset and held-out block, the causes, their pseudo-inverse on the training rows, and those
    rows. The same answer as ``take_out``, kept because the simulated windows share their causes and only the parts change."""
    key = hashlib.blake2b(repr((X.shape, per_day, span_days, fold.tolist())).encode() + np.ascontiguousarray(X).tobytes()).digest()
    if key not in _FITS:
        fits = []
        for o in range(span_days + 1):
            Xo = X[o * per_day:o * per_day + len(fold)]
            for f in range(int(fold.max()) + 1):
                train = fold != f
                fits.append((Xo, np.linalg.pinv(Xo[train], rcond=1e-8), train))
        _FITS[key] = fits
        while len(_FITS) > _FITS_KEPT:
            _FITS.popitem(last=False)
    _FITS.move_to_end(key)
    return _FITS[key]


def prepare(
    counts: np.ndarray, grid: Grid, *, causes: np.ndarray | None = None, span_days: int = SPAN_DAYS,
    block_days: int = BLOCK_DAYS, values: bool = False,
) -> Prepared:
    """Residuals for every part at every whole-day offset, for every held-out block.

    ``counts`` is (steps, parts); NaN is a missing step. ``values=True`` skips the log (the caller's
    numbers are already levels).
    """
    counts = np.asarray(counts, dtype=float)
    y = counts if values else np.log1p(counts)
    T, n = y.shape
    if T != grid.n:
        raise ValueError(f"prepare: {T} rows for a grid of {grid.n}")
    L = frame_length(T, grid.per_day, span_days)
    fold = fold_of(L, grid.per_day, block_days)
    n_folds = int(fold.max()) + 1 if L > 0 else 0
    if n_folds < 2:
        raise ValueError("prepare: too few days for a held-out block and a training block")
    slot = np.arange(T) % grid.per_day
    X = np.eye(grid.per_day)[slot]  # the time-of-day profile, one mean per slot
    if causes is not None and causes.size:
        X = np.concatenate([X, np.asarray(causes, dtype=float)], axis=1)
    resid = np.empty((n, span_days + 1, n_folds, L))
    if np.all(np.isfinite(y)):
        for k, (Xo, inverse, train) in enumerate(_complete_fits(X, fold, grid.per_day, span_days)):
            o, f = divmod(k, n_folds)
            yo = y[o * grid.per_day:o * grid.per_day + L]
            resid[:, o, f] = (yo - Xo @ (inverse @ yo[train])).T
        return Prepared(resid=resid, fold=fold, per_day=grid.per_day)
    for o in range(span_days + 1):
        a = o * grid.per_day
        Xo, yo = X[a:a + L], y[a:a + L]
        for f in range(n_folds):
            if np.all(np.isfinite(yo)):  # same fit for every part: solve once
                resid[:, o, f] = take_out(yo, Xo, fold != f).T
                continue
            for i in range(n):
                resid[i, o, f] = take_out(yo[:, i], Xo, fold != f)
    return Prepared(resid=resid, fold=fold, per_day=grid.per_day)


def draw_shifts(n: int, draws: int, rng: np.random.Generator, span_days: int = SPAN_DAYS) -> np.ndarray:
    """(draws, parts): whole days, 0 to span_days, all different within a draw. When ``draws`` covers every
    arrangement there is (840 for four parts, 2,520 for five), each one comes once and nothing is sampled."""
    if n > span_days + 1:
        raise ValueError(f"draw_shifts: {n} parts do not fit in 0..{span_days} days")
    if draws >= math.perm(span_days + 1, n):
        return np.array(list(itertools.permutations(range(span_days + 1), n)))
    return np.stack([rng.permutation(span_days + 1)[:n] for _ in range(draws)])


def pair_masks(ok: np.ndarray, fold: np.ndarray, f: int) -> tuple[np.ndarray, np.ndarray]:
    """(train, test) masks over pairs (t, t + 1). A pair with a missing end, or one end on each side of
    the held-out block's edge, is in neither."""
    both = ok[..., :-1] & ok[..., 1:]
    a, b = fold[:-1] == f, fold[1:] == f
    return both & ~a & ~b, both & a & b


def _sums_complete(prep: Prepared, shifts: np.ndarray, f: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """What ``cut_costs`` sums over the training and the held-out pairs, when no step is missing.

    A draw only picks one of seven shifted copies of each part. So every product any draw can need is summed once, over
    the shifted copies, and each draw looks its own up."""
    n, offsets, _, L = prep.resid.shape
    if shifts.min() < 0 or shifts.max() >= offsets:  # it would look up another part's copy
        raise ValueError(f"cut_costs: a shift outside 0..{offsets - 1} days")
    z = prep.resid[:, :, f].reshape(n * offsets, L)
    u = np.concatenate([np.ones((1, L - 1)), z[:, :-1], z[:, 1:]])
    at = np.arange(n) * offsets + shifts
    ids = np.concatenate([np.zeros((len(shifts), 1), dtype=int), 1 + at, 1 + n * offsets + at], axis=1)
    out = []
    for mask in pair_masks(np.ones(L, dtype=bool), prep.fold, f):
        g = u[:, mask] @ u[:, mask].T
        out += [np.full(len(shifts), int(mask.sum())), g[ids[:, :, None], ids[:, None, :]]]
    return tuple(out)


def _sums(prep: Prepared, shifts: np.ndarray, f: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The same with missing steps: which pairs count differs from draw to draw, so each draw is summed by itself."""
    n, D = prep.n, len(shifts)
    x = np.stack([prep.resid[i, shifts[:, i], f] for i in range(n)], axis=2)  # (D, L, n)
    ok = np.all(np.isfinite(x), axis=2)
    x = np.where(ok[:, :, None], x, 0.0)
    train, test = pair_masks(ok, prep.fold, f)
    both = np.concatenate([np.ones((D, x.shape[1] - 1, 1)), x[:, :-1], x[:, 1:]], axis=2)
    return (train.sum(1), np.matmul(np.swapaxes(both * train[:, :, None], 1, 2), both),
            test.sum(1), np.matmul(np.swapaxes(both * test[:, :, None], 1, 2), both))


def cut_costs(prep: Prepared, shifts: np.ndarray, partitions: Sequence[demon.Partition]) -> tuple[np.ndarray, np.ndarray]:
    """Held-out bits per step lost by each partition, per draw: (draws, partitions). And scored pairs per draw."""
    n = prep.n
    D = len(shifts)
    F = prep.resid.shape[2]
    groups = sorted({tuple(sorted(p)) for part in partitions for p in part} | {tuple(range(n))}, key=lambda g: (len(g), g))
    loss = {(i, g): np.zeros(D) for g in groups for i in g}
    pairs = np.zeros(D)
    sums = _sums_complete if np.all(np.isfinite(prep.resid)) else _sums
    for f in range(F):
        m_tr, g_tr, m_te, g_te = sums(prep, shifts, f)
        if np.any(m_tr < n + 3):
            raise ValueError("cut_costs: too few training pairs")
        pairs += m_te
        for size, same in itertools.groupby(groups, key=len):
            same = list(same)
            # Groups of one size are solved together, each once for all its parts: they share the left-hand side.
            now = np.array([[0] + [1 + j for j in g] for g in same])  # (groups, 1 + size): what forecasts
            nxt = np.array([[n + 1 + i for i in g] for g in same])  # (groups, size): what is forecast
            M, c = g_tr[:, now[:, :, None], now[:, None, :]], g_tr[:, now[:, :, None], nxt[:, None, :]]
            M = M + 1e-9 * np.trace(M, axis1=2, axis2=3)[:, :, None, None] * np.eye(size + 1)
            beta = np.linalg.solve(M, c)  # (draws, groups, 1 + size, size)
            rss = g_tr[:, nxt, nxt] - (beta * c).sum(axis=2)
            var = np.maximum(rss / (m_tr[:, None, None] - (size + 1)), 1e-12)
            Mt, ct = g_te[:, now[:, :, None], now[:, None, :]], g_te[:, now[:, :, None], nxt[:, None, :]]
            sse = g_te[:, nxt, nxt] - 2 * (beta * ct).sum(axis=2) + (beta * (Mt @ beta)).sum(axis=2)
            bits = 0.5 * (m_te[:, None, None] * np.log2(var) + sse / (var * np.log(2)))
            for a, g in enumerate(same):
                for b, i in enumerate(g):
                    loss[i, g] += bits[:, a, b]
    whole = {i: loss[i, tuple(range(n))] for i in range(n)}
    out = np.stack([sum(loss[i, tuple(sorted(p))] - whole[i] for p in part for i in p) for part in partitions], axis=1)
    return out / np.maximum(pairs, 1)[:, None], pairs


def weakest(costs: np.ndarray, normalization: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """demon.mip_index for many draws at once: (index, size-corrected cost), whole system never a candidate."""
    cut = normalization > 0
    safe = np.where(cut, normalization, 1.0)
    raw = np.where(cut, costs / safe, np.inf)
    clipped = np.where(cut, np.maximum(costs, 0.0) / safe, np.inf)
    idx = np.array([int(np.lexsort((r, c))[0]) for r, c in zip(raw, clipped)])
    return idx, clipped[np.arange(len(costs)), idx]


@dataclass(frozen=True)
class Score:
    names: tuple[str, ...]
    partitions: tuple
    costs: np.ndarray  # (partitions,) bits per step, the real data
    null_costs: np.ndarray  # (draws, partitions)
    cut: int  # index of the weakest cut
    size: float  # its cost, bits per step
    corrected: float  # its cost after the size correction
    null_corrected: np.ndarray  # (draws,) each draw's own weakest cut
    null_pairs: float  # mean scored pairs per draw; below ``pairs`` when missing steps do not line up
    p_real: float  # share of draws the real score beats
    distinct_draws: int
    pairs: int
    frame: int

    @property
    def above(self) -> bool:
        return self.p_real >= ABOVE

    def label(self, which: int | None = None) -> str:
        part = self.partitions[self.cut if which is None else which]
        return " | ".join("+".join(self.names[i] for i in p) for p in part)

    def to_dict(self) -> dict:
        null_size = np.sort(self.null_corrected)
        raw = self.null_costs.min(axis=1)  # each draw's lowest cut, before a size below zero counts as zero
        return {
            "null_lowest_cut_raw": {"mean": round(float(raw.mean()), 5), "p5": round(float(np.quantile(raw, 0.05)), 5),
                                    "p50": round(float(np.median(raw)), 5), "p95": round(float(np.quantile(raw, 0.95)), 5)},
            "weakest_cut": self.label(), "bits_per_step": round(self.size, 5), "size_corrected": round(self.corrected, 6),
            "p_real": round(self.p_real, 4), "above": self.above,
            "null_size_corrected": {"mean": round(float(null_size.mean()), 6), "sd": round(float(null_size.std(ddof=1)), 6),
                                    "p97_5": round(float(np.quantile(null_size, ABOVE)), 6)},
            "null_draws": len(null_size), "distinct_null_draws": self.distinct_draws, "scored_pairs": self.pairs, "null_scored_pairs_mean": round(self.null_pairs, 1),
            "frame_steps": self.frame,
            "every_cut": {self.label(i): round(float(c), 5) for i, c in enumerate(self.costs) if len(self.partitions[i]) > 1},
        }


def score(prep: Prepared, names: Sequence[str], *, n_null: int = N_NULL, rng: np.random.Generator) -> Score:
    """The real data and n_null whole-day shifts of it, each with the full search over cuts."""
    n = prep.n
    partitions = demon.set_partitions(n)
    norm = np.array([demon.partition_normalization(p) for p in partitions])
    shifts = np.concatenate([np.zeros((1, n), dtype=int), draw_shifts(n, n_null, rng)])
    costs, pairs = cut_costs(prep, shifts, partitions)
    idx, corrected = weakest(costs, norm)
    return Score(
        names=tuple(names), partitions=tuple(tuple(tuple(p) for p in part) for part in partitions),
        costs=costs[0], null_costs=costs[1:], cut=int(idx[0]), size=float(costs[0, idx[0]]), corrected=float(corrected[0]),
        null_corrected=corrected[1:], null_pairs=float(pairs[1:].mean()), p_real=float(np.mean(corrected[1:] < corrected[0])),
        distinct_draws=len({tuple(s) for s in shifts[1:]}), pairs=int(pairs[0]), frame=prep.resid.shape[3],
    )


# --- Passes -------------------------------------------------------------------------------------

PASSES = ("1_raw", "2_copies", "3a_others_waits", "3b_all_waits", "juniper_only", "queue_only", "3a_and_slow_changes")
HEADLINE, STRICT, SLOW = "3a_others_waits", "3b_all_waits", "3a_and_slow_changes"
_WITHOUT_HER = (HEADLINE, STRICT, SLOW, "juniper_only")


@dataclass(frozen=True)
class Causes:
    """Shared causes on one grid. Each is (steps, columns)."""

    juniper: np.ndarray
    queue_others: np.ndarray
    queue_all: np.ndarray
    sitting: np.ndarray | None = None  # the version with outreach only
    slow: np.ndarray | None = None  # weekends and drift, for the pass that names them


def causes_for(name: str, c: Causes) -> np.ndarray | None:
    """3b takes out the other jobs' waits and all waits, as separate causes. All waits alone would blur the
    other jobs' share, and then the strict pass let through what 3a stopped."""
    cols = {
        "1_raw": [], "2_copies": [], "3a_others_waits": [c.juniper, c.queue_others],
        "3b_all_waits": [c.juniper, c.queue_others, c.queue_all], "juniper_only": [c.juniper], "queue_only": [c.queue_others],
        SLOW: [c.juniper, c.queue_others] + ([c.slow] if c.slow is not None else []),
    }[name]
    if name in (HEADLINE, STRICT, SLOW) and c.sitting is not None:
        cols = cols + [c.sitting]
    return np.concatenate(cols, axis=1) if cols else None


def counts_for(name: str, rows: Sequence[Row], names: Sequence[str], grid: Grid) -> np.ndarray:
    """The rows a pass is allowed to count. ``rows`` already carry their part."""
    if name != "1_raw":
        rows, _ = drop_copies(rows)
    if name in _WITHOUT_HER:
        rows = drop_presence(rows)
    return count_rows(rows, names, grid)


def run_passes(
    rows: Sequence[Row] | np.ndarray, names: Sequence[str], grid: Grid, causes: Causes, *, missing: np.ndarray | None = None,
    n_null: int = N_NULL, seed: int = 0, passes: Sequence[str] = PASSES,
) -> dict[str, Score]:
    """Every pass asked for. ``rows`` may be ready (steps, parts) counts, for simulated parts that have no
    copies and no presence rows to take out."""
    ready = isinstance(rows, np.ndarray)
    out = {}
    for name in passes:
        if ready and name == "2_copies" and "1_raw" in out:
            out[name] = out["1_raw"]
            continue
        counts = rows if ready else counts_for(name, rows, names, grid)
        if missing is not None:
            counts = np.where(missing, np.nan, counts)
        prep = prepare(counts, grid, causes=causes_for(name, causes))
        out[name] = score(prep, names, n_null=n_null, rng=np.random.default_rng(seed))
    return out


# --- Which parts are fit to score ---------------------------------------------------------------


@dataclass(frozen=True)
class PartCheck:
    active: float  # share of steps with a row
    cv: float  # spread of the count over its mean
    cv_after_profile: float
    longest_silence_h: float
    dropped: str | None = None


def check_parts(counts: np.ndarray, names: Sequence[str], grid: Grid) -> dict[str, PartCheck]:
    """Hourly grid. A part active in under a quarter of hours, or ticking like a clock, is dropped and named."""
    out = {}
    slot = np.arange(grid.n) % grid.per_day
    for i, name in enumerate(names):
        c = counts[:, i]
        c = np.where(np.isfinite(c), c, 0.0)
        mean = float(c.mean())
        profile = np.array([c[slot == s].mean() for s in range(grid.per_day)])
        cv = float(c.std() / mean) if mean > 0 else 0.0
        cv2 = float((c - profile[slot]).std() / mean) if mean > 0 else 0.0
        active = float((c > 0).mean())
        run = best = 0
        for v in c:
            run = 0 if v > 0 else run + 1
            best = max(best, run)
        why = None
        if active < MIN_ACTIVE:
            why = f"active in {active:.1%} of hours, under {MIN_ACTIVE:.0%}"
        elif cv < CLOCK_CV:
            why = f"a fixed clock: its count varies by {cv:.2f} of its mean, under {CLOCK_CV}"
        out[name] = PartCheck(active=active, cv=cv, cv_after_profile=cv2, longest_silence_h=best * grid.hours, dropped=why)
    return out


# --- Wording ------------------------------------------------------------------------------------

LEFT_OUT_TEXT = "Talk, memory, body and noticing were not measured in it."
# Added 2026-12-23, after the one real run (PR #5844): the size is the weakest cut, so one part that stands alone brings it to
# nothing. scripts/integration_rung_limits.py: links among two or three of the four parts are seen in 0% to 10% of runs.
PARTIAL_LINK_TEXT = "This is about all the parts together: a link between only some of them, even a strong one, would read the same."
UNSEEN_TEXT = "Hours when Juniper was home but neither seen nor writing are still in it."


def noticing_text(rows: int, whole_routes: int, same_id: int) -> str:
    """Counted in the same run as the score, so a moved window can never print an old count."""
    return (f"Noticing: {rows:,} rows, {whole_routes:,} summed over whole routes, {same_id:,} sharing an id with a part "
            "or a chat turn.")


def cause_of_loss(scores: Mapping[str, Score]) -> str:
    """What took the link away, read from the passes that take out one thing at a time."""
    if not scores["2_copies"].above:
        return "jobs written down twice"
    if "juniper_only" not in scores or "queue_only" not in scores:
        return "a shared cause (which one was not measured)"
    j, q = not scores["juniper_only"].above, not scores["queue_only"].above
    if j and q:
        return "either Juniper's turns or other jobs on the GPU queue"
    if j:
        return "Juniper's turns"
    if q:
        return "other jobs on the GPU queue"
    return "Juniper's turns and other jobs on the GPU queue, only both together,"


def sentence(
    scores: Mapping[str, Score] | None, *, copies: Mapping | None = None, detectable: str = "",
    refused: str | None = None, strict_finds: float | None = None, outage_reads: float | None = None,
    noticing: str = "", second: str = "", beside: str = "The version with outreach is printed beside it.",
    untested: int | None = None,
) -> dict:
    """The one sentence the spec's table allows, chosen by code, with everything that must travel with it.
    A pass missing from ``scores`` was not measured, because its own controls showed it is blind.

    ``strict_finds``: how often 3b still finds a planted link of the detectable strength when the parts' own
    jobs fill the queue (control 2). ``outage_reads``: how often short unmarked outages read as a link (control 5).
    ``second``: set for the version with outreach only, and says why it is not the main result.
    ``beside``: what the main result says of the version with outreach. The weekly run does not run it, and says so."""
    if refused or not scores:
        return {"verdict": "could_not_measure", "sentence": "Could not measure.", "why": refused or "nothing was scored"}
    a, b, raw = scores[HEADLINE], scores.get(STRICT), scores["1_raw"]
    names = ", ".join(a.names)
    num = lambda s: f"{s.size:.4f} bits per step at the weakest cut ({s.label()}), P(real) {s.p_real:.3f}"  # noqa: E731
    if a.above and b is not None and b.above:
        verdict = "above"
        text = (f"These organs ({names}) carry predictive links that shared jobs, Juniper's turns and the GPU queue do not "
                f"explain: {num(a)}; with all waits taken out, {num(b)}.")
    elif a.above:
        verdict = "above_but_queue" if b is not None else "above_queue_not_measured"
        text = (f"These organs ({names}) are linked: {num(a)}. Whether that is only their sharing one GPU queue was not measured, "
                "because the pass that takes all waits out cannot see a link of the size these parts leave room for."
                ) if b is None else (f"These organs ({names}) are linked, but the link cannot be told apart from their sharing one GPU queue: "
                f"{num(a)}; with all waits taken out, {num(b)}.")
    elif raw.above:
        verdict = "explained"
        text = (f"The link seen at first is not seen once {cause_of_loss(scores)} is taken out: at first {num(raw)}; "
                f"after, {num(a)}.")
    else:
        verdict = "none_seen"
        text = (f"No integration seen, down to the strength this test can detect ({detectable or 'not known'}): {num(a)}. "
                + PARTIAL_LINK_TEXT)
    if a.above and b is not None:
        text += " When the parts' own jobs fill the queue, " + (
            "how often taking all waits out still finds a real link is not known." if strict_finds is None else
            f"taking all waits out finds a real link of that size in only {strict_finds:.0%} of simulated runs.")
    if a.above:
        text += " Short outages nobody marked " + (
            "were not tested." if outage_reads is None else
            f"read as a link in {outage_reads:.0%} of simulated runs with no link.")
    if a.above:  # these controls ask whether a shared cause can fake a link, so they weaken a yes and not a "none seen"
        text += (" How many checks for a shared cause say nothing is not known." if untested is None else
                 f" {untested} checks for a shared cause say nothing, because the cause showed in under half of the simulated windows.")
    if a.above and SLOW not in scores:
        text += (" Taking weekends and slow drift out too was not measured, because that pass cannot see a link of the size "
                 "these parts leave room for. A weekly rhythm or a lasting change that all of them share is not ruled out.")
    elif a.above and not scores[SLOW].above:
        text += (" The link is not seen once weekends and slow drift are taken out too, so a weekly rhythm or a lasting "
                 "change that all of them share is not ruled out.")
    c = copies or {"shared_job_ids": 0, "rows_removed": 0}
    text += f" Pass 2 found {c['shared_job_ids']} job ids shared between parts and took out {c['rows_removed']} rows. "
    text += " ".join(t for t in (LEFT_OUT_TEXT, "" if second else beside,
                                 noticing, UNSEEN_TEXT) if t)
    return {"verdict": verdict, "sentence": f"{second} {text}" if second else text}


# --- Checks beside the score (they never change it) ---------------------------------------------


def step_costs(prep: Prepared, partition: demon.Partition, shifts: Sequence[int] | None = None) -> np.ndarray:
    """(frame - 1,) held-out bits lost at each scored step under one cut; NaN where nothing was scored."""
    shifts = [0] * prep.n if shifts is None else shifts
    n = prep.n
    out = np.full(prep.resid.shape[3] - 1, np.nan)
    group = {i: sorted(p) for p in partition for i in p}
    for f in range(prep.resid.shape[2]):
        x = np.stack([prep.resid[i, o, f] for i, o in enumerate(shifts)], axis=1)
        ok = np.all(np.isfinite(x), axis=1)
        train, test = pair_masks(ok, prep.fold, f)
        total = np.zeros(int(test.sum()))
        for i in range(n):
            nll = []
            for g in (group[i], list(range(n))):
                A = np.concatenate([np.ones((len(x) - 1, 1)), x[:-1][:, g]], axis=1)
                beta, *_ = np.linalg.lstsq(A[train], x[1:][train, i], rcond=None)
                var = max(float(((x[1:][train, i] - A[train] @ beta) ** 2).sum() / (train.sum() - A.shape[1])), 1e-12)
                e = x[1:][test, i] - A[test] @ beta
                nll.append(0.5 * (np.log2(var) + e ** 2 / (var * np.log(2))))
            total += nll[0] - nll[1]
        out[test] = total
    return out


def compare_steps(cost: np.ndarray, inside: np.ndarray, slot: np.ndarray, *, n_boot: int = 2000,
                  rng: np.random.Generator, day: np.ndarray | None = None) -> dict:
    """Arcs check: cut cost inside some hours against the same hours of day outside them. Whole days are resampled."""
    ok = np.isfinite(cost)
    inside, slot = np.asarray(inside, dtype=bool), np.asarray(slot)
    day = np.asarray(day) if day is not None else np.arange(len(cost)) // (int(slot.max()) + 1)
    slots = [s for s in np.unique(slot) if (ok & inside & (slot == s)).any() and (ok & ~inside & (slot == s)).any()]
    if not slots:
        return {"difference_bits": None, "why": "no hour of day has both"}

    def diff(w: np.ndarray) -> float:
        num = den = 0.0
        for s in slots:
            a, b = w * (ok & inside & (slot == s)), w * (ok & ~inside & (slot == s))
            if a.sum() and b.sum():
                c = np.where(ok, cost, 0.0)
                num += a.sum() * ((a * c).sum() / a.sum() - (b * c).sum() / b.sum())
                den += a.sum()
        return num / den if den else np.nan

    days = np.unique(day)
    pos = np.searchsorted(days, day)
    boots = np.array([diff(np.bincount(rng.integers(0, len(days), len(days)), minlength=len(days))[pos].astype(float))
                      for _ in range(n_boot)])
    boots = boots[np.isfinite(boots)]
    up = float((boots > 0).mean())
    return {"difference_bits": round(diff(np.ones(len(cost))), 5), "p5": round(float(np.quantile(boots, 0.05)), 5),
            "p95": round(float(np.quantile(boots, 0.95)), 5), "p_different": round(max(up, 1 - up), 4),
            "steps_inside": int((ok & inside).sum()), "hours_of_day_compared": len(slots)}


def rest_check(prep: Prepared, quiet_night: np.ndarray, s: Score, *, n_null: int = 60, rng: np.random.Generator) -> dict:
    """On nights without her turns, is the cost within 1 null SD of the null at the same cut and the same steps?"""
    cut = s.partitions[s.cut]

    def mean(shifts: Sequence[int]) -> float:
        c = step_costs(prep, cut, shifts)
        c = c[quiet_night & np.isfinite(c)]
        return float(c.mean()) if len(c) else np.nan

    value = mean([0] * prep.n)
    if not np.isfinite(value):
        return {"steps": 0, "why": "no night without her turns was scored"}
    null = np.array([mean(o) for o in draw_shifts(prep.n, n_null, rng)])
    null = null[np.isfinite(null)]
    return {"steps": int((np.isfinite(step_costs(prep, cut)) & quiet_night).sum()), "bits_per_step": round(value, 5),
            "null_mean": round(float(null.mean()), 5), "null_sd": round(float(null.std(ddof=1)), 5),
            "falls_to_null": bool(value <= null.mean() + null.std(ddof=1))}


def total_correlation(x: np.ndarray) -> float:
    """Bits the parts share at the same moment (Gaussian): the plain measure this one must not restate."""
    x = x[np.all(np.isfinite(x), axis=1)]
    return float(-0.5 * np.linalg.slogdet(np.corrcoef(x.T))[1] / np.log(2))


def rank_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    def ranks(v):
        v = np.asarray(v, dtype=float)
        return np.array([(v < x).sum() + ((v == x).sum() - 1) / 2 for x in v])
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else float("nan")


def restatement_check(prep: Prepared, s: Score, *, draws: int = N_NULL, rng: np.random.Generator) -> dict:
    """Does the cut cost only follow plain total correlation? Above 0.9 it adds nothing.

    Ranked over the real data and its shifted copies. Single days are too noisy to rank: even when one
    shared factor drove both numbers, they never passed 0.5.
    """
    norm = np.array([demon.partition_normalization(p) for p in s.partitions])
    shifts = np.concatenate([np.zeros((1, prep.n), dtype=int), draw_shifts(prep.n, draws, rng)])
    costs, _ = cut_costs(prep, shifts, s.partitions)
    raw = costs[:, norm > 0].min(axis=1)
    held = np.arange(len(prep.fold))
    tc = [total_correlation(np.stack([prep.resid[i, o, prep.fold, held] for i, o in enumerate(row)], axis=1)) for row in shifts]
    r = rank_correlation(raw, tc)
    return {"compared": len(tc), "rank_correlation": None if not np.isfinite(r) else round(r, 3),
            "adds_nothing": bool(np.isfinite(r) and r > 0.9)}


@dataclass
class CiteTable:
    """Cites made over items offered, per (citing organ, cited organ). Same-organ cites are not counted."""

    offered: Counter = field(default_factory=Counter)
    cited: Counter = field(default_factory=Counter)

    def rates(self) -> dict[tuple[str, str], float]:
        return {k: self.cited[k] / n for k, n in self.offered.items() if n > 0 and k[0] != k[1]}


def cites_check(table: CiteTable, groups: Sequence[Sequence[str]], *, n_shuffle: int = 2000,
                rng: np.random.Generator) -> dict:
    """Are cites rarer across the weakest cut than within it, against shuffled organ labels?"""
    rates = table.rates()
    names = [n for g in groups for n in g]
    side = {n: i for i, g in enumerate(groups) for n in g}
    pairs = [(a, b) for (a, b) in rates if a in side and b in side]
    vals = np.array([rates[p] for p in pairs])

    def gap(lab: Mapping[str, int]) -> float:
        same = np.array([lab[a] == lab[b] for a, b in pairs])
        return float(vals[same].mean() - vals[~same].mean()) if same.any() and (~same).any() else np.nan

    real = gap(side) if pairs else np.nan
    if not np.isfinite(real):
        return {"pairs": len(pairs), "why": "needs a pair inside a group and a pair across the cut"}
    order = np.array([side[n] for n in names])
    draws = np.array([gap(dict(zip(names, rng.permutation(order)))) for _ in range(n_shuffle)])
    draws = draws[np.isfinite(draws)]
    return {"pairs": len(pairs), "within_minus_across": round(real, 5), "p_rarer_across": round(float((draws < real).mean()), 4),
            # With few organs even perfect separation cannot score high here. Read the size, not this.
            "highest_p_possible": round(float((draws < draws.max()).mean()), 4),
            "rates": {f"{a}<-{b}": round(rates[a, b], 5) for a, b in pairs}}
