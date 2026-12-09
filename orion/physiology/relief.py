"""Relief, learned (needs-not-cost drive design, Patch 3: M3). Pure: no I/O, no model.

Design: docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md, M3. For act family f and need i:

    r_f,i = -( mean change in d_i over the act horizon after an act of f closes
              - mean change over MATCHED windows when f did not act )

so a positive r is RELIEF (the need dropped more than it does anyway). M4 (Patch 4, not built here) reads it as
D(d) - D(max(0, d - r_f)).

The matched control (why not the raw change: needs fall on their own, so a raw before/after reads mean reversion as
effect; the same trap the action-value control arm fixed, manual_migration_action_value_control_arm.sql). A window
is a control for f when no act of f closed within one horizon of it. An act and a control match when all three agree:

* the lane bind state of f's lanes at the start (binding vs slack; "no_lane" for a family with no lane; read from
  the stored physiology_state lane prices),
* the 4-hour block of the local day (Juniper's rhythm: morning writes are not caused by morning outreach),
* the tercile of d_i at the start (a deep need falls further than a shallow one by itself).

Acts are first collapsed into EPISODES (a close, then the next close at least one horizon later): most families
fire in bursts, and overlapping windows are near-copies, not independent samples. Each episode's change minus its
stratum's control mean is one paired difference; the standard error adds each stratum's control-mean variance
(control windows overlap on the 15-min grid, so a stratum's effective count is len x grid / H). An act whose stratum has fewer than
``MIN_CONTROLS`` controls is dropped (unmatched), never compared against the pooled mean.

Shrinkage (like orion/physiology/weights.py): r = mean x n / (n + KAPPA), KAPPA = 30: with no evidence a family
relieves nothing, and at n = 30 evidence and prior weigh the same.

Multiple tests: Benjamini-Hochberg at a false discovery rate of 10% across EVERY family x need test computed (a test
with too few pairs counts with p = 1, so it cannot be skipped to shrink m). A pair that does not survive reads r = 0,
not noise; a surviving r < 0 (the need rose after the act) stays signed and visible but is never learned.
``learned`` (Patch 4's gate): survives BH AND r > 0 AND has at least MIN_LEARNED_EPISODES (10) paired episodes (KAPPA only shrinks).

The horizon is the family's median act horizon (grammar_acts.horizon_sec, clipped to 15 min .. 24 h; 1 h when the
family states none), one per family so acts and controls are measured over the same span.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

KAPPA = 30.0
# The minimum paired episodes for "learned" (Patch 4's gate). Separate from KAPPA (round 2, question 3): KAPPA
# only shrinks r toward 0 (at n = 10, r keeps 10/40 of the mean drop); BH still has to pass. With KAPPA as the
# floor, a 30-day window at a 24 h horizon held at most 30 episodes, so the floor equalled the ceiling.
MIN_LEARNED_EPISODES = 10
FDR_Q = 0.10
MIN_CONTROLS = 5
MIN_PAIRS = 3
BLOCK_HOURS = 4
DEFAULT_HORIZON_SEC = 3600.0
MIN_HORIZON_SEC = 900.0
MAX_HORIZON_SEC = 86400.0
GRID_SEC = 900.0
# A need sample older than this at a window edge is no sample (the series had a gap there).
DEFAULT_MAX_GAP_SEC = 2 * 3600.0


@dataclass(frozen=True)
class NeedSeries:
    """One need's deficit over time, as last read: the value at t is the newest sample at or before t."""

    need: str
    times: tuple[datetime, ...]
    values: tuple[float, ...]
    max_gap_sec: float = DEFAULT_MAX_GAP_SEC

    @staticmethod
    def of(need: str, samples: Iterable[tuple[datetime, Optional[float]]],
           max_gap_sec: float = DEFAULT_MAX_GAP_SEC) -> "NeedSeries":
        pts = sorted((t, float(v)) for t, v in samples if v is not None and math.isfinite(float(v)))
        return NeedSeries(need, tuple(t for t, _ in pts), tuple(v for _, v in pts), max_gap_sec)

    def at(self, t: datetime) -> Optional[float]:
        i = bisect.bisect_right(self.times, t) - 1
        if i < 0 or (t - self.times[i]).total_seconds() > self.max_gap_sec:
            return None
        return self.values[i]

    def span(self) -> Optional[tuple[datetime, datetime]]:
        return (self.times[0], self.times[-1]) if self.times else None


@dataclass(frozen=True)
class ActClose:
    family: str
    closed_at: datetime
    horizon_sec: Optional[float] = None


@dataclass(frozen=True)
class ReliefEstimate:
    family: str
    need: str
    r: float                       # shrunk relief that prices work: 0 unless bh_pass
    mean_drop: Optional[float]     # unshrunk mean paired drop (act minus matched control); None with no pair
    n: int                         # paired EPISODES (closes within one horizon of the episode start collapse)
    se: Optional[float]
    p_value: float
    bh_pass: bool
    learned: bool                  # bh_pass and r > 0 and n >= MIN_LEARNED_EPISODES (Patch 4's gate)
    horizon_sec: float
    unmatched: int = 0             # episodes dropped: no reading at an edge, or too few controls in the stratum
    n_controls: int = 0            # control windows behind the matched episodes' strata
    closes: int = 0                # raw closes in the window (n counts episodes: bursts collapsed)
    # Why r reads what it reads (a 0 that was never testable is not a measured null):
    #   tested            a t-test ran (r is 0 unless BH passed)
    #   too_few_pairs     fewer than MIN_PAIRS matched episodes (counted in BH at p = 1)
    #   no_closes         the family did not act in the window (NOT counted in BH: no test)
    #   no_series         the need has no stored or rebuilt series (NOT counted in BH; see need_source)
    status: str = "tested"
    # How many episodes the window can hold at the UNCLIPPED act horizon. Below MIN_LEARNED_EPISODES, "learned" is impossible
    # in this window however the family acts: learnable False means untestable-in-window, not null.
    max_episodes: int = 0
    learnable: bool = False
    # The family's median stated act horizon, unclipped. horizon_sec (the measurement window) is clipped to
    # 15 min .. 24 h; when act_horizon_sec > horizon_sec the act was measured over less than its own horizon.
    act_horizon_sec: float = 0.0


# --- statistics ------------------------------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta (Numerical Recipes, Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    bt = math.exp(lbt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: float) -> float:
    """Two-sided p-value of Student's t with ``df`` degrees of freedom."""
    if not math.isfinite(t):
        return 0.0
    if df <= 0:
        return 1.0
    return min(1.0, max(0.0, _betai(df / 2.0, 0.5, df / (df + t * t))))


def benjamini_hochberg(pvals: Sequence[float], q: float = FDR_Q) -> list[bool]:
    """Which hypotheses survive BH at false discovery rate ``q`` (all m tests count)."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    k_max = 0
    for rank, i in enumerate(order, start=1):
        if pvals[i] <= q * rank / m:
            k_max = rank
    passed = [False] * m
    for rank, i in enumerate(order, start=1):
        if rank <= k_max:
            passed[i] = True
    return passed


def shrink(mean: float, n: int, kappa: float = KAPPA) -> float:
    return mean * n / (n + kappa) if n > 0 else 0.0


# --- matching --------------------------------------------------------------------------------------------------


def block_of(t: datetime, tz: ZoneInfo) -> int:
    return t.astimezone(tz).hour // BLOCK_HOURS


def terciles(values: Sequence[float]) -> tuple[float, float]:
    v = sorted(values)
    if not v:
        return (0.0, 0.0)
    return v[int((len(v) - 1) / 3)], v[int(2 * (len(v) - 1) / 3)]


def tercile_of(x: float, cuts: tuple[float, float]) -> int:
    return 0 if x <= cuts[0] else (1 if x <= cuts[1] else 2)


def act_horizon(closes: Sequence[ActClose]) -> float:
    """The family's median stated act horizon, UNCLIPPED (what the act claims to take to show its effect)."""
    hs = sorted(c.horizon_sec for c in closes
                if c.horizon_sec is not None and math.isfinite(c.horizon_sec) and c.horizon_sec > 0)
    return hs[len(hs) // 2] if hs else DEFAULT_HORIZON_SEC


def family_horizon(closes: Sequence[ActClose]) -> float:
    hs = sorted(min(MAX_HORIZON_SEC, max(MIN_HORIZON_SEC, c.horizon_sec)) for c in closes
                if c.horizon_sec is not None and math.isfinite(c.horizon_sec) and c.horizon_sec > 0)
    return hs[len(hs) // 2] if hs else DEFAULT_HORIZON_SEC


def _grid(start: datetime, end: datetime, step_sec: float) -> list[datetime]:
    out, t = [], start
    while t <= end:
        out.append(t)
        t += timedelta(seconds=step_sec)
    return out


@dataclass
class _Paired:
    diffs: list[float] = field(default_factory=list)        # one per matched EPISODE: act change - control mean
    ctrl_var_terms: list[tuple[int, float]] = field(default_factory=list)  # per stratum: (episodes in it, var/n_eff)
    unmatched: int = 0
    n_controls: int = 0


def episodes(closes: Sequence[datetime], horizon_sec: float) -> list[datetime]:
    """Collapse bursts: the first close, then the next close at least one horizon later. Acts inside one window
    are one episode (their windows overlap, so their changes are near-copies, never independent samples)."""
    out: list[datetime] = []
    for t in sorted(closes):
        if not out or (t - out[-1]).total_seconds() >= horizon_sec:
            out.append(t)
    return out


def paired_differences(series: NeedSeries, closes: Sequence[datetime], horizon_sec: float, *,
                       bind_of: Callable[[datetime], str], tz: ZoneInfo, start: datetime, end: datetime,
                       all_closes: Optional[Sequence[datetime]] = None, grid_sec: float = GRID_SEC,
                       min_controls: int = MIN_CONTROLS) -> _Paired:
    """Per episode: act change minus its stratum's control-mean change (change = d(t+H) - d(t)). Also each
    stratum's control-mean variance, so the test does not treat the control mean as exact."""
    h = timedelta(seconds=horizon_sec)
    span = series.span()
    out = _Paired()
    eps = episodes(closes, horizon_sec)
    if span is None:
        out.unmatched = len(eps)
        return out
    lo, hi = max(start, span[0]), min(end, span[1]) - h
    if hi <= lo:
        out.unmatched = len(eps)
        return out
    cuts = terciles(series.values)
    marks = sorted(all_closes if all_closes is not None else closes)

    def acted_near(t: datetime) -> bool:
        i = bisect.bisect_left(marks, t - h)
        return i < len(marks) and marks[i] <= t + h

    def change(t: datetime) -> Optional[tuple[float, tuple]]:
        a, b = series.at(t), series.at(t + h)
        if a is None or b is None:
            return None
        return b - a, (bind_of(t), block_of(t, tz), tercile_of(a, cuts))

    ctrl: dict[tuple, list[float]] = {}
    for t in _grid(lo, hi, grid_sec):
        if acted_near(t):
            continue
        got = change(t)
        if got is not None:
            ctrl.setdefault(got[1], []).append(got[0])
    used: dict[tuple, int] = {}
    for t0 in eps:
        if not (lo <= t0 <= hi):
            out.unmatched += 1
            continue
        got = change(t0)
        if got is None:
            out.unmatched += 1
            continue
        cs = ctrl.get(got[1]) or []
        if len(cs) < min_controls:
            out.unmatched += 1
            continue
        out.diffs.append(got[0] - sum(cs) / len(cs))
        used[got[1]] = used.get(got[1], 0) + 1
    for key, k in used.items():
        cs = ctrl[key]
        out.n_controls += len(cs)
        m = sum(cs) / len(cs)
        var = sum((x - m) ** 2 for x in cs) / max(1, len(cs) - 1)
        # Control windows on a grid finer than H overlap: about len * grid / H of them are independent.
        n_eff = max(1.0, min(len(cs), len(cs) * grid_sec / horizon_sec))
        out.ctrl_var_terms.append((k, var / n_eff))
    return out


def estimate_relief(series: Mapping[str, NeedSeries], closes: Sequence[ActClose], *,
                    bind_of: Callable[[str, datetime], str], start: datetime, end: datetime,
                    tz: ZoneInfo = ZoneInfo("America/Denver"), families: Optional[Iterable[str]] = None,
                    kappa: float = KAPPA, q: float = FDR_Q, grid_sec: float = GRID_SEC,
                    min_controls: int = MIN_CONTROLS, min_pairs: int = MIN_PAIRS,
                    min_learned: int = MIN_LEARNED_EPISODES) -> list[ReliefEstimate]:
    """Every family x need test, BH across all of them. ``bind_of(family, t)``: the family's lane bind state.

    n counts EPISODES (bursts collapsed), not closes. se = sqrt(var(diffs)/n + sum_s (n_s/n)^2 var_ctrl_s/n_eff_s).
    Zero spread is no test (p = 1), never certainty."""
    by_fam: dict[str, list[ActClose]] = {}
    for c in closes:
        if start <= c.closed_at <= end:
            by_fam.setdefault(c.family, []).append(c)
    fams = sorted(set(families) if families is not None else by_fam)
    rows: list[dict] = []
    for f in fams:
        fc = by_fam.get(f, [])
        hz = family_horizon(fc)
        times = sorted(c.closed_at for c in fc)
        for need in sorted(series):
            pr = paired_differences(series[need], times, hz, bind_of=lambda t, f=f: bind_of(f, t), tz=tz,
                                    start=start, end=end, grid_sec=grid_sec, min_controls=min_controls)
            n = len(pr.diffs)
            mean = sum(pr.diffs) / n if n else None
            se = p = None
            if n >= max(2, min_pairs):
                var = sum((x - mean) ** 2 for x in pr.diffs) / (n - 1)
                ctrl = sum((k / n) ** 2 * v for k, v in pr.ctrl_var_terms)
                se = math.sqrt(var / n + ctrl)
                p = t_two_sided_p(mean / se, n - 1) if se > 0 else 1.0
            rows.append({"family": f, "need": need, "n": n, "mean": mean, "se": se,
                         "p": 1.0 if p is None else p, "h": hz, "unmatched": pr.unmatched,
                         "n_controls": pr.n_controls, "closes": len(times),
                         "act_h": act_horizon(fc),
                         # From the UNCLIPPED act horizon (round 2, question 4): a 7-day act measured over a 24 h
                         # window is not learnable here, however many closes it has.
                         "max_episodes": int((end - start).total_seconds() // max(hz, act_horizon(fc)))})
    # BH counts every family that ACTED (too-few-pairs at p = 1, so m cannot be shrunk by skipping them). A family
    # with no close in the window is no test at all (status no_closes), like a need with no series.
    idx = [i for i, r in enumerate(rows) if r["closes"] > 0]
    got = benjamini_hochberg([rows[i]["p"] for i in idx], q)
    passed = [False] * len(rows)
    for i, ok in zip(idx, got):
        passed[i] = ok
    out = []
    for r, ok in zip(rows, passed):
        ok = bool(ok and r["mean"] is not None and r["n"] >= max(2, min_pairs))
        drop = None if r["mean"] is None else -r["mean"]
        rr = round(shrink(drop, r["n"], kappa), 6) if ok else 0.0
        out.append(ReliefEstimate(
            family=r["family"], need=r["need"], r=rr,
            mean_drop=None if drop is None else round(drop, 6), n=r["n"],
            se=None if r["se"] is None else round(r["se"], 6), p_value=round(r["p"], 8), bh_pass=ok,
            # Patch 4's gate is relief only: a surviving r < 0 (the need ROSE after the act) is kept signed and
            # visible here, but it is never "learned" relief.
            learned=ok and rr > 0 and r["n"] >= min_learned and r["max_episodes"] >= min_learned, horizon_sec=r["h"], unmatched=r["unmatched"],
            n_controls=r["n_controls"], closes=r["closes"],
            status=("no_closes" if r["closes"] == 0 else "tested" if r["se"] is not None else "too_few_pairs"),
            max_episodes=r["max_episodes"], learnable=r["max_episodes"] >= min_learned,
            act_horizon_sec=round(r["act_h"], 3)))
    return out


def untested_rows(families: Iterable[str], needs: Iterable[str]) -> list[ReliefEstimate]:
    """One row per family x need that has NO series: status no_series, r 0, outside BH (never a test)."""
    out = []
    for f in sorted(set(families)):
        for need in sorted(set(needs)):
            out.append(ReliefEstimate(family=f, need=need, r=0.0, mean_drop=None, n=0, se=None, p_value=1.0,
                                      bh_pass=False, learned=False, horizon_sec=0.0, status="no_series",
                                      max_episodes=0, learnable=False))
    return out


# One definition, used by the replay eval and GET /physiology/relief (round 2, question 6):
#   in_bh    a family that ACTED in the window x a need with a series: status tested or too_few_pairs. This is m.
#   tested   a t-test ran (>= MIN_PAIRS matched episodes): status tested.
IN_BH_STATUSES = ("tested", "too_few_pairs")
STATUSES = ("tested", "too_few_pairs", "no_closes", "no_series")


def summarize(rows: Iterable[Any]) -> dict:
    """Counts for a batch of ReliefEstimate objects or stored row dicts (the same keys)."""
    def g(r, k):
        return r.get(k) if isinstance(r, Mapping) else getattr(r, k)

    rows = list(rows)
    in_bh = [r for r in rows if g(r, "status") in IN_BH_STATUSES]
    surv = [r for r in in_bh if g(r, "bh_pass")]
    return {
        "in_bh": len(in_bh),
        "tested": sum(1 for r in rows if g(r, "status") == "tested"),
        "by_status": {s: sum(1 for r in rows if g(r, "status") == s) for s in STATUSES},
        "bh_survivors": len(surv),
        "relief_survivors": sum(1 for r in surv if g(r, "r") > 0),
        "worsening_survivors": sum(1 for r in surv if g(r, "r") < 0),
        "learned": sum(1 for r in rows if g(r, "learned")),
        "unlearnable_in_window": sum(1 for r in in_bh if not g(r, "learnable")),
        # r = 0 for two different reasons (round 3, question 3): could not be learned in this window, vs could
        # have been and was not (a measured null).
        "measured_null": sum(1 for r in in_bh if g(r, "learnable") and not g(r, "bh_pass")),
        "unlearnable": sorted(f"{g(r, 'family')}:{g(r, 'need')}" for r in in_bh if not g(r, "learnable")),
        "rows": len(rows),
    }


__all__ = [
    "ActClose", "BLOCK_HOURS", "FDR_Q", "KAPPA", "MIN_CONTROLS", "NeedSeries", "ReliefEstimate",
    "IN_BH_STATUSES", "MIN_LEARNED_EPISODES", "STATUSES", "act_horizon", "benjamini_hochberg", "block_of",
    "episodes", "summarize", "untested_rows", "estimate_relief", "family_horizon", "paired_differences", "shrink",
    "t_two_sided_p", "terciles",
]
