"""The six controls for the integration test. They run before any real score, and one failure stops it.

Spec: docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md (rev 6), "Controls, run first".

Simulated parts keep each real part's own habits (time-of-day profile, how bursty its count is, how
long it stays busy) and nothing about how real parts line up with each other. Juniper's turn times and
the GPU queue are the real ones. So a control can be run without any real integration score existing.

A run is "above" by the same rule as the real data. A control is judged on the share of runs that are:

- must not see: at most MAX_FALSE of runs above. A perfect test sits near 2.5%.
- must see: at least MIN_SEEN of runs above.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Mapping, Sequence

import numpy as np

from orion.substrate import integration_rung as ir

RUNS = 100
MAX_FALSE = 0.10
MIN_SEEN = 0.80
# A link of strength g: when the other parts are one standard deviation busier than usual, this part writes
# e^g times as many rows in the next step.
STRENGTHS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5)
DRIVES = (0.25, 0.5, 0.75, 1.0, 1.5)  # same scale, for a common driver
OUTAGE_SHARE = 0.10
CORE = ("1_raw", "2_copies", ir.HEADLINE, ir.STRICT)


@dataclass(frozen=True)
class PartModel:
    """One part's own habits: rate = profile * exp(spread * u - spread^2 / 2), u an AR(1) with memory ``stay``."""

    profile: np.ndarray
    spread: float
    stay: float


def fit_part(counts: np.ndarray, per_day: int) -> PartModel:
    """Matched to the count's mean by time of day, its extra variance, and its step-to-step covariance."""
    c = np.where(np.isfinite(counts), counts, 0.0)
    slot = np.arange(len(c)) % per_day
    # A little of the overall mean, so an hour with no row in 27 days is rare in the simulation, not impossible.
    m = np.array([(c[slot == s].sum() + c.mean()) / ((slot == s).sum() + 1) for s in range(per_day)])
    m = np.maximum(m, 1e-3)
    e = c - m[slot]
    extra = max((e ** 2).mean() - c.mean(), 0.0) / (m[slot] ** 2).mean()
    s2 = float(np.log1p(extra))
    cov = float((e[1:] * e[:-1]).mean() / (m[slot][1:] * m[slot][:-1]).mean())
    stay = float(np.clip(np.log1p(max(cov, 0.0)) / s2, 0.0, 0.95)) if s2 > 1e-6 else 0.0
    return PartModel(profile=m, spread=float(np.sqrt(s2)), stay=stay)


def latents(models: Sequence[PartModel], T: int, rng: np.random.Generator, burn: int = 100) -> np.ndarray:
    """(T, n) independent AR(1)s with mean 0 and spread 1: how busy each part is of its own accord."""
    stay = np.array([m.stay for m in models])
    u = np.zeros((T + burn, len(models)))
    noise = rng.normal(size=u.shape) * np.sqrt(1 - stay ** 2)
    for t in range(1, T + burn):
        u[t] = stay * u[t - 1] + noise[t]
    u = u[burn:]
    return (u - u.mean(0)) / u.std(0)


def simulate(models: Sequence[PartModel], grid: ir.Grid, rng: np.random.Generator, *, link: float = 0.0,
             drive: np.ndarray | None = None) -> np.ndarray:
    """(steps, parts) counts. ``link``: each part's log rate follows how busy all the others were, of their own
    accord, one step before. So every possible cut crosses a planted link. One hop only: letting a pushed
    part push back runs away above a link of about 0.5. ``drive`` (steps, parts) is added to the log rates.

    A part's own spread is the real one, even when it is 0 (its real count is no burstier than chance).
    """
    n, slot = len(models), np.arange(grid.n) % grid.per_day
    log_rate = np.stack([np.log(m.profile[slot]) for m in models], axis=1)
    spread = np.array([m.spread for m in models])
    z = latents(models, grid.n, rng)
    busy = z * spread
    if link:
        # Only parts whose own busyness shows in their count can be seen to push another.
        shows = z * (spread > 0)
        others = (shows.sum(1, keepdims=True) - shows) / np.sqrt(np.maximum((spread > 0).sum() - (spread > 0), 1))
        busy[1:] += link * others[:-1]
    if drive is not None:
        busy = busy + drive
    busy = busy - np.log(np.mean(np.exp(np.minimum(busy, 5.0)), axis=0))  # same mean count as the real part
    return rng.poisson(np.exp(np.minimum(log_rate + busy, 6.0))).astype(float)


def to_rows(counts: np.ndarray, names: Sequence[str], grid: ir.Grid, rng: np.random.Generator) -> list[ir.Row]:
    rows = []
    for i, name in enumerate(names):
        kind = "chat_turn" if name == ir.OUTREACH else next(k for k in ir.PARTS[name] if k not in ir.PRESENCE_KINDS)
        for t in np.repeat(np.arange(grid.n), counts[:, i].astype(int)):
            rows.append(ir.Row(kind=kind, at=(t + rng.random()) * grid.hours, cid=f"{name}-{len(rows)}", part=name))
    return rows


def with_copies(rows: list[ir.Row], names: Sequence[str], grid: ir.Grid, rng: np.random.Generator, *,
                keep_ids: bool = True) -> list[ir.Row]:
    """Each part's jobs are written down again by every other part one step later, at most about as often as that
    part writes rows of its own."""
    n_rows = {p: max(sum(r.part == p for r in rows), 1) for p in names}
    kind = {p: next(r.kind for r in rows if r.part == p) for p in names}
    out = list(rows)
    for r in rows:
        for p in names:
            if p != r.part and rng.random() < min(1.0, n_rows[p] / n_rows[r.part]):
                at = r.at + grid.hours
                if at < grid.n * grid.hours:
                    out.append(replace(r, part=p, kind=kind[p], at=at, cid=r.cid if keep_ids else f"copy-{len(out)}"))
    return out


@dataclass(frozen=True)
class World:
    """What the controls take from the real window: each part's own habits, her turns, and the queue."""

    names: tuple[str, ...]
    grid: ir.Grid
    models: tuple[PartModel, ...]
    causes: ir.Causes
    turns: np.ndarray  # hours, Juniper's turns, lead-in included
    waits: np.ndarray  # hours, every GPU wait
    waited_ms: np.ndarray
    wait_owner: np.ndarray  # part name, or "everything else"

    def queue(self, mine: bool) -> tuple[np.ndarray, np.ndarray]:
        use = np.ones(len(self.waits), dtype=bool) if mine else ~np.isin(self.wait_owner, self.names)
        return self.waits[use], self.waited_ms[use]


HOWS = ("same_hour", "two_hours_later", "over_twelve_hours", "one_after_another")


def response(times: np.ndarray, grid: ir.Grid, how: str, n: int, weights: np.ndarray | None = None) -> np.ndarray:
    """(steps, parts): how a common driver reaches each part, scaled to mean 0 and spread 1.

    The first three are the spec's. In the fourth the parts answer 0, 1, 2 and 3 hours later, in turn: the
    case that looks most like one part driving the next. None has the exact shape pass 3 takes out (it
    uses log(1 + x)), so the control also tests the misfit.
    """
    s = grid.starts

    def at(delay: float) -> np.ndarray:
        return np.sqrt(ir.between(times, s - delay, s - delay + max(grid.hours, 1.0) if delay else s + grid.hours, weights))

    if how == "over_twelve_hours":
        cols = [np.sqrt(ir.between(times, s - 12, s, weights))] * n
    elif how == "one_after_another":
        cols = [at(i % 4) for i in range(n)]
    else:
        cols = [at({"same_hour": 0, "two_hours_later": 2}[how])] * n
    d = np.stack(cols, axis=1)
    sd = d.std(0)
    return (d - d.mean(0)) / np.where(sd > 0, sd, 1.0)


def _outages(grid: ir.Grid, rng: np.random.Generator) -> np.ndarray:
    down = np.zeros(grid.n, dtype=bool)
    while down.mean() < OUTAGE_SHARE:
        a = rng.integers(0, grid.n)
        down[a:a + max(1, int(rng.integers(3, 13) / grid.hours))] = True
    return down


def one_run(world: World, spec: tuple, seed: int, n_null: int = ir.N_NULL) -> dict[str, tuple[bool, float]]:
    """One simulated window through the passes a control needs: pass -> (above, bits per step)."""
    kind, arg, passes = spec
    rng = np.random.default_rng([seed, abs(hash_text(f"{kind}:{arg}")) % 2 ** 31])
    g, names, causes, missing = world.grid, world.names, world.causes, None
    if kind == "independent":
        counts = simulate(world.models, g, rng)
    elif kind in ("one_system", "one_system_own_queue"):
        counts = simulate(world.models, g, rng, link=arg)
    elif kind in ("copies", "copies_no_ids"):
        counts = simulate(world.models, g, rng)
    elif kind == "juniper":
        how, size = arg
        counts = simulate(world.models, g, rng, drive=size * response(world.turns, g, how, len(names)))
    elif kind in ("queue_others", "queue_all"):
        how, size = arg
        at, ms = world.queue(mine=kind == "queue_all")
        drive = (response(at, g, how, len(names)) + response(at, g, how, len(names), ms)) / 2
        counts = simulate(world.models, g, rng, drive=size * drive)
    elif kind in ("outage", "outage_unmarked"):
        counts = simulate(world.models, g, rng)
        down = _outages(g, rng)
        counts[down] = 0
        missing = np.repeat(down[:, None], len(names), axis=1) if kind == "outage" else None
    else:
        raise ValueError(kind)
    if kind == "one_system_own_queue":
        causes = replace(causes, queue_all=_own_queue(world, counts, rng))
    rows = counts
    if kind in ("copies", "copies_no_ids"):
        rows = with_copies(to_rows(counts, names, g, rng), names, g, rng, keep_ids=kind == "copies")
    scores = ir.run_passes(rows, names, g, causes, missing=missing, n_null=n_null, seed=seed, passes=passes)
    return {k: (s.above, s.size) for k, s in scores.items()}


def hash_text(s: str) -> int:
    h = 0
    for ch in s:
        h = (h * 131 + ord(ch)) % (2 ** 61 - 1)
    return h


def _own_queue(world: World, counts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """All waits, when the parts' own simulated jobs also fill the queue at the real rate per row."""
    at, ms = world.queue(mine=False)
    all_at, all_ms = [at], [ms]
    for i, name in enumerate(world.names):
        own = world.wait_owner == name
        if not own.any():
            continue
        per_row = own.sum() / max(sum(world.models[i].profile) * world.grid.n / world.grid.per_day, 1.0)
        k = rng.poisson(per_row * counts[:, i])
        all_at.append((np.repeat(np.arange(world.grid.n), k) + rng.random(k.sum())) * world.grid.hours)
        all_ms.append(rng.choice(world.waited_ms[own], size=k.sum()))
    return ir.queue_causes(np.concatenate(all_at), np.concatenate(all_ms), world.grid)


Runner = Callable[[Sequence[tuple[tuple, int]]], list[dict]]


def serial(world: World, n_null: int = ir.N_NULL) -> Runner:
    return lambda jobs: [one_run(world, spec, seed, n_null) for spec, seed in jobs]


def _rates(results: Sequence[dict]) -> dict[str, dict]:
    return {p: {"above": round(float(np.mean([r[p][0] for r in results])), 3),
                "median_bits": round(float(np.median([r[p][1] for r in results])), 5)} for p in results[0]}


def run_controls(world: World, run: Runner, *, runs: int = RUNS, passes: Sequence[str] = CORE) -> dict:
    """All six. ``passed`` is False if any one fails; ``failures`` says which and why."""
    passes = tuple(passes)
    specs: list[tuple] = [("independent", None, passes)]
    specs += [(k, s, passes) for k in ("one_system", "one_system_own_queue") for s in STRENGTHS]
    specs += [("copies", None, ("1_raw", "2_copies")), ("copies_no_ids", None, ("1_raw", "2_copies"))]
    has_queue = len(world.waits) > 0
    specs += [("juniper", (h, d), ("2_copies", ir.HEADLINE, ir.STRICT)) for h in HOWS for d in DRIVES]
    if has_queue:
        specs += [(k, (h, d), ("2_copies", ir.HEADLINE, ir.STRICT)) for k in ("queue_others", "queue_all") for h in HOWS for d in DRIVES]
    specs += [("outage", None, passes), ("outage_unmarked", None, passes)]
    jobs = [(spec, seed) for spec in specs for seed in range(runs)]
    flat = run(jobs)
    res = {(spec[0], spec[1]): _rates(flat[i * runs:(i + 1) * runs]) for i, spec in enumerate(specs)}
    return judge(res, passes, runs)


def judge(res: Mapping[tuple, dict], passes: Sequence[str], runs: int) -> dict:
    fails: list[str] = []

    def quiet(name: str, rates: Mapping[str, dict], which: Sequence[str]) -> None:
        fails.extend(f"{name}: {p} is above in {rates[p]['above']:.0%} of runs, at most {MAX_FALSE:.0%} allowed"
                     for p in which if rates[p]["above"] > MAX_FALSE)

    out: dict = {"runs_each": runs, "max_false": MAX_FALSE, "min_seen": MIN_SEEN}
    out["1_independent"] = res["independent", None]
    quiet("1 independent", res["independent", None], passes)

    one = {}
    for kind in ("one_system", "one_system_own_queue"):
        ladder = {s: res[kind, s] for (k, s) in res if k == kind}
        seen = {}
        for p in passes:
            hit = [s for s in sorted(ladder) if ladder[s][p]["above"] >= MIN_SEEN]
            seen[p] = {"strength": hit[0], "bits_per_step": ladder[hit[0]][p]["median_bits"]} if hit else None
            if not hit and kind == "one_system":
                fails.append(f"2 one system: {p} never reaches {MIN_SEEN:.0%} of runs, up to strength {max(ladder)}")
        one[kind] = {"what_this_test_can_see": seen, "by_strength": {str(s): v for s, v in ladder.items()}}
    out["2_one_system"] = one

    c = res["copies", None]
    out["3_copies"] = {"with_ids": c, "ids_missing": res["copies_no_ids", None]}
    if c["1_raw"]["above"] < MIN_SEEN:
        fails.append(f"3 copies: pass 1 sees them in only {c['1_raw']['above']:.0%} of runs, so pass 2 is not tested")
    quiet("3 copies", c, ("2_copies",))

    for label, kinds in (("4_juniper", ("juniper",)), ("6_queue", ("queue_others", "queue_all"))):
        out[label] = {}
        for kind in kinds:
            if not any(k == kind for k, _ in res):
                continue
            must = (ir.STRICT,) if kind == "queue_all" else (ir.HEADLINE, ir.STRICT)
            for how in HOWS:
                ladder = {d: res[kind, (how, d)] for (k, a) in res if k == kind for h, d in [a] if h == how}
                hit = [d for d in sorted(ladder) if ladder[d]["2_copies"]["above"] >= MIN_SEEN]
                name = f"{label[0]} {kind} {how}"
                out[label][f"{kind}:{how}"] = {"seen_before_it_is_taken_out_at": hit[0] if hit else None,
                                               "by_drive": {str(d): v for d, v in ladder.items()}}
                if not hit:
                    out[label][f"{kind}:{how}"]["note"] = "never strong enough to be seen, so taking it out proves little here"
                # Judged at every strength up to the first one the test plainly sees.
                for d in sorted(ladder):
                    if not hit or d <= hit[0]:
                        quiet(f"{name} at {d}", ladder[d], must)
    out["5_outage"] = {"marked": res["outage", None], "unmarked": res["outage_unmarked", None]}
    quiet("5 outage", res["outage", None], passes)
    out["failures"], out["passed"] = fails, not fails
    return out


def detectable_text(controls: Mapping) -> str:
    seen = controls["2_one_system"]["one_system"]["what_this_test_can_see"].get(ir.HEADLINE)
    if not seen:
        return "not known"
    return (f"a link where a busy spell in the other parts multiplies a part's next step by {math.exp(seen['strength']):.1f}, "
            f"about {seen['bits_per_step']:.4f} bits per step, found in {MIN_SEEN:.0%} of simulated runs")
