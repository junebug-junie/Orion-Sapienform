"""The controls for the integration test. They run before any real score, and one failure stops it.

Spec: docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md (rev 7), "Controls, run first".

Simulated parts keep each real part's own habits (time-of-day profile, how bursty its count is, how
long it stays busy) and nothing about how real parts line up with each other. Juniper's turn times and
the GPU queue are the real ones. So a control can be run without any real integration score existing.

A run is "above" by the same rule as the real data. A control is judged on the share of runs that are:

- must not see: at most MAX_FALSE of runs above. A perfect test sits near 2.5%.
- must see: at least MIN_SEEN of runs above.

A shared-cause control only counts where the cause was visible before it was taken out (MIN_TESTED). A
cause that never shows proves nothing, so a driver with no visible version fails as "not tested".
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import combinations, permutations
from typing import Callable, Mapping, Sequence

import numpy as np

from orion.substrate import integration_rung as ir

RUNS = 100
MAX_FALSE = 0.10
MIN_SEEN = 0.80
MIN_TESTED = 0.50
# A link of strength g: when the other parts are one standard deviation busier than usual, this part writes
# e^g times as many rows in the next step.
STRENGTHS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5)
DRIVES = (0.25, 0.5, 0.75, 1.0, 1.5)  # same scale, for a common driver
OUTAGE_SHARE = 0.10
# Taken from the bus record: 14 stretches of one or two whole clock hours, none longer, in which cortex-exec (8) or hub
# (6) had no job traffic (bus_traffic_rollup_5m, counted 2026-12-23). Some were only idle. A stop that began and ended
# inside hours with traffic is not in the count.
SHORT_OUTAGES = 14
CORE = ("1_raw", "2_copies", ir.HEADLINE, ir.STRICT)
SHARED = ("2_copies", ir.HEADLINE, ir.STRICT)
LINKED = CORE + ("juniper_only", "queue_only", ir.SLOW)
# Without these a grain has no result to give. The other passes can be "not measured" on their own.
MUST_SEE = ("1_raw", "2_copies", ir.HEADLINE)
# The parts whose writers (orion-mind, orion-thought) had no job traffic in the same hour, four times. Three of the
# four were idle hours, by their health messages. The fourth is from before the record can say.
SILENT_TOGETHER = ("prime", "imagining")
CHANGES = ("weekend", "level_change")
CHANGE_SIZES = (0.5, 0.8)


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
    slot = np.arange(grid.n) % grid.per_day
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
    can_fall_silent: tuple[bool, ...] | None = None  # a part that wrote in every hour had no outage; None: any can

    def queue(self, mine: bool) -> tuple[np.ndarray, np.ndarray]:
        use = np.ones(len(self.waits), dtype=bool) if mine else ~np.isin(self.wait_owner, self.names)
        return self.waits[use], self.waited_ms[use]


HOWS = ("same_hour", "two_hours_later", "over_twelve_hours", "one_after_another", "hours_apart")


def response(times: np.ndarray, grid: ir.Grid, how: str, n: int, weights: np.ndarray | None = None) -> np.ndarray:
    """(steps, parts): how a common driver reaches each part, scaled to mean 0 and spread 1.

    The first three are the spec's. In the fourth the parts answer 0, 1, 2 and 3 hours later, in turn: the
    case that looks most like one part driving the next. In the fifth they answer 0, 3, 7 and 11 hours later. None has the exact shape pass 3 takes out (it
    uses log(1 + x)), so the control also tests the misfit.
    """
    s = grid.starts

    def at(delay: float) -> np.ndarray:
        return np.sqrt(ir.between(times, s - delay, s - delay + max(grid.hours, 1.0) if delay else s + grid.hours, weights))

    if how == "over_twelve_hours":
        cols = [np.sqrt(ir.between(times, s - 12, s, weights))] * n
    elif how == "one_after_another":
        cols = [at(i % 4) for i in range(n)]
    elif how == "hours_apart":
        cols = [at((0, 3, 7, 11)[i % 4]) for i in range(n)]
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
    elif kind in CHANGES:
        shape = ir.slow_causes(g)[:, 0] if kind == "weekend" else (np.arange(g.n) >= rng.integers(g.n // 4, 3 * g.n // 4)) * 1.0
        counts = simulate(world.models, g, rng, drive=-arg * np.repeat(shape[:, None], len(names), axis=1))
    elif kind in ("outage", "outage_unmarked"):
        counts = simulate(world.models, g, rng)
        down = _outages(g, rng)
        counts[down] = 0
        missing = np.repeat(down[:, None], len(names), axis=1) if kind == "outage" else None
    elif kind == "pair":
        a, b, cause, how, size = arg
        at, ms = (world.turns, None) if cause == "juniper" else world.queue(mine=False)
        two = response(at, g, how, 2) if ms is None else (response(at, g, how, 2) + response(at, g, how, 2, ms)) / 2
        drive = np.zeros((g.n, len(names)))
        drive[:, [names.index(a), names.index(b)]] = size * two
        counts = simulate(world.models, g, rng, drive=drive)
        # The same two parts scored as if they were all there is: shows the cause is really there to be seen.
        idx = [names.index(a), names.index(b)]
        alone = ir.run_passes(counts[:, idx], (a, b), g, causes, n_null=n_null, seed=seed, passes=("1_raw",))["1_raw"]
    elif kind in ("outage_short", "outage_some"):
        counts = simulate(world.models, g, rng)
        down = np.zeros(g.n, dtype=bool)
        for a in rng.integers(0, g.n, SHORT_OUTAGES):
            down[a:a + int(rng.integers(1, 3) / min(g.hours, 1.0))] = True
        quiet = _silenceable(world) if kind == "outage_short" else arg
        counts[np.ix_(down, np.isin(names, quiet))] = 0
    else:
        raise ValueError(kind)
    if kind == "one_system_own_queue":
        causes = replace(causes, queue_all=_own_queue(world, counts, rng))
    rows = counts
    if kind in ("copies", "copies_no_ids"):
        rows = with_copies(to_rows(counts, names, g, rng), names, g, rng, keep_ids=kind == "copies")
    scores = ir.run_passes(rows, names, g, causes, missing=missing, n_null=n_null, seed=seed, passes=passes)
    out = {k: (s.above, s.size) for k, s in scores.items()}
    return out | {"the_two_alone": (alone.above, alone.size)} if kind == "pair" else out


def _silenceable(world: World) -> tuple[str, ...]:
    can = world.can_fall_silent or (True,) * len(world.names)
    return tuple(n for n, c in zip(world.names, can) if c)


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


def _put_down_to_a_cause(results: Sequence[dict]) -> float:
    """Share of runs where a planted link, with no shared cause at all, would be worded as explained by one."""
    return round(float(np.mean([r["1_raw"][0] and not r[ir.HEADLINE][0] for r in results])), 3)


def run_controls(world: World, run: Runner, *, runs: int = RUNS) -> dict:
    """All of them. ``passed`` is False if any one fails; ``failures`` says which and why."""
    specs: list[tuple] = [("independent", None, LINKED)]
    specs += [(k, s, LINKED) for k in ("one_system", "one_system_own_queue") for s in STRENGTHS]
    specs += [("copies", None, ("1_raw", "2_copies")), ("copies_no_ids", None, ("1_raw", "2_copies"))]
    specs += [(k, (h, d), SHARED) for k in ("juniper", "queue_others", "queue_all") for h in HOWS for d in DRIVES]
    specs += [("outage", None, CORE), ("outage_unmarked", None, CORE), ("outage_short", None, CORE)]
    quiet = [(n,) for n in _silenceable(world)] + ([SILENT_TOGETHER] if set(SILENT_TOGETHER) <= set(_silenceable(world)) else [])
    specs += [("outage_some", q, CORE) for q in quiet]
    limit = drive_limit(world.models)
    pairs = [(*p, "same_hour") for p in combinations(world.names, 2)] + [(*p, "one_after_another") for p in permutations(world.names, 2)]
    specs += [("pair", (a, b, cause, how, limit), SHARED) for a, b, how in pairs for cause in ("juniper", "queue_others")]
    specs += [(k, s, CORE + (ir.SLOW,)) for k in CHANGES for s in CHANGE_SIZES]
    flat = run([(spec, seed) for spec in specs for seed in range(runs)])
    chunks = {(spec[0], spec[1]): flat[i * runs:(i + 1) * runs] for i, spec in enumerate(specs)}
    # Outreach is below the line a part needs, so it may not loosen what a pass has to be able to see.
    out = judge({k: _rates(v) for k, v in chunks.items()}, runs, limit,
                second_spread([m for n, m in zip(world.names, world.models) if n != ir.OUTREACH]))
    out["2_one_system"]["link_worded_as_a_shared_cause"] = {str(s): _put_down_to_a_cause(chunks["one_system", s]) for s in STRENGTHS}
    return out


def drive_limit(models: Sequence[PartModel]) -> float:
    """The strongest common driver the real parts leave room for, on the DRIVES ladder.

    A driver that links parts must show in at least two of them, and it cannot move a part more than that
    part's own unexplained spread, which already contains every real driver. So: the second largest spread,
    rounded up to the next step of the ladder.
    """
    return next((d for d in DRIVES if d >= second_spread(models)), DRIVES[-1])


def second_spread(models: Sequence[PartModel]) -> float:
    """Not rounded: rounding up is strict for a leak, and would be loose for what a pass has to be able to see."""
    return round(sorted((m.spread for m in models), reverse=True)[1], 3)


def judge(res: Mapping[tuple, dict], runs: int, limit: float, sight: float | None = None) -> dict:
    """``limit``: leaks count up to this driver, so a higher one is stricter. ``sight``: a pass that needs a stronger
    link than this to see anything is not measured, so a higher one is looser."""
    sight = limit if sight is None else sight
    fails: list[str] = []

    def loud(rates: Mapping[str, dict], which: Sequence[str]) -> list[str]:
        return [f"{p} is above in {rates[p]['above']:.0%} of runs, at most {MAX_FALSE:.0%} allowed"
                for p in which if rates[p]["above"] > MAX_FALSE]

    def quiet(name: str, rates: Mapping[str, dict], which: Sequence[str]) -> None:
        fails.extend(f"{name}: {w}" for w in loud(rates, which))

    out: dict = {"runs_each": runs, "max_false": MAX_FALSE, "min_seen": MIN_SEEN, "min_tested": MIN_TESTED,
                 "strongest_driver_the_parts_leave_room_for": limit, "a_pass_must_see_a_link_of": sight}
    out["1_independent"] = res["independent", None]
    quiet("1 independent", res["independent", None], LINKED)

    one: dict = {}
    for kind in ("one_system", "one_system_own_queue"):
        ladder = {s: res[kind, s] for (k, s) in res if k == kind}
        seen = {}
        for p in LINKED:
            hit = [s for s in sorted(ladder) if ladder[s][p]["above"] >= MIN_SEEN]
            seen[p] = {"strength": hit[0], "bits_per_step": ladder[hit[0]][p]["median_bits"]} if hit else None
            if not hit and kind == "one_system" and p in MUST_SEE:
                fails.append(f"2 one system: {p} never reaches {MIN_SEEN:.0%} of runs, up to strength {max(ladder)}")
        one[kind] = {"what_this_test_can_see": seen, "by_strength": {str(s): v for s, v in ladder.items()}}
    at = one["one_system"]["what_this_test_can_see"][ir.HEADLINE]
    one["strict_pass_finds_it_when_own_jobs_fill_the_queue"] = (
        res["one_system_own_queue", at["strength"]][ir.STRICT]["above"] if at else None)
    out["2_one_system"] = one
    seen = one["one_system"]["what_this_test_can_see"]
    out["passes_not_measured"] = {
        p: "sees no link at any strength tried" if v is None else
        f"needs a link of strength {v['strength']}, and the parts leave room for {sight}"
        for p, v in seen.items() if v is None or v["strength"] > sight}
    fails += [f"2 one system: {p} {out['passes_not_measured'][p]}" for p in MUST_SEE
              if p in out["passes_not_measured"] and seen[p] is not None]

    c = res["copies", None]
    out["3_copies"] = {"with_ids": c, "ids_missing": res["copies_no_ids", None]}
    if c["1_raw"]["above"] < MIN_SEEN:
        fails.append(f"3 copies: pass 1 sees them in only {c['1_raw']['above']:.0%} of runs, so pass 2 is not tested")
    quiet("3 copies", c, ("2_copies",))

    out["4_juniper"], out["6_queue"], out["not_tested"], out["leaks_beyond_the_limit"] = {}, {}, [], []
    for label, kind in (("4_juniper", "juniper"), ("6_queue", "queue_others"), ("6_queue", "queue_all")):
        must = (ir.STRICT,) if kind == "queue_all" else (ir.HEADLINE, ir.STRICT)
        tested = False
        for how in HOWS:
            ladder = {a[1]: v for (k, a), v in res.items() if k == kind and a[0] == how}
            shown = [d for d in sorted(ladder) if ladder[d]["2_copies"]["above"] >= MIN_TESTED]
            # Every strength the parts leave room for, and at least up to the first where the cause shows.
            top = max(limit, shown[0]) if shown else limit
            for d, rates in sorted(ladder.items()):
                if d <= top:
                    quiet(f"{label[0]} {kind} {how} at {d}", rates, must)
                else:
                    out["leaks_beyond_the_limit"] += [f"{label[0]} {kind} {how} at {d}: {w}" for w in loud(rates, must)]
            tested = tested or bool(shown)
            if not shown:
                out["not_tested"].append(f"{label[0]} {kind} {how}: the cause never shows, so taking it out proves nothing here")
            out[label][f"{kind}:{how}"] = {"shows_from": shown[0] if shown else None, "judged_up_to": top,
                                           "by_drive": {str(d): v for d, v in ladder.items()}}
        if not tested:
            fails.append(f"{label[0]} {kind}: not tested, the cause never shows in any version")
    out["5_outage"] = {"marked": res["outage", None], "unmarked": res["outage_unmarked", None],
                       "short_unmarked": res["outage_short", None],
                       "short_unmarked_some_parts": {"+".join(a): v for (k, a), v in res.items() if k == "outage_some"}}
    out["8_pairs"] = {f"{a[0]}+{a[1]}:{a[2]}:{a[3]}": v for (k, a), v in res.items() if k == "pair"}
    for k, v in out["8_pairs"].items():
        quiet(f"8 pair {k}", v, (ir.HEADLINE, ir.STRICT))
    out["pairs_whose_cause_never_shows"] = [k for k, v in out["8_pairs"].items() if v["the_two_alone"]["above"] < MIN_TESTED]
    for cause in ("juniper", "queue_others"):
        mine = [k for k in out["8_pairs"] if k.split(":")[1] == cause]
        hidden = [k for k in mine if k in out["pairs_whose_cause_never_shows"]]
        out["not_tested"] += [f"8 pair {k}: the cause never shows, so taking it out proves nothing here" for k in hidden]
        if len(hidden) == len(mine):
            fails.append(f"8 pair {cause}: not tested, the cause never shows in any pair")
    quiet("5 outage", res["outage", None], CORE)
    # Not a gate: pass 3 does not claim to stop these. The rates travel with the result.
    out["7_slow_changes"] = {f"{k}:{s}": res[k, s] for k in CHANGES for s in CHANGE_SIZES if (k, s) in res}
    def worst(top: float | None) -> dict:
        got = [(rates[p]["above"], f"{k} at {d}, {p}") for label in ("4_juniper", "6_queue") for k, v in out[label].items()
               for d, rates in v["by_drive"].items() if float(d) <= (v["judged_up_to"] if top is None else top)
               for p in ((ir.STRICT,) if k.startswith("queue_all") else (ir.HEADLINE, ir.STRICT))]
        return dict(zip(("above", "where"), max(got)))

    out["worst_judged_leak"] = worst(None)
    # The same drivers in both versions, to read side by side: the main parts' own limit, rounded up as drive_limit does.
    out["worst_leak_up_to_the_main_limit"] = worst(next((d for d in DRIVES if d >= sight), DRIVES[-1]))
    out["failures"], out["passed"] = fails, not fails
    return out


def outage_reads(controls: Mapping) -> float:
    """The worst rate at which short unmarked outages read as a link: all parts at once, one part, or two."""
    o = controls["5_outage"]
    return max(v[ir.HEADLINE]["above"] for v in (o["short_unmarked"], *o.get("short_unmarked_some_parts", {}).values()))


def detectable_text(controls: Mapping) -> str:
    seen = controls["2_one_system"]["one_system"]["what_this_test_can_see"].get(ir.HEADLINE)
    if not seen:
        return "not known"
    return (f"a link where a busy spell in the other parts multiplies a part's next step by {math.exp(seen['strength']):.1f}, "
            f"about {seen['bits_per_step']:.4f} bits per step, found in {MIN_SEEN:.0%} of simulated runs")
