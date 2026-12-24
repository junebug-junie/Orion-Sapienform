"""The weekly integration measure: the main version at the one-hour grain, controls first (issue #3296, patch 3).

``measure`` reads a window, runs every control, and scores the real data only when they all pass. It is the same code as
the offline run: orion/substrate/integration_rung_load.py reads, integration_rung_controls.py tests, integration_rung.py
scores and words the result. It takes about a CPU-hour, so it runs in its own low-priority process
(services/orion-durable-runs/app/integration_measure_child.py), never on an event loop.

Spec: docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md (rev 8).
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from orion.schemas.integration_measure import MIN_CONTROL_RUNS
from orion.substrate import demon
from orion.substrate import integration_rung as ir
from orion.substrate import integration_rung_controls as ic
from orion.substrate import integration_rung_load as load
from orion.substrate.integration_rung import prepare  # by name: the grant scan reads `x.prepare` as every class's prepare

SEED = 3296
BOOTSTRAP = 2000
BESIDE = ("The version with outreach was not run. This window shares about three quarters of its days with the one before it, so two "
          "weeks in a row are not two independent results.")
CODE_FILES = (ir.__file__, ic.__file__, load.__file__, demon.__file__, __file__)
Runner = Callable[[ic.World], Callable[[Sequence], list]]


def code_revision() -> str:
    """The measuring code itself, hashed. The image holds no git revision, and a version number would not change with it."""
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(Path(f).name.encode() + Path(f).read_bytes())
    return f"sha256:{h.hexdigest()[:16]}"


def could_not(why: str, **found) -> dict:
    """The part of a row that says a measurement was not possible. Never a size."""
    said = ir.sentence(None, refused=why)
    return {"outcome": said["verdict"], "sentence": said["sentence"], "why": said["why"], "spec_revision": ir.SPEC_REVISION,
            "parts_hash": ir.parts_hash(), "code_revision": code_revision(), **found}


def size_interval(prep: ir.Prepared, score: ir.Score, *, seed: int, n_boot: int = BOOTSTRAP) -> tuple[float, float]:
    """95% interval of the size: whole days of held-out cost, resampled, at the cut already chosen.

    It says how much the size depends on which days were in the window. It does not carry the choice of cut, and it is
    not read off the null, which answers another question (is there a link at all)."""
    cost = ir.step_costs(prep, score.partitions[score.cut])
    ok = np.isfinite(cost)
    day = np.arange(len(cost)) // prep.per_day
    days = np.unique(day[ok])
    total = np.array([cost[ok & (day == d)].sum() for d in days])
    steps = np.array([(ok & (day == d)).sum() for d in days])
    pick = np.random.default_rng(seed).integers(0, len(days), size=(n_boot, len(days)))
    low, high = np.quantile(total[pick].sum(axis=1) / steps[pick].sum(axis=1), (0.025, 0.975))
    return float(low), float(high)


def measure(read: load.Reader, window_end: date, *, runner: Runner, runs: int = ic.RUNS, seed: int = SEED,
            say: Callable[[str], None] = lambda _: None) -> dict:
    """Everything of the row but its id and its times. A window that cannot be measured is an answer, not an error; a read
    that fails or code that breaks raises."""
    window = load.window_ending(window_end)
    if window == load.FIXED:
        raise ValueError("the fixed window is scored once, offline, by scripts/integration_rung_replay.py")
    if runs < MIN_CONTROL_RUNS:
        raise ValueError(f"a real score needs at least {MIN_CONTROL_RUNS} runs of each control")
    try:
        census = load.census({k: int(n) for k, n in read(load.census_query(window))}, window)
    except ir.UnlistedKind as exc:
        return could_not(str(exc))
    found: dict = {"left_out_kinds": [{"kind": k, "rows": v["rows"], "reason": v["left_out"]}
                                      for k, v in census.items() if v["part"] is None]}
    try:
        down, missing_rec = load.missing_hours(read, window)
    except load.CannotMeasure as exc:
        return could_not(str(exc), **found)
    found |= {"missing_hours": missing_rec["missing_hours"], "hours_checked": missing_rec["hours_checked_for_health"],
              "hours_checked_in_part": missing_rec["hours_checked_in_part"], "hours_not_checkable": missing_rec["hours_that_cannot_be_checked"]}
    rows = load.load_rows(read, window)
    waits, ms, owner, _ = load.load_waits(read, window)
    turns, seen = load.her_times(rows)
    names = ir.part_names()
    mine, dropped = ir.assign([r for r in rows if r.at >= 0])
    _, copies = ir.drop_copies(mine)
    grid = window.grid(ir.GRAINS[0])
    checks = ir.check_parts(ir.count_rows(mine, names, grid), names, grid)
    by_part = Counter(r.part for r in mine)
    found |= {"rows_by_part": {n: by_part[n] for n in names}, "rows_dropped": dropped}
    if bad := {n: c.dropped for n, c in checks.items() if c.dropped}:
        # The controls and the null are built for these four parts. With one gone it is another test, that nobody has checked.
        return could_not("; ".join(f"{n} dropped: {why}" for n, why in bad.items()), **found,
                         parts_used=[n for n in names if n not in bad],
                         dropped_parts=[{"part": n, "rows": by_part[n], "reason": why} for n, why in bad.items()])
    found["parts_used"] = list(names)
    # Every read comes before the sums: a read that fails after them would cost the hour again.
    whole_routes = sum(int(n) for _, grain, n in read(load.count_queries(window)["noticing"]) if grain == "whole route")
    noticed = census.get("metacog_observation", {}).get("rows", 0)
    same_id = load.reach_table(read, window).get("metacog_observation", {}).get("same_id_rows", 0)
    causes = load.causes_on(grid, turns, seen, waits, ms, owner, names)
    world = load.make_world(grid, mine, names, checks, causes, turns, waits, ms, owner)
    say(f"controls start, {runs} runs each")
    controls = ic.run_controls(world, runner(world), runs=runs)
    blind = dict(controls["passes_not_measured"])
    strict_finds = controls["2_one_system"]["strict_pass_finds_it_when_own_jobs_fill_the_queue"]
    found |= {"controls_runs": runs, "controls_failures": list(controls["failures"]), "controls_not_tested": list(controls["not_tested"]),
              "passes_not_measured": blind,
              "strict_pass_finds_rate": strict_finds, "outage_reads_rate": ic.outage_reads(controls)}
    can_see = controls["2_one_system"]["one_system"]["what_this_test_can_see"].get(ir.HEADLINE)
    if can_see:
        found |= {"detectable": ic.detectable_text(controls), "detectable_multiplier": math.exp(can_see["strength"]),
                  "detectable_bits_per_step": can_see["bits_per_step"]}
    if not controls["passed"]:
        return could_not("controls failed: " + "; ".join(controls["failures"]), **found)
    if ir.HEADLINE in blind or not can_see:
        return could_not(f"the main pass is blind here: {blind.get(ir.HEADLINE, 'no planted link was found often enough')}", **found)
    say("controls passed, scoring")
    missing = np.repeat(load.to_grid(down, grid)[:, None], len(names), axis=1)
    scores = ir.run_passes(mine, names, grid, causes, missing=missing, seed=seed, n_null=ir.EVERY_SHIFT,
                           passes=tuple(p for p in ir.PASSES if p not in blind))
    said = ir.sentence(scores, copies=copies, detectable=found["detectable"], strict_finds=strict_finds, beside=BESIDE,
                       untested=len(found["controls_not_tested"]),
                       outage_reads=found["outage_reads_rate"], noticing=ir.noticing_text(noticed, whole_routes, same_id))
    main, strict = scores[ir.HEADLINE], scores.get(ir.STRICT)
    counts = np.where(missing, np.nan, ir.counts_for(ir.HEADLINE, mine, names, grid))
    low, high = size_interval(prepare(counts, grid, causes=ir.causes_for(ir.HEADLINE, causes)), main, seed=seed)
    return {"outcome": said["verdict"], "sentence": said["sentence"], "spec_revision": ir.SPEC_REVISION, "parts_hash": ir.parts_hash(),
            "code_revision": code_revision(), **found, "size_bits_per_step": main.size, "size_low": low, "size_high": high,
            "weakest_cut": main.label(), "p_real": main.p_real, "strict_size_bits_per_step": strict.size if strict else None,
            "strict_p_real": strict.p_real if strict else None, "passes": {k: s.to_dict() for k, s in scores.items()}}
