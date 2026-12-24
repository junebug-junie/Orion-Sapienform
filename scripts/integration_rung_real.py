"""The one real run of the integration test (patch 2). Kept apart from the controls on purpose.

Nothing here runs unless scripts/integration_rung_replay.py is given --score-real, and then only for a
version and grain whose controls passed in that same process. Written and tested before any real score
exists, so nothing below was chosen after seeing one.

Spec: docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md (rev 7).
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from typing import Callable, Mapping, Sequence

import numpy as np

from orion.substrate import demon
from orion.substrate import integration_rung as ir
from orion.substrate import integration_rung_controls as ic

NETWORK_NULLS = 40
# Which part an organ in experience_shown / experience_use belongs to.
ORGAN_PART = {"prime": "prime", "prime_catchup": "prime", "curiosity": "inquiry", "reading": "inquiry",
              "reverie": "imagining", "painting": "imagining", "dream": "imagining", "camera": "seeing"}
ARC_KINDS = ("conversation", "strain")
NIGHT_UTC = (6, 14)  # 23:00 to 07:00 in Denver in winter
Reader = Callable[[str], list[list[str]]]


def network_arm(prep: ir.Prepared, counts: np.ndarray, causes: np.ndarray | None, grid: ir.Grid, *, n_null: int,
                rng: np.random.Generator) -> dict:
    """The trained network beside the linear score. One split, last third held out. It never decides."""
    y = np.log1p(counts)
    L = prep.resid.shape[3]
    train = np.arange(L) < int(2 / 3 * L)
    X = np.eye(grid.per_day)[np.arange(grid.n) % grid.per_day]
    if causes is not None:
        X = np.concatenate([X, causes], axis=1)
    offs = [np.stack([ir.take_out(y[a:a + L, i], X[a:a + L], train) for i in range(prep.n)], axis=1)
            for a in (o * grid.per_day for o in range(ir.SPAN_DAYS + 1))]

    def weakest(shift: Sequence[int]) -> tuple[float, demon.LatticeCosts, int]:
        x = np.stack([offs[o][:, i] for i, o in enumerate(shift)], axis=1)
        lat, _ = demon.held_out_lattice(x, lags=(1,), train_rows=int(train.sum()), allow_gaps=True)
        i, s = demon.mip_index(lat.network_bits, lat.normalization, 0)
        return s, lat, i

    real, lat, i = weakest([0] * prep.n)
    null = np.array([weakest(s)[0] for s in ir.draw_shifts(prep.n, n_null, rng)])
    return {"weakest_cut": lat.partitions[i], "bits_per_step": round(float(lat.network_bits[i, 0]), 5),
            "p_real": round(float((null < real).mean()), 4), "null_draws": n_null, "decides": False}


def arc_mask(arcs: Sequence[tuple[float, float]], grid: ir.Grid, frame: int) -> np.ndarray:
    s = grid.starts[:frame]
    m = np.zeros(frame, dtype=bool)
    for a, b in arcs:
        m |= (s < b) & (s + grid.hours > a)
    return m


def quiet_nights(turns: np.ndarray, grid: ir.Grid, frame: int) -> np.ndarray:
    """Steps of nights in which Juniper wrote nothing."""
    s = grid.starts[:frame]
    lo, hi = NIGHT_UTC
    out = np.zeros(frame, dtype=bool)
    for d in range(int(np.ceil(frame * grid.hours / 24))):
        a, b = d * 24 + lo, d * 24 + hi
        if not ((turns >= a) & (turns < b)).any():
            out |= (s >= a) & (s + grid.hours <= b)
    return out


def stability(counts: np.ndarray, causes: np.ndarray, grid: ir.Grid, names: Sequence[str]) -> dict:
    """The weakest cut in the first and the last thirteen days, each fitted on its own days only."""
    size = 13 * grid.per_day
    half = ir.Grid(grid.hours, size)
    parts = demon.set_partitions(len(names))
    norm = np.array([demon.partition_normalization(p) for p in parts])
    cuts = []
    for a in (0, grid.n - size):
        prep = ir.prepare(counts[a:a + size], half, causes=causes[a:a + size], span_days=0)
        costs, _ = ir.cut_costs(prep, np.zeros((1, len(names)), dtype=int), parts)
        best = parts[int(ir.weakest(costs, norm)[0][0])]
        cuts.append(" | ".join("+".join(names[i] for i in p) for p in best))
    return {"first_half": cuts[0], "second_half": cuts[1], "same": cuts[0] == cuts[1]}


def joint_silence(counts: np.ndarray, names: Sequence[str], grid: ir.Grid) -> dict:
    """Longest stretch with no row from any part but seeing. An unnoticed shared outage reads as integration,
    and the bus record misses short ones, so a long stretch here would be a reason for doubt."""
    use = [i for i, n in enumerate(names) if n != "seeing"]
    best = run = 0
    for v in np.nansum(counts[:, use], axis=1):
        run = 0 if v > 0 else run + 1
        best = max(best, run)
    return {"parts": [names[i] for i in use], "longest_h": best * grid.hours}


def load_cites(read: Reader) -> ir.CiteTable:
    kind_part = {k: p for p, ks in ir.PARTS.items() for k in ks}
    t = ir.CiteTable()
    lo, hi = ir.WINDOW_START, ir.WINDOW_END
    for reader, kind, n in read(f"""SELECT s.reader_organ, e.source_kind, count(*) FROM experience_shown s
        CROSS JOIN LATERAL unnest(s.event_ids) x JOIN temporal_self_event e ON e.event_id = x
        WHERE s.shown_at >= '{lo}' AND s.shown_at < '{hi}' GROUP BY 1, 2"""):
        if reader in ORGAN_PART and kind in kind_part:
            t.offered[ORGAN_PART[reader], kind_part[kind]] += int(n)
    for citer, kind, n in read(f"""SELECT u.citing_organ, e.source_kind, count(*) FROM experience_use u
        JOIN temporal_self_event e ON e.event_id = u.event_id
        WHERE u.cited_at >= '{lo}' AND u.cited_at < '{hi}' GROUP BY 1, 2"""):
        if citer in ORGAN_PART and kind in kind_part:
            t.cited[ORGAN_PART[citer], kind_part[kind]] += int(n)
    return t


def load_arcs(read: Reader) -> dict[str, list[tuple[float, float]]]:
    zero = f"'{ir.WINDOW_START}'::timestamptz"
    out: dict[str, list[tuple[float, float]]] = {k: [] for k in ARC_KINDS}
    for kind, a, b in read(f"""SELECT kind, extract(epoch FROM began_at - {zero}) / 3600,
        extract(epoch FROM coalesce(ended_at, began_at) - {zero}) / 3600 FROM temporal_self_arc
        WHERE kind IN ({','.join(repr(k) for k in ARC_KINDS)}) AND began_at < '{ir.WINDOW_END}'
          AND coalesce(ended_at, began_at) >= {zero}"""):
        out[kind].append((float(a), float(b)))
    return out


def load_seats(read: Reader) -> tuple[tuple[str, ...], np.ndarray]:
    """The five heartbeat seats by hour: summed level, missing unless all twelve buckets are complete."""
    got = read(f"""SELECT floor(extract(epoch FROM bucket_start - '{ir.WINDOW_START}'::timestamptz) / 3600)::int, site_index,
        sum(level_sum), count(DISTINCT bucket_start) FILTER (WHERE NOT partial), count(DISTINCT routing_version)
        FROM heartbeat_seat_rollup_5m WHERE bucket_start >= '{ir.WINDOW_START}' AND bucket_start < '{ir.WINDOW_END}' GROUP BY 1, 2""")
    n = 1 + max((int(g[1]) for g in got), default=-1)
    x = np.full((ir.WINDOW_HOURS, n), np.nan)
    for h, site, total, complete, versions in got:
        if int(complete) == 12 and int(versions) == 1:
            x[int(h), int(site)] = float(total)
    return tuple(f"seat {i}" for i in range(n)), x


def guarded(check: Callable[[], dict]) -> dict:
    """A side check that breaks says so. It never takes the score down with it."""
    try:
        return check()
    except (Exception, SystemExit) as exc:  # noqa: BLE001 -- read() raises SystemExit
        return {"error": f"{type(exc).__name__}: {exc}"[:400]}


def known_hand_offs(rows: Sequence[ir.Row], world: ic.World, missing: np.ndarray, seed: int) -> dict:
    kept, _ = ir.drop_copies(rows)
    handed = ir.handed_on(kept)
    left = [r for i, r in enumerate(kept) if i not in handed]
    again = ir.run_passes(left, world.names, world.grid, world.causes, missing=missing, seed=seed, passes=(ir.HEADLINE,),
                          n_null=ir.EVERY_SHIFT)[ir.HEADLINE]
    thoughts = [r for r in rows if r.part == "prime"]
    return {"rows_taken_out": len(handed), "by_part": dict(Counter(kept[i].part for i in handed)), "score_without_them": again.to_dict(),
            "prime_thoughts_with_no_stored_wake": sum(not r.woke for r in thoughts), "prime_thoughts": len(thoughts)}


def side_checks(rows: Sequence[ir.Row], world: ic.World, s: ir.Score, prep: ir.Prepared, counts: np.ndarray,
                missing: np.ndarray, read: Reader, seed: int) -> dict:
    grid, names = world.grid, world.names
    rng = np.random.default_rng(seed)
    cost = ir.step_costs(prep, s.partitions[s.cut])
    frame = len(cost)
    slot = np.arange(frame) % grid.per_day
    groups = [[names[i] for i in p] for p in s.partitions[s.cut]]
    return {k: guarded(f) for k, f in {
        "known_hand_offs": lambda: known_hand_offs(rows, world, missing, seed),
        "cites": lambda: ir.cites_check(load_cites(read), groups, rng=rng),
        "arcs": lambda: {k: ir.compare_steps(cost, arc_mask(a, grid, frame), slot, rng=rng) for k, a in load_arcs(read).items()},
        "rest": lambda: ir.rest_check(prep, quiet_nights(world.turns, grid, frame), s, rng=rng),
        "stability": lambda: stability(counts, ir.causes_for(ir.HEADLINE, world.causes), grid, names),
        "not_a_restatement": lambda: ir.restatement_check(prep, s, rng=rng),
        "joint_silence": lambda: joint_silence(counts, names, grid),
    }.items()}


def comparison_arm(world: ic.World, read: Reader, seed: int) -> dict:
    """The five heartbeat seats through the same hours, score, null and held-out days."""
    names, x = load_seats(read)
    out: dict = {"seats": len(names), "complete_hours": int(np.all(np.isfinite(x), axis=1).sum())}
    scores = ir.run_passes(x, names, world.grid, world.causes, seed=seed, passes=("1_raw", ir.HEADLINE))
    return out | {k: v.to_dict() for k, v in scores.items()}


def scored_dates(grid: ir.Grid) -> str:
    """The real data is scored on the first days of the window only, as many as a shifted copy keeps."""
    start = datetime.fromisoformat(ir.WINDOW_START)
    days = ir.frame_length(grid.n, grid.per_day) / grid.per_day
    return f"{start:%Y-%m-%d} to {start + timedelta(days=days):%Y-%m-%d} ({days:.0f} days; the last {ir.SPAN_DAYS} only feed the null)"


SECOND = ("Second version, with outreach as a fifth part. It never replaces the main result: outreach wrote in under a "
          "quarter of the hours, below the line a part needs.")


def score_real(out: dict, worlds: Mapping, down: np.ndarray, to_grid: Callable, read: Reader, *, seed: int,
               network_nulls: int = NETWORK_NULLS, save: Callable[[], None] = lambda: None) -> None:
    """Fills ``out``. A version whose main-grain controls failed is refused; another grain that failed is left out.

    Every score and the sentence are saved before any side check runs."""
    main_hours = ir.GRAINS[0]
    noticing = ir.noticing_text(
        out["census"]["metacog_observation"]["rows"],
        sum(int(n) for _, grain, n in out["count_queries"]["noticing"]["rows"] if grain == "whole route"),
        out["reach"]["metacog_observation"]["same_id_rows"])
    todo = []

    def why_not(rec: Mapping) -> str | None:
        if rec.get("refused"):
            return rec["refused"]
        c = rec["controls"][f"{main_hours}h"]
        return None if c["passed"] else "controls failed: " + "; ".join(c["failures"])

    second = out["versions"].get("with_outreach")
    # The recorded run of 2026-12-23 said "printed beside it" of a version it could not measure (Orion, PR #5844).
    beside = ({"beside": "The version with outreach was not run."} if second is None else
              {"beside": "The version with outreach could not be measured."} if why_not(second) else {})
    for version, rec in out["versions"].items():
        why = why_not(rec)
        if why:
            rec["result"] = ir.sentence(None, refused=why)
            continue
        rec["scores"] = {}
        for h in ir.GRAINS:
            controls = rec["controls"].get(f"{h}h")
            if controls is None or not controls["passed"]:
                rec["scores"][f"{h}h"] = {"not_measured": "its controls did not run" if controls is None else "its own controls failed"}
                continue
            world, rows = worlds[version, h]
            missing = np.repeat(to_grid(down, world.grid)[:, None], len(world.names), axis=1)
            blind = controls.get("passes_not_measured", {})  # a blind pass is not scored, so it cannot give a verdict
            scores = ir.run_passes(rows, world.names, world.grid, world.causes, missing=missing, seed=seed,
                                   n_null=ir.EVERY_SHIFT, passes=tuple(p for p in ir.PASSES if p not in blind))
            out["real_window_scored"] = True
            rec["scores"][f"{h}h"] = {k: s.to_dict() for k, s in scores.items()} | {k: {"not_measured": why} for k, why in blind.items()}
            if h == main_hours:
                rec["scored_dates"] = scored_dates(world.grid)
                rec["result"] = ir.sentence(
                    scores, copies=rec["pass_2"], detectable=ic.detectable_text(controls),
                    strict_finds=controls["2_one_system"]["strict_pass_finds_it_when_own_jobs_fill_the_queue"],
                    outage_reads=ic.outage_reads(controls), noticing=noticing,
                    second="" if version == "main" else SECOND, untested=len(controls.get("not_tested", ())), **beside)
                todo.append((version, rec, world, rows, missing, scores[ir.HEADLINE]))
    # Only the main version ever gives the sentence.
    out["sentence"] = out["versions"]["main"]["result"]
    save()
    print(out["sentence"]["sentence"])
    for version, rec, world, rows, missing, headline in todo:
        causes = ir.causes_for(ir.HEADLINE, world.causes)
        counts = np.where(missing, np.nan, ir.counts_for(ir.HEADLINE, rows, world.names, world.grid))
        prep = ir.prepare(counts, world.grid, causes=causes)
        rec["network"] = guarded(lambda: network_arm(prep, counts, causes, world.grid, n_null=network_nulls,
                                                     rng=np.random.default_rng(seed)))
        rec["checks_beside_the_score"] = side_checks(rows, world, headline, prep, counts, missing, read, seed)
        if version == "main":
            out["comparison_arm"] = guarded(lambda: comparison_arm(world, read, seed))
        save()
