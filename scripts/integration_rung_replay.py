#!/usr/bin/env python3
"""Does Orion act as one system? Organs as the parts. Read-only, offline (issue #3296, step B2).

Spec: docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md (rev 7).

    .venv/bin/python scripts/integration_rung_replay.py --out <dir>               # controls only
    .venv/bin/python scripts/integration_rung_replay.py --out <dir> --score-real  # the one real run (patch 2)

Without --score-real nothing computes how the real parts line up with each other. The controls use each
real part's own habits, Juniper's real turn times and the real GPU queue, and nothing else.
With it, the controls run first in the same process, and one failure means no real score.

Reads through scripts/orion_sql_read.py, so as Orion's own read login: Orion can rerun every number.
Aggregates only are written. No text of any experience leaves the database.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orion.substrate import integration_rung as ir  # noqa: E402
from orion.substrate import integration_rung_controls as ic  # noqa: E402

ELSE = "everything else"
# Which part a GPU wait's job belongs to: its durable workflow, else the bare holder name.
WORKFLOW_PART = {
    "curiosity.investigate": "inquiry", "curiosity.compaction": "inquiry", "reading.turn": "inquiry",
    "reading.resonance": "inquiry", "reverie.visual": "imagining", "dream.carry": "imagining", "dream.day": "imagining",
    "dream": "imagining", "orion-thought": "imagining",
}
# Named holders that belong to no part. cortex-exec and cortex-orch do not say which organ asked.
OTHER_HOLDERS = ("cortex-exec", "cortex-orch", "orion-topic-foundry", "orion-memory-consolidation", "orion-hub-retro", "operator")
IN_WINDOW = f"occurred_at >= '{ir.WINDOW_START}' AND occurred_at < '{ir.WINDOW_END}'"
HOURS = f"extract(epoch FROM occurred_at - '{ir.WINDOW_START}'::timestamptz) / 3600"

SEED = 3296

COUNT_QUERIES = {
    "noticing": """SELECT m.trigger_kind, CASE WHEN m.trigger_kind = 'transport' THEN
  CASE WHEN m.trigger_reason LIKE 'transport:rpc_timeout%' THEN 'one call' ELSE 'whole route' END END AS grain, count(*)
FROM temporal_self_event e LEFT JOIN orion_metacog m ON m.id = e.source_ref
WHERE e.source_kind = 'metacog_observation' AND e.occurred_at >= '2026-11-25' AND e.occurred_at < '2026-12-22'
GROUP BY 1, 2 ORDER BY 3 DESC""",
    "outreach": """SELECT coalesce(client_meta->>'source', 'composed message') AS source, count(*),
  count(DISTINCT date_trunc('hour', created_at)) AS hours
FROM chat_history_log WHERE created_at >= '2026-11-25' AND created_at < '2026-12-22'
  AND (client_meta->>'unsolicited')::boolean GROUP BY 1 ORDER BY 2 DESC""",
}


def read(sql: str) -> list[list[str]]:
    p = subprocess.run([sys.executable, str(REPO / "scripts" / "orion_sql_read.py"), " ".join(sql.split())],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"integration_rung_replay: read failed: {(p.stderr or p.stdout).strip()[:400]}")
    return [line.split("|") for line in p.stdout.splitlines() if line]


def wait_part(holder: str, workflow: str) -> tuple[str, bool]:
    """(part or 'everything else', could it be placed)."""
    if workflow:
        return WORKFLOW_PART.get(workflow, ELSE), True
    if holder.startswith("durable-runs:curiosity-compaction"):
        return "inquiry", True
    if holder.startswith("durable-runs:compactor:"):
        return ELSE, True
    head = holder.split(":", 1)[0]
    if head in WORKFLOW_PART:
        return WORKFLOW_PART[head], True
    return ELSE, head in OTHER_HOLDERS


def load_rows() -> list[ir.Row]:
    """Rows of the parts' kinds and chat turns. chr(31) joins the names a row carries."""
    kinds = [k for ks in ir.PARTS.values() for k in ks] + ["chat_turn"]
    got = read(f"""SELECT e.source_kind, {HOURS}, e.source_ref, coalesce(e.correlation_id, ''),
      replace(array_to_string(coalesce(e.related_refs, '{{}}') || coalesce(e.payload_json->>'wake_ref', ''), chr(31)), '|', '/'),
      coalesce(e.payload_json->>'speaker', ''), coalesce(c.client_meta->>'source', ''),
      (e.source_kind = 'vision_percept' AND (coalesce(e.payload_json->>'event_type', '') = 'person_presence'
        OR coalesce(e.payload_json->>'entities', '') LIKE '%person%')), (coalesce(e.payload_json->>'wake_road', '') <> '')
      FROM temporal_self_event e LEFT JOIN chat_history_log c ON e.source_kind = 'chat_turn' AND c.correlation_id = e.correlation_id
      WHERE e.source_kind IN ({','.join(repr(k) for k in kinds)})
        AND e.occurred_at >= '{ir.WINDOW_START}'::timestamptz - interval '{ir.LEAD_IN_HOURS} hours'
        AND e.occurred_at < '{ir.WINDOW_END}' ORDER BY e.occurred_at, e.event_id""")
    return [ir.Row(kind=k, at=float(at), ref=ref, cid=cid or None, names=tuple(n for n in names.split(chr(31)) if n),
                   speaker=sp, source=src, person=person == "t", woke=woke == "t") for k, at, ref, cid, names, sp, src, person, woke in got]


def load_waits() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    got = read(f"""SELECT {HOURS}, coalesce((e.payload_json->>'waited_ms')::float, 0), coalesce(e.payload_json->>'holder', ''),
      coalesce(d.workflow, '') FROM temporal_self_event e
      LEFT JOIN durable_run_workflow d ON e.payload_json->>'holder' = 'durable-runs:' || d.run_id
      WHERE e.source_kind = 'gpu_wait' AND e.occurred_at >= '{ir.WINDOW_START}'::timestamptz - interval '{ir.LEAD_IN_HOURS} hours'
        AND e.occurred_at < '{ir.WINDOW_END}'""")
    at = np.array([float(g[0]) for g in got])
    ms = np.array([float(g[1]) for g in got])
    placed = [wait_part(g[2], g[3]) for g in got]
    owner = np.array([p for p, _ in placed])
    inside = at >= 0
    unplaced = Counter(g[2].split(":", 1)[0] for g, (_, ok), i in zip(got, placed, inside) if i and not ok)
    return at, ms, owner, {
        "rows_by_part": {str(k): int(((owner == k) & inside).sum()) for k in sorted(set(owner))},
        "hours_waited_by_part": {str(k): round(float(ms[(owner == k) & inside].sum()) / 3.6e6, 1) for k in sorted(set(owner))},
        "holders_not_placed": dict(unplaced),
    }


def load_sittings() -> tuple[np.ndarray, np.ndarray]:
    zero = f"'{ir.WINDOW_START}'::timestamptz"
    got = read(f"""SELECT extract(epoch FROM started_at - {zero}) / 3600, extract(epoch FROM coalesce(ended_at, last_input_at) - {zero}) / 3600
      FROM retro_sitting WHERE started_at < '{ir.WINDOW_END}' AND coalesce(ended_at, last_input_at) >= {zero}""")
    return np.array([float(a) for a, _ in got]), np.array([float(b) for _, b in got])


# Services whose outage would make silence say nothing, and whose silence that would be. Names as they sign their
# health messages. orion-dream writes dream_cycle and sends none, so its outages cannot be seen.
NEEDED = {"cortex-exec": "every part", "llm-gateway": "every part", "orion-gpu-pool": "every part", "orion-durable-runs": "every part",
          "sql-writer": "prime, inquiry", "hub": "inquiry", "orion-mind": "prime", "orion-thought": "imagining",
          "vision-window": "seeing", "vision-host": "seeing"}
NO_HEALTH_RECORD = {"orion-dream": "imagining"}


def missing_hours() -> tuple[np.ndarray, dict]:
    """Hours to leave out: the record itself was not being written, or a service it needs was down.

    Down means no health message in a complete five-minute bucket. No job traffic is not down: an idle service has
    none, and leaving its hours out would throw away real quiet (found in review of PR #5804). The bus record names
    who sent each health message only from part-way through the window. Earlier hours cannot be checked, and are kept."""
    got = read(f"""SELECT floor({HOURS})::int, count(*) FROM temporal_self_event
      WHERE source_kind IN ('attention_row', 'prediction_surprise') AND {IN_WINDOW} GROUP BY 1""")
    down = np.ones(ir.WINDOW_HOURS, dtype=bool)
    for h, _ in got:
        down[int(h)] = False
    no_record = int(down.sum())
    signed = read(f"""SELECT floor(extract(epoch FROM bucket_start - '{ir.WINDOW_START}'::timestamptz) / 3600)::int, bucket_start::text,
        array_to_string(ARRAY(SELECT concat(p->>'organ', '=', p->>'count') FROM jsonb_array_elements(publishes) p WHERE p->>'channel' = 'orion:system:health'), ' ')
      FROM bus_traffic_rollup_5m WHERE bucket_start >= '{ir.WINDOW_START}' AND bucket_start < '{ir.WINDOW_END}'
        AND NOT partial AND jsonb_array_length(publishes) > 0""")
    hours_down = {s: set() for s in NEEDED}
    sent: dict[str, list[int]] = {s: [] for s in NEEDED}
    for h, _, names in signed:
        got_from = Counter()
        for organ, _, n in (x.rpartition("=") for x in names.split()):
            got_from[organ] += int(n)
        for s in NEEDED:
            sent[s].append(got_from[s])
            if not got_from[s]:
                hours_down[s].add(int(h))
    for hs in hours_down.values():
        down[list(hs)] = True
    buckets = Counter(int(h) for h, _, _ in signed)  # a five-minute bucket that is absent or partial says nothing
    checked = {h for h, n in buckets.items() if n == 12}
    if down.mean() > 0.25:
        raise SystemExit(f"{down.mean():.0%} of hours would be left out: the bus record is not usable here")
    return down, {
        "how": "an hour is missing when neither attention_row nor prediction_surprise wrote a row in it, or when a service the "
               "parts need sent no health message in a complete five-minute bucket of it (bus_traffic_rollup_5m)",
        "missing_hours": int(down.sum()), "hours_without_a_record": no_record,
        "hours_down_by_service": {s: len(hs) for s, hs in hours_down.items()},
        "hours_checked_for_health": len(checked), "hours_checked_in_part": len(buckets) - len(checked),
        "hours_that_cannot_be_checked": ir.WINDOW_HOURS - len(buckets),
        # Several cortex-exec containers sign with one name, so one of them down shows only as fewer messages. Not a rule: read it.
        "fewest_health_messages_as_share_of_usual": {s: round(min(v) / max(float(np.median(v)), 1.0), 2) for s, v in sent.items() if v},
        "cannot_tell": "hours before the record named who sent each health message, any outage of orion-dream, one cortex-exec "
                       "container down while the others run, and a stop of under five minutes still read as silence. "
                       "equilibrium_service_transitions records each service going down, and Orion's login may not read it (issue #5627).",
    }


def to_grid(hourly: np.ndarray, grid: ir.Grid) -> np.ndarray:
    """A step is missing if any hour it touches is."""
    s = grid.starts
    return np.array([hourly[int(np.floor(a)):int(np.ceil(a + grid.hours))].any() for a in s])


def her_times(rows: list[ir.Row]) -> tuple[np.ndarray, np.ndarray]:
    """Juniper's own turns, and moments a person was recorded in the house. Never outreach, never a guest."""
    turns = np.array([r.at for r in rows if r.kind == "chat_turn" and r.speaker == "juniper"])
    seen = np.array([r.at for r in rows if r.kind in ir.PRESENCE_KINDS or (r.kind == "vision_percept" and r.person)])
    return turns, seen


def causes_on(grid: ir.Grid, turns, seen, waits, ms, owner, names, sittings=None) -> ir.Causes:
    others = ~np.isin(owner, names)
    return ir.Causes(
        juniper=ir.juniper_causes(turns, seen, grid), queue_others=ir.queue_causes(waits[others], ms[others], grid),
        queue_all=ir.queue_causes(waits, ms, grid), slow=ir.slow_causes(grid), sitting=ir.sitting_causes(*sittings, grid) if sittings else None,
    )


_WORLD: ic.World | None = None


def _start(world: ic.World) -> None:
    global _WORLD
    _WORLD = world


def _job(job):
    return ic.one_run(_WORLD, *job)


def pool_runner(world: ic.World, workers: int):
    def run(jobs):
        with ProcessPoolExecutor(workers, initializer=_start, initargs=(world,)) as ex:
            return list(ex.map(_job, jobs, chunksize=8))
    return run


def reach_table() -> dict:
    """How far each left-out kind reaches: rows, and rows whose correlation_id is also on a part's row or a chat turn."""
    known = [k for ks in ir.PARTS.values() for k in ks] + ["chat_turn"]
    got = read(f"""WITH ids AS (SELECT DISTINCT correlation_id FROM temporal_self_event WHERE {IN_WINDOW}
        AND correlation_id IS NOT NULL AND source_kind IN ({','.join(repr(k) for k in known)}))
      SELECT e.source_kind, count(*), count(i.correlation_id), count(DISTINCT i.correlation_id) FROM temporal_self_event e
      LEFT JOIN ids i ON i.correlation_id = e.correlation_id
      WHERE {IN_WINDOW} AND e.source_kind NOT IN ({','.join(repr(k) for k in known)}) GROUP BY 1 ORDER BY 2 DESC""")
    return {k: {"rows": int(n), "same_id_rows": int(s), "same_id_distinct": int(d)} for k, n, s, d in got}


def save(where: Path, out: dict) -> None:
    where.mkdir(parents=True, exist_ok=True)
    (where / "results.json").write_text(json.dumps(out, indent=1, default=str) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=ic.RUNS)
    ap.add_argument("--workers", type=int, default=4, help="the server also runs Orion: more workers slow them down")
    ap.add_argument("--main-only", action="store_true", help="a quick look: main version and main grain only")
    ap.add_argument("--score-real", action="store_true", help="patch 2 only: score the real window if every control passes")
    args = ap.parse_args()
    if args.score_real and (args.runs < ic.RUNS or args.main_only):
        ap.error(f"--score-real needs the full controls: at least {ic.RUNS} runs each, and not --main-only")
    t0 = time.time()
    out: dict = {
        "spec": ir.SPEC_REVISION, "changed_from_rev_6": list(ir.DEPARTURES), "generated_at": datetime.now(timezone.utc).isoformat(), "parts_hash": ir.parts_hash(),
        "seeds": {"controls": "0 to runs - 1, mixed with the control's name", "real": SEED},
        "window": {"from": ir.WINDOW_START, "to": ir.WINDOW_END, "hours": ir.WINDOW_HOURS}, "real_window_scored": False,
        "count_queries": {k: {"sql": q, "rows": read(q)} for k, q in COUNT_QUERIES.items()},
    }
    out["census"] = ir.census({k: int(n) for k, n in read(
        f"SELECT source_kind, count(*) FROM temporal_self_event WHERE {IN_WINDOW} GROUP BY 1")})
    print("census: " + ", ".join(f"{k} {v['rows']} ({v['part'] or 'left out'})" for k, v in out["census"].items()))
    out["reach"] = reach_table()
    rows = load_rows()
    waits, ms, owner, out["gpu_waits"] = load_waits()
    down, out["missing"] = missing_hours()
    sittings = load_sittings()
    turns, seen = her_times(rows)
    inside = [r for r in rows if r.at >= 0]
    out["juniper"] = {"turns_in_window": int((turns >= 0).sum()),
                      "hours_seen_in_the_house": len({int(h) for h in seen if h >= 0})}
    hourly = ir.window_grid(1.0)
    print(f"GPU waits: {out['gpu_waits']['rows_by_part']}; holders not placed: {out['gpu_waits']['holders_not_placed'] or 'none'}")
    out["versions"] = {}
    worlds = {}
    for version, outreach in (("main", False), ("with_outreach", True))[:1 if args.main_only else 2]:
        names = ir.part_names(outreach)
        mine, dropped = ir.assign(inside, outreach=outreach)
        kept, copies = ir.drop_copies(mine)
        checks = ir.check_parts(ir.count_rows(mine, names, hourly), names, hourly)
        rec = out["versions"][version] = {
            "rows_by_part": dict(Counter(r.part for r in mine)), "rows_dropped": dropped, "pass_2": copies,
            "parts": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in asdict(v).items()} for k, v in checks.items()},
        }
        print(f"[{version}] rows {rec['rows_by_part']}; pass 2: {copies['shared_job_ids']} shared job ids, "
              f"{copies['rows_removed']} rows out, by pair {copies['ids_by_pair']}")
        # The version with outreach is printed although outreach just misses the hours line (spec, "The second version").
        bad = {k: v.dropped for k, v in checks.items() if v.dropped and not (k == ir.OUTREACH and "active" in v.dropped)}
        if bad:
            rec["refused"] = "; ".join(f"{k} dropped: {why}" for k, why in bad.items())
            continue
        rec["controls"] = {}
        for h in ir.GRAINS[:1 if args.main_only else None]:
            grid = ir.window_grid(h)
            counts = ir.count_rows(mine, names, grid)
            world = ic.World(
                names=names, grid=grid, models=tuple(ic.fit_part(counts[:, i], grid.per_day) for i in range(len(names))),
                causes=causes_on(grid, turns, seen, waits, ms, owner, names, sittings if outreach else None),
                turns=turns, waits=waits, waited_ms=ms, wait_owner=owner,
                can_fall_silent=tuple(checks[n].longest_silence_h >= 1 for n in names),
            )
            worlds[version, h] = (world, mine)
            c = ic.run_controls(world, pool_runner(world, args.workers), runs=args.runs)
            c["simulated_parts"] = {n: {"spread": round(m.spread, 3), "stay": round(m.stay, 3)} for n, m in zip(names, world.models)}
            rec["controls"][f"{h}h"] = c
            print(f"[{version}] {h} h controls: {'passed' if c['passed'] else 'FAILED'}; can see: {ic.detectable_text(c)}")
            for title in ("failures", "not_tested", "leaks_beyond_the_limit"):
                for f in c[title]:
                    print(f"    {title.replace('_', ' ')}: {f}")
            for p, why in c["passes_not_measured"].items():
                print(f"    not measured: {p} {why}")
            print("    not ruled out (pass 3a above with no link): "
                  + ", ".join(f"{k} {v[ir.HEADLINE]['above']:.0%}" for k, v in c["7_slow_changes"].items()), flush=True)
            save(args.out, out)  # the whole run takes over an hour: a run that is stopped keeps the steps it finished
    if args.score_real:
        from scripts.integration_rung_real import score_real  # kept apart so a controls run cannot reach it
        # Saved as soon as the scores exist, and again after the side checks: a real result is never lost.
        score_real(out, worlds, down, to_grid, read, seed=SEED, save=lambda: save(args.out, out))
    out["runtime_s"] = round(time.time() - t0, 1)
    save(args.out, out)
    print(f"real window scored: {out['real_window_scored']}; runtime {out['runtime_s']} s; {args.out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
