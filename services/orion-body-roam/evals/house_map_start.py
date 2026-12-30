"""How fast does the house map start? The real Finder in a made-up house, with looks like the live places' own.

Read-only. It answers one question of Orion's: do unsure looks starve the map of routes? Design:
docs/superpowers/specs/2026-12-29-body-house-map-design.md, part 2.

  places.jsonl: select row_to_json(t) from (select place_id, visits, embedding from body_place) t
  PYTHONPATH=<repo> python services/orion-body-roam/evals/house_map_start.py places.jsonl [runs]

A look is a place's embedding plus noise. "spread" is its mean cosine distance from that place; the live places with
5 visits or more show 0.03 to 0.13. The walk, the ways and the share of standing still come from house_map_replay.
Not a real drive: the noise has no structure, and real spots may differ more.
"""
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from orion.embodiment.roam import house_map as hm
from orion.embodiment.roam.places import Place, PlaceMemory

_spec = importlib.util.spec_from_file_location("house_map_replay", Path(__file__).with_name("house_map_replay.py"))
replay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(replay)

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
WAYS = (hm.LEFT, hm.STRAIGHT, hm.RIGHT)
STAY, ROAM_LOOKS = 0.69, 12  # as on the first 12 roams
PARTS = (slice(0, 12), slice(12, 50), slice(50, 150), slice(150, None))


def drive(centres, visits, *, spread, warm, looks, seed):
    """One made-up run. Returns the share of sure looks in each part, the share of steps that taught a route, and
    how many places are held at the end."""
    rng, n = np.random.default_rng(seed), len(centres)
    unit = centres / np.linalg.norm(centres, axis=1, keepdims=True)
    size = visits / visits.sum()
    house = replay.made_up_house(size, STAY, rng)
    turn = rng.integers(3, size=n)
    lies = [{int(j): WAYS[(k + turn[i]) % 3] for k, j in enumerate(np.flatnonzero(house[i]))} for i in range(n)]
    noise = np.sqrt(1 / (1 - spread) ** 2 - 1) / np.sqrt(unit.shape[1] - 1)
    known = [Place(f"p{i}", T0, T0, int(visits[i]), None, None, tuple(centres[i]), "m") for i in range(n)] if warm else []
    finder, sure, steps, taught = hm.Finder(PlaceMemory(known), hm.Routes()), [], 0, 0
    while len(sure) < looks:
        at, before, did = int(rng.choice(n, p=size)), None, None
        finder.start()
        for _ in range(ROAM_LOOKS):
            w = finder.look(unit[at] + rng.normal(size=unit.shape[1]) * noise, model="m", at=T0, did=did)
            sure.append(w.sure)
            if before is not None:
                steps += 1
                taught += finder.routes.add(hm.Step("d", "r", before[0], finder.here, did, False, 3.0,
                                                    before[1] and w.sure)) is not None
            before, was = (finder.here, w.sure), at
            at = int(rng.choice(n, p=house[at]))
            did = lies[was][at] if at != was else WAYS[rng.integers(3)]
    return [float(np.mean(sure[p])) for p in PARTS] + [taught / steps, len(finder.places)]


def _job(args):
    centres, visits, kw = args
    return drive(centres, visits, **kw)


def main():
    rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    centres, visits = np.array([r["embedding"] for r in rows], float), np.array([r["visits"] for r in rows], float)
    with ProcessPoolExecutor(min(runs, 24)) as pool:
        for warm in (False, True):
            for spread in (0.03, 0.09, 0.13, 0.18):
                jobs = [(centres, visits, dict(spread=spread, warm=warm, looks=500, seed=s)) for s in range(runs)]
                r = np.mean(list(pool.map(_job, jobs)), 0)
                print(f"{'live places' if warm else 'from nothing'}, spread {spread:.2f}: sure on looks 1-12 {r[0]:.0%}, "
                      f"13-50 {r[1]:.0%}, 51-150 {r[2]:.0%}, 151-500 {r[3]:.0%}; steps that taught a route {r[4]:.0%}; "
                      f"places held {r[5]:.0f}", flush=True)


if __name__ == "__main__":
    main()
