"""Live eval: build a snapshot from this host's real transcripts and check it is not an empty shell.

    PYTHONPATH=. python orion/dev_universe/evals/run_snapshot_eval.py [--days 14]

Host-only (needs ~/.claude/projects and gh). Exits 1 when a check fails. Prints the
numbers so a reader can judge them, not just the verdict.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

from orion.dev_universe import snapshot as snap

CHECKS = {
    # A sketch with no sessions is an empty universe, not a quiet one.
    "sessions_present": lambda s, m: m["sessions"] >= 1,
    # Most sessions should carry Juniper's own first prompt; a title-less universe cannot be searched.
    "titled_share_ge_0_8": lambda s, m: m["titled_share"] >= 0.8,
    # Workstream inference must find real worktrees for most sessions, or every galaxy is "main".
    "worktree_share_ge_0_5": lambda s, m: m["worktree_share"] >= 0.5,
    # GitHub titles must load, or PR and issue bodies are unlabeled dots.
    "github_ok": lambda s, m: s["sources"]["github"]["status"] == "ok",
    # Parse damage: a few torn last lines are normal (a session mid-write); 50+ means the format changed.
    "bad_lines_lt_50": lambda s, m: s["sources"]["transcripts"]["bad_lines"] < 50,
}


def _cross_pairs(sets: list[tuple[str, set]], galaxy_of: dict[str, str], min_shared: int) -> int:
    n = 0
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            if galaxy_of.get(sets[i][0]) != galaxy_of.get(sets[j][0]) and len(sets[i][1] & sets[j][1]) >= min_shared:
                n += 1
    return n


def overlap_baseline(s: dict, trials: int = 500, seed: int = 0) -> dict:
    """Red-thread counts against a shuffled baseline. Every session keeps how many files it
    edited, but the files are dealt out again at random from the same pool. If the real
    count is no higher than the shuffled one, threads at that level are chance, not shared
    work. Reported, not gated: it describes the map, it does not judge it."""
    galaxy_of = {sid: g["id"] for g in s["galaxies"] for sid in g["sessions"]}
    sets = [(x["id"], list(x["files"])) for x in s["sessions"] if x["files"]]
    if any(x["files_total"] > len(x["files"]) for x in s["sessions"]):
        return {"status": "skipped", "reason": "some sessions' file lists are capped in the snapshot"}
    pool = [f for _, fs in sets for f in fs]
    rng = random.Random(seed)
    out = {"status": "ok", "trials": trials}
    for m in (1, 2):
        seen = _cross_pairs([(i, set(fs)) for i, fs in sets], galaxy_of, m)
        null = []
        for _ in range(trials):
            # Redeal when a session gets the same file twice: a real session edits a file
            # once, and a doubled file would shrink the shuffled count.
            for _try in range(200):
                rng.shuffle(pool)
                k, dealt = 0, []
                for sid, fs in sets:
                    dealt.append((sid, set(pool[k:k + len(fs)])))
                    k += len(fs)
                if all(len(d) == len(fs) for (_, d), (_, fs) in zip(dealt, sets)):
                    break
            else:
                return {"status": "skipped", "reason": "could not deal files without repeats"}
            null.append(_cross_pairs(dealt, galaxy_of, m))
        out[f"shared_ge_{m}"] = {"seen": seen, "shuffled_mean": round(sum(null) / trials, 2),
                                 "p_shuffled_ge_seen": round(sum(v >= seen for v in null) / trials, 3)}
    return out


def metrics(s: dict) -> dict:
    sessions = s["sessions"]
    n = len(sessions) or 1
    return {
        "sessions": len(sessions),
        "galaxies": len(s["galaxies"]),
        "titled_share": round(sum(1 for x in sessions if x["title"]) / n, 3),
        "worktree_share": round(sum(1 for x in sessions if x["workstream"] != "main") / n, 3),
        "bodies": dict(Counter(b["kind"] for b in s["bodies"])),
        "untitled_prs": sum(1 for b in s["bodies"] if b["kind"] == "pr" and not b.get("title")),
        "overlaps": len(s["overlaps"]),
        "overlap_baseline": overlap_baseline(s),
        "prime": s["prime"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=14.0)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        s = snap.run(state_dir=Path(tmp), window_days=args.days)
    m = metrics(s)
    results = {name: bool(fn(s, m)) for name, fn in CHECKS.items()}
    print(json.dumps({"metrics": m, "checks": results}, indent=1))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
