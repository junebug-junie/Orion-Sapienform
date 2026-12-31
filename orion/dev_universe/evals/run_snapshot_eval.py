"""Live eval: build a snapshot from this host's real transcripts and check it is not an empty shell.

    PYTHONPATH=. python orion/dev_universe/evals/run_snapshot_eval.py [--days 14]

Host-only (needs ~/.claude/projects and gh). Exits 1 when a check fails. Prints the
numbers so a reader can judge them, not just the verdict.
"""

from __future__ import annotations

import argparse
import json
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
    # Every session needs a display title a person can read (the sessions table's first column).
    "display_titled_share_eq_1": lambda s, m: m["display_titled_share"] == 1.0,
    # A bare id is the last resort; most sessions must be named by a rename, a title, or a prompt.
    "id_only_titles_le_0_05": lambda s, m: m["id_only_title_share"] <= 0.05,
}


def metrics(s: dict) -> dict:
    sessions = s["sessions"]
    n = len(sessions) or 1
    return {
        "sessions": len(sessions),
        "galaxies": len(s["galaxies"]),
        "titled_share": round(sum(1 for x in sessions if x["title"]) / n, 3),
        "display_titled_share": round(sum(1 for x in sessions if (x.get("display_title") or "").strip()) / n, 3),
        "id_only_title_share": round(sum(1 for x in sessions if x.get("title_source") == "id") / n, 3),
        "by_source": dict(Counter(x.get("source", "claude") for x in sessions)),
        "title_sources": dict(Counter(f"{x.get('source', 'claude')}:{x.get('title_source')}" for x in sessions)),
        "worktree_share": round(sum(1 for x in sessions if x["workstream"] != "main") / n, 3),
        "bodies": dict(Counter(b["kind"] for b in s["bodies"])),
        "untitled_prs": sum(1 for b in s["bodies"] if b["kind"] == "pr" and not b.get("title")),
        "overlaps": len(s["overlaps"]),
        # Built into every snapshot (snapshot.overlap_baseline) so the page shows it too.
        "overlap_baseline": s.get("overlap_baseline"),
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
