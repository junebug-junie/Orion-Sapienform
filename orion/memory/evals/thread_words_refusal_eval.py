"""How often would the words of conversation threads stop a text of Orion's that is fine to post? (Orion's review of PR #6037, question 7.)

The guard for GitHub (orion/memory/mesh_edge.py, ``public_hits``) also reads the titles, quotes and raw answers that threads keep, from six words
up. This builds that part of the guard alone from saved runs of the keeper, and asks it about comments that Orion really posted. Those are
public, so each refusal is a false one or an old leak. It prints counts and links to public comments, **never the words of a thread**.

    python -m orion.memory.evals.thread_words_refusal_eval --runs ~/.orion/chat-threads-replay/fixture

``--runs`` is a folder of run-*.json files (scripts/chat_threads_replay.py). The invented days are in fixture/. They share few subjects with
Orion's public work, so a zero there is a floor and not the rate of real use. **Run it again on the three real days before the block goes on.**

Stop rule: more than 1 comment in 200 refused, and the switch stays off until MIN_WORDS for threads is raised or titles are left out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

from orion.memory.mesh_edge import SHINGLE_WORDS, MeshEdgeGuard, chat_guard

LOGINS = ("orion-sapienform", "orion-claude-bot[bot]")
STOP_ABOVE = 1 / 200
REPO = "junebug-junie/Orion-Sapienform"


def thread_words(run: dict[str, Any]) -> list[str]:
    """What THREAD_WORDS_SQL and THREAD_MEMORY_SQL would give for the same run."""
    out = [t.get("title") or "" for t in run.get("threads") or []]
    out += [m.get(k) or "" for m in run.get("moves") or [] for k in ("quote", "because")]
    for keep in run.get("keeps") or []:
        out += [keep.get("raw_answer") or "", json.dumps(keep.get("dropped") or [], ensure_ascii=False)]
    out += [json.dumps(n.get("refused") or [], ensure_ascii=False) for n in run.get("nights") or []]
    for tellings in (run.get("tellings") or {}).values():
        out += [text for t in tellings for text in (t.get("title") or "", t.get("gist") or "", *(s.get("text") or "" for s in t.get("story") or []))]
    return [t for t in out if t]


def guard_of(files: Iterable[Path]) -> MeshEdgeGuard:
    return chat_guard([], [], [w for f in files for w in thread_words(json.loads(f.read_text()))])


def refused(guard: MeshEdgeGuard, comments: Iterable[tuple[str, str]]) -> list[tuple[str, int, str]]:
    """(link, words matched, kind). Never the words."""
    return [(url, max(h.words for h in hits), hits[0].kind) for url, body in comments if (hits := guard.find(body))]


def fetch(before: str, repo: str) -> list[tuple[str, str]]:
    out = []
    for part in ("issues/comments", "pulls/comments"):
        raw = subprocess.run(["gh", "api", "--paginate", f"repos/{repo}/{part}?per_page=100", "-q",
                              ".[] | {url: .html_url, login: .user.login, at: .created_at, body: .body}"], check=True, capture_output=True, text=True, timeout=1500).stdout
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        out += [(r["url"], r["body"] or "") for r in rows if r["login"] in LOGINS and r["at"] < before]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--before", default="2026-12-25", help="only comments from before this day")
    ap.add_argument("--repo", default=REPO)
    args = ap.parse_args()
    files = sorted(args.runs.expanduser().rglob("run-*.json"))
    if not files:
        print(f"no run-*.json in {args.runs}")
        return 2
    guard, comments = guard_of(files), fetch(args.before, args.repo)
    if not comments or not guard.phrases:
        print(f"nothing to compare: {len(comments)} comments, {len(guard.phrases)} guarded phrases")
        return 2
    hits = refused(guard, comments)
    rate = len(hits) / len(comments)
    print(f"runs {len(files)}  guarded phrases {len(guard.phrases)}  runs of {SHINGLE_WORDS} words {len(guard.shingles)}")
    print(f"comments {len(comments)}  refused {len(hits)}  ({rate:.2%}; the limit is {STOP_ABOVE:.2%})")
    for url, words, kind in hits:
        print(f"  {url}  {words} words, {kind}")
    print("PASS" if rate <= STOP_ABOVE else "NOT PASSED")
    return int(rate > STOP_ABOVE)


if __name__ == "__main__":
    sys.exit(main())
