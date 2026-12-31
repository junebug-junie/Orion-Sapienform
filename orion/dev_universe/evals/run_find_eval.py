"""Live eval: does `universe find "PR N"` name the session that really worked on the PR?

    PYTHONPATH=. python orion/dev_universe/evals/run_find_eval.py [--prs 60]

Host-only (needs ~/.claude/projects, ~/.orion/dev-universe and gh). It reads, and writes nothing there.

The check does not use the map's own evidence. For each of the newest PRs it asks GitHub for the commits,
and looks for the session whose tool calls held a commit's headline just before that commit was made. That
session committed it. The answer is right when `find` names that session or one that its handoffs lead to.

Exits 1 when a check fails. It prints every PR that is not plainly right, so a reader can judge it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from orion.dev_universe import snapshot as snap
from orion.dev_universe.control import server
from orion.dev_universe.control.find import find
from orion.dev_universe.control.log import state_dir

COMMIT_SECONDS = 900.0  # a commit's hooks can run this long after the command was written
MAX_WRONG_SHARE = 0.05
MIN_NAMED_SHARE = 0.7  # below this it asks so often that it is no use (0.85 on 2026-12-24)
MISC_PRS = 8  # a session that touched more PRs than this is listed as a possible misc window


def ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def commits_of(pr: int) -> list[tuple[float, str]]:
    p = subprocess.run(["gh", "pr", "view", str(pr), "--json", "commits", "--jq",
                        ".commits[] | [.committedDate, .messageHeadline] | @json"], capture_output=True, text=True)
    rows = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("[")]
    return [(ts(d), h) for d, h in rows if not h.startswith("Merge ")]


def committers(transcripts: dict[str, str], commits: dict[int, list[tuple[float, str]]]) -> dict[int, list[tuple[float, str]]]:
    """PR -> (commit time, session) for each commit whose headline a session's tool call held before it."""
    want: dict[str, list[tuple[float, int]]] = defaultdict(list)  # two commits can share their first words
    for pr, cs in commits.items():
        for at, h in cs:
            want[json.dumps(h)[1:-1][:60]].append((at, pr))
    # The first words of a headline find the line quickly; only then is the line parsed.
    out: dict[int, list[tuple[float, str]]] = defaultdict(list)
    for sid, path in transcripts.items():
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"tool_use"' not in line or "commit" not in line:
                    continue
                for h, made in want.items():
                    if h in line:
                        try:
                            obj = json.loads(line)
                            out_at = ts(obj["timestamp"]) if obj.get("type") == "assistant" else 0.0
                        except (ValueError, KeyError, TypeError):
                            continue
                        for at, pr in made:
                            if -COMMIT_SECONDS <= out_at - at <= 5:
                                out[pr].append((at, sid))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prs", type=int, default=60)
    args = ap.parse_args()
    s = json.loads((state_dir() / "snapshot.json").read_text())
    transcripts = {}
    touches = copies = 0
    for q in s["sessions"]:  # read again, so the eval tests this checkout's parser and not the running server's
        p = Path(q.get("transcript_path") or "")
        if q.get("prs") and p.is_file():
            r = snap.parse_session_file(p)
            q.update(prs=r.prs, pr_touched=r.pr_touched, last_work_at=r.last_work_at)
            transcripts[q["id"]] = str(p)
            q["pr_link_hours"] = r.pr_link_hours
            touches += sum(t for t, _ in r.pr_link_hours.values())
            copies += sum(c for _, c in r.pr_link_hours.values())
    with tempfile.TemporaryDirectory() as tmp:
        log = state_dir() / "log.jsonl"
        (Path(tmp) / "log.jsonl").write_bytes(log.read_bytes() if log.exists() else b"")
        sessions = server.Control(tmp, snapshot=lambda: s).sessions_view()["sessions"]
    by = {x["session_id"]: x for x in sessions}
    prs = sorted({p for x in sessions for p in x["prs"]}, reverse=True)[:args.prs]
    with ThreadPoolExecutor(8) as pool:
        commits = dict(zip(prs, pool.map(commits_of, prs)))
    truth = committers(transcripts, commits)

    def from_(sid: str, ancestor: str) -> bool:
        seen: set[str] = set()
        while sid and sid not in seen:
            if sid == ancestor:
                return True
            seen.add(sid)
            sid = (by.get(sid) or {}).get("handoff_from")
        return False

    count: Counter[str] = Counter()
    for pr in prs:
        got = find(sessions, f"PR {pr}")
        named = [x["session_id"] for x in got["live"]]
        who = [sid for _, sid in sorted(truth.get(pr) or []) if not (by.get(sid) or {}).get("helper")]
        last = who[-1] if who else None
        if not named or got["unsure"] or len(named) > 1:
            kind = "asks"
        elif last is None:
            kind = "sends, committer not found"
        else:
            kind = ("sends, right" if from_(named[0], last) else "sends, to an earlier committer"
                    if any(from_(named[0], x) for x in who) else "sends, WRONG")
        count[kind] += 1
        if kind != "sends, right":
            print(f"PR {pr}: {kind}; named {[by[x].get('tmux') for x in named]}; committer {last}"
                  f" ({(by.get(last) or {}).get('tmux') or 'not live'}); {got['unsure'] or ''}")
        elif len(by[named[0]]["prs"]) > MISC_PRS:
            print(f"PR {pr}: right, and its session touched {len(by[named[0]]['prs'])} PRs")
    # The same question by words: the name of the workstream whose session committed last. One wrong send fails, and so does none at all;
    # how often it asks has no pass mark yet.
    titles = {b["number"]: b.get("title") or "" for b in s.get("bodies") or [] if b.get("kind") == "pr" and b.get("number")}
    words: Counter[str] = Counter()
    asked: set[str] = set()
    for pr in prs:  # newest first, so the first PR of a workstream holds its last commit
        who = [sid for _, sid in sorted(truth.get(pr) or []) if not (by.get(sid) or {}).get("helper")]
        name = (by.get(who[-1]) or {}).get("workstream") if who else None
        if not name or name in asked:
            continue
        asked.add(name)
        got = find(sessions, name, titles)
        named = [x["session_id"] for x in got["live"]]
        kind = ("asks, nobody live" if not named else "asks, several" if len(named) > 1 or got["unsure"]
                else "sends, right" if from_(named[0], who[-1]) else "sends, WRONG")
        words[kind] += 1
        if kind in ("sends, WRONG", "asks, several"):
            print(f"words {name!r}: {kind}; named {[by[x].get('tmux') for x in named]}; committer {who[-1]}")
    judged = sum(count[k] for k in ("sends, right", "sends, to an earlier committer", "sends, WRONG"))
    share = touches / max(touches + copies, 1)
    # A send whose committer was not found proves nothing, so it does not help the floor.
    named_share = judged / max(len(prs), 1)
    checks = {"named_share_ok": named_share >= MIN_NAMED_SHARE,
              "wrong_share_ok": judged > 0 and count["sends, WRONG"] / judged <= MAX_WRONG_SHARE,
              "words_none_wrong_ok": words["sends, WRONG"] == 0,
              "words_some_right_ok": words["sends, right"] > 0,  # all asking: words are of no use, whatever the cause
              "touch_share_ok": share > 0 and server.links_ok(s["sessions"])}
    print(json.dumps({"prs": len(prs), "counts": count, "by_words": words, "named_share": round(named_share, 2), "link_touches": touches, "link_copies": copies,
                      "touch_share": round(share, 3), "checks": checks}, indent=1))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
