"""How often would the words of conversation threads stop a text of Orion's that is fine to post? (Orion's review of PR #6037, question 7.)

The guard for GitHub (orion/memory/mesh_edge.py, ``public_hits``) also reads the titles, quotes and raw answers that threads keep, from six words
up. This builds that part of the guard alone from saved runs of the keeper, and asks it about comments that Orion really posted. Those are
public, so each refusal is a false one or an old leak. It prints counts and links to public comments, **never the words of a thread**.

    python -m orion.memory.evals.thread_words_refusal_eval --runs ~/.orion/chat-threads-replay/fixture

``--runs`` is a folder of run-*.json files (scripts/chat_threads_replay.py). The invented days are in fixture/. They share few subjects with
Orion's public work, so a zero there is a floor and not the rate of real use. **Run it again on the three real days before the block goes on.**

Stop rule: more than 1 comment in 200 refused, and the switch stays off until MIN_WORDS for threads is raised or titles are left out.

**After the switch-on it runs by itself** (scripts/install_thread_words_rate_cron.sh, looked at once a day):

    python -m orion.memory.evals.thread_words_refusal_eval --live --if-grown --notify

``--live`` reads the words from the database with the guard's own two queries. The words never expire, so the guard only grows: ``--if-grown`` measures
again when there are twice as many guarded phrases as at the last measurement, or after 30 days. ``--notify`` sends Juniper one card when the rate is
above the limit, and one a month while the measurement itself fails. Keep ``--before``: later comments went through this guard, so they would count as fine by construction.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from orion.memory.mesh_edge import SHINGLE_WORDS, THREAD_MEMORY_SQL, THREAD_WORDS_SQL, MeshEdgeGuard, chat_guard
from orion.memory.threads.private import write_private
from orion.memory.threads.source import Fetch, host_fetch

LOGINS = ("orion-sapienform", "orion-claude-bot[bot]")
STOP_ABOVE = 1 / 200
REPO = "junebug-junie/Orion-Sapienform"
STATE = Path.home() / ".orion" / "chat-threads" / "refusal-rate.json"      # counts and dates only
AGAIN_AFTER = timedelta(days=30)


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


def live_guard(fetch: Fetch) -> MeshEdgeGuard:
    return chat_guard([], [], [str(r["text"] or "") for sql in (THREAD_WORDS_SQL, THREAD_MEMORY_SQL) for r in fetch(sql)])


def due(state: dict[str, Any], phrases: int, now: datetime) -> bool:
    if not state.get("at"):
        return True
    return phrases >= 2 * int(state["phrases"]) or now - datetime.fromisoformat(state["at"]) >= AGAIN_AFTER


def send_card(message: str) -> bool:
    from orion.notify.client import NotifyClient

    client = NotifyClient(os.getenv("NOTIFY_BASE_URL", "http://localhost:7140"), api_token=os.getenv("NOTIFY_API_TOKEN"), timeout=10)
    return client.attention_request(message, severity="warning", context={"source_service": "thread_words_refusal_eval", "reason": "thread_words_refusal_rate"}).ok


def measure(guard: MeshEdgeGuard, comments: list[tuple[str, str]]) -> tuple[int, float]:
    hits = refused(guard, comments)
    rate = len(hits) / len(comments)
    print(f"guarded phrases {len(guard.phrases)}  runs of {SHINGLE_WORDS} words {len(guard.shingles)}")
    print(f"comments {len(comments)}  refused {len(hits)}  ({rate:.2%}; the limit is {STOP_ABOVE:.2%})")
    for url, words, kind in hits:
        print(f"  {url}  {words} words, {kind}")
    print("PASS" if rate <= STOP_ABOVE else "NOT PASSED")
    return len(hits), rate


def run_live(*, if_grown: bool, comments: Callable[[], list[tuple[str, str]]], fetch: Fetch, state_file: Path = STATE,
             card: Optional[Callable[[str], bool]] = None, now: Optional[datetime] = None) -> int:
    """0: fine, or nothing to do. 1: above the limit. 2: could not be measured. A card that was not taken is tried again on the next run."""
    now = now or datetime.now(timezone.utc)
    try:
        state = json.loads(state_file.read_text())
    except (OSError, ValueError):
        state = {}
    try:
        guard = live_guard(fetch)
        if not guard.phrases:
            print("no guarded thread words yet")
            return 0
        if if_grown and not due(state, len(guard.phrases), now):
            print(f"not due: {len(guard.phrases)} guarded phrases, {state['phrases']} when it was measured on {state['at'][:10]}")
            return 0
        said = comments()
        if not said:
            raise RuntimeError("no comments to compare with")
        hits, rate = measure(guard, said)
    except Exception as exc:  # noqa: BLE001 -- the kind only: a database error can quote a row
        print(f"NOT MEASURED: {type(exc).__name__}")
        told = state.get("failure_told_at")
        if card and (not told or now - datetime.fromisoformat(told) >= AGAIN_AFTER) and card("How often conversation threads would stop a harmless post of Orion's could not be measured "
                                                      f"({type(exc).__name__}). Recommendation: have an agent look at logs/orion-thread-words-rate.log."):
            write_private(state_file, json.dumps({**state, "failure_told_at": now.isoformat()}), folder=state_file.parent)
        return 2
    above = rate > STOP_ABOVE
    if above and not card:
        print("no card was asked for (--notify), so this is not remembered and the daily run measures it again")
        return 1
    if above and not card(f"The words of conversation threads would stop {hits} of {len(said)} harmless GitHub comments of Orion's ({rate:.2%}; the limit is "
                                   f"{STOP_ABOVE:.2%}). Nothing leaked: posts are held that need not be. Recommendation: count a thread's words from eight in a "
                                   "row, not six (chat_guard in orion/memory/mesh_edge.py)."):
        print("the card was not taken, so this runs again next time")
        return 1
    write_private(state_file, json.dumps({"phrases": len(guard.phrases), "at": now.isoformat(), "comments": len(said), "refused": hits}), folder=state_file.parent)
    return int(above)


def main() -> int:
    ap = argparse.ArgumentParser()
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--runs", type=Path, help="a folder of run-*.json files")
    where.add_argument("--live", action="store_true", help="the words that are in the database now")
    ap.add_argument("--if-grown", action="store_true", help="with --live: only when the guarded phrases doubled, or after 30 days")
    ap.add_argument("--notify", action="store_true", help="with --live: a card to Juniper when it is above the limit or can not be measured")
    ap.add_argument("--before", default="2026-12-25", help="only comments from before this day")
    ap.add_argument("--repo", default=REPO)
    args = ap.parse_args()
    if args.live:
        return run_live(if_grown=args.if_grown, comments=lambda: fetch(args.before, args.repo), fetch=host_fetch(), card=send_card if args.notify else None)
    if args.if_grown or args.notify:
        ap.error("--if-grown and --notify need --live")
    files = sorted(args.runs.expanduser().rglob("run-*.json"))
    if not files:
        print(f"no run-*.json in {args.runs}")
        return 2
    guard, comments = guard_of(files), fetch(args.before, args.repo)
    if not comments or not guard.phrases:
        print(f"nothing to compare: {len(comments)} comments, {len(guard.phrases)} guarded phrases")
        return 2
    print(f"runs {len(files)}")
    return int(measure(guard, comments)[1] > STOP_ABOVE)


if __name__ == "__main__":
    sys.exit(main())
