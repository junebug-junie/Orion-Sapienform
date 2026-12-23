"""Which live session should hear about this? Answered from the map, with no model call.

A PR belongs to every session that linked it, and most of those have handed off or ended. The
session that owns the work now is at the end of the handoff chain, so a match is followed forward to
the newest live session of its chain. Checked on 2026-12-23: of the 60 newest PRs, 56 led to exactly
one live session, 3 to two and 1 to none. In 15 of the 56, no live session had linked the PR itself.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

MAX_SHOWN = 8


def _terms(query: str) -> list[str]:
    q = re.sub(r"\b(?:pr|pull request)\s*#?\s*(?=\d)", " ", query.lower())
    return q.replace("#", " ").split()


def _hit(session: dict[str, Any], terms: list[str], pr_titles: dict[int, str]) -> bool:
    """Every term must match: a number of 3 or more digits is a PR number, a word is part of a name."""
    prs = [p for p in session.get("prs") or [] if isinstance(p, int)]
    hay = " ".join(str(x) for x in (session.get("title"), session.get("workstream"), session.get("cwd"),
                                    session.get("tmux"), *(pr_titles.get(p) for p in prs)) if x).lower()
    return all(int(t) in prs if t.isdigit() and len(t) >= 3 else t in hay for t in terms)


def find(sessions: list[dict[str, Any]], query: str, pr_titles: dict[int, str] | None = None) -> dict[str, Any]:
    """{"live": sessions to tell, "ended": matches with nobody live after them, newest handoff only}."""
    by_id = {s["session_id"]: s for s in sessions}
    q = query.strip()
    for s in sessions:  # an exact address means that session, not its successor
        if q and q in (s["session_id"], s.get("tmux")):
            return {"live": [s], "ended": []} if s.get("state") != "ended" else {"live": [], "ended": [s]}
    terms = _terms(q)
    if not terms:
        return {"live": [], "ended": []}
    after: dict[str, list[str]] = defaultdict(list)
    for s in sessions:
        if s.get("handoff_from"):
            after[s["handoff_from"]].append(s["session_id"])

    def later(sid: str) -> set[str]:
        seen: set[str] = set()
        todo = list(after.get(sid, []))
        while todo:
            x = todo.pop()
            if x not in seen and x != sid:
                seen.add(x)
                todo += after.get(x, [])
        return seen

    def is_live(sid: str) -> bool:
        return by_id[sid].get("state") != "ended"

    live: dict[str, dict[str, Any]] = {}
    ended: dict[str, dict[str, Any]] = {}
    for s in sessions:
        if not _hit(s, terms, pr_titles or {}):
            continue
        chain = {s["session_id"]} | later(s["session_id"])
        up = {x for x in chain if is_live(x)}
        for x in up:
            if not (later(x) & up):
                live[x] = by_id[x]
        if not up:
            for x in chain:
                if not later(x):
                    ended[x] = by_id[x]
    return {"live": list(live.values()), "ended": [] if live else list(ended.values())}


def render(s: dict[str, Any]) -> str:
    """One short line per session, so a supervisor reads tens of tokens and not the whole list."""
    prs = ", ".join(f"PR #{p}" for p in (s.get("prs") or [])[-4:]) or "no PR"
    return f"{s.get('tmux') or s['session_id']} | {s.get('state')} | {s.get('workstream') or '?'} | {prs} | {s.get('title') or ''}"
