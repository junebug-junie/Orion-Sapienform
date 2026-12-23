"""Which live session should hear about this? Answered from the map, with no model call.

Most sessions that linked a PR have handed off or ended, and some hand off and then keep working for a
day. So the owner is the session that touched the PR last. The work moved on to its successor only when
the handoff came after that touch. Two sessions that both touched it lately are both named, and the
sender asks.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime
from typing import Any

MAX_SHOWN = 8
# A session that hands off still writes a closing message, and may link its PR in it.
WRAP_UP_SECONDS = 600.0
# Another session that touched the PR this close to the last touch may own it too.
RIVAL_SECONDS = 7200.0
_PR_RE = re.compile(r"(?:\b(?:pr|pull request)\s*#?|#)\s*(\d+)", re.I)

Session = dict[str, Any]


def _ts(value: Any) -> float:
    """Seconds since 1970 from a number or an ISO string; 0 when unknown."""
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


class _Map:
    def __init__(self, sessions: list[Session]):
        self.by_id = {s["session_id"]: s for s in sessions}
        self.next: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for s in sessions:
            if s.get("handoff_from"):
                self.next[s["handoff_from"]].append((_ts(s.get("handoff_at")), s["session_id"]))

    def live(self, sid: str) -> bool:
        s = self.by_id[sid]
        return s.get("state") != "ended" and bool(s.get("tmux"))  # no pane: it cannot be typed into

    def after(self, sid: str, since: float) -> list[str]:
        """Successors it handed off to after `since`, newest first."""
        return [x for at, x in sorted(self.next.get(sid, []), reverse=True) if at >= since - WRAP_UP_SECONDS]

    def worked_on(self, sid: str) -> bool:
        """It kept working after its last handoff, past the closing message."""
        last = max((at for at, _ in self.next.get(sid, [])), default=0.0)
        return _ts(self.by_id[sid].get("last_work_at")) > last + WRAP_UP_SECONDS

    def forward(self, sid: str, seen: frozenset[str] = frozenset()) -> str | None:
        """The live session that carries on from here: itself, or the newest successor that leads to one."""
        if sid in seen:
            return None
        if self.live(sid) and (not self.next.get(sid) or self.worked_on(sid)):
            return sid
        for x in self.after(sid, 0.0):
            got = self.forward(x, seen | {sid})
            if got:
                return got
        return sid if self.live(sid) else None


def _owners(m: _Map, pr: int, linked: list[str]) -> set[str]:
    def touched(sid: str) -> float:
        return _ts((m.by_id[sid].get("pr_touched") or {}).get(str(pr)))

    def carried(sid: str) -> str | None:
        for x in m.after(sid, touched(sid)):
            got = m.forward(x, frozenset({sid}))
            if got:
                return got
        return sid if m.live(sid) else None

    if not any(touched(x) for x in linked):  # a snapshot without touch times: name everyone, and ask
        return {got for got in map(carried, linked) if got}
    newest: float | None = None
    out: set[str] = set()
    for sid in sorted(linked, key=touched, reverse=True):
        if newest is not None and touched(sid) < newest - RIVAL_SECONDS:
            break
        got = carried(sid)
        if got:
            newest = touched(sid) if newest is None else newest
            out.add(got)
    return out


def find(sessions: list[Session], query: str, pr_titles: dict[int, str] | None = None,
         skip: frozenset[str] = frozenset()) -> dict[str, list[Session]]:
    """{"live": sessions to tell, "ended": matches when nobody live carries them on}. Input order."""
    sessions = [s for s in sessions if s["session_id"] not in skip]
    q = query.strip()
    exact = [s for s in sessions if q and q in (s["session_id"], s.get("tmux"))]
    if exact:  # an exact address means that session, not its successor
        return {"live": [s for s in exact if s.get("state") != "ended"],
                "ended": [s for s in exact if s.get("state") == "ended"]}
    prs = {int(n) for n in _PR_RE.findall(q)}
    words = _PR_RE.sub(" ", q).lower().split()
    prs |= {int(w) for w in words if w.isdigit() and len(w) >= 3}
    words = [w for w in words if not (w.isdigit() and len(w) >= 3)]
    if not prs and not words:
        return {"live": [], "ended": []}

    def hit(s: Session) -> bool:
        has = [p for p in s.get("prs") or [] if isinstance(p, int)]
        hay = " ".join(str(x) for x in (s.get("title"), s.get("workstream"), s.get("cwd"), s.get("tmux"),
                                        *((pr_titles or {}).get(p) for p in has)) if x).lower()
        return prs <= set(has) and all(w in hay for w in words)

    m = _Map(sessions)
    hits = [s["session_id"] for s in sessions if hit(s)]
    if prs:
        found = set.intersection(*(_owners(m, p, hits) for p in prs)) if hits else set()
    else:
        found = {got for got in map(m.forward, hits) if got}
    return {"live": [s for s in sessions if s["session_id"] in found],
            "ended": [] if found else [m.by_id[x] for x in hits if not m.live(x)]}


def render(s: Session) -> str:
    """One short line per session, so a supervisor reads tens of tokens and not the whole list."""
    prs = ", ".join(f"PR #{p}" for p in (s.get("prs") or [])[-4:]) or "no PR"
    worked = str(s.get("last_work_at") or "?")[:16].replace("T", " ")
    return (f"{s.get('tmux') or s['session_id']} | {s.get('state')} | last worked {worked} UTC | "
            f"{s.get('workstream') or '?'} | {prs} | {s.get('title') or ''}")
