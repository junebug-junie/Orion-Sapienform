"""Which live session should hear about this? Answered from the map, with no model call.

Most sessions that linked a PR have handed off or ended, and some hand off and then keep working for a
day. So the owner is the session that touched the PR last, unless another that touched it before still runs
too: then a window that only helped could be the last, and all are named. The work moved on to its successor only when
the handoff came after that touch. Two sessions that both touched it lately are both named. When the last
one to touch it cannot be told, the older ones are only shown, with the reason, and the sender asks.
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime
from typing import Any

MAX_SHOWN = 8
# A session that hands off still writes a closing message, and may link its PR in it.
WRAP_UP_SECONDS = 600.0
# A session that handed off and touched the PR again this close to its successor's touch may own it too.
# Sessions outside the last one's handoff chain are named at any distance.
RIVAL_SECONDS = 7200.0
_PR_RE = re.compile(r"(?:\b(?:pr|pull request)\s*#?|#)\s*(\d+)", re.I)

Session = dict[str, Any]


def ts(value: Any) -> float:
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
                self.next[s["handoff_from"]].append((ts(s.get("handoff_at")), s["session_id"]))

    def live(self, sid: str) -> bool:
        s = self.by_id[sid]
        return s.get("state") != "ended" and bool(s.get("tmux"))  # no pane: it cannot be typed into

    def descends(self, sid: str, ancestor: str) -> bool:
        """The handoffs from `ancestor` lead to `sid`, or it is the same session."""
        seen: set[str] = set()
        while sid in self.by_id and sid not in seen:
            if sid == ancestor:
                return True
            seen.add(sid)
            sid = self.by_id[sid].get("handoff_from") or ""
        return False

    def after(self, sid: str, since: float) -> list[str]:
        """Successors it handed off to after `since`, newest first."""
        return [x for at, x in sorted(self.next.get(sid, []), reverse=True) if at >= since - WRAP_UP_SECONDS]

    def worked_on(self, sid: str) -> bool:
        """It kept working after its last handoff, past the closing message."""
        last = max((at for at, _ in self.next.get(sid, [])), default=0.0)
        return ts(self.by_id[sid].get("last_work_at")) > last + WRAP_UP_SECONDS

    def forward(self, sid: str, seen: frozenset[str] = frozenset()) -> set[str]:
        """The live sessions that carry on from here: the end of the handoff chain, and also a session on
        the way that worked after its handoff and later than the end of the chain did."""
        if sid in seen:
            return set()
        heirs = self.heirs(sid, 0.0, seen)
        if not self.live(sid):
            return heirs
        if not heirs:
            return {sid}
        if not self.by_id[sid].get("last_work_at"):  # it handed off, so it worked: the map lost when. Name both.
            return heirs | {sid}
        # A successor that has just started has done no work the map knows; its handoff counts.
        worked = {x: max(ts(self.by_id[x].get("last_work_at")), ts(self.by_id[x].get("handoff_at")))
                  for x in heirs | {sid}}
        return heirs | {sid} if self.worked_on(sid) and worked[sid] > max(worked[x] for x in heirs) else heirs

    def heirs(self, sid: str, since: float, seen: frozenset[str] = frozenset()) -> set[str]:
        """Where its newest successor since then leads, or the next newest when that one leads nowhere."""
        return next((got for x in self.after(sid, since) if (got := self.forward(x, seen | {sid}))), set())


def _owners(m: _Map, pr: int, own: str | None) -> tuple[set[str], str | None]:
    """(live sessions that may own the PR, why not to send to them without asking)."""
    def touched(sid: str) -> float:
        return ts((m.by_id[sid].get("pr_touched") or {}).get(str(pr)))

    # Helpers (review keep-up runs, background jobs) touch many PRs and own none.
    linked = [x for x, s in m.by_id.items() if pr in (s.get("prs") or []) and not s.get("helper")]
    carried = {x: m.heirs(x, touched(x)) or ({x} if m.live(x) else set()) for x in linked}
    if not any(map(touched, linked)):
        out = set().union(*carried.values())
        return out, "the map does not know who touched it last" if linked else None
    linked.sort(key=touched, reverse=True)
    last, out = linked[0], set()
    why = None
    if not carried[last]:
        s = m.by_id[last]
        why = (f"the session that touched PR #{pr} last ({last}) "
               + ("has ended" if s.get("state") == "ended" else "is not in a cc-* tmux pane"))
    elif own in carried[last]:
        why = f"you touched PR #{pr} last"
    newest = None
    for sid in linked:
        if newest is not None and touched(sid) < newest - RIVAL_SECONDS:
            break
        if carried[sid] - {own}:
            newest = touched(sid) if newest is None else newest
            out |= carried[sid] - {own}
    # A window that only helped (a conflict, a merge) may be the last to touch it. So every session that touched
    # it before and did not hand it to the last one is named too, when its work still runs somewhere else.
    if out:
        out |= set().union(*(carried[x] for x in linked if touched(x) and not m.descends(last, x))) - {own}
    return out, why


def find(sessions: list[Session], query: str, pr_titles: dict[int, str] | None = None,
         skip: frozenset[str] = frozenset(), own: str | None = None) -> dict[str, Any]:
    """{"live": sessions to tell, "ended": matches when nobody live carries them on, "unsure": why the live
    ones may be the wrong ones, or None, "exact": the query is one session's address}. Input order. `own` is the caller, who is never
    named. Words need the map's link and work times too: PR titles are matched, and `forward` reads `last_work_at`."""
    sessions = [s for s in sessions if s["session_id"] not in skip]
    q = query.strip()
    exact = [s for s in sessions if q and q in (s["session_id"], s.get("tmux"))]
    if exact:  # an exact address means that session, not its successor
        return {"live": [s for s in exact if s.get("state") != "ended"],
                "ended": [s for s in exact if s.get("state") == "ended"], "unsure": None, "exact": True}
    prs = sorted({int(n) for n in _PR_RE.findall(q)}
                 | {int(w) for w in _PR_RE.sub(" ", q).split() if w.isdigit() and len(w) >= 3})
    words = [w for w in _PR_RE.sub(" ", q).lower().split() if not (w.isdigit() and len(w) >= 3)]

    def has_words(sid: str) -> bool:
        s = m.by_id[sid]
        titles = [(pr_titles or {}).get(p) for p in {*(s.get("prs") or []), *prs}]
        hay = " ".join(str(x) for x in (s.get("title"), s.get("workstream"), s.get("cwd"), s.get("tmux"), *titles)
                       if x).lower()
        return all(w in hay for w in words)

    m = _Map(sessions)
    why = None
    if prs:
        # The owner comes first and the words only narrow it down: a word must never bring back an older owner.
        hits = [x for x, s in m.by_id.items() if set(prs) & set(s.get("prs") or [])]
        each = [_owners(m, p, own) for p in prs]
        why = next((w for _, w in each if w), None)
        found = set.intersection(*(o for o, _ in each))
        if len(prs) > 1 and any(o for o, _ in each):
            # A second PR must not settle a doubt about the first: a window that helped on one may own the other.
            if not found or any(len(o) > 1 for o, _ in each):
                why = why or ("one of those PRs may have more than one owner" if found else
                              "no single session owns all of those PRs")
                found = set().union(*(o for o, _ in each))
        named = {x for x in found if has_words(x)}
        if found and not named:
            why = why or "the words do not fit the session that owns the PR"
        found = named or found
    else:
        hits = [x for x in m.by_id if words and has_words(x)]
        found = set().union(*map(m.forward, hits)) - {own}
    return {"live": [s for s in sessions if s["session_id"] in found],
            "ended": [m.by_id[x] for x in hits if not m.live(x) and x != own] if not found or why else [],
            "unsure": why, "exact": False}


def render(s: Session) -> str:
    """One short line per session, so a supervisor reads tens of tokens and not the whole list."""
    prs = ", ".join(f"PR #{p}" for p in (s.get("prs") or [])[-4:]) or "no PR"
    worked = str(s.get("last_work_at") or "?")[:16].replace("T", " ")
    return (f"{s.get('tmux') or s['session_id']} | {s.get('state')} | last worked {worked} UTC | "
            f"{s.get('workstream') or '?'} | {prs} | {s.get('title') or ''}")
