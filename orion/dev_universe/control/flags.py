"""Flags for Prime, and Prime's digest. Both are plain functions of the log: no model call.

Flags (each raised once per cause; same_file at most once per file and pair per 10 minutes):

- same_file: two different live sessions edited the same file within 60 s. Same absolute
  path means one checkout (mode clobber); same repo path in two worktrees means a later
  merge conflict (mode merge). Two sessions in one handoff lineage (a predecessor and its
  successor) are one line of work, so they are never flagged.
- blocked: a session ran `scripts/universe blocked "<reason>"`.
- scope_change: a session ran `scripts/universe scope "<scope>"`.
- tangent_parked: a handoff parked a new tangent.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from orion.dev_universe.control.log import ts_of

SAME_FILE_SECONDS = 60.0
# The same file and pair of sessions is flagged again only after this many seconds.
SAME_FILE_REFLAG_SECONDS = 600.0


def same_file_flags(edits: Iterable[dict], live_ids: set[str] | None = None,
                    window: float = SAME_FILE_SECONDS, lineages: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Candidate same_file flags from edit events. live_ids None: liveness unknown, keep all.
    lineages: session id -> handoff lineage; two sessions in one lineage are not flagged."""
    lineages = lineages or {}
    groups: dict[str, list[tuple[float, dict]]] = defaultdict(list)
    for ev in edits:
        if ev.get("kind") != "edit":
            continue
        sid, path = ev.get("session_id"), ev.get("path")
        t = ts_of(ev)
        if not isinstance(sid, str) or not isinstance(path, str) or t is None:
            continue
        if live_ids is not None and sid not in live_ids:
            continue
        key = ev.get("repo_path") or path
        groups[key].append((t, ev))
    out: dict[str, dict[str, Any]] = {}
    for key, items in groups.items():
        items.sort(key=lambda x: x[0])
        for i, (ti, a) in enumerate(items):
            for tj, b in items[i + 1:]:
                if tj - ti > window:
                    break
                if a["session_id"] == b["session_id"]:
                    continue
                la, lb = lineages.get(a["session_id"]), lineages.get(b["session_id"])
                if la is not None and la == lb:
                    continue
                if a["path"] == b["path"]:
                    mode = "clobber"
                elif a.get("worktree") and b.get("worktree") and a.get("worktree") != b.get("worktree"):
                    mode = "merge"
                else:
                    continue
                sessions = sorted({a["session_id"], b["session_id"]})
                cause = f"same_file:{mode}:{key}:{','.join(sessions)}"
                if cause not in out:
                    paths = sorted({a["path"], b["path"]})
                    out[cause] = {"flag": "same_file", "cause": cause, "mode": mode, "repo_path": key,
                                  "paths": paths, "sessions": sessions, "seconds_apart": round(tj - ti, 1)}
    return [out[c] for c in sorted(out)]


def event_flags(events: Iterable[dict]) -> list[dict[str, Any]]:
    out = []
    for ev in events:
        kind = ev.get("kind")
        if kind in ("blocked", "scope_change"):
            text = ev.get("reason") if kind == "blocked" else ev.get("scope")
            out.append({"flag": kind, "cause": f"{kind}:{ev.get('id')}", "sessions": [ev.get("session_id")],
                        "text": text})
        elif kind == "tangent_parked":
            out.append({"flag": "tangent_parked", "cause": f"tangent_parked:{ev.get('tangent_id')}",
                        "sessions": [ev.get("session_id")], "tangent_id": ev.get("tangent_id"),
                        "text": ev.get("title")})
    return out


def new_flags(events: list[dict], *, live_ids: set[str] | None, raised: dict[str, float], now: float,
              lineages: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Flags not raised before. raised: cause -> when it was last raised (updated here).
    A same_file cause may be raised again after SAME_FILE_REFLAG_SECONDS; other causes never.
    events: the recent log (edits and others)."""
    found = same_file_flags(events, live_ids, lineages=lineages) + event_flags(events)
    out = []
    for f in found:
        last = raised.get(f["cause"])
        if last is not None and (f["flag"] != "same_file" or now - last < SAME_FILE_REFLAG_SECONDS):
            continue
        raised[f["cause"]] = now
        out.append(f)
    return out


def raised_causes(events: Iterable[dict]) -> dict[str, float]:
    """cause -> when it was last raised, from logged flag events."""
    out: dict[str, float] = {}
    for e in events:
        if e.get("kind") == "flag" and isinstance(e.get("cause"), str):
            out[e["cause"]] = max(out.get(e["cause"], 0.0), ts_of(e) or 0.0)
    return out


def digest(*, since: int, cursor: int, new_events: list[dict], tangents: dict[str, dict],
           sessions: list[dict], all_events: list[dict] | None = None) -> dict[str, Any]:
    """What changed since the cursor. Deterministic: same input, same output.
    sessions: [{session_id, state, prs?, title?}] (live sessions with their snapshot facts)."""
    handoffs = [{k: e.get(k) for k in ("at", "lineage", "from_session", "spawn_id", "page_path", "budget_kind",
                                       "prompts", "context_tokens", "context_share", "window", "reason", "context_latched",
                                       "machine_prompts", "parked", "seconded")}
                for e in new_events if e.get("kind") == "handoff"]
    parked_ids = [e["tangent_id"] for e in new_events if e.get("kind") == "tangent_parked" and e.get("tangent_id")]
    resolved_ids = [e["tangent_id"] for e in new_events if e.get("kind") == "tangent_resolved" and e.get("tangent_id")]

    def tangent_view(tid: str) -> dict[str, Any] | None:
        t = tangents.get(tid)
        if t is None:
            return None
        return {"id": t["id"], "title": t["title"], "parent": t["parent"], "parked_by": t["parked_by"],
                "status": t["status"], "resolution": t["resolution"]}

    flags_open = [{k: e.get(k) for k in ("at", "flag", "cause", "mode", "repo_path", "paths", "sessions", "text",
                                         "tangent_id", "spawn_id", "tmux", "lost_after_byte") if e.get(k) is not None}
                  for e in new_events if e.get("kind") == "flag"]
    blocked = [{"session_id": e.get("session_id"), "reason": e.get("reason"), "at": e.get("at")}
               for e in new_events if e.get("kind") == "blocked"]
    scopes = [{"session_id": e.get("session_id"), "scope": e.get("scope"), "at": e.get("at")}
              for e in new_events if e.get("kind") == "scope_change"]
    # A session may retry every turn: one line per (session, worktree, reason), with a count and the last time.
    refused_by: dict[tuple, dict[str, Any]] = {}
    for e in new_events:
        if e.get("kind") != "handoff_refused":
            continue
        key = (e.get("from_session"), e.get("worktree"), e.get("reason"))
        r = refused_by.setdefault(key, {"lineage": e.get("lineage"), "from_session": key[0], "worktree": key[1],
                                        "reason": key[2], "count": 0})
        r["count"] += 1
        r["at"] = e.get("at")
    refused = list(refused_by.values())
    messages = [{"to": e.get("to_session"), "actor": e.get("actor"), "at": e.get("at"), "text": e.get("text")}
                for e in new_events if e.get("kind") in ("message_sent", "message_delivered")]
    by_state: dict[str, list[str]] = defaultdict(list)
    pr_sessions: dict[int, set[str]] = defaultdict(set)
    for s in sessions:
        sid = s.get("session_id")
        if not isinstance(sid, str):
            continue
        by_state[str(s.get("state") or "unknown")].append(sid)
        for pr in s.get("prs") or []:
            if isinstance(pr, int):
                pr_sessions[pr].add(sid)
    shared_prs = [{"pr": pr, "sessions": sorted(ss)} for pr, ss in sorted(pr_sessions.items()) if len(ss) > 1]
    open_count = sum(1 for t in tangents.values() if t["status"] == "open")
    return {
        "since": since, "cursor": cursor,
        "handoffs": handoffs,
        "handoffs_refused": refused,
        "tangents_new": [v for v in (tangent_view(t) for t in parked_ids) if v],
        "tangents_resolved": [v for v in (tangent_view(t) for t in resolved_ids) if v],
        "flags_open": flags_open,
        "blocked": blocked,
        "scope_changes": scopes,
        "messages": messages,
        "sessions_by_state": {k: sorted(v) for k, v in sorted(by_state.items())},
        "shared_prs": shared_prs,
        "counts": {"events": len(new_events), "handoffs": len(handoffs), "flags": len(flags_open),
                   "tangents_open": open_count},
    }


def render_digest(d: dict[str, Any]) -> str:
    """The digest as short plain lines, for `scripts/universe digest`."""
    lines = [f"digest since {d['since']} -> cursor {d['cursor']} ({d['counts']['events']} events)"]
    for h in d["handoffs"]:
        tokens = h.get("context_tokens")  # the share is of a guessed window, so it is not shown here
        context = f"{tokens:,} tokens" if isinstance(tokens, int) else "size not recorded"
        lines.append(f"handoff: {h.get('from_session')} -> spawn {h.get('spawn_id')} (lineage {h.get('lineage')}, "
                     f"{h.get('budget_kind')}, {h.get('prompts')} prompts, context {context})")
    for r in d.get("handoffs_refused") or []:
        times = f" x{r['count']}" if (r.get("count") or 1) > 1 else ""
        lines.append(f"handoff refused{times}: {r.get('from_session')} (lineage {r.get('lineage')}): {r.get('reason')}")
    for f in d["flags_open"]:
        who = ", ".join(s for s in f.get("sessions") or [] if s)
        extra = f.get("repo_path") or f.get("text") or ""
        lines.append(f"flag {f.get('flag')}{' ' + f['mode'] if f.get('mode') else ''}: {who} {extra}".rstrip())
    for b in d["blocked"]:
        lines.append(f"blocked: {b['session_id']}: {b['reason']}")
    for s in d["scope_changes"]:
        lines.append(f"scope: {s['session_id']}: {s['scope']}")
    for t in d["tangents_new"]:
        lines.append(f"tangent new: {t['id']} {t['title']} (parked by {', '.join(t['parked_by'])})")
    for t in d["tangents_resolved"]:
        r = t.get("resolution") or {}
        lines.append(f"tangent resolved: {t['id']} {r.get('how')} {r.get('ref')}")
    for p in d["shared_prs"]:
        lines.append(f"shared PR #{p['pr']}: {', '.join(p['sessions'])}")
    for state, ids in d["sessions_by_state"].items():
        lines.append(f"live sessions, Claude status {state}: {len(ids)} ({', '.join(i[:8] for i in ids)})")
    lines.append(f"open tangents: {d['counts']['tangents_open']}")
    return "\n".join(lines)
