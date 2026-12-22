"""Tangents: ideas a session had but did not build.

A reducer folds three log events into the current state:

- tangent_parked   {tangent_id, title, parent?, lineage?, source?}  a new idea (or sub-idea)
- tangent_seconded {tangent_id, lineage?, source?}                  another session parked the same id
- tangent_resolved {tangent_id, how, ref}                           built (PR), filed (issue) or killed (reason)

Matching is by id only, never by similar words. A tangent leaves the map only through a
resolve. When a parent is resolved, its open sub-ideas stay open and lose the parent.
"""

from __future__ import annotations

import re
import secrets
from typing import Any, Callable, Iterable

TANGENT_ID_RE = re.compile(r"^t-[0-9a-f]{6}$")
HOWS = ("built", "filed", "killed")


def new_id(existing: Iterable[str], rand: Callable[[int], str] = secrets.token_hex) -> str:
    taken = set(existing)
    for _ in range(100):
        tid = f"t-{rand(3)}"
        if tid not in taken:
            return tid
    raise RuntimeError("no free tangent id")


def check_resolution(how: Any, ref: Any) -> tuple[str, Any]:
    """(how, ref) normalized, or ValueError with the reason. built and filed need a positive
    number (PR, issue); killed needs a non-empty reason."""
    if how not in HOWS:
        raise ValueError("resolve needs one of --built <PR number>, --filed <issue number>, --killed \"<reason>\"")
    if how in ("built", "filed"):
        if isinstance(ref, bool):
            raise ValueError(f"--{how} needs a number")
        try:
            n = int(str(ref).strip().lstrip("#"))
        except (TypeError, ValueError):
            raise ValueError(f"--{how} needs a number, got {ref!r}") from None
        if n <= 0:
            raise ValueError(f"--{how} needs a positive number")
        return how, n
    reason = ref.strip() if isinstance(ref, str) else ""
    if not reason:
        raise ValueError("--killed needs a reason; an empty reason is refused")
    return how, reason


def _source(ev: dict) -> str | None:
    src = ev.get("source")
    return src if isinstance(src, str) and src else None


def reduce(events: Iterable[dict]) -> dict[str, dict[str, Any]]:
    """id -> {id, title, parent, parked_by[], sources[], lineages[], status, resolution, parked_at}."""
    state: dict[str, dict[str, Any]] = {}
    for ev in events:
        apply(state, ev)
    return state


def apply(state: dict[str, dict[str, Any]], ev: dict) -> None:
    """Fold one event into state, in place. reduce() is apply() over a list; the control
    plane's cached fold (control/fold.py) calls it one new event at a time."""
    kind = ev.get("kind")
    tid = ev.get("tangent_id")
    if not isinstance(tid, str) or not TANGENT_ID_RE.match(tid):
        return
    sid = ev.get("session_id")
    lineage = ev.get("lineage")
    if kind == "tangent_parked":
        if tid in state:
            return
        parent = ev.get("parent")
        if not (isinstance(parent, str) and parent in state and state[parent]["status"] == "open"):
            parent = None
        state[tid] = {"id": tid, "title": str(ev.get("title") or ""), "parent": parent,
                      "parked_by": [sid] if isinstance(sid, str) else [],
                      "sources": [s for s in [_source(ev)] if s],
                      "lineages": [lineage] if isinstance(lineage, str) else [],
                      "status": "open", "resolution": None, "parked_at": ev.get("at")}
    elif kind == "tangent_seconded":
        t = state.get(tid)
        if t is None or t["status"] != "open":
            return
        if isinstance(sid, str) and sid not in t["parked_by"]:
            t["parked_by"].append(sid)
        src = _source(ev)
        if src and src not in t["sources"]:
            t["sources"].append(src)
        if isinstance(lineage, str) and lineage not in t["lineages"]:
            t["lineages"].append(lineage)
    elif kind == "tangent_resolved":
        t = state.get(tid)
        if t is None or t["status"] != "open":
            return
        try:
            how, ref = check_resolution(ev.get("how"), ev.get("ref"))
        except ValueError:
            return
        t["status"] = "resolved"
        t["resolution"] = {"how": how, "ref": ref, "by": ev.get("actor"), "at": ev.get("at")}
        for child in state.values():
            if child["parent"] == tid and child["status"] == "open":
                child["parent"] = None


def open_tangents(state: dict[str, dict[str, Any]], lineage: str | None = None) -> list[dict[str, Any]]:
    out = [t for t in state.values() if t["status"] == "open" and (lineage is None or lineage in t["lineages"])]
    return sorted(out, key=lambda t: (t.get("parked_at") or "", t["id"]))
