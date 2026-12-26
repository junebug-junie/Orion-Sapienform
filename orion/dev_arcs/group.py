"""Group GitHub PRs and universe sessions under design specs."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from orion.session_threads.pr_message import SPEC_GLOB_RE

WINDOW_DAYS = 7
MAIN_ARCS_CAP = 12
DENVER = ZoneInfo("America/Denver")


def spec_paths_of(paths: list[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        if SPEC_GLOB_RE.match(p) and p not in out:
            out.append(p)
    return out


def _source_ok(sources: dict[str, Any] | None, name: str) -> bool:
    src = (sources or {}).get(name)
    if not isinstance(src, dict):
        return False
    return str(src.get("status") or "") == "ok"


def arc_status(prs: list[dict[str, Any]]) -> str:
    if not prs:
        return "spec only"
    states = {str(p.get("state") or "") for p in prs}
    merged = "merged" in states
    openish = bool(states & {"draft", "open"})
    if merged and openish:
        return "partly landed"
    if merged:
        return "landed"
    if states == {"draft"}:
        return "draft"
    return "open"


def _left(prs: list[dict[str, Any]], sessions: list[dict[str, Any]], *,
          github_ok: bool = True, universe_ok: bool = True, cut: list[int] | None = None,
          unread: list[int] | None = None, partial: int = 0) -> list[str]:
    left: list[str] = []
    if github_ok:
        for p in prs:
            if p.get("state") == "draft":
                left.append(f"draft PR #{p['number']}")
            elif p.get("state") == "open":
                left.append(f"open PR #{p['number']}")
    if universe_ok:
        for s in sessions:
            if s.get("running"):
                left.append(f"session running: {s.get('title') or s.get('id')}")
    if github_ok:
        left.extend(f"PR #{n} file list cut" for n in cut or [])
        left.extend(f"PR #{n} file list unread" for n in unread or [])
        if not cut and not unread and all(p.get("state") == "merged" for p in prs):
            if partial:  # a list nobody linked here may still hold this spec: say so on the arc itself
                left.append(("" if prs else "no PR seen, ") + f"{partial} PR file list(s) unread or cut")
            elif not prs:
                left.append("no PR yet")
    return left


def _activity(arc: dict[str, Any]) -> str:
    times = [p.get("updated_at") or p.get("merged_at") or "" for p in arc["prs"]]
    times += [s.get("last_at") or "" for s in arc["sessions"]]
    return max(times) if times else ""


def build_payload(*, day: str, prs: list[dict[str, Any]], sessions: list[dict[str, Any]],
                  sources: dict[str, Any]) -> dict[str, Any]:
    arcs: dict[str, dict[str, Any]] = {}

    def arc(spec: str) -> dict[str, Any]:
        return arcs.setdefault(spec, {"spec": spec, "prs": [], "sessions": [], "shared_with": []})

    no_spec_prs: list[dict[str, Any]] = []
    pr_specs: dict[int, list[str]] = {}
    for pr in prs:
        specs = spec_paths_of(list(pr.get("files") or []))
        pr_specs[int(pr["number"])] = specs
        slim = {k: pr[k] for k in (
            "number", "title", "state", "merged_at", "updated_at", "files_cut", "files_unread",
        ) if k in pr}
        if not specs:
            no_spec_prs.append(slim)
            continue
        for spec in specs:
            arc(spec)["prs"].append(slim)
            others = [s for s in specs if s != spec]
            for other in others:
                if other not in arc(spec)["shared_with"]:
                    arc(spec)["shared_with"].append(other)

    unmatched: list[dict[str, Any]] = []
    no_spec_sessions: list[dict[str, Any]] = []
    for sess in sessions:
        slim = {k: sess.get(k) for k in
                ("id", "title", "source", "headless", "running", "worktree", "branch", "prs", "last_at")}
        if sess.get("running_unknown"):
            slim["running_unknown"] = True
        specs = spec_paths_of(list(sess.get("specs") or []))
        linked = [n for n in (sess.get("prs") or []) if isinstance(n, int)]
        joined: list[str] = []
        for spec in specs:
            joined.append(spec)
        for n in linked:
            for spec in pr_specs.get(n) or []:
                if spec not in joined:
                    joined.append(spec)
        if joined:
            for spec in joined:
                arc(spec)["sessions"].append(slim)
            continue
        if any(n in {p["number"] for p in no_spec_prs} for n in linked):
            no_spec_sessions.append(slim)
            continue
        unmatched.append(slim)

    github_ok = _source_ok(sources, "github")
    universe_ok = _source_ok(sources, "universe")
    cut_prs = {int(p["number"]) for p in prs if p.get("files_cut")}
    unread_prs = {int(p["number"]) for p in prs if p.get("files_unread")}
    built = []
    for spec, raw in arcs.items():
        # A session here links a PR whose file list was cut or unread: that PR may carry this spec, so do not
        # deny it. With no PR at all, any such file list may be the missing one. An arc whose read PRs are all
        # merged stays landed when nothing links it to such a PR: `left` carries the doubt, so one flaky read
        # does not push every finished arc back into the main arcs.
        cut = sorted({n for s in raw["sessions"] for n in (s.get("prs") or []) if n in cut_prs}) if universe_ok else []
        unread = sorted({n for s in raw["sessions"] for n in (s.get("prs") or []) if n in unread_prs}) if universe_ok else []
        status = arc_status(raw["prs"]) if github_ok else None
        if (status in ("spec only", "landed") and (cut or unread)) or (
                status == "spec only" and unread_prs | cut_prs):
            status = "unknown"
        running = any(s.get("running") for s in raw["sessions"]) if universe_ok else None
        built.append({
            "spec": spec,
            "status": status,
            "session_running": running,
            "prs": raw["prs"] if github_ok else [],
            "sessions": raw["sessions"] if universe_ok else [],
            "done": [p["number"] for p in raw["prs"] if p.get("state") == "merged"] if github_ok else [],
            "left": _left(raw["prs"], raw["sessions"], github_ok=github_ok, universe_ok=universe_ok,
                          cut=cut, unread=unread, partial=len((unread_prs | cut_prs) - {int(p["number"]) for p in raw["prs"]})),
            "shared_with": raw["shared_with"],
        })
    inflight = [a for a in built if a["status"] != "landed" or a["session_running"]]
    inflight.sort(key=_activity, reverse=True)
    main = [{"spec": a["spec"], "status": a["status"], "left": a["left"],
             "session_running": a["session_running"]} for a in inflight[:MAIN_ARCS_CAP]]
    cuts = []
    if len(inflight) > MAIN_ARCS_CAP:
        cuts.append({"list": "main_arcs", "left_out": len(inflight) - MAIN_ARCS_CAP})
    built.sort(key=lambda a: a["spec"])
    return {
        "day": day,
        "main_arcs": main,
        "arcs": built,
        "no_spec": {"prs": no_spec_prs, "sessions": no_spec_sessions},
        "unmatched_sessions": unmatched,
        "cuts": cuts,
        "files_unread": sorted(unread_prs) if github_ok else [],
        "sources": sources,
    }


def denver_today(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return now.astimezone(DENVER).date().isoformat()


def merged_cutoff(now: datetime | None = None) -> datetime:
    now = now or datetime.now(timezone.utc)
    start = datetime.combine(now.astimezone(DENVER).date() - timedelta(days=WINDOW_DAYS - 1),
                             datetime.min.time(), tzinfo=DENVER)
    return start.astimezone(timezone.utc)
