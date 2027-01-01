"""Fetch GitHub PRs and universe sessions for the daily arcs page."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from orion.dev_arcs.group import merged_cutoff, spec_paths_of

logger = logging.getLogger(__name__)

GITHUB_API = "https://api.github.com"
_PER_PAGE = 100
_MAX_LIST_PAGES = 50
_MAX_FILE_PAGES = 30  # GitHub lists at most 3,000 files per PR
_FILE_FAILURES_STOP = 5  # this many failed file reads in a row is a rate limit or an outage: stop asking
_PROMPT_KEYS = (
    "first_prompt",
    "last_prompt",
    "prompt",
    "transcript",
    "transcript_path",
    "transcript_missing",
)


def pr_state(pull: dict[str, Any]) -> str | None:
    """Map a GitHub pull to draft / open / merged. Closed-unmerged returns None."""
    if pull.get("merged_at"):
        return "merged"
    if pull.get("draft"):
        return "draft"
    if str(pull.get("state") or "") == "open":
        return "open"
    return None


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _iso(value: Any) -> str | None:
    parsed = _parse_time(value)
    if parsed is None:
        return str(value) if value else None
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _github_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "orion-dev-arcs",
    }


def _raise_for_status(resp: Any, what: str) -> None:
    if getattr(resp, "status_code", 0) != 200:
        raise RuntimeError(f"{what} http_{resp.status_code}")


async def _github_get(client: Any, repo: str, path: str, token: str, *,
                      params: dict[str, Any] | None = None) -> Any:
    resp = await client.get(
        f"{GITHUB_API}/repos/{repo}{path}",
        headers=_github_headers(token),
        params=params,
    )
    _raise_for_status(resp, f"github {path}")
    return resp.json()


async def _pr_files(client: Any, repo: str, token: str, number: int) -> tuple[list[str], bool]:
    """Changed paths, and True when the list was cut. One huge PR must not make every PR unread."""
    paths: list[str] = []
    for page in range(1, _MAX_FILE_PAGES + 1):
        rows = await _github_get(
            client, repo, f"/pulls/{int(number)}/files", token,
            params={"per_page": _PER_PAGE, "page": page},
        )
        rows = [f for f in (rows or []) if isinstance(f, dict)]
        for row in rows:
            name = str(row.get("filename") or "")
            if name:
                paths.append(name)
        if len(rows) < _PER_PAGE:
            break
        if page == _MAX_FILE_PAGES:
            return paths, True
    return paths, False


async def list_prs(*, repo: str, token: str, now: datetime | None = None) -> list[dict[str, Any]]:
    """Open PRs, plus closed PRs merged on or after the 7-Denver-day cutoff."""
    import httpx

    now = now or datetime.now(timezone.utc)
    cutoff = merged_cutoff(now)
    kept: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        for state, sort in (("open", "created"), ("closed", "updated")):
            for page in range(1, _MAX_LIST_PAGES + 1):
                rows = await _github_get(
                    client, repo, "/pulls", token,
                    params={"state": state, "per_page": _PER_PAGE, "sort": sort,
                            "direction": "desc", "page": page},
                )
                rows = [p for p in (rows or []) if isinstance(p, dict) and p.get("number")]
                stop_closed = False
                for pull in rows:
                    mapped = pr_state(pull)
                    if mapped is None:
                        continue
                    if mapped == "merged":
                        merged_at = _parse_time(pull.get("merged_at"))
                        if merged_at is None or merged_at < cutoff:
                            continue
                    kept.append({
                        "number": int(pull["number"]),
                        "title": str(pull.get("title") or ""),
                        "state": mapped,
                        "draft": bool(pull.get("draft")),
                        "merged_at": _iso(pull.get("merged_at")),
                        "updated_at": _iso(pull.get("updated_at")),
                    })
                    if state == "closed":
                        updated = _parse_time(pull.get("updated_at"))
                        if updated is not None and updated < cutoff:
                            stop_closed = True
                if len(rows) < _PER_PAGE or stop_closed:
                    break
                if state == "closed":
                    oldest = _parse_time(rows[-1].get("updated_at")) if rows else None
                    if oldest is None or oldest < cutoff:
                        break
                if page == _MAX_LIST_PAGES:
                    raise RuntimeError(f"github pulls state={state} list cut")
        in_a_row = 0
        last_error = ""
        for pr in kept:
            if in_a_row >= _FILE_FAILURES_STOP:
                pr["files"], pr["files_unread"] = [], True
                continue
            try:
                pr["files"], cut = await _pr_files(client, repo, token, pr["number"])
            except Exception as exc:  # noqa: BLE001 -- one flaky file list must not unread every PR
                pr["files"], pr["files_unread"] = [], True
                in_a_row += 1
                last_error = str(exc) or type(exc).__name__
                logger.warning("arcs_pr_files_unread pr=%s error=%s", pr["number"], last_error)
                if in_a_row == _FILE_FAILURES_STOP:
                    logger.warning("arcs_pr_files_stopped after %s failures in a row", in_a_row)
                continue
            in_a_row = 0
            if cut:
                pr["files_cut"] = True
    if kept and all(pr.get("files_unread") for pr in kept):
        raise RuntimeError(f"no PR file list could be read: {last_error}")
    return kept


def _pr_numbers(raw: Any) -> list[int]:
    out: list[int] = []
    for item in raw or []:
        if isinstance(item, int):
            n = item
        elif isinstance(item, dict) and item.get("number") is not None:
            n = int(item["number"])
        else:
            try:
                n = int(item)
            except (TypeError, ValueError):
                continue
        if n not in out:
            out.append(n)
    return out


def join_sessions(snapshot: dict[str, Any], table: dict[str, Any]) -> list[dict[str, Any]]:
    """Join snapshot specs/prs with the sessions table. Never copy prompt fields."""
    snap_by_id = {
        str(s.get("id")): s
        for s in (snapshot or {}).get("sessions") or []
        if isinstance(s, dict) and s.get("id")
    }
    table_by_id = {
        str(s.get("id")): s
        for s in (table or {}).get("sessions") or []
        if isinstance(s, dict) and s.get("id")
    }
    ids: list[str] = []
    for sid in list(table_by_id) + list(snap_by_id):
        if sid not in ids:
            ids.append(sid)
    rows: list[dict[str, Any]] = []
    for sid in ids:
        snap = snap_by_id.get(sid) or {}
        tab = table_by_id.get(sid) or {}
        live_state = str(((tab.get("live") or {}) if isinstance(tab.get("live"), dict) else {}).get("state") or "")
        running = live_state in ("live", "tmux")
        worktree_path = tab.get("worktree_path") or snap.get("worktree_path")
        row = {
            "id": sid,
            "title": tab.get("title") or "",
            "source": tab.get("source") or snap.get("source") or "",
            "headless": bool(tab.get("headless") if "headless" in tab else snap.get("headless")),
            "branch": tab.get("branch") if tab.get("branch") is not None else snap.get("branch"),
            "worktree_path": worktree_path,
            "worktree": worktree_path,
            "last_at": tab.get("last_at") or snap.get("last_at"),
            "specs": spec_paths_of(list(snap.get("specs") or [])),
            "prs": _pr_numbers(snap.get("prs") if snap.get("prs") is not None else tab.get("prs")),
            "running": running,
        }
        if live_state == "unknown" or (not tab and not live_state):
            row["running_unknown"] = True
            row["running"] = False
        for key in _PROMPT_KEYS:
            row.pop(key, None)
        rows.append(row)
    return rows


def _keep_session(session: dict[str, Any], cutoff: datetime) -> bool:
    if session.get("running"):
        return True
    last_at = _parse_time(session.get("last_at"))
    return last_at is not None and last_at >= cutoff


def _snapshot_age(built_at: Any, now: datetime) -> tuple[str | None, int | None]:
    parsed = _parse_time(built_at)
    if parsed is None:
        return (str(built_at) if built_at else None), None
    iso = parsed.astimezone(timezone.utc).isoformat()
    age = max(0, int((now - parsed).total_seconds()))
    return iso, age


async def list_sessions(*, universe_url: str, now: datetime | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read /snapshot.json and /sessions.json, join, keep running or last-7-day sessions."""
    import httpx

    now = now or datetime.now(timezone.utc)
    cutoff = merged_cutoff(now)
    base = universe_url.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            snap_resp = await client.get(f"{base}/snapshot.json")
            _raise_for_status(snap_resp, "universe snapshot")
            table_resp = await client.get(
                f"{base}/sessions.json",
                params={"limit": 1000, "headless": "show"},
            )
            _raise_for_status(table_resp, "universe sessions")
            snapshot = snap_resp.json() or {}
            table = table_resp.json() or {}
        joined = join_sessions(snapshot, table)
        kept = [s for s in joined if _keep_session(s, cutoff)]
        built_at, age = _snapshot_age(snapshot.get("built_at") or table.get("snapshot_built_at"), now)
        status: dict[str, Any] = {"status": "ok"}
        if built_at:
            status["snapshot_built_at"] = built_at
        if age is not None:
            status["snapshot_age_seconds"] = age
        return kept, status
    except Exception as exc:  # noqa: BLE001 -- failed read is UNREAD, not zero sessions
        return [], {"status": "UNREAD", "reason": str(exc)}


async def gather(*, repo: str, universe_url: str, token: str,
                 now: datetime | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    now = now or datetime.now(timezone.utc)
    sources: dict[str, Any] = {}
    try:
        prs = await list_prs(repo=repo, token=token, now=now)
        sources["github"] = {"status": "ok"}
    except Exception as exc:  # noqa: BLE001 -- failed GitHub read is UNREAD, not zero PRs
        prs = []
        sources["github"] = {"status": "UNREAD", "reason": str(exc)}
    try:
        sessions, universe = await list_sessions(universe_url=universe_url, now=now)
        sources["universe"] = universe
        if universe.get("status") != "ok":
            sessions = []
    except Exception as exc:  # noqa: BLE001 -- failed universe read is UNREAD, not zero sessions
        sessions = []
        sources["universe"] = {"status": "UNREAD", "reason": str(exc)}
    return prs, sessions, sources
