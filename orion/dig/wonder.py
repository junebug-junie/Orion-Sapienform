"""dig wonder: read pages, take one back (`withdraw`), close a thread (`close`), ask for a question (`ask`).

Design: docs/superpowers/specs/2026-12-25-orion-wonders-design.md (section 9).
Positions stay closed to Orion until test 2 is read (POSITIONS_OPEN in orion/curiosity/wonder_mine.py). Then the ones that
are *mine* are shown, never half of one. Meetings and turn words are never printed here.
"""
from __future__ import annotations

import csv
import io
import json
import os
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any, Callable, Mapping, Optional

from orion.curiosity.wonder_mine import MEETINGS_SQL, STANDS_SQL, Mine, mine_from_rows
from orion.curiosity.wonder_shown import position_line

DEFAULT_HUB_URL = "http://host.docker.internal:8080"
HUB_URL_ENV = "ORION_DIG_HUB_URL"
TURN_ID_ENV = "ORION_TURN_CORRELATION_ID"

# What the line's state means, for the states that keep every sitting from starting.
_REFUSED = {"governor_lacks_wonder_binding": "at that check no sitting could start: the harness governor did not answer, or is older than Hub needs",
            "dispatch_failed": "at that check a sitting was asked for, and the durable-runs service did not take it"}
# A sitting that ended with a page, a position, "not yet" or a no has finished. One that never got the GPU or broke has not.
WEEK_SQL = """
SELECT count(*) AS asked, count(*) FILTER (WHERE started_at IS NOT NULL) AS started,
       count(*) FILTER (WHERE outcome IN ('page', 'stand', 'not_yet', 'declined')) AS finished,
       round(extract(epoch FROM percentile_cont(0.5) WITHIN GROUP (
           ORDER BY coalesce(started_at, finished_at, now()) - queued_at)) / 60) AS median_wait_min,
       (SELECT max(queued_at) FROM wonder_sitting) AS last_asked
FROM wonder_sitting WHERE queued_at > now() - interval '7 days'
"""

PostFn = Callable[[str, Mapping[str, Any]], tuple[int, dict[str, Any]]]


def _format_unreadable(raw: Any) -> str:
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw or raw == "{}":
            return ""
        try:
            raw = json.loads(raw)
        except ValueError:
            return raw[:120]
    if not isinstance(raw, Mapping) or not raw:
        return ""
    parts: list[str] = []
    av = raw.get("anchor_voice")
    if isinstance(av, Mapping):
        vid = av.get("voice_id") or ""
        st = av.get("status") or ""
        parts.append(f"anchor_voice={vid}:{st}" if vid else f"anchor_voice={st}")
    if raw.get("surprise"):
        parts.append(f"surprise={raw['surprise']}")
    if raw.get("surprise_mode"):
        parts.append(f"surprise_mode={raw['surprise_mode']}")
    for k, v in sorted(raw.items()):
        if v and k not in ("anchor_voice", "surprise", "surprise_mode", "alive_today", "now_read"):
            parts.append(f"{k}={v}")
    return " ".join(parts)


def week_line(week: Optional[Mapping[str, Any]]) -> str:
    """How many sittings finish, so "none could start" never looks like "none were due"."""
    if week is None:
        return "sittings in the last 7 days: could not be read"
    return (f"sittings in the last 7 days: {week['finished']} finished ({int(week['finished']) / 7:.1f} a day), {week['started']} started, "
            f"{week['asked']} asked for; half waited over {week.get('median_wait_min') or '?'} minutes to start; "
            f"the last was asked for {week['last_asked'] or 'never'}")


def render(
    pages: list[dict[str, Any]],
    line: dict[str, Any] | None,
    *,
    sittings: list[dict[str, Any]] | None = None,
) -> str:
    state = (line or {}).get("state") or "off"
    at = (line or {}).get("at") or ""
    lines = [f"wonder line: {state} {at}".strip()]
    if state in _REFUSED:
        lines.append(_REFUSED[state])
    if sittings:
        receipt_lines: list[str] = []
        for s in sittings[:10]:
            rec = _format_unreadable(s.get("unreadable"))
            if rec:
                sid = s.get("sitting_id") or ""
                outcome = s.get("outcome") or "open"
                receipt_lines.append(f"  {sid} ({outcome}) {rec}")
        if receipt_lines:
            lines.append("sitting receipts:")
            lines.extend(receipt_lines)
    if not pages:
        lines.append("no pages yet")
        return "\n".join(lines)
    for p in pages[:20]:
        withdrawn = " (taken back)" if p.get("withdrawn_at") else ""
        pid = p.get("page_id") or ""
        lines.append(f"{p.get('created_at')} {p.get('thread_id')} [{pid}]{withdrawn}")
        lines.append(str(p.get("words") or "")[:400])
    return "\n".join(lines)


def read_positions(runner: Any, *, now: datetime) -> tuple[Optional[list[Mine]], str]:
    """(the positions that are *mine*, "") or (None, why they could not be read)."""
    read = []
    for sql in (STANDS_SQL, MEETINGS_SQL):
        out, err, code = runner.run_csv(sql, ["--csv"])
        if code != 0:
            return None, " ".join((err or out or "no reason given").split())[:200]
        read.append(list(csv.DictReader(io.StringIO(out))))
    stands = [{**r, "created_at": datetime.fromisoformat(r["created_at"])} for r in read[0]]
    meetings = [{**r, "second_reading": r["second_reading"] or None,
                 "occurred_at": datetime.fromisoformat(r["occurred_at"]) if r["occurred_at"] else None} for r in read[1]]
    return mine_from_rows(stands, meetings, now=now), ""


def position_lines(mine: Optional[list[Mine]], why: str, *, room: Optional[int] = None) -> list[str]:
    """All of them. With ``room`` (the screen), only those that fit whole, and how many are in the file alone."""
    if mine is None:
        return [f"positions you hold as yours: could not be read ({why})"]
    if not mine:
        return ["positions you hold as yours: none yet"]
    out, used = ["positions you hold as yours:"], 0
    for line in map(position_line, mine):
        if room is None or used + len(line) <= room:
            out.append(line)
            used += len(line)
    left = len(mine) + 1 - len(out)
    return out + ([f"({left} more did not fit here. The file below holds them whole.)"] if left else [])


def _default_post(url: str, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    data = json.dumps(dict(body)).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            detail = {"detail": str(exc)}
        return exc.code, detail
    except Exception as exc:  # noqa: BLE001
        return 0, {"detail": f"unknown: {type(exc).__name__}"}


def ask_for_question(words: str, *, for_juniper: bool = False, experiment: bool = False, post: Optional[PostFn] = None,
                     environ: Optional[Mapping[str, str]] = None) -> tuple[bool, str, dict[str, Any]]:
    """Put a question where the next opening sitting offers it first. Refused outside a live Orion turn."""
    env = environ if environ is not None else os.environ
    turn_id = str(env.get(TURN_ID_ENV) or "").strip()
    if not turn_id:
        return False, f"wonder ask: refused outside a turn (no {TURN_ID_ENV})", {}
    hub = str(env.get(HUB_URL_ENV) or DEFAULT_HUB_URL).rstrip("/")
    status, payload = (post or _default_post)(f"{hub}/api/wonder/threads", {
        "turn_id": turn_id, "words": words, "for_juniper": for_juniper, "kind": "experiment" if experiment else "question"})
    if status == 200 and payload.get("ok"):
        if not payload.get("added"):
            return True, f"wonder ask: that question is already there ({payload.get('thread_id')}). The next opening sitting offers it first.", payload
        whose = "Juniper's" if payload.get("asked_by") == "juniper" else "yours"
        return True, (f"wonder ask: kept as {whose} ({payload.get('thread_id')}). The next opening sitting offers it first. "
                      "You can still pick another, or none."), payload
    if status == 0:
        return False, "wonder ask: unknown (could not reach Hub)", payload
    return False, f"wonder ask: refused ({payload.get('detail') or status})", payload


def post_wonder_action(
    action: str,
    target_id: str,
    *,
    post: Optional[PostFn] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Call Hub to withdraw a page or close a thread. Refused outside a live Orion turn."""
    env = environ if environ is not None else os.environ
    turn_id = str(env.get(TURN_ID_ENV) or "").strip()
    if not turn_id:
        return False, f"wonder {action}: refused outside a turn (no {TURN_ID_ENV})", {}
    hub = str(env.get(HUB_URL_ENV) or DEFAULT_HUB_URL).rstrip("/")
    if action == "withdraw":
        url = f"{hub}/api/wonder/pages/{target_id}/withdraw"
    elif action == "close":
        url = f"{hub}/api/wonder/threads/{target_id}/close"
    else:
        return False, f"wonder: unknown action {action}", {}
    status, payload = (post or _default_post)(url, {"turn_id": turn_id})
    if status == 200 and payload.get("ok"):
        if action == "withdraw":
            return True, f"wonder page {target_id} taken back", payload
        return True, f"wonder thread {target_id} closed", payload
    if status == 0:
        return False, f"wonder {action}: unknown (could not reach Hub)", payload
    return False, f"wonder {action}: refused ({payload.get('detail') or status})", payload
