"""`dig arcs`: the stored daily work-in-play page. Read-only.

Reads ``orion_dev_arc_roundup`` through ReadOnlyPsql. Does not gather GitHub or
universe itself. Lines come from ``orion.dev_arcs.render.render_lines``, so dig
and the Hub page share the same UNREAD rules.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date
from typing import Any, Protocol

from orion.dev_arcs.group import denver_today
from orion.dev_arcs.render import render_lines

GRANT_HINT = "scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql"
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

NEWEST = (
    "SELECT row_to_json(t) FROM (SELECT day_id, written_at, payload, sources "
    "FROM orion_dev_arc_roundup ORDER BY day_id DESC LIMIT 1) t"
)
DAY = (
    "SELECT row_to_json(t) FROM (SELECT day_id, written_at, payload, sources "
    "FROM orion_dev_arc_roundup WHERE day_id = DATE '{day}') t"
)


class ArcsError(ValueError):
    pass


class PsqlRunner(Protocol):
    def run(self, sql: str, flags: list[str]) -> tuple[str, int]: ...


def _jsonish(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _day_str(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "isoformat"):
        return str(value.isoformat())[:10]
    return str(value).strip()[:10]


def _written_at(value: Any) -> str | None:
    if value in (None, ""):
        return None
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    return str(value)


def _sql_for(args: list[str]) -> str:
    if not args:
        return NEWEST
    day = str(args[0]).strip()
    if not DAY_RE.fullmatch(day):
        raise ArcsError(f"not a date: {day!r} (want YYYY-MM-DD)")
    try:
        date.fromisoformat(day)
    except ValueError as exc:
        raise ArcsError(f"not a date: {day!r} (want YYYY-MM-DD)") from exc
    return DAY.format(day=day)


def _read_row(runner: PsqlRunner, sql: str) -> dict[str, Any] | None:
    if "\\" in sql:
        raise ArcsError("could not look: SQL must not contain a backslash")
    out, code = runner.run(sql, ["-q", "-At"])
    if code != 0:
        msg = " ".join(out.split())[:240] or f"psql exit {code}"
        hint = ""
        lowered = out.lower()
        if "orion_dev_arc_roundup" in lowered and (
            "permission denied" in lowered or "does not exist" in lowered
        ):
            hint = f" (the work-in-play table or its read grant is not in place yet: {GRANT_HINT})"
        raise ArcsError(f"could not look: {msg}{hint}")
    for ln in out.splitlines():
        ln = ln.strip()
        if ln.startswith("{"):
            row = json.loads(ln)
            if isinstance(row, dict):
                return row
    return None


def _write_enabled() -> bool | None:
    """Hub's switch, or None when this process cannot see it (an Orion turn does not carry the key)."""
    raw = os.environ.get("HUB_ARCS_ROUNDUP_ENABLED")
    if raw is None or not raw.strip():
        return None
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def cmd_arcs(args: list[str], runner: PsqlRunner) -> tuple[list[str], dict]:
    """Newest stored page, or one Denver day. No row: no page yet, not empty success."""
    sql = _sql_for(args)
    row = _read_row(runner, sql)
    write_enabled = _write_enabled()
    if row is None:
        if args and str(args[0]).strip() != denver_today():
            lines = [f"no work-in-play page stored for {str(args[0]).strip()}"]
        else:
            lines = render_lines({}, written_at=None, stale=False, write_enabled=write_enabled)
        return lines, {"row": None, "notes": lines}

    payload = _jsonish(row.get("payload")) or {}
    if not isinstance(payload, dict):
        payload = {}
    sources = _jsonish(row.get("sources"))
    if sources and not payload.get("sources"):
        payload = {**payload, "sources": sources}

    day = _day_str(row.get("day_id") or payload.get("day"))
    written_at = _written_at(row.get("written_at"))
    old = bool(day) and day != denver_today()
    # Only the newest page can be late. A day asked for by date is a past page.
    lines = render_lines(
        payload,
        written_at=written_at,
        stale=old and not args,
        past_day=old and bool(args),
        write_enabled=write_enabled,
    )
    full = {
        "day_id": day or None,
        "written_at": written_at,
        "payload": payload,
        "sources": sources if sources is not None else payload.get("sources"),
    }
    return lines, full
