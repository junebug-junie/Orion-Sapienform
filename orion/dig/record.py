"""`dig record`: Orion reads the Docker door's record (spec 2026-12-03, A3; issue #4188).

The door (services/orion-docker-door) appends one JSON line per Docker request to
``docker-YYYY-MM-DD.jsonl`` (UTC days) on the host; the governor mounts that folder read-only at
``/mnt/orion-record``. The door sets the kernel append-only flag on each file, so nobody here can
change what it says. ``--steps`` reads ``steps-YYYY-MM-DD.jsonl`` (turn steps), which patch A2 adds;
until then it says there are none.

Line 1 says whether the wall is up: ``wall=off`` while a Docker socket exists in this container,
because then a docker call can skip the door and the record is partial.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

RECORD_DIR_ENV = "ORION_RECORD_DIR"
DEFAULT_RECORD_DIR = "/mnt/orion-record"
SOCKET_PATHS = ("/var/run/docker.sock", "/run/docker.sock")
USAGE = "usage: record [--day YYYY-MM-DD] [--turn <correlation id>] [--refused] [--steps]"


class RecordError(ValueError):
    pass


@dataclass(frozen=True)
class Query:
    day: date
    turn: Optional[str] = None
    refused: bool = False
    steps: bool = False


def record_dir() -> Path:
    return Path(os.environ.get(RECORD_DIR_ENV) or DEFAULT_RECORD_DIR)


def parse_args(args: list[str], today: Optional[date] = None) -> Query:
    day = today or datetime.now(timezone.utc).date()
    turn: Optional[str] = None
    refused = steps = False
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--day" and i + 1 < len(args):
            try:
                day = date.fromisoformat(args[i + 1])
            except ValueError as exc:
                raise RecordError(f"not a date: {args[i + 1]!r} (want YYYY-MM-DD, UTC)") from exc
            i += 2
        elif a == "--turn" and i + 1 < len(args):
            turn = args[i + 1]
            i += 2
        elif a == "--refused":
            refused, i = True, i + 1
        elif a == "--steps":
            steps, i = True, i + 1
        else:
            raise RecordError(f"unknown or malformed: {a!r}. {USAGE}")
    return Query(day=day, turn=turn, refused=refused, steps=steps)


def wall_line(socket_paths: Optional[Iterable[str]] = None) -> str:
    """First output line: is there a way around the door in this container?"""
    found = [p for p in (SOCKET_PATHS if socket_paths is None else socket_paths) if _is_socket(p)]
    if found:
        return (f"wall=off: a Docker socket exists here ({', '.join(found)}); docker calls can skip "
                "the door, so this record is partial.")
    return ("wall=on: no Docker socket in this container. Calls from here go through the door and are "
            "recorded. Other containers can still hold a socket, so this record is not every Docker "
            "call on the machine.")


def _is_socket(path: str) -> bool:
    import stat

    try:
        return stat.S_ISSOCK(os.stat(path).st_mode)
    except OSError:
        return False


def read_rows(folder: Path, prefix: str, day: date) -> tuple[Path, list[dict[str, Any]]]:
    path = folder / f"{prefix}-{day.isoformat()}.jsonl"
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return path, rows
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                rows.append({"ts": "?", "decision": "unreadable", "reason": line[:80]})
                continue
            if isinstance(row, dict):
                rows.append(row)
    return path, rows


def _turn_of(row: dict[str, Any]) -> str:
    return str(row.get("claimed_turn") or row.get("correlation_id") or "")


def docker_line(row: dict[str, Any]) -> str:
    """time, decision, method, target, command, reason, claimed turn."""
    ts = str(row.get("ts") or "?")[11:19] or "?"
    cmd = row.get("exec_cmd")
    if isinstance(cmd, list):
        cmd = " ".join(str(c) for c in cmd)
    target = row.get("container") or row.get("path") or "-"
    parts = [ts, str(row.get("decision") or "?"), str(row.get("method") or "-"), str(target)]
    if cmd:
        parts.append(f"cmd={str(cmd)[:120]}")
    parts.append(f"reason={row.get('reason') or '-'}")
    parts.append(f"turn={_turn_of(row) or '-'}")
    return " ".join(parts)


def step_line(row: dict[str, Any]) -> str:
    ts = str(row.get("ts") or row.get("at") or "?")[11:19] or "?"
    kind = row.get("kind") or row.get("type") or row.get("tool") or "step"
    text = row.get("summary") or row.get("text") or row.get("input") or ""
    return f"{ts} {kind} turn={_turn_of(row) or '-'} {str(text)[:160]}".rstrip()


def run(q: Query, folder: Optional[Path] = None,
        socket_paths: Optional[Iterable[str]] = None) -> tuple[list[str], dict[str, Any]]:
    """(printed lines, full result for the dig file)."""
    folder = folder or record_dir()
    lines = [wall_line(socket_paths)]
    if not folder.is_dir():
        lines.append(f"no record folder at {folder} (the governor mounts it read-only; is it deployed?)")
        return lines, {"folder": str(folder), "rows": []}
    prefix = "steps" if q.steps else "docker"
    path, rows = read_rows(folder, prefix, q.day)
    if q.turn:
        if not any(_turn_of(r) for r in rows):
            lines.append("turn ids are not recorded on these rows yet (patch A2). --turn cannot match, "
                         "so this is not \"your turn made no calls\".")
            return lines, {"folder": str(folder), "file": str(path), "rows": []}
        rows = [r for r in rows if _turn_of(r) == q.turn]
    if q.refused and not q.steps:
        rows = [r for r in rows if r.get("decision") != "allow"]
    if not path.is_file():
        what = "turn steps" if q.steps else "docker calls"
        later = " (patch A2 of the safe-sandbox spec adds them)" if q.steps else ""
        lines.append(f"no {what} recorded for {q.day} (UTC){later}: {path} does not exist")
        return lines, {"folder": str(folder), "file": str(path), "rows": []}
    total = len(rows)
    refused = sum(1 for r in rows if r.get("decision") != "allow") if not q.steps else 0
    head = f"{total} {'steps' if q.steps else 'calls'} on {q.day} (UTC)"
    if not q.steps:
        head += f", {refused} refused"
    if q.turn:
        head += f", turn {q.turn}"
    lines.append(head + f": {path}")
    fmt = step_line if q.steps else docker_line
    lines.extend(fmt(r) for r in rows)
    return lines, {"folder": str(folder), "file": str(path), "query": q.__dict__ | {"day": q.day.isoformat()},
                   "rows": rows}
