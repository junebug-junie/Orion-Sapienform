"""Read way lifecycle moments (born, changed, rested, unrested) from the wiki directory.

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (section 10, "Days and the now").
One experience when a way is born (v1), changed (v>1), rested, or unrested — NOT one per use.
Pure file reader (read-only); safe on a :ro bind of /mnt/orion-fcc/wiki.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from orion.ways.record import way_events, ways_enabled

_HEADER_RE = re.compile(
    r"^wiki:(?P<slug>[a-z0-9][a-z0-9/-]{0,127})\s+v(?P<ver>\d+)\s+turn:(?P<turn>\S+)\s+written:(?P<at>\S+)"
)
_VERSION_FILE_RE = re.compile(r"^(.+)\.v(\d+)\.md$")


def _parse_ts(raw: str | None) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def read_way_moments(
    wiki_root: Path,
    lo: datetime,
    hi: datetime,
    *,
    clean_slugs: set[str] | None = None,
    environ: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return way lifecycle moment rows in ``[lo, hi)`` for ``temporal_self/sources.py:way_moment``.

    Marked or unjudged ways have their ``title`` redacted (None) per section 9 so a marked way's
    title never appears in Orion's now or the daily letter.
    """
    if not ways_enabled(environ) or not wiki_root.is_dir():
        return []

    if clean_slugs is None:
        try:
            from orion.dig.wiki import load_map_index
            _pages, clean = load_map_index(wiki_root, current_turn_id="moments", environ=environ)
        except Exception:  # noqa: BLE001 -- fail closed: redact titles if cleanliness cannot be judged
            clean = set()
    else:
        clean = set(clean_slugs)

    rows: list[dict[str, Any]] = []
    # 1. Way version files (*.v<n>.md) -> born (v1) or changed (v>1)
    for path in sorted(wiki_root.rglob("*.md")):
        if path.name.startswith("."):
            continue
        rel = path.relative_to(wiki_root).as_posix()
        vm = _VERSION_FILE_RE.match(rel)
        if not vm:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        if len(lines) < 2:
            continue
        hm = _HEADER_RE.match(lines[0].strip())
        if not hm:
            continue
        if "kind:way" not in lines[0] and "kind: way" not in lines[0]:
            continue
        at = _parse_ts(hm.group("at"))
        if at is None or not (lo <= at < hi):
            continue
        slug = hm.group("slug")
        ver = int(hm.group("ver"))
        verdict = "born" if ver == 1 else "changed"
        topic_m = re.search(r"\btopic:([a-z-]+)", lines[0])
        title = lines[1].strip() if slug in clean else None
        rows.append({
            "moment_id": f"{slug}@v{ver}:{verdict}",
            "slug": slug,
            "version": ver,
            "verdict": verdict,
            "title": title,
            "topic": topic_m.group(1) if topic_m else None,
            "turn_id": hm.group("turn"),
            "at": at,
        })

    # 2. .ways.jsonl rested / unrested events
    for ev in way_events(wiki_root):
        kind = str(ev.get("event") or "")
        if kind not in ("rested", "unrested"):
            continue
        at = _parse_ts(ev.get("at"))
        if at is None or not (lo <= at < hi):
            continue
        slug = str(ev.get("slug") or "").strip()
        if not slug:
            continue
        rows.append({
            "moment_id": f"{slug}:{kind}:{ev.get('at')}",
            "slug": slug,
            "version": None,
            "verdict": kind,
            "title": None,
            "topic": None,
            "turn_id": ev.get("turn_id"),
            "at": at,
        })

    rows.sort(key=lambda r: (r["at"], r["moment_id"]))
    return rows
