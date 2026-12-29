"""What changed on Orion's map that day, for the daily letter (Patch 3).

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (section 10, "Daily letter").
Rules:
- Shown only on days when something changed on the map (a way born, revised, rested/unrested, or settled).
- Returns None / empty string when ORION_WAYS_ENABLED=0 or nothing changed.
- Held out of the "Who am I now?" sitting while issue #5679 is open (strip_ways_section_for_self_now).
- Nothing here is a score.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from orion.ways.moments import read_way_moments
from orion.ways.record import way_events, ways_enabled

WAYS_HEADING = "## What changed on my map"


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


def gather_ways_day(
    wiki_root: Path | None,
    start: datetime,
    end: datetime,
    *,
    environ: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Gather ways that were born, revised, rested/unrested, or settled in ``[start, end)``."""
    if not ways_enabled(environ):
        return None
    root = wiki_root or (Path((environ or os.environ).get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "wiki")
    if not root.is_dir():
        return None

    moments = read_way_moments(root, start, end, environ=environ)
    settled: list[dict[str, Any]] = []
    for ev in way_events(root):
        if ev.get("event") != "went":
            continue
        at = _parse_ts(ev.get("at"))
        if at is None or not (start <= at < end):
            continue
        settled.append({
            "slug": str(ev.get("slug") or ""),
            "outcome": str(ev.get("outcome") or ""),
            "after_skip": bool(ev.get("after_skip")),
            "at": at.isoformat(),
        })

    if not moments and not settled:
        return None
    return {
        "moments": [
            {
                "slug": m["slug"],
                "verdict": m["verdict"],
                "version": m.get("version"),
                "title": m.get("title"),
                "at": m["at"].isoformat(),
            }
            for m in moments
        ],
        "settled": settled,
    }


def ways_section(ways_day: Mapping[str, Any] | None) -> str:
    """Render '## What changed on my map' for the daily letter, or '' when nothing changed."""
    if not ways_day:
        return ""
    moments = list(ways_day.get("moments") or ())
    settled = list(ways_day.get("settled") or ())
    if not moments and not settled:
        return ""
    lines = [WAYS_HEADING]
    for m in moments:
        slug = m.get("slug") or ""
        verdict = m.get("verdict") or ""
        ver = f" (v{m['version']})" if m.get("version") else ""
        title = f": {m['title']}" if m.get("title") else ""
        verb = {"born": "Wrote a new way", "changed": "Revised", "rested": "Rested", "unrested": "Unrested"}.get(verdict, verdict)
        lines.append(f"- {verb} [[{slug}]]{ver}{title}")
    for s in settled:
        slug = s.get("slug") or ""
        outcome = s.get("outcome") or ""
        note = " (after skipping it)" if s.get("after_skip") else ""
        lines.append(f"- Settled [[{slug}]]: {outcome}{note}")
    return "\n".join(lines)


def strip_ways_section_for_self_now(letter_md: str) -> str:
    """Remove the '## What changed on my map' section when feeding daily letters to 'Who am I now?' (issue #5679)."""
    if WAYS_HEADING not in letter_md:
        return letter_md
    out: list[str] = []
    skipping = False
    for line in letter_md.splitlines():
        if line.strip().startswith(WAYS_HEADING):
            skipping = True
            continue
        if skipping and line.startswith("## "):
            skipping = False
        if not skipping:
            out.append(line)
    return "\n".join(out)
