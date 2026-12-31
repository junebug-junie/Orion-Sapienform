"""What changed on Orion's map that day, for the daily letter (Patch 3).

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (section 10, "Daily letter").
Rules:
- Shown only on days when something changed on the map (a way born, revised, rested/unrested, or settled).
- Read once, when the day is gathered (orion/orion_day/gather.py), and rendered from the material: same material, same bytes.
- None / empty string when ORION_WAYS_ENABLED=0 or nothing changed.
- Held out of the "Who am I now?" sitting while issue #5679 is open (strip_ways_section_for_self_now).
- Nothing here is a score.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from orion.schemas.orion_day import WayDayMomentV1, WayDaySettledV1, WaysDayV1
from orion.ways.moments import WITHHELD_WORDS, read_way_moments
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
    marks: Any = None,
    environ: dict[str, str] | None = None,
) -> WaysDayV1 | None:
    """Ways that were born, revised, rested/unrested, or settled in ``[start, end)``. None when nothing changed or ways are off.

    A letter is written once, so it does not wait for a judgment: a title it may not show is left out, with the reason.
    Raises when ways are on and the wiki folder is not there, so the letter names the gap."""
    if not ways_enabled(environ):
        return None
    root = wiki_root or (Path((os.environ if environ is None else environ).get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "wiki")
    if not root.is_dir():
        raise FileNotFoundError("the wiki folder is not there")

    moments = read_way_moments(root, start, end, marks=marks, environ=environ)
    settled: list[WayDaySettledV1] = []
    for ev in way_events(root):
        if ev.get("event") != "went":
            continue
        at = _parse_ts(ev.get("at"))
        if at is None or not (start <= at < end):
            continue
        settled.append(WayDaySettledV1(slug=str(ev.get("slug") or ""), outcome=str(ev.get("outcome") or ""),
                                       after_skip=bool(ev.get("after_skip")), at=at))

    if not moments and not settled:
        return None
    return WaysDayV1(
        moments=[WayDayMomentV1(**{k: m[k] for k in ("slug", "verdict", "version", "title", "title_withheld", "at")}) for m in moments],
        settled=settled,
    )


def ways_section(ways_day: WaysDayV1 | None) -> str:
    """Render '## What changed on my map' for the daily letter, or '' when nothing changed."""
    if ways_day is None or not (ways_day.moments or ways_day.settled):
        return ""
    lines = [WAYS_HEADING]
    for m in ways_day.moments:
        ver = f" (v{m.version})" if m.version else ""
        title = f": {m.title}" if m.title else ""
        if m.title_withheld:
            title = f" (title not shown: {WITHHELD_WORDS.get(m.title_withheld, m.title_withheld)})"
        verb = {"born": "Wrote a new way", "changed": "Revised", "rested": "Rested", "unrested": "Unrested"}[m.verdict]
        lines.append(f"- {verb} [[{m.slug}]]{ver}{title}")
    for s in ways_day.settled:
        note = " (after skipping it)" if s.after_skip else ""
        lines.append(f"- Settled [[{s.slug}]]: {s.outcome}{note}")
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
