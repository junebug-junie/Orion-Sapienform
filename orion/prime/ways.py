"""Prime sees clean ways sitting on the concern in front of it, and can use or skip one (Patch 3).

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (section 10, "Prime")
and 2026-12-28-orion-map-and-ways-build.md ("Proposed schema / API changes").

Prime NEVER mounts /mnt/orion-fcc writable: reads come from a :ro bind, and use/skip writes go
through a thin POST /ways/prime-move seam on orion-harness-governor.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping

from pydantic import BaseModel, ConfigDict

from orion.ways.record import ways_enabled
from orion.ways.spot import format_reminder_lines, select_reminders

HEADER = "ON YOUR MAP"
GOVERNOR_MOVE_PATH = "/ways/prime-move"


class PrimeWayMoveV1(BaseModel):
    """One use/skip move from Prime, sent to orion-harness-governor's thin write seam."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["use_way", "skip_way"]
    slug: str
    turn_id: str
    spot: str | None = None
    expect: str | None = None
    because: str | None = None


def ways_for_concern(
    wiki_root: Path | None = None,
    *,
    refs: Iterable[str] = (),
    shapes: Iterable[str] = (),
    pages_by_slug: Mapping[str, dict[str, Any]] | None = None,
    clean_slugs: set[str] | None = None,
    environ: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Select clean ways sitting on Prime's current concern using the same seat rule (max 2 ways)."""
    if not ways_enabled(environ):
        return [], ""
    ref_list = [r for r in refs if r]
    shape_list = [s for s in shapes if s]
    if not ref_list and not shape_list:
        return [], ""
    root = wiki_root or (Path((environ or os.environ).get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "wiki")
    if not root.is_dir():
        return [], ""
    if pages_by_slug is None or clean_slugs is None:
        from orion.dig.wiki import load_map_index
        pages_by_slug, clean_slugs = load_map_index(root, current_turn_id="prime", environ=environ)

    ways, _pages = select_reminders(
        root,
        pages_by_slug=pages_by_slug,
        clean_slugs=clean_slugs,
        refs=ref_list,
        shapes=shape_list,
        max_ways=2,
        max_pages=0,
    )
    if not ways:
        return [], ""
    lines = [HEADER, *format_reminder_lines(ways, [])]
    return ways, "\n".join(lines)


def post_prime_way_move(
    move: PrimeWayMoveV1,
    *,
    governor_url: str | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """POST a Prime use/skip move to orion-harness-governor (Prime never writes /mnt/orion-fcc directly)."""
    base = (governor_url or os.environ.get("HARNESS_GOVERNOR_URL") or "http://orion-athena-harness-governor:8090").rstrip("/")
    req = urllib.request.Request(
        f"{base}{GOVERNOR_MOVE_PATH}",
        data=move.model_dump_json().encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))
