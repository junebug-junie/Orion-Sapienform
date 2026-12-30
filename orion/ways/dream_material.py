"""Dream material from Orion's ways: pairs of clean ways that met at the same spot (Patch 3).

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (section 10, "Dreams").
A dream may take two ways that met in one spot as material for a question.
A dream NEVER writes a way, edits a way, or rests a way.
"""
from __future__ import annotations

import os
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping

from orion.ways.record import active_about_ties, is_way_rested, ways_enabled


def way_pairs_at_same_spot(
    wiki_root: Path | None = None,
    *,
    pages_by_slug: Mapping[str, dict[str, Any]] | None = None,
    clean_slugs: set[str] | None = None,
    environ: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Return pairs of clean, active ways that share a spot (an ``about`` ref or declared shape)."""
    if not ways_enabled(environ):
        return []
    root = wiki_root or (Path((environ or os.environ).get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "wiki")
    if not root.is_dir():
        return []
    if pages_by_slug is None or clean_slugs is None:
        from orion.dig.wiki import load_map_index
        pages_by_slug, clean_slugs = load_map_index(root, current_turn_id="dream", environ=environ)

    by_spot: dict[str, list[dict[str, Any]]] = {}

    def _add(spot: str, info: dict[str, Any]) -> None:
        bucket = by_spot.setdefault(spot, [])
        if all(x["slug"] != info["slug"] for x in bucket):
            bucket.append(info)

    clean_ways = {
        slug: info
        for slug, info in pages_by_slug.items()
        if info.get("kind") == "way"
        and slug in clean_slugs
        and info.get("topic") != "how-i-am"
        and not is_way_rested(root, slug)
    }
    for tie in active_about_ties(root):
        slug = tie.get("slug", "")
        ref = tie.get("ref", "")
        if slug in clean_ways and ref:
            _add(ref, clean_ways[slug])
    for slug, info in clean_ways.items():
        for shape in info.get("shapes") or ():
            if shape:
                _add(f"shape:{shape}", info)

    pairs: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    for spot in sorted(by_spot):
        ways = sorted(by_spot[spot], key=lambda w: w["slug"])
        if len(ways) < 2:
            continue
        for a, b in combinations(ways, 2):
            key = (spot, a["slug"], b["slug"])
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            pairs.append({
                "spot": spot,
                "way_a": a["slug"],
                "title_a": str(a.get("title") or ""),
                "way_b": b["slug"],
                "title_b": str(b.get("title") or ""),
            })
    return pairs
