"""The map reminder at the start of a chat turn (Patch 3).

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (section 4).

Rules enforced here:
- Titles only, never bodies.
- Chat start: at most ONE page and ONE way (<= 2 lines total), from exact named refs only
  (attachments, and what the last turn of this chat touched with its own tool calls).
- Pre-resolved outside prefix.py so prefix.py still never touches ORION_DIG_HOME or /wiki.
- Returns None whenever ORION_WAYS_ENABLED=0, ORION_MAP_REMINDER_ENABLED=0, or `wiki map quiet`.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from orion.ways.record import append_way_event, map_reminder_enabled
from orion.ways.spot import format_reminder_lines, select_reminders


def chat_start_refs(*, attachments: Iterable[Any] | None = None, last_turn_refs: Iterable[str] = ()) -> list[str]:
    """Exact refs for a chat's start: the files attached now, then what the last turn touched with its own tool calls
    (orion/harness/last_turn_refs.py). Message text is never read: it can quote a page or a stranger."""
    refs: list[str] = []
    for att in attachments or ():
        for field in ("path", "file_path", "filename", "name"):
            val = getattr(att, field, None) if not isinstance(att, Mapping) else att.get(field)
            if isinstance(val, str) and val.strip():
                refs.append(f"file:{val.strip()}")
    return list(dict.fromkeys([*refs, *last_turn_refs]))


def build_chat_start_reminder(
    *,
    refs: Iterable[str],
    turn_id: str,
    wiki_root: Path | None = None,
    pages_by_slug: Mapping[str, dict[str, Any]] | None = None,
    clean_slugs: set[str] | None = None,
    record_offers: bool = True,
    held_offers: list[dict[str, Any]] | None = None,
    environ: dict[str, str] | None = None,
) -> str | None:
    """Return at most 2 title-only 'On your map:' lines (<=1 way, <=1 page) for a chat turn start, or None.

    With ``held_offers`` the offers go into that list instead of the record. The caller passes them to
    ``record_held_offers`` once the motor starts, so a turn that dies first offered nothing."""
    if not map_reminder_enabled(environ):
        return None
    ref_list = [r for r in refs if r]
    if not ref_list:
        return None
    root = wiki_root or (Path((environ or os.environ).get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "wiki")
    if pages_by_slug is None or clean_slugs is None:
        from orion.dig.wiki import load_map_index
        pages_by_slug, clean_slugs = load_map_index(root, current_turn_id=turn_id, environ=environ)

    from orion.fcc.map_reminder_hook import load_shown_this_turn, save_shown_this_turn

    shown = load_shown_this_turn(turn_id)
    ways, pages = select_reminders(
        root,
        pages_by_slug=pages_by_slug,
        clean_slugs=clean_slugs,
        refs=ref_list,
        shapes=(),
        shown_this_turn=shown,
        max_ways=1,
        max_pages=1,
    )
    if not ways and not pages:
        return None
    for item in (*ways[:1], *pages[:1]):
        shown.add(item["slug"])
    save_shown_this_turn(turn_id, shown)
    lines = format_reminder_lines(ways[:1], pages[:1])[:2]
    if record_offers:
        offers = [
            {"root": root, "event": "offered", "slug": w["slug"], "turn_id": turn_id,
             "spot": w.get("matched_spot"), "seat": w.get("seat"), "by": "code"}
            for w in ways[:1]
        ]
        if held_offers is None:
            record_held_offers(offers)
        else:
            held_offers.extend(offers)
    return "\n".join(lines) if lines else None


def record_held_offers(offers: Iterable[Mapping[str, Any]]) -> None:
    """Write the offers ``build_chat_start_reminder`` held back."""
    for offer in offers:
        append_way_event(**offer)
