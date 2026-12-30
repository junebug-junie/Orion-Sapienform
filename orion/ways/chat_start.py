"""Chat-start and pursuit-start map reminder builders (Patch 3).

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (section 4).

Rules enforced here:
- Titles only, never bodies.
- Chat start: at most ONE page and ONE way (<= 2 lines total), from exact named refs only
  (attachments, open pursuit, refs from the last turn of this chat).
- Pre-resolved outside prefix.py so prefix.py still never touches ORION_DIG_HOME or /wiki.
- Returns None whenever ORION_WAYS_ENABLED=0, ORION_MAP_REMINDER_ENABLED=0, or `wiki map quiet`.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from orion.ways.record import append_way_event, map_reminder_enabled
from orion.ways.spot import format_reminder_lines, select_reminders

_PR_REF_RE = re.compile(r"\b(?:PR\s*#|pr:)(\d+)\b", re.I)
_ISSUE_REF_RE = re.compile(r"\b(?:issue\s*#|issue:)(\d+)\b", re.I)
_PURSUIT_REF_RE = re.compile(r"\b(pursuit_[0-9a-f]{12})\b")
_FILE_REF_RE = re.compile(r"\bfile:([A-Za-z0-9_./-]{2,180})")


def extract_chat_named_refs(
    *,
    attachments: Iterable[Any] | None = None,
    recent_turns: Iterable[Any] | None = None,
    open_pursuit_id: str | None = None,
) -> list[str]:
    """Extract exact named refs from attachments, open pursuit, and the last turn of this chat."""
    refs: list[str] = []

    def _add(ref: str) -> None:
        if ref and ref not in refs:
            refs.append(ref)

    if open_pursuit_id and _PURSUIT_REF_RE.fullmatch(open_pursuit_id.strip()):
        _add(f"pursuit:{open_pursuit_id.strip()}")

    for att in attachments or ():
        for field in ("path", "file_path", "filename", "name"):
            val = getattr(att, field, None) if not isinstance(att, Mapping) else att.get(field)
            if isinstance(val, str) and val.strip():
                _add(f"file:{val.strip()}")

    turns_list = list(recent_turns or ())
    if turns_list:
        last = turns_list[-1]
        text = ""
        for field in ("content", "text", "message", "body"):
            val = getattr(last, field, None) if not isinstance(last, Mapping) else last.get(field)
            if isinstance(val, str) and val.strip():
                text = val
                break
        if text:
            for n in _PR_REF_RE.findall(text):
                _add(f"pr:{n}")
            for n in _ISSUE_REF_RE.findall(text):
                _add(f"issue:{n}")
            for pid in _PURSUIT_REF_RE.findall(text):
                _add(f"pursuit:{pid}")
            for fp in _FILE_REF_RE.findall(text):
                _add(f"file:{fp}")

    return refs


def build_chat_start_reminder(
    *,
    refs: Iterable[str],
    turn_id: str,
    wiki_root: Path | None = None,
    pages_by_slug: Mapping[str, dict[str, Any]] | None = None,
    clean_slugs: set[str] | None = None,
    record_offers: bool = True,
    pending_offers: list[dict[str, Any]] | None = None,
    environ: dict[str, str] | None = None,
) -> str | None:
    """Return at most 2 title-only 'On your map:' lines (<=1 way, <=1 page) for a chat turn start, or None.

    With ``pending_offers`` the offers go into that list instead of the record. The caller passes them to
    ``record_pending_offers`` once the prompt goes to a model, so a turn that dies first offered nothing."""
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
             "spot": w.get("matched_spot"), "seat": w.get("seat"), "can_answer": True}
            for w in ways[:1]
        ]
        if pending_offers is None:
            record_pending_offers(offers)
        else:
            pending_offers.extend(offers)
    return "\n".join(lines) if lines else None


def record_pending_offers(offers: Iterable[Mapping[str, Any]]) -> None:
    """Write the offers ``build_chat_start_reminder`` held back."""
    for offer in offers:
        append_way_event(**offer)


def build_pursuit_start_reminder(
    *,
    pursuit_id: str,
    open_step_refs: Iterable[str] = (),
    shapes: Iterable[str] = (),
    turn_id: str,
    wiki_root: Path | None = None,
    pages_by_slug: Mapping[str, dict[str, Any]] | None = None,
    clean_slugs: set[str] | None = None,
    record_offers: bool = True,
    environ: dict[str, str] | None = None,
) -> str | None:
    """Return title-only 'On your map:' lines (<=2 ways, <=2 pages) for a pursuit turn start, or None."""
    if not map_reminder_enabled(environ):
        return None
    ref_list = [f"pursuit:{pursuit_id}"] + [r for r in open_step_refs if r]
    shape_list = [s for s in shapes if s]
    root = wiki_root or (Path((environ or os.environ).get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "wiki")
    if pages_by_slug is None or clean_slugs is None:
        from orion.dig.wiki import load_map_index
        pages_by_slug, clean_slugs = load_map_index(root, current_turn_id=turn_id, environ=environ)

    ways, pages = select_reminders(
        root,
        pages_by_slug=pages_by_slug,
        clean_slugs=clean_slugs,
        refs=ref_list,
        shapes=shape_list,
        max_ways=2,
        max_pages=2,
    )
    if not ways and not pages:
        return None
    lines = format_reminder_lines(ways, pages)
    if record_offers:
        for w in ways:
            append_way_event(
                root,
                "offered",
                w["slug"],
                turn_id=turn_id,
                spot=w.get("matched_spot"),
                seat=w.get("seat"),
                can_answer=True,
            )
    return "\n".join(lines) if lines else None
