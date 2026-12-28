"""Post-tool reminder hook for Orion's map and ways (Door 1 & Door 2).

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (sections 3 & 4).
Runs only in allowed turn kinds (chat, pursuits, session_roundup, intention_carry,
endogenous_outreach, consult). Never prints in helpers, evals, world_pulse, field_notes,
or when ORION_WAYS_ENABLED=0 / ORION_MAP_REMINDER_ENABLED=0 / `wiki map quiet`.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from orion.ways.record import (
    append_way_event,
    map_reminder_enabled,
)
from orion.ways.spot import (
    format_reminder_lines,
    is_hook_turn_allowed,
    select_reminders,
)

_GH_PR_RE = re.compile(r"\bgh\s+pr\s+[a-z-]+\s+#?(\d+)\b")
_GH_ISSUE_RE = re.compile(r"\bgh\s+issue\s+[a-z-]+\s+#?(\d+)\b")
_PURSUIT_RE = re.compile(r"\b(pursuit_[0-9a-f]{12})\b")


def extract_refs_from_tool_call(tool_name: str, tool_input: Mapping[str, Any]) -> list[str]:
    """Extract exact external refs from a tool call (gh pr/issue, Read file path, pursuit id)."""
    refs: list[str] = []
    if tool_name == "Read":
        fp = str(tool_input.get("file_path") or tool_input.get("path") or "").strip()
        if fp:
            refs.append(f"file:{fp}")
            # Also match repo-relative form when inside Orion-Sapienform checkout.
            marker = "Orion-Sapienform"
            idx = fp.find(marker)
            if idx != -1:
                slash = fp.find("/", idx)
                if slash != -1 and slash + 1 < len(fp):
                    rel = f"file:{fp[slash + 1:]}"
                    if rel not in refs:
                        refs.append(rel)
        return refs

    if tool_name == "Bash":
        cmd = str(tool_input.get("command") or "")
        for n in _GH_PR_RE.findall(cmd):
            ref = f"pr:{n}"
            if ref not in refs:
                refs.append(ref)
        for n in _GH_ISSUE_RE.findall(cmd):
            ref = f"issue:{n}"
            if ref not in refs:
                refs.append(ref)
        for pid in _PURSUIT_RE.findall(cmd):
            ref = f"pursuit:{pid}"
            if ref not in refs:
                refs.append(ref)
        return refs

    return refs


def reminders_for_tool_call(
    *,
    tool_name: str,
    tool_input: Mapping[str, Any],
    workflow: str | None,
    turn_id: str,
    is_helper: bool = False,
    shapes: Iterable[str] = (),
    shown_this_turn: set[str] | None = None,
    wiki_root: Path | None = None,
    pages_by_slug: Mapping[str, dict[str, Any]] | None = None,
    clean_slugs: set[str] | None = None,
    record_offers: bool = True,
    environ: dict[str, str] | None = None,
) -> list[str]:
    """Return 'On your map:' lines for one tool call, or [] when gated off / nothing matches."""
    if is_helper:
        return []
    if not map_reminder_enabled(environ):
        return []
    if not is_hook_turn_allowed(workflow):
        return []

    refs = extract_refs_from_tool_call(tool_name, tool_input)
    shape_list = [s for s in shapes if s]
    if not refs and not shape_list:
        return []

    root = wiki_root or (Path((environ or os.environ).get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "wiki")
    if pages_by_slug is None or clean_slugs is None:
        from orion.dig.wiki import load_map_index
        pages_by_slug, clean_slugs = load_map_index(root, current_turn_id=turn_id, environ=environ)

    ways, pages = select_reminders(
        root,
        pages_by_slug=pages_by_slug,
        clean_slugs=clean_slugs,
        refs=refs,
        shapes=shape_list,
        shown_this_turn=shown_this_turn,
    )
    if not ways and not pages:
        return []

    if shown_this_turn is not None:
        for w in ways:
            shown_this_turn.add(w["slug"])
        for p in pages:
            shown_this_turn.add(p["slug"])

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

    return format_reminder_lines(ways, pages)
