"""Pure, dependency-free formatters for Orion's current self records.

Kept separate from ``orion.self_state.reader`` so lightweight services such as
``orion-harness-governor`` (which intentionally does not install SQLAlchemy) can
render ``self:definition``, ``self:showing:<surface>``, and ``self:body`` blocks
without pulling in database drivers or SQLAlchemy.
"""
from __future__ import annotations

from typing import Any

SELF_BODY_CONCEPT_ID = "self:body"
SELF_SHOWING_CONCEPT_PREFIX = "self:showing:"
DEFINITION_UNREADABLE_TEXT = "my self record could not be read"
SELF_BODY_WHERE_TO_READ = "self_concept_history (concept_id = 'self:body')"


def _day_str(written_at: str | None) -> str:
    raw = str(written_at or "")[:10]
    return raw if len(raw) == 10 and raw[4] == "-" and raw[7] == "-" else ""


def _old_note(day: str, age_days: float | None) -> str:
    days_label = f"{int(round(age_days))} days old" if age_days is not None else "old"
    return f"old ({days_label}, written {day})" if day else f"old ({days_label})"


def format_definition_line(record: Any, *, marker: str = "In my own words") -> str | None:
    """Format ``self:definition`` for chat or stance. Never cuts stored text."""
    if record is None:
        return None
    status = str(getattr(record, "status", "fresh") or "fresh")
    if status == "read_failed":
        note = str(getattr(record, "status_note", "") or DEFINITION_UNREADABLE_TEXT).strip()
        return f"{marker}: {note}"
    if status == "absent":
        return None
    text_val = str(getattr(record, "text", "") or "").strip().replace("\n", " ")
    if not text_val:
        return None
    raw_version = getattr(record, "version", None)
    version = int(raw_version) if isinstance(raw_version, int) and not isinstance(raw_version, bool) else 1
    ev_count = int(getattr(record, "evidence_count", 0) or 0)
    day = _day_str(getattr(record, "written_at", None))
    meta_parts = [f"v{version}"]
    if day:
        meta_parts.append(day)
    meta_parts.append(f"{ev_count} evidence refs")
    if status == "cached_after_read_failure":
        note = str(getattr(record, "status_note", "") or "").strip()
        if note:
            meta_parts.append(note)
        if getattr(record, "is_old", False):
            meta_parts.append("old")
    elif status == "old" or getattr(record, "is_old", False):
        note = str(getattr(record, "status_note", "") or "").strip() or _old_note(day, getattr(record, "age_days", None))
        meta_parts.append(note)
    return f"{marker}, written during my own self-inquiry ({', '.join(meta_parts)}): {text_val}"


def format_showing_lines(record: Any) -> list[str]:
    """Format ``self:showing:<surface>`` whole (never cut) as ``[header, text]``."""
    if record is None:
        return []
    status = str(getattr(record, "status", "fresh") or "fresh")
    if status in ("absent", "read_failed"):
        return []
    text_val = str(getattr(record, "text", "") or "").strip()
    if not text_val:
        return []
    concept_id = str(getattr(record, "concept_id", "") or "").strip()
    surface = concept_id.removeprefix(SELF_SHOWING_CONCEPT_PREFIX) if concept_id.startswith(SELF_SHOWING_CONCEPT_PREFIX) else ""
    surface_label = "in chat" if surface == "chat" else ("in Prime" if surface == "prime" else "")
    raw_version = getattr(record, "version", None)
    version = int(raw_version) if isinstance(raw_version, int) and not isinstance(raw_version, bool) else 1
    day = _day_str(getattr(record, "written_at", None))
    bits = [concept_id or "self:showing", f"v{version}"]
    if day:
        bits.append(f"written {day}")
    if status == "cached_after_read_failure":
        note = str(getattr(record, "status_note", "") or "").strip()
        if note:
            bits.append(note)
        if getattr(record, "is_old", False):
            bits.append("old")
    elif status == "old" or getattr(record, "is_old", False):
        note = str(getattr(record, "status_note", "") or "").strip() or _old_note(day, getattr(record, "age_days", None))
        bits.append(note)
    lead = f"How I show up {surface_label}, in my own words" if surface_label else "How I show up, in my own words"
    return [f"{lead} ({', '.join(bits)}):", text_val]


def format_body_pointer_line(record: Any) -> str | None:
    """One-line pointer for ``self:body`` (date, version, where to read the rest). Never prints full prose."""
    if record is None:
        return None
    status = str(getattr(record, "status", "fresh") or "fresh")
    if status in ("absent", "read_failed"):
        return None
    raw_version = getattr(record, "version", None)
    day = _day_str(getattr(record, "written_at", None))
    entry_id = str(getattr(record, "entry_id", "") or "").strip()
    if raw_version is None and not day and not entry_id:
        return None
    bits = [SELF_BODY_CONCEPT_ID]
    if isinstance(raw_version, int) and not isinstance(raw_version, bool):
        bits.append(f"v{raw_version}")
    if day:
        bits.append(f"written {day}")
    if status == "cached_after_read_failure":
        note = str(getattr(record, "status_note", "") or "").strip()
        if note:
            bits.append(note)
        if getattr(record, "is_old", False):
            bits.append("old")
    elif status == "old" or getattr(record, "is_old", False):
        note = str(getattr(record, "status_note", "") or "").strip() or _old_note(day, getattr(record, "age_days", None))
        bits.append(note)
    return f"What I am made of ({', '.join(bits)}): read the full record in {SELF_BODY_WHERE_TO_READ}."
