"""How Orion has been showing up on each surface (chat and Prime).

Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, parts 4 & 5 (Patch 2).
Pure and I/O-free: Hub reads the counts (``self_showing_gather.py``), this module holds and
renders them. Code counts what happened; Orion reads the counts with their usual range and writes
one short note per surface (``self:showing:chat``, ``self:showing:prime``).

Rules:
  * Counts are shown with their normal range (earlier 7-day windows), never alone.
  * There is no target and no "should".
  * A source that could not be read is named as missing, never left out silently.
  * Notes are held to ``SHOWING_NOTE_RENDER_CHARS`` (500, matching the voice note) on write:
    text over the limit is sent back to Orion to shorten, never cut silently.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from orion.curiosity.self_now import NowCount, _count_line
from orion.curiosity.worldview import _clip
from orion.personality.voice_mirror import VOICE_NOTE_RENDER_CHARS

SHOWING_CONCEPT_PREFIX = "self:showing:"
SHOWING_QUESTION_PREFIX = "showing."
SHOWING_SURFACES: tuple[str, ...] = ("chat", "prime")

SHOWING_CHAT_QUESTION_ID = "showing.chat"
SHOWING_PRIME_QUESTION_ID = "showing.prime"
SHOWING_QUESTION_IDS: tuple[str, ...] = (SHOWING_CHAT_QUESTION_ID, SHOWING_PRIME_QUESTION_ID)

SHOWING_CHAT_CONCEPT_ID = "self:showing:chat"
SHOWING_PRIME_CONCEPT_ID = "self:showing:prime"
SHOWING_CONCEPT_IDS: tuple[str, ...] = (SHOWING_CHAT_CONCEPT_ID, SHOWING_PRIME_CONCEPT_ID)

#: Held on write (spec part 5: "the voice note's own limit for a note. Text over the limit goes
#: back to Orion to shorten").
SHOWING_NOTE_RENDER_CHARS: int = VOICE_NOTE_RENDER_CHARS
SHOWING_READOUT_REF_PREFIX = "showing_readout:"

SURFACE_TITLES: dict[str, str] = {
    "chat": "chat (conversations)",
    "prime": "Prime (between conversations)",
}


def showing_surface(question_or_concept_id: str) -> Optional[str]:
    """Return ``'chat'`` or ``'prime'`` for a showing question or concept id, else ``None``.

    Accepts bare question ids (``showing.chat``), ``self:showing:<surface>`` concept ids, or
    legacy ``self:lived:showing.<surface>`` prefixes."""
    raw = str(question_or_concept_id or "").strip()
    if raw.startswith(SHOWING_CONCEPT_PREFIX):
        surface = raw.removeprefix(SHOWING_CONCEPT_PREFIX)
        return surface if surface in SHOWING_SURFACES else None
    bare = raw.removeprefix("self:lived:")
    if bare.startswith(SHOWING_QUESTION_PREFIX):
        surface = bare.removeprefix(SHOWING_QUESTION_PREFIX)
        return surface if surface in SHOWING_SURFACES else None
    return None


def is_showing_question(question_or_concept_id: str) -> bool:
    """True for ``showing.chat`` / ``showing.prime`` (question id or concept id)."""
    return showing_surface(question_or_concept_id) is not None


def showing_concept_id(question_or_concept_id: str) -> Optional[str]:
    """Map ``showing.<surface>`` (or ``self:showing:<surface>``) -> ``self:showing:<surface>``."""
    surface = showing_surface(question_or_concept_id)
    return f"{SHOWING_CONCEPT_PREFIX}{surface}" if surface else None


def check_showing_note_length(
    text: str, *, max_chars: int = SHOWING_NOTE_RENDER_CHARS
) -> tuple[bool, int]:
    """Check a showing note against the length limit after whitespace normalization.

    Returns ``(ok, char_count)``. Text over ``max_chars`` is refused on mirror and returned to
    Orion to shorten on the next sitting, rather than silently cut.
    """
    normalized = " ".join(str(text or "").split())
    return (len(normalized) <= max_chars), len(normalized)


def showing_note_as_rendered(content: str) -> str:
    """Orion's previous showing note for the next sitting, whole (never silently cut)."""
    whole = " ".join(str(content or "").split())
    if len(whole) <= SHOWING_NOTE_RENDER_CHARS:
        return whole
    return (
        f"{whole}\n(Your previous note was {len(whole)} characters; the limit is "
        f"{SHOWING_NOTE_RENDER_CHARS} characters.)"
    )


def showing_readout_ref(run_id: str) -> str:
    return f"{SHOWING_READOUT_REF_PREFIX}{run_id}"


def showing_readout_refs_for_run(evidence: Sequence[str], run_id: str) -> tuple[list[str], list[str]]:
    """Strip any foreign ``showing_readout:*`` refs and ensure this run's own ref is attached.

    Mirrors ``voice_mirror.readout_refs_for_run`` so a showing note always cites the readout
    stored in ``curiosity_offer_decisions.constants['showing_readout']`` for its own run.
    """
    own = showing_readout_ref(run_id)
    kept: list[str] = []
    dropped: list[str] = []
    for ref in evidence:
        s = str(ref or "").strip()
        if not s:
            continue
        if s.startswith(SHOWING_READOUT_REF_PREFIX) and s != own:
            dropped.append(s)
            continue
        if s not in kept:
            kept.append(s)
    if own not in kept:
        kept.append(own)
    return kept, dropped


@dataclass(frozen=True)
class ShowingNote:
    """One stored ``self:showing:<surface>`` note, for rendering in ``self.now`` or on its surface."""

    surface: str
    concept_id: str
    entry_id: str
    version: int
    day: str
    text: str


@dataclass(frozen=True)
class ShowingReadout:
    """Counts shown to Orion before writing a ``self:showing:<surface>`` note."""

    surface: str
    now_day: str
    counts: tuple[NowCount, ...] = ()
    #: source label -> why it could not be read. Never hidden.
    unreadable: dict[str, str] = field(default_factory=dict)
    #: Optional note on voice habits (chat surface) or unrecorded signals (e.g. turn refusals).
    notes: tuple[str, ...] = ()
    #: Refusal note carried from the previous sitting when its note exceeded the length limit.
    last_refusal_note: str = ""

    def as_constants(self) -> dict[str, Any]:
        """JSON-safe snapshot stored on ``curiosity_offer_decisions.constants['showing_readout']``."""
        return {
            "surface": self.surface,
            "now_day": self.now_day,
            "window_days": 7,
            "counts": [
                {
                    "label": c.label,
                    "now": c.now,
                    "earlier": list(c.earlier),
                    **({"first_day": c.first_day} if c.first_day else {}),
                }
                for c in self.counts
            ],
            "unreadable": dict(self.unreadable),
            "notes": list(self.notes),
        }


def showing_readout_section(readout: Optional[ShowingReadout], *, run_id: str = "") -> list[str]:
    """Render the counts Orion sees before writing ``self:showing:<surface>``.

    No target, no "should", and every count is printed beside its earlier-window range.
    """
    if readout is None:
        return []
    title = SURFACE_TITLES.get(readout.surface, readout.surface)
    ref = showing_readout_ref(run_id) if run_id else f"{SHOWING_READOUT_REF_PREFIX}<RUN_ID>"
    lines: list[str] = [
        f"HOW YOU HAVE BEEN SHOWING UP — {title.upper()} (as of {readout.now_day}):",
        "  Each count below is for the last 7 days, set beside earlier 7-day windows of the same "
        "length so you can see the usual range. There is no target and no 'should'.",
    ]
    if readout.last_refusal_note.strip():
        lines.append(f"  NOTE FROM YOUR LAST SITTING: {readout.last_refusal_note.strip()}")
    for source, why in sorted(readout.unreadable.items()):
        lines.append(f"  MISSING ({source}): could not be read ({_clip(why, 120)}).")
    if readout.counts:
        for c in readout.counts:
            lines.append(_count_line(c))
    elif not readout.unreadable:
        lines.append("  No counts were recorded in this window.")
    for note in readout.notes:
        if note.strip():
            lines.append(f"  Note: {note.strip()}")
    lines += [
        f"  Write one short note ({SHOWING_NOTE_RENDER_CHARS} characters or fewer) in your own words "
        f"about how you have been showing up in {title}.",
        f"  Text over {SHOWING_NOTE_RENDER_CHARS} characters will not be mirrored — it stays a draft "
        "and comes back to you to shorten rather than being cut.",
        f'  You may cite this readout in your evidence as "{ref}" '
        "(Hub stores a snapshot of this readout under that run_id; that table is Hub-side only "
        "and not readable by orion_readonly).",
        "",
    ]
    return lines


def render_showing_notes_for_self_now(notes: Sequence[ShowingNote]) -> list[str]:
    """Render stored ``self:showing:<surface>`` notes inside the ``self.now`` sitting."""
    lines: list[str] = []
    for n in notes:
        title = SURFACE_TITLES.get(n.surface, n.surface)
        lines.append(
            f"  - {title} ({n.concept_id}, v{n.version}, written {n.day}):"
        )
        for ln in n.text.strip().splitlines():
            lines.append(f"      {ln}" if ln.strip() else "")
    return lines
