"""Voice mirror: Orion's habit choices and the readout Orion sees before writing a voice note.

Spec: docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md. Pure and I/O-free: Hub reads
the rows (services/orion-hub/scripts/voice_readout.py) and this module turns them into numbers.

The choice record. Orion writes one flat property per built habit on their ``:LivedAnswer`` node for
``lived.voice``: ``a.habit_<name> = "keep" | "ease" | "stop" | "no_choice"``. The spec drew this as
one map property (``a.habits = {...}``); FalkorDB cannot store a map as a node property, so the map
is flattened, one property per habit. The node is still the one record of the choice. The mirrored
``self_concept_history`` row copies it into ``evidence_refs`` as ``voice_habit:<name>=<value>``.

A missing key, or a value outside the four, is ``no_choice``. Code never turns silence into ``keep``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.personality.voice_habits import (
    HABIT_NAMES,
    HABITS_BY_NAME,
    VOICE_SOURCE,
    in_population,
    voice_rates,
)

CHOICE_VALUES: tuple[str, ...] = ("keep", "ease", "stop", "no_choice")
NO_CHOICE = "no_choice"
HABIT_PROPERTY_PREFIX = "habit_"
HABIT_REF_PREFIX = "voice_habit:"
READOUT_REF_PREFIX = "voice_readout:"
READOUT_WINDOW_DAYS = 28
SYNTHETIC_MODEL = "<synthetic>"

# The voice note in the chat prompt (spec section 3, "Rendering"). The felt-state lane
# ``orion_voice_note`` reads the newest self:lived:lived.voice row (30 days); cortex-exec puts it on
# the capsule as a CorePageV1; orion/harness/prefix.py renders it after page:origin, cut at
# VOICE_NOTE_RENDER_CHARS by orion.text_fit.fit_to_budget (a sentence end when one falls in the
# second half of the budget, else a word boundary plus "…"). The header carries the version as an
# integer between "v" and a comma so the measurement matches it exactly (VOICE_HEADER_RE below).
VOICE_NOTE_CTX_KEY = "orion_voice_note"
VOICE_NOTE_CONCEPT_ID = "self:lived:lived.voice"
VOICE_NOTE_RENDER_CHARS = 500
# The one pattern that finds the note version in a motor prompt: digits must be followed by a comma,
# so "v1" never matches "v11".
VOICE_HEADER_RE = re.compile(r"\(voice note v(\d+), written ")


VOICE_NOTE_STALE_CTX_KEY = "orion_voice_note_stale"


def voice_note_status(ctx: Mapping[str, Any], *, enabled: bool) -> str:
    """What this turn did with the voice note, for the trace:

    - ``v<N>``: rendered.
    - ``absent``: the read succeeded and there is no row.
    - ``stale:<days>d``: the newest row is older than 30 days, not rendered.
    - ``stale:~<days>d``: as above, but the last read failed, so the age is an estimate.
    - ``read_failed``: the last read failed and no row was ever seen.
    - ``reader_off``: the felt-state reader is disabled, so nothing was read.
    - ``off``: the render flag is off.
    """
    if not enabled:
        return "off"
    page = voice_note_page_from_payload(ctx.get(VOICE_NOTE_CTX_KEY))
    if page is not None:
        return f"v{page.version}"
    marker = ctx.get(VOICE_NOTE_STALE_CTX_KEY)
    if isinstance(marker, Mapping):
        if marker.get("reader_off"):
            return "reader_off"
        if marker.get("age_days") is not None:
            tilde = "~" if marker.get("estimated") else ""
            return f"stale:{tilde}{marker.get('age_days')}d"
        if marker.get("read_failed"):
            return "read_failed"
    return "absent"


def voice_note_as_rendered(content: str) -> str:
    """Orion's voice note as the chat prompt carries it, for the next self-inquiry run, so Orion
    revises the text they have been living with (Orion's review of PR #4346, Q8). When the render
    cut it, a line says so and gives the full length; nothing is cut silently."""
    from orion.text_fit import fit_to_budget

    whole = " ".join(str(content or "").split())
    shown = fit_to_budget(whole, VOICE_NOTE_RENDER_CHARS)
    if shown == whole:
        return whole
    return (
        f"{shown}\n(This is what your chat prompt carries. Your note was {len(whole)} characters; "
        f"the prompt cuts it at {VOICE_NOTE_RENDER_CHARS}.)"
    )


def voice_note_header(version: int, written_at: Optional[str]) -> str:
    return (
        f"How I choose to sound, in my own words (voice note v{int(version)}, "
        f"written {written_at or 'unknown'}):"
    )


def voice_note_page_from_payload(payload: Any):
    """The felt-state lane payload -> ``CorePageV1`` (concept ``self:lived:lived.voice``), or None
    when there is no usable note. The text is Orion's, whole; the render applies the cut."""
    from orion.schemas.thought import CorePageV1

    if not isinstance(payload, Mapping):
        return None
    if str(payload.get("concept_id") or VOICE_NOTE_CONCEPT_ID) != VOICE_NOTE_CONCEPT_ID:
        return None
    text = " ".join(str(payload.get("content") or "").split())
    if not text:
        return None
    try:
        version = int(payload.get("version") or 0)
    except (TypeError, ValueError):
        version = 0
    if version <= 0:
        return None
    refs = payload.get("evidence_refs")
    return CorePageV1(
        concept_id=VOICE_NOTE_CONCEPT_ID, version=version, text=text,
        written_at=str(payload.get("created_at") or "")[:10] or None,
        evidence_count=len(refs) if isinstance(refs, list) else 0,
    )


def habit_property(name: str) -> str:
    """The node property that holds Orion's choice for one habit."""
    return f"{HABIT_PROPERTY_PREFIX}{name}"


def normalize_choice(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if text in CHOICE_VALUES else NO_CHOICE


def normalize_choices(raw: Mapping[str, Any] | None, names: Sequence[str] = HABIT_NAMES) -> dict[str, str]:
    """``{habit: value}`` for every name, from a node row (``habit_<name>`` keys) or a plain map."""
    raw = raw or {}
    out: dict[str, str] = {}
    for name in names:
        value = raw.get(habit_property(name), raw.get(name))
        out[name] = normalize_choice(value)
    return out


def choice_refs(choices: Mapping[str, str]) -> list[str]:
    """The mirrored evidence refs, in ``HABIT_NAMES`` order."""
    return [f"{HABIT_REF_PREFIX}{name}={normalize_choice(choices.get(name))}" for name in HABIT_NAMES]


def parse_choice_refs(refs: Iterable[str]) -> dict[str, str]:
    """Back from refs. A habit with no ref is ``no_choice``. Unknown habit names are ignored."""
    found: dict[str, str] = {}
    for ref in refs or ():
        text = str(ref or "")
        if not text.startswith(HABIT_REF_PREFIX) or "=" not in text:
            continue
        name, value = text[len(HABIT_REF_PREFIX):].split("=", 1)
        if name in HABITS_BY_NAME and name not in found:
            found[name] = normalize_choice(value)
    return {name: found.get(name, NO_CHOICE) for name in HABIT_NAMES}


# A rate prints as a percent only over at least this many long replies (the measurement's block
# size). Below it the readout gives the count and says it is too few (Orion's review of #4325, Q9).
MIN_RATE_N = 40


def readout_refs_for_run(evidence: Iterable[str], run_id: str) -> tuple[list[str], int]:
    """The voice note's evidence with every ``voice_readout:`` ref checked against the run that
    showed the readout: a ref naming another run is dropped (it points at numbers this note was not
    shown), and this run's own ref is added once. Returns (refs, dropped). Pure.
    Orion's review of #4325, Q10."""
    own = f"{READOUT_REF_PREFIX}{run_id}"
    out: list[str] = []
    dropped = 0
    for ref in evidence or ():
        ref = str(ref)
        if ref.startswith(READOUT_REF_PREFIX) and ref != own:
            dropped += 1
            continue
        if ref not in out:
            out.append(ref)
    if run_id and own not in out:
        out.append(own)
    return out, dropped


@dataclass(frozen=True)
class ReplyRow:
    """One of Orion's Hub replies, as the readout and the measurement see it. No text is kept
    beyond the computation: callers pass ``response`` in and only numbers come out."""

    correlation_id: str
    response: str
    served_model: Optional[str]
    source: Optional[str] = VOICE_SOURCE


def dedupe_replies(rows: Iterable[ReplyRow]) -> list[ReplyRow]:
    """One reply per correlation_id, first seen wins."""
    seen: set[str] = set()
    out: list[ReplyRow] = []
    for row in rows:
        if row.correlation_id and row.correlation_id in seen:
            continue
        if row.correlation_id:
            seen.add(row.correlation_id)
        out.append(row)
    return out


def current_model(rows: Sequence[ReplyRow]) -> Optional[str]:
    """The served model of the newest reply that has a real one (rows newest first)."""
    for row in rows:
        model = (row.served_model or "").strip()
        if model and model != SYNTHETIC_MODEL:
            return model
    return None


@dataclass(frozen=True)
class VoiceReadout:
    """What Orion is shown, as numbers. ``as_constants`` is what the decision row stores."""

    window_days: int
    model: Optional[str]
    shown_habits: tuple[str, ...]
    rates: Optional[dict[str, Any]]  # VoiceRates.as_dict() over long replies on ``model``
    all_replies_on_model: int = 0
    left_out: dict[str, int] = field(default_factory=dict)  # other models, synthetic, no model
    choices: dict[str, str] = field(default_factory=dict)
    error: Optional[str] = None  # error class when the read failed
    failed_at: Optional[str] = None  # date of this failed read (YYYY-MM-DD)
    last_good_at: Optional[str] = None  # date of the last readout that did not fail
    has_note: Optional[bool] = False  # whether Orion has written a voice note before; None = could not be read
    previous_model: Optional[str] = None  # the newest other model in the window, if any
    previous_rates: Optional[dict[str, Any]] = None  # same rates over that model's long replies

    def as_constants(self) -> dict[str, Any]:
        return {
            "window_days": self.window_days,
            "model": self.model,
            "shown_habits": list(self.shown_habits),
            "rates": self.rates,
            "all_replies_on_model": self.all_replies_on_model,
            "left_out": dict(self.left_out),
            "choices": dict(self.choices),
            "error": self.error,
            "failed_at": self.failed_at,
            "last_good_at": self.last_good_at,
            "has_note": self.has_note,
            "previous_model": self.previous_model,
            "previous_rates": self.previous_rates,
        }


def build_readout(
    rows: Sequence[ReplyRow],
    *,
    shown_habits: Sequence[str],
    choices: Mapping[str, str],
    window_days: int = READOUT_WINDOW_DAYS,
) -> VoiceReadout:
    """Rates over the window's long replies served by the current model. Rows newest first.
    Replies from other models, ``<synthetic>``, and with no model are counted, never pooled in."""
    rows = dedupe_replies(rows)
    model = current_model(rows)
    left_out = {"other_models": 0, "synthetic": 0, "no_model": 0}
    previous_model: Optional[str] = None
    on_previous: list[str] = []
    on_model: list[str] = []
    all_on_model = 0
    for row in rows:
        if (row.source or "") != VOICE_SOURCE:
            continue  # not a Hub reply: outside the population entirely
        served = (row.served_model or "").strip()
        if not served:
            left_out["no_model"] += 1
            continue
        if served == SYNTHETIC_MODEL:
            left_out["synthetic"] += 1
            continue
        if served != model:
            left_out["other_models"] += 1
            previous_model = previous_model or served  # rows are newest first
            if served == previous_model and in_population(row.source, row.response):
                on_previous.append(row.response)
            continue
        if not (row.response or "").strip():
            continue
        all_on_model += 1
        if in_population(row.source, row.response):  # the one rule the labeled sample used
            on_model.append(row.response)
    shown = tuple(h for h in HABIT_NAMES if h in set(shown_habits))
    rates = voice_rates(on_model, habit_names=shown).as_dict() if shown else None
    previous_rates = voice_rates(on_previous, habit_names=shown).as_dict() if shown and previous_model else None
    return VoiceReadout(
        window_days=window_days,
        model=model,
        shown_habits=shown,
        rates=rates,
        all_replies_on_model=all_on_model,
        left_out=left_out,
        choices=normalize_choices(choices),
        previous_model=previous_model,
        previous_rates=previous_rates,
    )


def failed_readout(
    error_class: str,
    *,
    choices: Mapping[str, str],
    failed_at: Optional[str] = None,
    last_good_at: Optional[str] = None,
    window_days: int = READOUT_WINDOW_DAYS,
) -> VoiceReadout:
    return VoiceReadout(
        window_days=window_days,
        model=None,
        shown_habits=(),
        rates=None,
        choices=normalize_choices(choices),
        error=str(error_class)[:64],
        failed_at=failed_at,
        last_good_at=last_good_at,
    )


__all__ = [
    "MIN_RATE_N",
    "readout_refs_for_run",
    "CHOICE_VALUES",
    "HABIT_REF_PREFIX",
    "NO_CHOICE",
    "READOUT_REF_PREFIX",
    "READOUT_WINDOW_DAYS",
    "VOICE_HEADER_RE",
    "VOICE_NOTE_CONCEPT_ID",
    "VOICE_NOTE_CTX_KEY",
    "VOICE_NOTE_RENDER_CHARS",
    "VOICE_NOTE_STALE_CTX_KEY",
    "voice_note_status",
    "voice_note_as_rendered",
    "voice_note_header",
    "voice_note_page_from_payload",
    "ReplyRow",
    "VoiceReadout",
    "build_readout",
    "choice_refs",
    "current_model",
    "dedupe_replies",
    "failed_readout",
    "habit_property",
    "normalize_choice",
    "normalize_choices",
    "parse_choice_refs",
]
