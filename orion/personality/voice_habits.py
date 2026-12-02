"""Voice habits: which reply-level habits one Orion reply shows, and their rates.

Patch 1 of the voice mirror (docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md).
Orion is later shown these rates about their own Hub replies and writes a voice note choosing
which habits to keep. This module only measures; it never edits a reply.

Built habits are listed in ``HABITS``. Today that is one habit:

- ``contrast_not``: the ", not X" contrast frame. It reuses ``tone_dials._CONTRAST_NOT_RE``
  unchanged (``measure_tone_dials(reply).contrast_not_count > 0``). No new words.

The spec also proposes ``affirm_opener`` and ``retelling``. Both need a fixed word set, and word
sets are a repo-banned exception that needs Juniper's yes. That yes was not given (2026-12-02),
so neither is built. Adding one later is one new ``HabitSpec`` entry in ``HABITS`` (plus its
frozen-tuple hash test and its own labeled precision/recall check). Every caller iterates
``HABITS`` / ``HABIT_NAMES``, so nothing else changes.

A habit reaches Orion only after it clears the detector quality bar on hand labels made blind
(precision >= 0.8 and recall >= 0.6). The result is committed in ``voice_habits_quality.json``
(sample hash and confusion counts only, no reply text); ``cleared_habit_names()`` reads it.

Pure and I/O-free except ``load_quality``, which reads that one committed JSON file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Optional

from orion.personality.tone_dials import measure_tone_dials

# The cut the mirror counts: Orion's Hub replies longer than this many characters (raw length,
# code included, matching ``length(response) > 200`` in SQL). Juniper kept 200 on 2026-12-02,
# with a second verdict over all non-empty replies (``length_sensitive``).
MIN_REPLY_CHARS = 200

# Detector quality bar (spec "Detector quality bar").
MIN_PRECISION = 0.8
MIN_RECALL = 0.6

QUALITY_PATH = Path(__file__).with_name("voice_habits_quality.json")


def _contrast_not(reply: str) -> Optional[bool]:
    dials = measure_tone_dials(reply)
    if dials is None:
        return None
    return dials.contrast_not_count > 0


@dataclass(frozen=True)
class HabitSpec:
    """One built habit.

    ``definition`` is the plain-word definition a blind labeler gets (and nothing else).
    ``readout_label`` is how the readout names the habit to Orion, in plain words.
    ``detect`` returns True / False, or None when the reply has nothing to measure.
    """

    name: str
    definition: str
    readout_label: str
    detect: Callable[[str], Optional[bool]]


HABITS: tuple[HabitSpec, ...] = (
    HabitSpec(
        name="contrast_not",
        definition=(
            "The reply sets one thing against another by saying what something is and then, right "
            "after a comma or a dash, what it is not: \"X, not Y\" or \"X — not Y\" (for example: "
            "\"that is a choice, not a rule\"; \"I want to understand it — not just log it\"). "
            "Mark yes if the reply does this at least once anywhere. Mark no if it never does. A "
            "\"not\" after a comma that sets nothing against anything (\"No, not yet.\") is no."
        ),
        readout_label="set one thing against another with \", not X\"",
        detect=_contrast_not,
    ),
)

HABIT_NAMES: tuple[str, ...] = tuple(h.name for h in HABITS)
HABITS_BY_NAME: Mapping[str, HabitSpec] = MappingProxyType({h.name: h for h in HABITS})


@dataclass(frozen=True)
class VoiceHabits:
    """Which built habits one reply shows. ``hits[name]`` is a bool for every name in HABIT_NAMES."""

    hits: Mapping[str, bool]
    word_count: int
    question_count: int

    def __getitem__(self, name: str) -> bool:
        return self.hits[name]


def measure_voice_habits(reply: str) -> VoiceHabits | None:
    """The built habits of one reply, or None when the reply has nothing to measure (empty, only
    code). Never raises on any ``str``."""
    if not isinstance(reply, str):
        return None
    dials = measure_tone_dials(reply)
    if dials is None:
        return None
    hits: dict[str, bool] = {}
    for spec in HABITS:
        try:
            value = spec.detect(reply)
        except Exception:  # pragma: no cover -- a detector must never break a caller
            value = None
        if value is None:
            return None
        hits[spec.name] = bool(value)
    return VoiceHabits(
        hits=MappingProxyType(hits),
        word_count=dials.word_count,
        question_count=dials.question_count,
    )


@dataclass(frozen=True)
class VoiceRates:
    """Counts and shares over a set of replies. ``n`` counts measurable replies only."""

    n: int
    counts: Mapping[str, int]
    shares: Mapping[str, Optional[float]]
    words_per_reply: Optional[float]
    questions_per_reply: Optional[float]
    unmeasurable: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "counts": dict(self.counts),
            "shares": dict(self.shares),
            "words_per_reply": self.words_per_reply,
            "questions_per_reply": self.questions_per_reply,
            "unmeasurable": self.unmeasurable,
        }


def voice_rates(replies: Iterable[str], *, habit_names: Iterable[str] = HABIT_NAMES) -> VoiceRates:
    """Count each habit over ``replies``. Shares are None when ``n`` is 0. Pure."""
    names = tuple(habit_names)
    for name in names:
        if name not in HABITS_BY_NAME:
            raise KeyError(f"unknown habit {name!r}; built habits: {HABIT_NAMES}")
    counts = {name: 0 for name in names}
    n = unmeasurable = words = questions = 0
    for reply in replies:
        habits = measure_voice_habits(reply)
        if habits is None:
            unmeasurable += 1
            continue
        n += 1
        words += habits.word_count
        questions += habits.question_count
        for name in names:
            counts[name] += int(habits[name])
    shares = {name: (round(counts[name] / n, 4) if n else None) for name in names}
    return VoiceRates(
        n=n,
        counts=MappingProxyType(counts),
        shares=MappingProxyType(shares),
        words_per_reply=round(words / n, 2) if n else None,
        questions_per_reply=round(questions / n, 3) if n else None,
        unmeasurable=unmeasurable,
    )


# ----------------------------------------------------------------- detector quality


@dataclass(frozen=True)
class Confusion:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def precision(self) -> Optional[float]:
        d = self.tp + self.fp
        return round(self.tp / d, 4) if d else None

    @property
    def recall(self) -> Optional[float]:
        d = self.tp + self.fn
        return round(self.tp / d, 4) if d else None

    def passes(self) -> bool:
        p, r = self.precision, self.recall
        return p is not None and r is not None and p >= MIN_PRECISION and r >= MIN_RECALL

    def as_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "precision": self.precision,
            "recall": self.recall,
            "passes": self.passes(),
        }


def confusion(pairs: Iterable[tuple[bool, bool]]) -> Confusion:
    """``pairs`` of (label, detected). Pure."""
    tp = fp = fn = tn = 0
    for label, detected in pairs:
        if label and detected:
            tp += 1
        elif detected:
            fp += 1
        elif label:
            fn += 1
        else:
            tn += 1
    return Confusion(tp=tp, fp=fp, fn=fn, tn=tn)


def load_quality(path: Path | None = None) -> dict[str, Any]:
    """The committed detector-quality record. ``{}`` when the file is missing."""
    p = path or QUALITY_PATH
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def cleared_habit_names(quality: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    """Built habits whose committed confusion counts clear the bar, in ``HABITS`` order.

    The pass is recomputed from the counts, never read from a stored flag, so an edited
    ``passes: true`` cannot clear a habit. A habit with no record does not clear."""
    record = load_quality() if quality is None else quality
    habits = (record or {}).get("habits") or {}
    out: list[str] = []
    for name in HABIT_NAMES:
        counts = habits.get(name) or {}
        try:
            c = Confusion(
                tp=int(counts["tp"]), fp=int(counts["fp"]), fn=int(counts["fn"]), tn=int(counts["tn"])
            )
        except (KeyError, TypeError, ValueError):
            continue
        if c.passes():
            out.append(name)
    return tuple(out)


__all__ = [
    "HABITS",
    "HABIT_NAMES",
    "HABITS_BY_NAME",
    "MIN_PRECISION",
    "MIN_RECALL",
    "MIN_REPLY_CHARS",
    "Confusion",
    "HabitSpec",
    "VoiceHabits",
    "VoiceRates",
    "cleared_habit_names",
    "confusion",
    "load_quality",
    "measure_voice_habits",
    "voice_rates",
]
