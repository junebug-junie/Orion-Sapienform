"""Voice habits: which reply-level habits one Orion reply shows, and their rates.

Patch 1 of the voice mirror (docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md).
Orion is later shown these rates about their own Hub replies and writes a voice note choosing
which habits to keep. This module only measures; it never edits a reply.

Built habits are listed in ``HABITS``. Today that is one habit:

- ``contrast_not``: the ", not X" contrast frame. It reuses ``tone_dials._CONTRAST_NOT_RE``
  unchanged (``measure_tone_dials(reply).contrast_not_count > 0``). No new words.

The spec also proposes ``affirm_opener`` and ``retelling``. Both need a fixed word set, and word
sets are a repo-banned exception that needs Juniper's yes. That yes was not given (2026-12-02),
so neither is built. Adding one later is one new ``HabitSpec`` entry in ``HABITS``, a
frozen-tuple hash test for its word set, and its own blind labeling round
(``check_voice_habit_labels.py ... --habits <name>``), which is scored and committed per habit
without touching the other habits' records. Every caller iterates ``HABITS`` / ``HABIT_NAMES``.

A habit reaches Orion only after it clears the detector quality bar on hand labels made blind
(precision >= 0.8 and recall >= 0.6, on at least 60 labels). The result is committed in
``voice_habits_quality.json`` (sample hash and confusion counts only, no reply text);
``cleared_habit_names()`` reads it, and a record stops clearing when the detector or the
definition changes after the check.

Pure and I/O-free except ``load_quality``, which reads that one committed JSON file.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Optional

from orion.personality.tone_dials import _CONTRAST_NOT_RE, ToneDials, measure_tone_dials

# The cut the mirror counts: Orion's Hub replies longer than this many characters (raw length,
# code included, matching ``length(response) > 200`` in SQL). Juniper kept 200 on 2026-12-02,
# with a second verdict over all non-empty replies (``length_sensitive``).
MIN_REPLY_CHARS = 200
# The population every voice number is about: Orion's Hub replies (chat_history_log.source).
VOICE_SOURCE = "hub_orion"


def in_population(source: Optional[str], response: Optional[str]) -> bool:
    """The ONE rule for which replies the mirror counts (Orion, PR #4319 Q8): a Hub reply longer
    than MIN_REPLY_CHARS raw characters. The labeled sample, the weekly table, and the readout all
    pass rows through this, so the checked precision and recall are about the same population
    the readout reports. This is the rule of record. The readout SQL does NOT pre-filter length:
    it needs every non-empty reply for the "N long replies (M in all)" line, and the window is a
    few hundred rows (26-40 ms for 28 days, measured 2026-12-03)."""
    return (source or "") == VOICE_SOURCE and len(response or "") > MIN_REPLY_CHARS

# Detector quality bar (spec "Detector quality bar").
MIN_PRECISION = 0.8
MIN_RECALL = 0.6
# A habit clears only on at least this many labeled replies (the spec's 60-reply sample).
MIN_LABELED = 60
# Juniper's spot-check verdicts that let a habit clear. "pending" and "definition_rejected" do not.
SPOT_CHECK_CLEARS = ("agreed", "corrected")

QUALITY_PATH = Path(__file__).with_name("voice_habits_quality.json")


def _contrast_not(reply: str, dials: ToneDials) -> bool:
    # Known gap (Orion, PR #4319 Q2): tone_dials also counts a one-word head such as "No, not
    # yet.", which the definition calls no. Shape alone cannot drop it without dropping real
    # one-word contrasts ("Recent, not present." -- a labeled yes). Its size is not measured by
    # any frozen query; the next labeling round aligns the definition instead (issue #4339).
    return dials.contrast_not_count > 0


def _input_shaping() -> str:
    """What decides which text a detector sees (Orion, #4319 Q3 on #4325): code stripping, URL
    folding, list / heading markers, the cut-short marker. Part of every habit's fingerprint, so
    changing any of them un-clears the habit until it is checked again."""
    import inspect

    from orion.personality import tone_dials as td

    try:
        strip_src = inspect.getsource(td._strip_code)
    except (OSError, TypeError):  # no source shipped: fall back to the compiled body
        strip_src = td._strip_code.__code__.co_code.hex()
    return "\x1e".join([
        strip_src, td._FENCE_LINE_RE.pattern, td._INLINE_FENCE_RE.pattern, td._URL_RE.pattern,
        td._LIST_RE.pattern, td._HEADING_RE.pattern, td.CUT_SHORT_MARKER,
    ])


def _fingerprint(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class HabitSpec:
    """One built habit.

    ``definition`` is the plain-word definition a blind labeler gets (and nothing else).
    ``readout_label`` is how the readout names the habit to Orion, in plain words.
    ``detect`` gets the reply and its tone dials (never None) and returns True / False.
    ``fingerprint`` changes whenever the detector's behavior can change (for contrast_not: the
    tone_dials pattern and flags, and the input shaping in ``_input_shaping``: code stripping,
    URL folding, list / heading markers). A committed quality record clears the habit only while its
    fingerprint and definition hash match the code, so editing the detector un-clears it until
    it is checked again.
    """

    name: str
    definition: str
    readout_label: str
    detect: Callable[[str, ToneDials], bool]
    fingerprint: str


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
        fingerprint=_fingerprint(
            "contrast_not", "v1", _CONTRAST_NOT_RE.pattern, str(int(_CONTRAST_NOT_RE.flags)), _input_shaping()
        ),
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
    first_person_per_100_words: float = 0.0  # tone_dials companion dial (reported, never flagged)

    def __getitem__(self, name: str) -> bool:
        return self.hits[name]


def measure_voice_habits(reply: str) -> VoiceHabits | None:
    """The built habits of one reply, or None when the reply has nothing to measure (empty, only
    code: ``measure_tone_dials`` returns None). That rule is shared by every habit, so all habits
    count over the same replies. A detector always answers for a measurable reply. Never raises."""
    if not isinstance(reply, str):
        return None
    dials = measure_tone_dials(reply)
    if dials is None:
        return None
    hits: dict[str, bool] = {}
    for spec in HABITS:
        try:
            hits[spec.name] = bool(spec.detect(reply, dials))
        except Exception:  # pragma: no cover -- a detector must never break a caller
            return None
    return VoiceHabits(
        hits=MappingProxyType(hits),
        word_count=dials.word_count,
        question_count=dials.question_count,
        first_person_per_100_words=dials.first_person_singular_per_100_words,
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
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}  # an unreadable record clears no habit; it never crashes a run
    return data if isinstance(data, dict) else {}


def definition_sha(names: Iterable[str]) -> str:
    """SHA-256 of the definitions a labeler was given for one labeling round (these habits)."""
    blob = json.dumps({n: HABITS_BY_NAME[n].definition for n in names}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _counts(record: Mapping[str, Any]) -> Optional[Confusion]:
    try:
        values = [record[k] for k in ("tp", "fp", "fn", "tn")]
    except (KeyError, TypeError):
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in values):
        return None
    return Confusion(*values)


def habit_clears(name: str, record: Mapping[str, Any] | None) -> bool:
    """Whether one habit's committed record clears it today. All must hold:

    - the counts are non-negative integers over at least ``MIN_LABELED`` labeled replies;
    - precision and recall, recomputed from the counts (never a stored flag), clear the bar;
    - the record's ``detector_fingerprint`` matches the code's detector now;
    - the record's ``definition_sha256`` (what the labeler was given, over ``labeled_habits``)
      matches the definitions in the code now;
    - Juniper has spot-checked the spot-check list (least certain plus random) and did not reject the definition
      (``labels.spot_check_status`` is ``agreed`` or ``corrected``) for THIS habit, and the record
      carries the sha256 of the spot-check list that verdict was given on. Pending blocks
      (Orion, #4319 Q6; round 2 Q5);
    - the labeler's transcript attestation says ``blind`` is true (round 2 Q1). The attestation is a
      best-effort record of the tool calls the labeler ran, not proof of blindness; Juniper's spot
      check is the independent gate."""
    spec = HABITS_BY_NAME.get(name)
    if spec is None or not record:
        return False
    c = _counts(record)
    if c is None or c.tp + c.fp + c.fn + c.tn < MIN_LABELED or not c.passes():
        return False
    if record.get("detector_fingerprint") != spec.fingerprint:
        return False
    labeled = record.get("labeled_habits")
    if not isinstance(labeled, list) or name not in labeled or any(n not in HABITS_BY_NAME for n in labeled):
        return False
    if record.get("definition_sha256") != definition_sha(labeled):
        return False
    labels = record.get("labels")
    if not isinstance(labels, Mapping) or labels.get("spot_check_status") not in SPOT_CHECK_CLEARS:
        return False
    if not _is_sha256(labels.get("spot_list_sha256")):
        return False
    attestation = labels.get("blind_attestation")
    return (isinstance(attestation, Mapping) and attestation.get("blind") is True
            and _is_sha256(attestation.get("transcript_sha256")))


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def cleared_habit_names(quality: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    """Built habits whose committed record clears them (``habit_clears``), in ``HABITS`` order."""
    record = load_quality() if quality is None else quality
    habits = (record or {}).get("habits") or {}
    return tuple(name for name in HABIT_NAMES if habit_clears(name, habits.get(name)))


def apply_spot_overlay(
    quality: Mapping[str, Any] | None,
    overlay: Mapping[str, Any] | None,
    *,
    current_list_sha256: str | None = None,
) -> dict[str, Any]:
    """Merge a Hub eval_label_review verdict into a quality dict (pure).

    ``overlay`` keys: ``habit``, ``verdict`` (``agreed``|``corrected``|``definition_rejected``),
    ``list_sha256``. Only those spot-check fields are written. Blind attestation and detector
    gates stay on the committed record. If ``current_list_sha256`` is set and does not equal
    the overlay's list sha, the overlay is ignored (stale L1 cannot clear live L2).
    """
    base: dict[str, Any] = json.loads(json.dumps(quality or {}))
    if not isinstance(overlay, Mapping):
        return base
    habit = overlay.get("habit")
    verdict = overlay.get("verdict")
    list_sha = overlay.get("list_sha256")
    if not isinstance(habit, str) or habit not in HABITS_BY_NAME:
        return base
    if verdict not in SPOT_CHECK_CLEARS and verdict != "definition_rejected":
        return base
    if not _is_sha256(list_sha):
        return base
    if current_list_sha256 is not None and list_sha != current_list_sha256:
        return base
    habits = base.setdefault("habits", {})
    if not isinstance(habits, dict):
        return base
    rec = habits.get(habit)
    if not isinstance(rec, dict):
        return base
    labels = dict(rec.get("labels") or {}) if isinstance(rec.get("labels"), Mapping) else {}
    labels["spot_check_status"] = verdict
    labels["spot_list_sha256"] = list_sha
    if overlay.get("by") is not None:
        labels["spot_check_by"] = str(overlay.get("by") or "")[:60] or None
    if overlay.get("source") is not None:
        labels["spot_check_source"] = str(overlay.get("source") or "")[:200] or None
    rec = dict(rec)
    rec["labels"] = labels
    habits = dict(habits)
    habits[habit] = rec
    base["habits"] = habits
    return base


__all__ = [
    "HABITS",
    "HABIT_NAMES",
    "HABITS_BY_NAME",
    "MIN_LABELED",
    "MIN_PRECISION",
    "MIN_RECALL",
    "MIN_REPLY_CHARS",
    "SPOT_CHECK_CLEARS",
    "VOICE_SOURCE",
    "in_population",
    "Confusion",
    "HabitSpec",
    "VoiceHabits",
    "VoiceRates",
    "apply_spot_overlay",
    "cleared_habit_names",
    "confusion",
    "definition_sha",
    "habit_clears",
    "load_quality",
    "measure_voice_habits",
    "voice_rates",
]
