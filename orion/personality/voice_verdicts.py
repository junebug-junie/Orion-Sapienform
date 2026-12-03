"""Voice mirror measurement: did Orion's choice move the replies? (pure, I/O-free)

Spec: docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md, section 4 ("Measurement").
Hub (the readout) and ``scripts/analysis/measure_voice_mirror.py`` (the weekly aggregate) read the
rows; this module turns them into verdicts.

The rules, in order:

- A reply counts for a note version only when its ``motor_boot`` prompt carried exactly one voice
  header, ``(voice note v<N>, written ``. No header: the reply is note-free (baseline material).
  Two or more headers, or no ``motor_boot`` row: the reply counts for nothing.
- Per habit, consecutive versions with the same choice form one choice run.
- Inside a run, replies are split by served model and cut in time order into blocks of 40. Each
  full block gets one verdict against a fixed note-free baseline on the same model: replies before
  the first voice note, up to 28 days back, at least 40 of them. No such baseline: ``model_changed``.
- ``followed`` when the block's share is lower at p < 0.05 (one-sided Fisher exact test), else
  ``model_override``. The verdict is computed again over all non-empty replies; if the two
  disagree it is ``length_sensitive``. An open partial block is ``pending``; a partial block of a
  run that ended is ``unjudged``. ``keep`` gives ``kept``, ``no_choice`` gives ``no_choice``.
- Two ``model_override`` blocks in a row on the current model put the habit on ``rate_only``.
- ``<synthetic>`` and no-model replies are left out of every count and reported.

Only numbers leave this module. Reply text is read for the count and dropped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.personality.voice_habits import HABIT_NAMES, VOICE_SOURCE, in_population, measure_voice_habits
from orion.personality.voice_mirror import VOICE_HEADER_RE, NO_CHOICE, SYNTHETIC_MODEL, normalize_choices

BLOCK_SIZE = 40
BASELINE_MIN = 40
BASELINE_DAYS = 28
ALPHA = 0.05
OVERRIDE_STREAK = 2
FLAT_DROP = 0.30


VERDICTS = (
    "followed", "model_override", "pending", "unjudged", "kept", "no_choice",
    "model_changed", "length_sensitive",
)


def note_versions_in_prompt(prompt: Optional[str]) -> Optional[tuple[int, ...]]:
    """Every voice-note version in one motor prompt. None when there is no prompt at all."""
    if prompt is None:
        return None
    return tuple(int(m.group(1)) for m in VOICE_HEADER_RE.finditer(prompt))


def fisher_lower_p(k_block: int, n_block: int, k_base: int, n_base: int) -> float:
    """One-sided Fisher exact p: the chance the block holds ``k_block`` or fewer hits if block and
    baseline shared one rate (hypergeometric lower tail)."""
    total_k = k_block + k_base
    total_n = n_block + n_base
    if n_block <= 0 or n_base <= 0:
        return 1.0
    denom = math.comb(total_n, n_block)
    lo = max(0, total_k - n_base)
    p = sum(math.comb(total_k, x) * math.comb(total_n - total_k, n_block - x) for x in range(lo, k_block + 1))
    return min(1.0, p / denom)


@dataclass(frozen=True)
class NoteVersion:
    """One mirrored voice note. ``choices`` is the node's map when the node was read (it wins), else
    the mirrored refs. ``error`` is ``habits_mirror_mismatch`` when the two disagreed."""

    version: int
    run_id: str
    created_at: datetime
    choices: Mapping[str, str]
    error: Optional[str] = None


def reconcile_version(
    *, version: int, run_id: str, created_at: datetime, ref_choices: Mapping[str, str],
    node_choices: Optional[Mapping[str, str]],
) -> NoteVersion:
    refs = normalize_choices(ref_choices)
    if node_choices is None:
        return NoteVersion(version, run_id, created_at, refs)
    node = normalize_choices(node_choices)
    return NoteVersion(version, run_id, created_at, node, None if node == refs else "habits_mirror_mismatch")


@dataclass(frozen=True)
class Reply:
    correlation_id: str
    created_at: datetime
    response: str
    served_model: Optional[str]
    note_versions: Optional[tuple[int, ...]]  # None: no motor_boot row found


@dataclass
class _Measured:
    at: datetime
    model: str
    long: bool
    hits: dict
    words: int
    questions: int
    note: Any  # int version, "none", or None (counts for nothing)


def _measure_replies(replies: Iterable[Reply]) -> tuple[list[_Measured], dict]:
    left_out = {"synthetic": 0, "no_model": 0, "no_motor_prompt": 0, "two_headers": 0}
    out: list[_Measured] = []
    seen: set = set()
    # Newest copy of a repeated correlation_id wins (same rule as the weekly table and the readout).
    for r in sorted(replies, key=lambda x: x.created_at, reverse=True):
        if r.correlation_id and r.correlation_id in seen:
            continue
        seen.add(r.correlation_id)
        model = (r.served_model or "").strip()
        if not model:
            left_out["no_model"] += 1
            continue
        if model == SYNTHETIC_MODEL:
            left_out["synthetic"] += 1
            continue
        habits = measure_voice_habits(r.response or "")
        if habits is None:
            continue
        if r.note_versions is None:
            note: Any = None
            left_out["no_motor_prompt"] += 1
        elif len(r.note_versions) == 0:
            note = "none"
        elif len(r.note_versions) == 1:
            note = r.note_versions[0]
        else:
            note = None
            left_out["two_headers"] += 1
        out.append(_Measured(
            at=r.created_at, model=model, long=in_population(VOICE_SOURCE, r.response),
            hits={h: habits[h] for h in HABIT_NAMES}, words=habits.word_count,
            questions=habits.question_count, note=note,
        ))
    out.sort(key=lambda m: m.at)
    return out, left_out


@dataclass(frozen=True)
class Counts:
    n: int
    hits: int
    words_per_reply: Optional[float]
    questions_per_reply: Optional[float]

    @property
    def share(self) -> Optional[float]:
        return round(self.hits / self.n, 4) if self.n else None

    def as_dict(self) -> dict:
        return {"n": self.n, "hits": self.hits, "share": self.share,
                "words_per_reply": self.words_per_reply, "questions_per_reply": self.questions_per_reply}


def _counts(rows: Sequence[_Measured], habit: str) -> Counts:
    n = len(rows)
    return Counts(
        n=n, hits=sum(1 for r in rows if r.hits[habit]),
        words_per_reply=round(sum(r.words for r in rows) / n, 2) if n else None,
        questions_per_reply=round(sum(r.questions for r in rows) / n, 3) if n else None,
    )


@dataclass
class BlockVerdict:
    habit: str
    choice: str
    versions: tuple[int, ...]
    model: Optional[str]
    verdict: str
    block_index: int = 0
    block: Optional[Counts] = None
    baseline: Optional[Counts] = None
    p: Optional[float] = None
    all_replies_verdict: Optional[str] = None
    all_block: Optional[Counts] = None
    all_baseline: Optional[Counts] = None
    flat: bool = False
    decided_at: Optional[datetime] = None  # when this verdict became final (shown "once" after it)

    def as_dict(self) -> dict:
        return {
            "habit": self.habit, "choice": self.choice, "versions": list(self.versions), "model": self.model,
            "verdict": self.verdict, "block_index": self.block_index,
            "block": self.block.as_dict() if self.block else None,
            "baseline": self.baseline.as_dict() if self.baseline else None,
            "p": None if self.p is None else round(self.p, 4),
            "all_replies_verdict": self.all_replies_verdict,
            "all_block": self.all_block.as_dict() if self.all_block else None,
            "all_baseline": self.all_baseline.as_dict() if self.all_baseline else None,
            "flat": self.flat,
            "decided_at": self.decided_at.isoformat() if self.decided_at else None,
        }


@dataclass
class HabitResult:
    habit: str
    verdicts: list[BlockVerdict] = field(default_factory=list)
    rate_only: bool = False
    rate_only_since: Optional[datetime] = None

    def latest(self) -> Optional[BlockVerdict]:
        return self.verdicts[-1] if self.verdicts else None

    def as_dict(self) -> dict:
        return {"habit": self.habit, "rate_only": self.rate_only,
                "rate_only_since": self.rate_only_since.isoformat() if self.rate_only_since else None,
                "verdicts": [v.as_dict() for v in self.verdicts]}


@dataclass
class MirrorResult:
    first_note_at: Optional[datetime]
    current_model: Optional[str]
    habits: dict
    baselines: dict  # model -> {habit: Counts} (long replies)
    left_out: dict
    version_errors: list

    def as_dict(self) -> dict:
        return {
            "first_note_at": self.first_note_at.isoformat() if self.first_note_at else None,
            "current_model": self.current_model,
            "habits": {h: r.as_dict() for h, r in self.habits.items()},
            "baselines": {m: {h: c.as_dict() for h, c in hs.items()} for m, hs in self.baselines.items()},
            "left_out": dict(self.left_out),
            "version_errors": list(self.version_errors),
        }


def choice_runs(versions: Sequence[NoteVersion], habit: str) -> list[tuple[str, tuple[int, ...], bool]]:
    """(choice, versions, ended) per run of consecutive versions with the same choice."""
    ordered = sorted(versions, key=lambda v: (v.created_at, v.version))
    runs: list[tuple[str, list[int]]] = []
    for v in ordered:
        choice = v.choices.get(habit, NO_CHOICE)
        if runs and runs[-1][0] == choice:
            runs[-1][1].append(v.version)
        else:
            runs.append((choice, [v.version]))
    return [(c, tuple(vs), i < len(runs) - 1) for i, (c, vs) in enumerate(runs)]


def _block_verdict(habit, choice, versions, model, idx, block, base, all_block, all_base) -> BlockVerdict:
    b, bs = _counts(block, habit), _counts(base, habit)
    p = fisher_lower_p(b.hits, b.n, bs.hits, bs.n)
    verdict = "followed" if p < ALPHA else "model_override"
    ab, abs_ = _counts(all_block, habit), _counts(all_base, habit)
    all_v = None
    if ab.n and abs_.n:
        all_v = "followed" if fisher_lower_p(ab.hits, ab.n, abs_.hits, abs_.n) < ALPHA else "model_override"
        if all_v != verdict:
            verdict = "length_sensitive"
    flat = False
    if verdict == "followed":
        for attr in ("words_per_reply", "questions_per_reply"):
            before, after = getattr(bs, attr), getattr(b, attr)
            if before and after is not None and (before - after) / before > FLAT_DROP:
                flat = True
    return BlockVerdict(habit, choice, versions, model, verdict, idx, b, bs, p, all_v, ab, abs_, flat)


def measure(
    versions: Sequence[NoteVersion],
    replies: Iterable[Reply],
    *,
    habits: Sequence[str],
    current_model: Optional[str] = None,
) -> MirrorResult:
    """Verdicts per habit (see the module docstring). ``current_model`` defaults to the newest
    counted reply's model."""
    rows, left_out = _measure_replies(replies)
    ordered = sorted(versions, key=lambda v: (v.created_at, v.version))
    first = ordered[0].created_at if ordered else None
    model_now = current_model or (rows[-1].model if rows else None)
    errors = [{"version": v.version, "error": v.error} for v in ordered if v.error]

    def baseline(model: str, long_only: bool) -> list[_Measured]:
        if first is None:
            return []
        start = first - timedelta(days=BASELINE_DAYS)
        return [r for r in rows if r.model == model and r.note == "none" and start <= r.at < first
                and (r.long or not long_only)]

    models = sorted({r.model for r in rows})
    baselines = {
        m: {h: _counts(baseline(m, True), h) for h in habits} for m in models if baseline(m, True)
    }
    results: dict = {}

    def run_end(vs: tuple) -> Optional[datetime]:
        """When a choice run ended: the next version's time."""
        last = max(x.created_at for x in ordered if x.version in vs)
        later = [v.created_at for v in ordered if v.created_at > last]
        return min(later) if later else None

    for habit in habits:
        res = HabitResult(habit)
        for choice, vs, ended in choice_runs(ordered, habit):
            run_rows = [r for r in rows if r.note in vs]
            if choice in ("keep", "no_choice"):
                long_rows = [r for r in run_rows if r.long]
                res.verdicts.append(BlockVerdict(
                    habit, choice, vs, model_now, "kept" if choice == "keep" else "no_choice",
                    block=_counts(long_rows, habit)))
                continue
            for model in sorted({r.model for r in run_rows}, key=lambda m: min(r.at for r in run_rows if r.model == m)):
                long_rows = [r for r in run_rows if r.model == model and r.long]
                all_rows = [r for r in run_rows if r.model == model]
                base_long, base_all = baseline(model, True), baseline(model, False)
                if len(base_long) < BASELINE_MIN:
                    first_on_model = min(r.at for r in all_rows)
                    res.verdicts.append(BlockVerdict(habit, choice, vs, model, "model_changed",
                                                     block=_counts(long_rows, habit), decided_at=first_on_model))
                    continue
                for i in range(0, len(long_rows), BLOCK_SIZE):
                    block = long_rows[i:i + BLOCK_SIZE]
                    idx = i // BLOCK_SIZE + 1
                    if len(block) < BLOCK_SIZE:
                        res.verdicts.append(BlockVerdict(
                            habit, choice, vs, model, "unjudged" if ended else "pending", idx,
                            block=_counts(block, habit), baseline=_counts(base_long, habit),
                            decided_at=run_end(vs) if ended else None))
                        break
                    lo, hi = block[0].at, block[-1].at
                    all_block = [r for r in all_rows if lo <= r.at <= hi]
                    verdict = _block_verdict(habit, choice, vs, model, idx, block, base_long,
                                             all_block, base_all)
                    verdict.decided_at = hi
                    res.verdicts.append(verdict)
        # Two model_override blocks in a row on the current model: from then on rate only, until the
        # served model changes (spec section 4, "After repeated overrides"). Latches once reached.
        streak = 0
        for v in res.verdicts:
            if v.model != model_now or v.verdict not in ("followed", "model_override", "length_sensitive"):
                continue
            streak = streak + 1 if v.verdict == "model_override" else 0
            if streak >= OVERRIDE_STREAK and not res.rate_only:
                res.rate_only, res.rate_only_since = True, v.decided_at
        results[habit] = res
    return MirrorResult(first, model_now, results, baselines, left_out, errors)


__all__ = [
    "ALPHA", "BASELINE_DAYS", "BASELINE_MIN", "BLOCK_SIZE", "FLAT_DROP", "OVERRIDE_STREAK",
    "VERDICTS", "VOICE_HEADER_RE", "BlockVerdict", "Counts", "HabitResult", "MirrorResult",
    "NoteVersion", "Reply", "choice_runs", "fisher_lower_p", "measure", "note_versions_in_prompt",
    "reconcile_version",
]
