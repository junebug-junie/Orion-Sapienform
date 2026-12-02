"""Reduce settled bets into one ``FacultyRecordV1`` per faculty. Pure: no I/O, no clock.

Window and decay: bets settled in the last ``window_days`` count, each weighted
``0.5 ** (age / half_life)``, so an old failure fades and a healed faculty can recover (an all-time
total would be an absorbing state). Intervals are Wilson score intervals on the decay-weighted share
with Kish's effective sample size ``sum(w)^2 / sum(w^2)`` (equal weights give back n; ``sum(w)`` would
shrink the evidence by the decay itself and hide a real failure streak).

Candidate status, first match wins (``reasons`` names the rule that fired):

1. ``broken``: at least ``MIN_ATTEMPTS`` attempts and the failed-to-execute share's Wilson lower bound
   is above 0.5, or the latest ``BROKEN_STREAK`` attempts all failed to execute. Any claim kind.
2. Below ``MIN_GRADED`` graded bets: ``unknown`` (gradeability says why).
3. ``unreliable`` (success claims only): the upheld share's upper bound is below 0.5 -- the act fails
   more often than it works, with confidence.
4. ``miscalibrated``: the decay-weighted mean stated confidence lies outside the upheld share's
   interval (both over the same bets: graded ones that stated a confidence) by more than
   ``min(CALIBRATION_SLACK, 0.25 * min(p, 1 - p))`` -- an absolute 0.05 at p = 0.07 would forgive a
   ~70% relative miss. For intervals the upheld share is the realized coverage. Skipped when the
   stated confidence was formed at a coarser key shared with other faculties (``belief_key``): the
   act ledger keeps one posterior per verb|actor|signal, so judging one trigger name against it
   would blame that name for its siblings.
5. ``reliable``: success claims whose lower bound is at least 0.5; interval claims that pass rule 4;
   event claims that pass rule 4 AND have Brier skill above 0 (calibration-in-the-large is necessary,
   not sufficient: always saying the base rate passes it).
6. ``unknown``.

Shared answers (``SettledBetV1.answer_key``): bets settled by one real-world answer (the ~30 daily
guesses at one power bill) are not independent. Each key is one UNIT: its bets' upheld shares, stated
confidences and weights are averaged into one, and ``MIN_GRADED``, the Wilson intervals (Kish over unit
weights) and the calibration check all count units. A bet with no key is its own unit, so every other
faculty reduces exactly as before. Brier skill is not computed over shared answers.

Slow sources (``SLOW_SOURCE_WINDOWS``): a source that settles about once a month (the power bill) gets
its own window and half-life, so ``MIN_GRADED`` answers can ever sit in the window together;
``collect.py`` reads those sources that far back.

Series break (shared bet primitives, Patch C): a faculty key has no signal in it, so when a family switches what
it bets on (``artifact_produced`` -> ``output_used``), its bets arrive under a new ``belief_key`` and old and
new would blend in one window. ``reduce_bets`` derives the break from the data: inside a faculty with more
than one ``belief_key`` in the window, the newest key is the one whose first ``made_at`` (the act's
``opened_at``) is latest, and it is a switch only when no older key opened a bet after that moment. Keys that
keep opening side by side are two live bet families, not a switch (live 2026-12-01: a retro line said to
Juniper bets ``juniper_replied``, one said to a guest bets ``artifact_produced``, both then under
``act.hub.retro_commentary.say``; #4098 split them apart by signal, ``adapters.SIGNAL_FACULTY_NAMES``, and since
#4137 the delivered side is a masked receipt, ``adapters.RECEIPT_SPLITS``); they
blend as before, and a cut-over to one of them would silently drop the other. A known pair of concurrent families
belongs in ``SIGNAL_FACULTY_NAMES``; the blend is the fallback for one nobody has listed yet.
(Known limit: a rare family whose earlier bets aged out while the frequent one paused reads as
the newest key; it needs ``SERIES_CUTOVER`` graded answers in the window before that can drop anything.) The grade keeps reading the older keys until the newest has ``SERIES_CUTOVER``
graded answers (upheld/refuted, settled by the world or Juniper; bets sharing an ``answer_key`` count once,
as for ``MIN_GRADED``) in the window, then reads only the newest.
Bets of the series not being graded still count as executed attempts, so a new signal whose acts fail to
run still shows as ``broken``. The streak fields still count every bet (only a failed-to-start streak is read). If
the older keys fall below ``MIN_GRADED`` graded answers before the cut-over, both series blend instead, so a
slow faculty is not ``unknown`` for days. No new row type, no hand-written timestamp. When the old key's bets age out
of the window, one key is left and the faculty reduces as before.

Held status (``advance`` / ``advance_carry``): a new candidate replaces the held status only after it has held for
``HOLD`` consecutive evaluations, so one bad hour does not flip a faculty (trailing-window
thresholds need hysteresis).
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Mapping, Optional, Sequence

from orion.prediction.grading import grade
from orion.schemas.self_monitor import FacultyRecordV1, SettledBetV1

WINDOW_DAYS = 7.0
HALF_LIFE_DAYS = 3.5
MIN_GRADED = 10
MIN_ATTEMPTS = 10
BROKEN_STREAK = 5
CALIBRATION_SLACK = 0.05
HOLD = 3
Z = 1.96
# Graded answers (units) the newest belief_key of a faculty needs in the window before the grade cuts over to it
# (#3953 acceptance 3b: switching a family's signal must not flip its status in the first 30 new bets).
SERIES_CUTOVER = 30

_GRADING_SETTLERS = ("world", "juniper")

# One power bill a month: MIN_GRADED (10) bills need ~10 months, so the window holds 13 and a bill
# halves in weight every 6 months.
BILL_WINDOW_DAYS = 400.0
BILL_HALF_LIFE_DAYS = 180.0
SLOW_SOURCE_WINDOWS: dict[str, tuple[float, float]] = {
    "prediction_bill_forecast_kwh": (BILL_WINDOW_DAYS, BILL_HALF_LIFE_DAYS),
    "prediction_bill_forecast_usd": (BILL_WINDOW_DAYS, BILL_HALF_LIFE_DAYS),
}


@dataclass(frozen=True)
class Ungradeable:
    """A faculty the organ knows about but cannot grade from its own bets (see catalog.py)."""

    faculty: str
    source: str
    gradeability: str
    unlock: str


def wilson(share: float, n_eff: float, z: float = Z) -> tuple[float, float]:
    """Wilson score interval (``z`` = 1.96: 95 %) for a share over ``n_eff`` (effective) trials; (0, 1) with
    none. The one Wilson in the bet primitives (promise_ledger_replay_eval imports it)."""
    if n_eff <= 0:
        return 0.0, 1.0
    denom = 1 + z * z / n_eff
    centre = (share + z * z / (2 * n_eff)) / denom
    half = z * math.sqrt(share * (1 - share) / n_eff + z * z / (4 * n_eff * n_eff)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def kish(weights: Sequence[float]) -> float:
    total = sum(weights)
    squares = sum(w * w for w in weights)
    return (total * total / squares) if squares > 0 else 0.0


def _weight(bet: SettledBetV1, now: datetime, half_life_days: float = HALF_LIFE_DAYS) -> float:
    age_days = max(0.0, (now - bet.settled_at).total_seconds() / 86400.0)
    return 0.5 ** (age_days / half_life_days)


@dataclass(frozen=True)
class _Unit:
    """One independent answer: a bet, or every bet sharing an ``answer_key`` averaged into one."""

    weight: float
    upheld: float                  # upheld share of the unit's graded bets
    stated: Optional[float]        # mean stated confidence of the unit's bets that stated one
    stated_upheld: Optional[float]  # upheld share over those same bets


def _units(graded: Sequence[SettledBetV1], now: datetime, half_life_days: float) -> list[_Unit]:
    groups: dict[str, list[SettledBetV1]] = defaultdict(list)
    for bet in graded:
        groups[bet.answer_key or f"bet:{bet.bet_id}"].append(bet)
    out = []
    for bets in groups.values():
        stated = [b for b in bets if b.stated is not None]
        out.append(_Unit(
            weight=sum(_weight(b, now, half_life_days) for b in bets) / len(bets),
            upheld=sum(b.outcome == "upheld" for b in bets) / len(bets),
            stated=(sum(b.stated for b in stated) / len(stated)) if stated else None,
            stated_upheld=(sum(b.outcome == "upheld" for b in stated) / len(stated)) if stated else None,
        ))
    return out


def _streak(bets: Sequence[SettledBetV1]) -> tuple[Optional[str], int, Optional[datetime]]:
    counted = [b for b in sorted(bets, key=lambda b: b.settled_at, reverse=True)
               if b.outcome in ("upheld", "refuted", "failed_to_execute")]
    if not counted:
        return None, 0, None
    kind = counted[0].outcome
    n = 0
    since = None
    for bet in counted:
        if bet.outcome != kind:
            break
        n += 1
        since = bet.settled_at
    return kind, n, since


def _slack(p: float) -> float:
    return min(CALIBRATION_SLACK, 0.25 * min(p, 1.0 - p))


def reduce_faculty(faculty: str, bets: Sequence[SettledBetV1], *, now: datetime,
                   window_days: float = WINDOW_DAYS, pooled_belief: Optional[str] = None,
                   half_life_days: float = HALF_LIFE_DAYS,
                   held_out: frozenset[str] = frozenset()) -> FacultyRecordV1:
    """``pooled_belief``: the belief key this faculty shares with other faculties, if any (set by
    ``reduce_bets``). Calibration is not judged then (rule 4). ``held_out``: bet ids of the series the
    grade does not read (series break, set by ``reduce_bets``); they still count as executed attempts."""
    start = now - timedelta(days=window_days)
    bets = [b for b in bets if start <= b.settled_at <= now]
    settled = [b for b in bets if b.outcome in ("upheld", "refuted") and b.settled_by in _GRADING_SETTLERS]
    graded = [b for b in settled if b.bet_id not in held_out]
    executed_elsewhere = [b for b in settled if b.bet_id in held_out]
    failed = [b for b in bets if b.outcome == "failed_to_execute"]
    expired = [b for b in bets if b.outcome == "expired_unsettled"]
    attempts = graded + executed_elsewhere + failed
    kinds = sorted({b.claim_kind for b in bets})
    claim_kind = kinds[0] if len(kinds) == 1 else None

    units = _units(graded, now, half_life_days)
    shared = any(b.answer_key for b in graded)
    wg = [u.weight for u in units]
    wa = [_weight(b, now, half_life_days) for b in attempts]
    w_graded = sum(wg)
    w_upheld = sum(u.weight * u.upheld for u in units)
    w_attempts = sum(wa)
    w_failed = sum(w for w, b in zip(wa, attempts) if b.outcome == "failed_to_execute")

    reliability = lo = hi = None
    if w_graded > 0:
        reliability = w_upheld / w_graded
        lo, hi = wilson(reliability, kish(wg))
    exec_fail = exec_lo = None
    if w_attempts > 0:
        exec_fail = w_failed / w_attempts
        exec_lo = wilson(exec_fail, kish(wa))[0]

    stated = [b for b in graded if b.stated is not None]
    stated_units = [u for u in units if u.stated is not None]
    ws = [u.weight for u in stated_units]
    stated_mean = cal_rel = cal_lo = cal_hi = None
    if stated_units and sum(ws) > 0:
        stated_mean = sum(u.weight * u.stated for u in stated_units) / sum(ws)
        cal_rel = sum(u.weight * u.stated_upheld for u in stated_units) / sum(ws)
        cal_lo, cal_hi = wilson(cal_rel, kish(ws))
    brier = skill = None
    # Brier per bet would count a shared answer once per guess: not computed over shared answers.
    if stated and claim_kind in ("success", "event") and pooled_belief is None and not shared:
        g = grade([b.stated for b in stated], [b.outcome == "upheld" for b in stated])
        brier, skill = g["brier"], g["skill"]

    streak_kind, streak_len, streak_since = _streak(bets)

    if graded and len(units) >= MIN_GRADED and stated:
        gradeability, unlock = "graded", None
    elif bets and all(b.settled_by == "self" for b in bets):
        gradeability, unlock = "ungradeable:self_graded", "settle against the world, not Orion's own re-judgment"
    elif graded and not stated:
        gradeability, unlock = "ungradeable:no_stated_confidence", "record a confidence before the outcome"
    elif bets and not graded and not failed:
        gradeability, unlock = "ungradeable:never_settled", "settle bets before they expire"
    elif shared:
        gradeability, unlock = "ungradeable:too_few", (
            f"needs {MIN_GRADED} independent answers in {window_days:g} days: {len(units)} so far "
            f"({len(graded)} bets; bets sharing one answer count once)")
    else:
        gradeability, unlock = "ungradeable:too_few", f"needs {MIN_GRADED} graded bets in {window_days:g} days"

    reasons: list[str] = []
    candidate = "unknown"
    if len(attempts) >= MIN_ATTEMPTS and exec_lo is not None and exec_lo > 0.5:
        candidate = "broken"
        reasons.append(f"failed_to_execute {len(failed)}/{len(attempts)} (lower bound {exec_lo:.2f})")
    elif streak_kind == "failed_to_execute" and streak_len >= BROKEN_STREAK:
        candidate = "broken"
        reasons.append(f"last {streak_len} attempts failed to execute")
    elif gradeability != "graded":
        reasons.append(gradeability)
    elif None in (reliability, lo, hi, stated_mean, cal_rel, cal_lo, cal_hi):
        reasons.append("no graded evidence")  # unreachable while "graded" implies both sets non-empty
    else:
        what = "coverage" if claim_kind == "interval" else "happened"
        judged = pooled_belief is None
        slack = _slack(stated_mean)
        off = judged and (stated_mean < cal_lo - slack or stated_mean > cal_hi + slack)
        if claim_kind == "success" and hi < 0.5:
            candidate = "unreliable"
            reasons.append(f"works {reliability:.0%} (upper bound {hi:.2f} < 0.5)")
        elif off:
            candidate = "miscalibrated"
            reasons.append(f"stated {stated_mean:.2f}, {what} {cal_rel:.2f} [{cal_lo:.2f}, {cal_hi:.2f}]")
        elif claim_kind == "success":
            if lo >= 0.5:
                candidate = "reliable"
                reasons.append(f"works {reliability:.0%} (lower bound {lo:.2f})")
            else:
                reasons.append(f"works {reliability:.0%}, interval [{lo:.2f}, {hi:.2f}] spans 0.5")
        elif claim_kind == "event" and not (skill is not None and skill > 0):
            reasons.append(f"stated {stated_mean:.2f} matches {what} {cal_rel:.2f}, but no skill over the base rate")
        elif judged:
            candidate = "reliable"
            reasons.append(f"stated {stated_mean:.2f} matches {what} {cal_rel:.2f} [{cal_lo:.2f}, {cal_hi:.2f}]")
        if not judged:
            reasons.append(f"calibration not judged: confidence is pooled at {pooled_belief}")
    if shared:
        reasons.append(f"n counts answers, not bets: {len(graded)} bets on {len(units)} answers")
    # Streak over bets is ~30x long for one bill; it only drives `broken`, and bill bets never fail to
    # execute, so it is left per bet.

    return FacultyRecordV1(
        faculty=faculty,
        sources=sorted({b.source for b in bets}),
        claim_kind=claim_kind,
        gradeability=gradeability,
        unlock=unlock,
        window_start=start,
        window_end=now,
        n_bets=len(bets),
        n_graded=len(units),   # answers, not bets, when bets share one (n_bets keeps the raw count)
        n_failed_to_execute=len(failed),
        n_expired=len(expired),
        weight_graded=w_graded,
        reliability=reliability,
        reliability_lo=lo,
        reliability_hi=hi,
        execution_failure=exec_fail,
        execution_failure_lo=exec_lo,
        stated_mean=stated_mean,
        calibrated_share=cal_rel,
        calibrated_lo=cal_lo,
        calibrated_hi=cal_hi,
        brier=brier,
        brier_skill=skill,
        streak_kind=streak_kind,
        streak_len=streak_len,
        streak_since=streak_since,
        candidate_status=candidate,
        status=candidate,
        status_since=None,
        candidate_held=1,
        reasons=reasons,
    )


def _is_graded(bet: SettledBetV1) -> bool:
    return bet.outcome in ("upheld", "refuted") and bet.settled_by in _GRADING_SETTLERS


def _answers(bets: Iterable[SettledBetV1]) -> int:
    """Independent answers among these bets: one per answer_key, one per bet without a key (as _units)."""
    return len({b.answer_key or f"bet:{b.bet_id}" for b in bets})


def _spans(fbets: Sequence[SettledBetV1], now: datetime, window_days: float):
    """(bets in the window with a key, key -> first made_at, the newest key, keys open side by side?)."""
    start = now - timedelta(days=window_days)
    inside = [b for b in fbets if start <= b.settled_at <= now and b.belief_key]
    first: dict[str, datetime] = {}
    last: dict[str, datetime] = {}
    for bet in inside:
        if bet.belief_key not in first or bet.made_at < first[bet.belief_key]:
            first[bet.belief_key] = bet.made_at
        if bet.belief_key not in last or bet.made_at > last[bet.belief_key]:
            last[bet.belief_key] = bet.made_at
    if len(first) < 2:
        return inside, first, None, False
    newest = max(first, key=lambda k: (first[k], k))
    return inside, first, newest, any(last[k] >= first[newest] for k in last if k != newest)


def series_shape(fbets: Sequence[SettledBetV1], *, now: datetime, window_days: float) -> Optional[str]:
    """None (fewer than two belief keys in the window), "side_by_side" (two live families) or "switch"."""
    _, _, newest, concurrent = _spans(fbets, now, window_days)
    return None if newest is None else ("side_by_side" if concurrent else "switch")


def series_break(fbets: Sequence[SettledBetV1], *, now: datetime,
                 window_days: float) -> tuple[frozenset[str], Optional[str]]:
    """The faculty's series break, derived from its bets: (bet ids the grade does not read, a reason line),
    or (empty, None) when the window holds fewer than two belief keys. See the module docstring."""
    inside, first, newest, concurrent = _spans(fbets, now, window_days)
    if newest is None:
        return frozenset(), None
    if concurrent:
        # keys open side by side: two live families, not a switch; blended, and said so
        return frozenset(), f"belief keys open side by side, blended: {', '.join(sorted(first))}"
    n_new = _answers(b for b in inside if b.belief_key == newest and _is_graded(b))
    n_old = _answers(b for b in inside if b.belief_key != newest and _is_graded(b))
    since = first[newest].astimezone(timezone.utc).strftime("%Y-%m-%d %H:%MZ")
    cut = n_new >= SERIES_CUTOVER
    if not cut and n_old < MIN_GRADED:
        # The older keys have aged below the graded minimum: grading them alone would read "unknown" for days
        # in a slow faculty. Blend (the reading before the switch existed) until the new key has enough.
        return frozenset(), (f"series break: {newest} since {since}; {n_new}/{SERIES_CUTOVER} new graded answers, "
                             f"older keys down to {n_old} graded, blended")
    held = frozenset(b.bet_id for b in inside if (b.belief_key == newest) != cut)
    which = "new key only" if cut else "older keys until the new key has enough"
    return held, (f"series break: {newest} since {since}; {n_new}/{SERIES_CUTOVER} new graded answers, "
                  f"grading {which}")


def reduce_bets(bets: Iterable[SettledBetV1], *, now: datetime, window_days: float = WINDOW_DAYS,
                ungradeable: Iterable[Ungradeable] = ()) -> list[FacultyRecordV1]:
    """Group by faculty and reduce. Each bet_id counts once (first seen wins)."""
    seen: set[str] = set()
    by_faculty: dict[str, list[SettledBetV1]] = defaultdict(list)
    for bet in bets:
        if bet.bet_id in seen:
            continue
        seen.add(bet.bet_id)
        by_faculty[bet.faculty].append(bet)
    owners: dict[str, set[str]] = defaultdict(set)
    for faculty, fbets in by_faculty.items():
        for bet in fbets:
            if bet.belief_key:
                owners[bet.belief_key].add(faculty)

    def pooled(fbets: list[SettledBetV1], held: frozenset[str]) -> Optional[str]:
        shared = sorted({b.belief_key for b in fbets
                         if b.belief_key and b.bet_id not in held and len(owners[b.belief_key]) > 1})
        return shared[0] if shared else None

    def windowing(fbets: list[SettledBetV1]) -> tuple[float, float]:
        slow = [SLOW_SOURCE_WINDOWS[b.source] for b in fbets if b.source in SLOW_SOURCE_WINDOWS]
        if slow and len(slow) == len(fbets):
            return max(window_days, max(w for w, _ in slow)), max(h for _, h in slow)
        return window_days, HALF_LIFE_DAYS

    records = []
    for f, b in sorted(by_faculty.items()):
        win, half = windowing(b)
        held, note = series_break(b, now=now, window_days=win)
        record = reduce_faculty(f, b, now=now, window_days=win, pooled_belief=pooled(b, held),
                                half_life_days=half, held_out=held)
        if note:
            record = record.model_copy(update={"reasons": [*record.reasons, note]})
        records.append(record)
    known = {r.faculty for r in records}
    start = now - timedelta(days=window_days)
    for u in ungradeable:
        if u.faculty in known:
            continue
        records.append(FacultyRecordV1(
            faculty=u.faculty, sources=[u.source], gradeability=u.gradeability, unlock=u.unlock,
            window_start=start, window_end=now, n_bets=0, n_graded=0, n_failed_to_execute=0,
            n_expired=0, weight_graded=0.0, candidate_status="unknown", status="unknown",
            candidate_held=1, reasons=[u.gradeability],
        ))
    return records


def carry_of(record: FacultyRecordV1) -> dict:
    """The compact hysteresis carry for one faculty: what ``advance_carry`` needs from the previous
    evaluation, and nothing else (the graph checkpoint holds one of these per faculty)."""
    return {"status": record.status,
            "status_since": record.status_since.isoformat() if record.status_since else None,
            "candidate_status": record.candidate_status, "candidate_held": record.candidate_held}


def _carry_since(carry: Mapping) -> Optional[datetime]:
    raw = carry.get("status_since")
    if raw is None:
        return None
    try:
        dt = raw if isinstance(raw, datetime) else datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


_STATUSES = ("reliable", "unreliable", "broken", "miscalibrated", "unknown")


def advance_carry(carry: Optional[Mapping], current: FacultyRecordV1, *, now: datetime,
                  hold: int = HOLD) -> FacultyRecordV1:
    """Carry the held status forward from a compact carry (``carry_of``). The first evaluation (no
    carry, or a carry with no held status yet, or one that no longer parses) adopts its candidate:
    its window is already ``window_days`` of evidence. After that a different candidate must hold
    ``hold`` consecutive evaluations before it becomes the status."""
    since = None if carry is None else _carry_since(carry)
    status = None if carry is None else carry.get("status")
    if since is None or status not in _STATUSES:
        return current.model_copy(update={"status": current.candidate_status, "status_since": now,
                                          "candidate_held": hold})
    prev_candidate = carry.get("candidate_status")
    try:
        prev_held = int(carry.get("candidate_held") or 0)
    except (TypeError, ValueError):
        prev_held = 0
    held = prev_held + 1 if current.candidate_status == prev_candidate else 1
    if current.candidate_status != status and held >= hold:
        status, since = current.candidate_status, now
    return current.model_copy(update={"status": status, "status_since": since, "candidate_held": held})


def advance(previous: Optional[FacultyRecordV1], current: FacultyRecordV1, *, now: datetime,
            hold: int = HOLD) -> FacultyRecordV1:
    """``advance_carry`` from a whole previous record (same faculty)."""
    if previous is not None and previous.faculty != current.faculty:
        raise ValueError(f"advance: {previous.faculty!r} is not {current.faculty!r}")
    return advance_carry(None if previous is None else carry_of(previous), current, now=now, hold=hold)
