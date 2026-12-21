"""Pure evidence extractors mapping authoritative Orion runtime records into FeelingEvidenceItemV1.

No I/O, no wall clock, no LLM calls. Every emitted item cites an openable ``source_table`` and
``source_ref``.

Explicit protections built into the extractors:
1. ``connection`` deficit is NEVER mapped to negative valence ("loneliness") and never pressures
   outreach. It may only carry mild neutral/mobilizing rhythm information.
2. ``learning`` is excluded by default pending its metric gate (issue #4845), selectable only via
   ``include_learning=True`` for diagnostic replay.
3. Boilerplate ``artifact_produced`` acts and ``expired`` closes are excluded from predictive
   appraisal so routine background completions cannot flood valence.
4. Individual need deficits are used directly; the cubic-norm ``PhysiologyNeedsV1.drive`` is never
   counted alongside its six components (no double-counting).
5. When ``cabinet_hot`` is already active on a fresh ``arousal`` reading, ``heat`` worsening /
   load is suppressed in ``homeostatic_velocity`` so the same thermal incident is not double-counted
   across ``homeostatic_velocity`` and ``embodied`` (cooling / relief still registers).
6. ``FacultyStatus`` matches ``orion/schemas/self_monitor.py`` exactly (``broken``, ``unreliable``,
   ``miscalibrated``, ``reliable``, ``unknown``), and ``:at:`` keepalive rows are ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Mapping, Optional, Sequence, Tuple

from orion.feeling.baselines import (
    DEFAULT_MAX_STALE_SEC,
    DEFAULT_STAGNATION_FLOOR,
    DEFAULT_STAGNATION_WINDOW_SEC,
    DEFAULT_VELOCITY_WINDOW_SEC,
    NeedSnapshot,
    finite_opt,
    need_trajectory,
    utc,
)
from orion.schemas.feeling import FeelingEvidenceItemV1
from orion.schemas.physiology import NEED_IDS

# Needs excluded from core-affect projection until their metric gates close.
DEFAULT_EXCLUDED_NEEDS: frozenset[str] = frozenset({"learning"})
# Connection is interaction rhythm, NEVER emotional loneliness.
NON_VALENCE_NEEDS: frozenset[str] = frozenset({"connection"})

# Velocity tuning (homeostatic_velocity).
VELOCITY_DEADBAND = 0.05
# A 0.40 deficit change over 1 hour maps to magnitude 1.0.
VELOCITY_FULL_SCALE = 0.40
# Minimum sustained high-burden magnitude when a need stagnates without improving.
STAGNATION_BASE_MAG = 0.30
STAGNATION_MAX_MAG = 0.60

# Consequential act signals (predictive). Boilerplate artifact_produced is intentionally absent.
# Split honestly between variable per-act forecasts (juniper_replied, output_used) and signals
# whose ``predicted`` column is an authored constant/near-constant baseline (promise_kept=0.5,
# juniper_answered~0.8, motor_applied=0.5, motion_witnessed=0.5).
CONSEQUENTIAL_SIGNAL_WEIGHTS: Mapping[str, float] = {
    "promise_kept": 1.00,
    "output_used": 0.85,
    "motor_applied": 0.75,
    "motion_witnessed": 0.75,
    "juniper_replied": 0.70,
    "juniper_answered": 0.70,
}
VARIABLE_FORECAST_SIGNALS: frozenset[str] = frozenset({"juniper_replied", "output_used"})
FIXED_BASELINE_SIGNALS: frozenset[str] = frozenset(
    {"promise_kept", "juniper_answered", "motor_applied", "motion_witnessed"}
)
IGNORED_OUTCOME_SOURCES: frozenset[str] = frozenset({"expired"})
PREDICTION_ERROR_DEADBAND = 0.05
DEFAULT_PREDICTIVE_WINDOW_SEC = 2 * 3600.0
DEFAULT_PREDICTIVE_HALF_LIFE_SEC = 45 * 60.0

# Relational turn-change appraisal (chat_history_log.spark_meta['turn_change_appraisal']).
DEFAULT_RELATIONAL_WINDOW_SEC = 90 * 60.0
DEFAULT_RELATIONAL_HALF_LIFE_SEC = 30 * 60.0

# Relief (physiology_need_relief).
DEFAULT_RELIEF_WINDOW_SEC = 3600.0
RELIEF_BLIND_NO_ROWS = "no_rows"
RELIEF_BLIND_GATE = "gate_not_satisfied"

# Embodied arousal/body constraints.
DEFAULT_AROUSAL_MAX_AGE_SEC = 360.0
VALID_AROUSAL_LEVELS: frozenset[str] = frozenset({"strained", "engaged", "idle"})

# Capability transitions: exact FacultyStatus vocabulary from orion/schemas/self_monitor.py.
DEFAULT_CAPABILITY_WINDOW_SEC = 2 * 3600.0
DEFAULT_CAPABILITY_HALF_LIFE_SEC = 60 * 60.0
BROKEN_FACULTY_STATUSES: frozenset[str] = frozenset({"broken"})
DEGRADED_FACULTY_STATUSES: frozenset[str] = frozenset({"unreliable", "miscalibrated"})
HEALTHY_FACULTY_STATUSES: frozenset[str] = frozenset({"reliable"})


@dataclass(frozen=True)
class ReliefRuleInput:
    """One row from ``physiology_need_relief``. ``row_ref`` names the row, so it needs the batch time
    too: ``<family>:<need>@<computed_at>``."""

    family: str
    need: str
    r: float
    learned: bool
    bh_pass: bool
    computed_at: datetime
    row_ref: str


@dataclass(frozen=True)
class ActOutcomeInput:
    """One closed row from ``grammar_acts``."""

    act_id: str
    actor: str
    signal_id: Optional[str]
    closed_at: datetime
    predicted: Optional[float]
    outcome_value: Optional[float]
    outcome_source: Optional[str] = None
    surprise_nats: Optional[float] = None
    surprise_kind: Optional[str] = None


@dataclass(frozen=True)
class TurnChangeInput:
    """One classified user turn from ``chat_history_log``."""

    correlation_id: str
    occurred_at: datetime
    shift_kind: Optional[str]
    novelty_score: Optional[float]
    confidence: Optional[float]
    status: Optional[str]


@dataclass(frozen=True)
class ArousalInput:
    """Latest operational arousal reading (from Redis or ``temporal_self_event``)."""

    event_id: str
    observed_at: datetime
    level: str
    since: datetime
    reasons: Tuple[str, ...] = ()
    cabinet_temp_c: Optional[float] = None
    gpu_queue_depth: Optional[int] = None


@dataclass(frozen=True)
class BodyConstraintsInput:
    """Latest physiology_state lane constraint summary (excluding exogenous and self_spent).

    ``readable_lane_count`` counts how many ``lane:*`` entries had a fresh, non-``no_reading``
    bind state. When ``readable_lane_count == 0`` and both lane tuples are empty, the constraints
    reading carries no usable lane evidence (unknown, never slack).
    """

    tick_id: str
    observed_at: datetime
    binding_lanes: Tuple[str, ...] = ()
    stuck_lanes: Tuple[str, ...] = ()
    readable_lane_count: int = 0


@dataclass(frozen=True)
class FacultyChangeInput:
    """One ``faculty_status_changed`` row from ``temporal_self_event``."""

    event_id: str
    occurred_at: datetime
    faculty_id: str
    from_status: Optional[str]
    to_status: Optional[str]
    keepalive: bool = False


def _clamp01(x: float) -> float:
    return 0.0 if not math.isfinite(x) else min(1.0, max(0.0, float(x)))


def _decay(age_sec: float, half_life_sec: float) -> float:
    if age_sec <= 0.0:
        return 1.0
    if half_life_sec <= 0.0:
        return 0.0
    return math.exp(-math.log(2.0) * (age_sec / half_life_sec))


def _stagnation_mag(current: float, stagnation_floor: float) -> float:
    excess = _clamp01((current - stagnation_floor) / max(1e-6, 1.0 - stagnation_floor))
    return _clamp01(STAGNATION_BASE_MAG + excess * (STAGNATION_MAX_MAG - STAGNATION_BASE_MAG))


def extract_homeostatic_evidence(
    snapshots: Sequence[NeedSnapshot],
    now: datetime,
    *,
    include_learning: bool = False,
    cabinet_hot_active: bool = False,
    velocity_window_sec: float = DEFAULT_VELOCITY_WINDOW_SEC,
    max_stale_sec: float = DEFAULT_MAX_STALE_SEC,
    stagnation_window_sec: float = DEFAULT_STAGNATION_WINDOW_SEC,
    stagnation_floor: float = DEFAULT_STAGNATION_FLOOR,
) -> tuple[list[FeelingEvidenceItemV1], bool, list[str]]:
    """Extract homeostatic need-velocity and chronic-stagnation evidence.

    Returns ``(items, known, warnings)``. ``known`` is False when no active need had a fresh
    reading within ``max_stale_sec``.
    """
    excluded = frozenset() if include_learning else DEFAULT_EXCLUDED_NEEDS
    active_needs = [n for n in NEED_IDS if n not in excluded]
    items: list[FeelingEvidenceItemV1] = []
    warnings: list[str] = []
    read_count = 0
    latest_read_tick: Optional[tuple[datetime, str]] = None
    heat_high_elsewhere = False

    for need in active_needs:
        traj = need_trajectory(
            snapshots,
            need,
            now,
            velocity_window_sec=velocity_window_sec,
            max_stale_sec=max_stale_sec,
            stagnation_window_sec=stagnation_window_sec,
            stagnation_floor=stagnation_floor,
        )
        if traj is None:
            warnings.append(f"need_unread:{need}")
            continue
        read_count += 1
        if latest_read_tick is None or traj.observed_at > latest_read_tick[0]:
            latest_read_tick = (traj.observed_at, traj.tick_id)

        # Protection: connection is interaction rhythm, NEVER loneliness / negative valence.
        if need in NON_VALENCE_NEEDS:
            if traj.baseline_available and traj.delta <= -VELOCITY_DEADBAND:
                mag = _clamp01(abs(traj.delta) / VELOCITY_FULL_SCALE) * 0.5
                items.append(
                    FeelingEvidenceItemV1(
                        evidence_id=f"homeostatic:connection_rhythm:{traj.tick_id}",
                        family="homeostatic_velocity",
                        source_table="physiology_state",
                        source_ref=traj.tick_id,
                        occurred_at=traj.observed_at,
                        direction="neutral",
                        magnitude=round(mag, 4),
                        confidence=0.8,
                        label="rhythm_reconnected:connection",
                        detail={"need": need, "current": traj.current, "delta": traj.delta},
                    )
                )
            elif traj.current >= 0.50:
                mag = _clamp01((traj.current - 0.50) / 0.50) * 0.35
                items.append(
                    FeelingEvidenceItemV1(
                        evidence_id=f"homeostatic:connection_gap:{traj.tick_id}",
                        family="homeostatic_velocity",
                        source_table="physiology_state",
                        source_ref=traj.tick_id,
                        occurred_at=traj.observed_at,
                        direction="mobilizing",
                        magnitude=round(mag, 4),
                        confidence=0.6,
                        label="rhythm_gap_long:connection",
                        detail={"need": need, "current": traj.current, "delta": traj.delta},
                    )
                )
            continue

        # Independence rule: when embodied already carries fresh cabinet_hot, do not double-count
        # heat worsening/stagnation/load here (cooling relief still registers positively).
        heat_deduped = need == "heat" and cabinet_hot_active
        heat_high_elsewhere = heat_high_elsewhere or (heat_deduped and traj.current >= 0.40)

        # Standard homeostatic needs: horizon, surprise, energy, heat (and learning if enabled).
        if traj.baseline_available and traj.delta <= -VELOCITY_DEADBAND:
            mag = _clamp01(abs(traj.delta) / VELOCITY_FULL_SCALE)
            start_level = traj.baseline if traj.baseline is not None else traj.current
            burden_boost = 0.75 + 0.25 * _clamp01(start_level)
            items.append(
                FeelingEvidenceItemV1(
                    evidence_id=f"homeostatic:drop:{need}:{traj.tick_id}",
                    family="homeostatic_velocity",
                    source_table="physiology_state",
                    source_ref=traj.tick_id,
                    occurred_at=traj.observed_at,
                    direction="positive",
                    magnitude=round(_clamp01(mag * burden_boost), 4),
                    confidence=0.85,
                    label=f"need_dropping:{need}",
                    detail={
                        "need": need,
                        "current": traj.current,
                        "baseline": traj.baseline,
                        "delta": traj.delta,
                    },
                )
            )
        elif heat_deduped:
            warnings.append("heat_deduped_against_cabinet_hot")
        elif traj.baseline_available and traj.delta >= VELOCITY_DEADBAND:
            rise_mag = _clamp01(traj.delta / VELOCITY_FULL_SCALE)
            if traj.sustained_high:
                # Monotonicity: worsening from a chronic high burden is never weaker than stagnation.
                stag_mag = _stagnation_mag(traj.current, stagnation_floor)
                mag = max(rise_mag, stag_mag)
                label = f"need_rising_while_stagnating:{need}"
            else:
                mag = rise_mag
                label = f"need_rising:{need}"
            items.append(
                FeelingEvidenceItemV1(
                    evidence_id=f"homeostatic:rise:{need}:{traj.tick_id}",
                    family="homeostatic_velocity",
                    source_table="physiology_state",
                    source_ref=traj.tick_id,
                    occurred_at=traj.observed_at,
                    direction="negative",
                    magnitude=round(mag, 4),
                    confidence=0.85,
                    label=label,
                    detail={
                        "need": need,
                        "current": traj.current,
                        "baseline": traj.baseline,
                        "delta": traj.delta,
                    },
                )
            )
        elif traj.sustained_high:
            mag = _stagnation_mag(traj.current, stagnation_floor)
            items.append(
                FeelingEvidenceItemV1(
                    evidence_id=f"homeostatic:stagnation:{need}:{traj.tick_id}",
                    family="homeostatic_velocity",
                    source_table="physiology_state",
                    source_ref=traj.tick_id,
                    occurred_at=traj.observed_at,
                    direction="negative",
                    magnitude=round(mag, 4),
                    confidence=0.75,
                    label=f"need_stagnating:{need}",
                    detail={
                        "need": need,
                        "current": traj.current,
                        "delta": traj.delta,
                        "sample_count": traj.sample_count,
                    },
                )
            )
        elif traj.current >= 0.40:
            # Elevated steady burden that is NOT stagnating yet -> mobilization without negative valence.
            mag = _clamp01((traj.current - 0.40) / 0.60) * 0.45
            items.append(
                FeelingEvidenceItemV1(
                    evidence_id=f"homeostatic:load:{need}:{traj.tick_id}",
                    family="homeostatic_velocity",
                    source_table="physiology_state",
                    source_ref=traj.tick_id,
                    occurred_at=traj.observed_at,
                    direction="mobilizing",
                    magnitude=round(mag, 4),
                    confidence=0.75,
                    label=f"need_active:{need}",
                    detail={"need": need, "current": traj.current, "delta": traj.delta},
                )
            )

    if read_count == 0 or latest_read_tick is None:
        return [], False, warnings
    if not items:
        # Grounded rest marker: every "known / at_rest" reading carries its openable physiology_state row
        # so an empty-shell blind tick can never impersonate genuine calm.
        rest_at, rest_tick_id = latest_read_tick
        items.append(
            FeelingEvidenceItemV1(
                # Hot, but embodied already carries it: say so rather than call the whole body at rest.
                evidence_id=f"homeostatic:{'rest_except_heat' if heat_high_elsewhere else 'at_rest'}:{rest_tick_id}",
                family="homeostatic_velocity",
                source_table="physiology_state",
                source_ref=rest_tick_id,
                occurred_at=rest_at,
                direction="neutral",
                magnitude=0.0,
                confidence=1.0,
                label="homeostatic_rest_except_heat" if heat_high_elsewhere else "homeostatic_at_rest",
                detail={"needs_read": read_count},
            )
        )
    if not include_learning:
        warnings.append("need_excluded:learning:metric_gate_pending")
    return items, True, warnings


def extract_relief_evidence(
    acts: Sequence[ActOutcomeInput],
    relief_rules: Sequence[ReliefRuleInput],
    now: datetime,
    *,
    window_sec: float = DEFAULT_RELIEF_WINDOW_SEC,
    include_learning: bool = False,
) -> tuple[list[FeelingEvidenceItemV1], Optional[str]]:
    """Extract evidence from learned ``physiology_need_relief`` pairs when a matching act closed.

    Deduplicates multiple historical batches to the newest ``computed_at`` per ``(family, need)``.

    Returns ``(items, blind_reason)``. ``blind_reason`` is set when the lane could not have reported
    whatever Orion did: ``no_rows`` (no usable rule row) or ``gate_not_satisfied`` (rows exist, but no
    pair passes the learner's gate; true of every batch so far, issues #4844 and #4875). None means
    the lane works and an empty list is a quiet hour.
    """
    now_utc = utc(now)
    excluded = frozenset() if include_learning else DEFAULT_EXCLUDED_NEEDS
    latest_rules: dict[tuple[str, str], ReliefRuleInput] = {}
    for rule in relief_rules:
        if rule.need in excluded or rule.need in NON_VALENCE_NEEDS:
            continue
        key = (rule.family, rule.need)
        prev = latest_rules.get(key)
        if prev is None or utc(rule.computed_at) > utc(prev.computed_at):
            latest_rules[key] = rule

    by_family: dict[str, list[ReliefRuleInput]] = {}
    for rule in latest_rules.values():
        r_val = finite_opt(rule.r)
        if r_val is None:
            continue
        if (rule.learned and r_val > 0.0) or (rule.bh_pass and r_val < 0.0):
            by_family.setdefault(rule.family, []).append(rule)

    if not latest_rules:
        return [], RELIEF_BLIND_NO_ROWS
    if not by_family:
        return [], RELIEF_BLIND_GATE

    items: list[FeelingEvidenceItemV1] = []
    for act in acts:
        closed_utc = utc(act.closed_at)
        age = (now_utc - closed_utc).total_seconds()
        if age < 0.0 or age > window_sec:
            continue
        if act.outcome_source in IGNORED_OUTCOME_SOURCES:
            continue
        matching = by_family.get(act.actor)
        if not matching:
            continue
        decay = _decay(age, window_sec * 0.5)
        for rule in matching:
            mag = _clamp01(abs(rule.r) * 3.0) * decay
            if mag < 0.02:
                continue
            direction = "positive" if rule.r > 0.0 else "negative"
            items.append(
                FeelingEvidenceItemV1(
                    evidence_id=f"relief:{act.act_id}:{rule.need}",
                    family="relief",
                    source_table="physiology_need_relief",
                    source_ref=rule.row_ref,
                    occurred_at=closed_utc,
                    direction=direction,
                    magnitude=round(_clamp01(mag), 4),
                    confidence=0.75,
                    label=f"learned_relief:{act.actor}:{rule.need}",
                    detail={
                        "act_id": act.act_id,
                        "actor": act.actor,
                        "need": rule.need,
                        "r": round(rule.r, 6),
                    },
                )
            )
    return items, None


def extract_predictive_evidence(
    acts: Sequence[ActOutcomeInput],
    now: datetime,
    *,
    window_sec: float = DEFAULT_PREDICTIVE_WINDOW_SEC,
    half_life_sec: float = DEFAULT_PREDICTIVE_HALF_LIFE_SEC,
) -> list[FeelingEvidenceItemV1]:
    """Extract signed prediction-error evidence from consequential closed ``grammar_acts``."""
    now_utc = utc(now)
    items: list[FeelingEvidenceItemV1] = []
    for act in acts:
        if act.signal_id not in CONSEQUENTIAL_SIGNAL_WEIGHTS:
            continue
        if act.outcome_source in IGNORED_OUTCOME_SOURCES:
            continue
        outcome_val = finite_opt(act.outcome_value)
        pred_val = finite_opt(act.predicted)
        if outcome_val is None or pred_val is None:
            continue
        closed_utc = utc(act.closed_at)
        age = (now_utc - closed_utc).total_seconds()
        if age < 0.0 or age > window_sec:
            continue

        err = outcome_val - pred_val
        decay = _decay(age, half_life_sec)
        sig_weight = CONSEQUENTIAL_SIGNAL_WEIGHTS[act.signal_id]
        basis_kind = "forecast_error" if act.signal_id in VARIABLE_FORECAST_SIGNALS else "outcome_vs_baseline"
        if abs(err) < PREDICTION_ERROR_DEADBAND:
            items.append(
                FeelingEvidenceItemV1(
                    evidence_id=f"predictive:{act.act_id}",
                    family="predictive",
                    source_table="grammar_acts",
                    source_ref=act.act_id,
                    occurred_at=closed_utc,
                    direction="neutral",
                    magnitude=0.0,
                    confidence=round(_clamp01(0.85 * sig_weight), 4),
                    label=f"outcome_at_baseline:{act.signal_id}",
                    detail={
                        "actor": act.actor,
                        "signal_id": act.signal_id,
                        "basis_kind": basis_kind,
                        "predicted": round(pred_val, 4),
                        "outcome_value": round(outcome_val, 4),
                        "error": round(err, 4),
                    },
                )
            )
            continue

        surp = finite_opt(act.surprise_nats)
        surp_boost = 1.25 if (surp is not None and surp >= math.log(10.0)) else 1.0
        mag = _clamp01(abs(err) * sig_weight * surp_boost * decay)
        if mag < 0.02:
            continue
        direction = "positive" if err > 0.0 else "negative"
        if basis_kind == "forecast_error":
            label = f"outcome_above_forecast:{act.signal_id}" if err > 0.0 else f"outcome_below_forecast:{act.signal_id}"
        else:
            label = f"outcome_realized:{act.signal_id}" if err > 0.0 else f"outcome_missed:{act.signal_id}"
        items.append(
            FeelingEvidenceItemV1(
                evidence_id=f"predictive:{act.act_id}",
                family="predictive",
                source_table="grammar_acts",
                source_ref=act.act_id,
                occurred_at=closed_utc,
                direction=direction,
                magnitude=round(mag, 4),
                confidence=round(_clamp01(0.85 * sig_weight), 4),
                label=label,
                detail={
                    "actor": act.actor,
                    "signal_id": act.signal_id,
                    "basis_kind": basis_kind,
                    "predicted": round(pred_val, 4),
                    "outcome_value": round(outcome_val, 4),
                    "error": round(err, 4),
                    "surprise_nats": None if surp is None else round(surp, 4),
                },
            )
        )
    return items


def extract_relational_evidence(
    turns: Sequence[TurnChangeInput],
    now: datetime,
    *,
    window_sec: float = DEFAULT_RELATIONAL_WINDOW_SEC,
    half_life_sec: float = DEFAULT_RELATIONAL_HALF_LIFE_SEC,
) -> list[FeelingEvidenceItemV1]:
    """Extract relational shift/repair evidence from ``chat_history_log.spark_meta``.

    ``REPAIR`` signals relational friction/correction (mobilizing + mild negative tension).
    ``STANCE`` and ``TOPIC`` signal mobilization without assuming positive or negative valence.
    ``NONE`` is neutral continuation.
    """
    now_utc = utc(now)
    items: list[FeelingEvidenceItemV1] = []
    for turn in turns:
        if turn.status != "ok" or not turn.shift_kind:
            continue
        occurred_utc = utc(turn.occurred_at)
        age = (now_utc - occurred_utc).total_seconds()
        if age < 0.0 or age > window_sec:
            continue
        decay = _decay(age, half_life_sec)
        raw_conf = finite_opt(turn.confidence)
        conf = _clamp01(raw_conf if raw_conf is not None else 0.7)
        nov = finite_opt(turn.novelty_score)
        shift = turn.shift_kind.upper()

        if shift == "REPAIR":
            mag = _clamp01(0.65 * decay)
            if mag >= 0.02:
                items.append(
                    FeelingEvidenceItemV1(
                        evidence_id=f"relational:repair:{turn.correlation_id}",
                        family="relational",
                        source_table="chat_history_log",
                        source_ref=turn.correlation_id,
                        occurred_at=occurred_utc,
                        direction="negative",
                        magnitude=round(mag, 4),
                        confidence=round(conf, 4),
                        label="turn_shift:repair",
                        detail={"shift_kind": shift, "novelty_score": nov},
                    )
                )
        elif shift == "STANCE":
            mag = _clamp01(0.55 * decay)
            if mag >= 0.02:
                items.append(
                    FeelingEvidenceItemV1(
                        evidence_id=f"relational:stance:{turn.correlation_id}",
                        family="relational",
                        source_table="chat_history_log",
                        source_ref=turn.correlation_id,
                        occurred_at=occurred_utc,
                        direction="mobilizing",
                        magnitude=round(mag, 4),
                        confidence=round(conf, 4),
                        label="turn_shift:stance",
                        detail={"shift_kind": shift, "novelty_score": nov},
                    )
                )
        elif shift == "TOPIC":
            mag = _clamp01(0.30 * decay)
            if mag >= 0.02:
                items.append(
                    FeelingEvidenceItemV1(
                        evidence_id=f"relational:topic:{turn.correlation_id}",
                        family="relational",
                        source_table="chat_history_log",
                        source_ref=turn.correlation_id,
                        occurred_at=occurred_utc,
                        direction="mobilizing",
                        magnitude=round(mag, 4),
                        confidence=round(conf, 4),
                        label="turn_shift:topic",
                        detail={"shift_kind": shift, "novelty_score": nov},
                    )
                )
        elif shift == "NONE":
            items.append(
                FeelingEvidenceItemV1(
                    evidence_id=f"relational:none:{turn.correlation_id}",
                    family="relational",
                    source_table="chat_history_log",
                    source_ref=turn.correlation_id,
                    occurred_at=occurred_utc,
                    direction="neutral",
                    magnitude=0.0,
                    confidence=round(conf, 4),
                    label="turn_shift:none",
                    detail={"shift_kind": shift, "novelty_score": nov},
                )
            )
    return items


def extract_embodied_evidence(
    arousal: Optional[ArousalInput],
    body: Optional[BodyConstraintsInput],
    now: datetime,
    *,
    max_arousal_age_sec: float = DEFAULT_AROUSAL_MAX_AGE_SEC,
    max_body_age_sec: float = DEFAULT_MAX_STALE_SEC,
) -> tuple[list[FeelingEvidenceItemV1], bool, bool, list[str]]:
    """Extract embodied mobilization and constraint evidence from operational arousal and lanes.

    Returns ``(items, known, cabinet_hot_active, warnings)``. ``known`` is False when arousal is
    missing/stale/future/unknown/invalid AND no fresh readable lane constraint exists.
    """
    now_utc = utc(now)
    items: list[FeelingEvidenceItemV1] = []
    warnings: list[str] = []
    arousal_known = False
    body_known = False
    cabinet_hot_active = False

    if arousal is not None:
        obs_utc = utc(arousal.observed_at)
        age = (now_utc - obs_utc).total_seconds()
        if arousal.level == "unknown":
            warnings.append("arousal_unknown")
        elif age < -60.0:
            warnings.append("arousal_future")
        elif age > max_arousal_age_sec:
            warnings.append("arousal_stale")
        elif arousal.level not in VALID_AROUSAL_LEVELS:
            warnings.append(f"arousal_invalid:{arousal.level}")
        else:
            arousal_known = True
            cab_temp = finite_opt(arousal.cabinet_temp_c)
            if arousal.level == "strained":
                has_heat = "cabinet_hot" in arousal.reasons
                has_gpu = "gpu_queue_sustained" in arousal.reasons
                cabinet_hot_active = has_heat
                mob = 0.85 if (has_heat and has_gpu) else 0.72
                items.append(
                    FeelingEvidenceItemV1(
                        evidence_id=f"embodied:strained:{arousal.event_id}",
                        family="embodied",
                        source_table="temporal_self_event",
                        source_ref=arousal.event_id,
                        occurred_at=obs_utc,
                        direction="mobilizing",
                        magnitude=mob,
                        confidence=0.95,
                        label="embodied_strained",
                        detail={
                            "arousal_level": arousal.level,
                            "reasons": ",".join(arousal.reasons),
                            "cabinet_temp_c": cab_temp,
                            "gpu_queue_depth": arousal.gpu_queue_depth,
                        },
                    )
                )
                items.append(
                    FeelingEvidenceItemV1(
                        evidence_id=f"embodied:strain_constraint:{arousal.event_id}",
                        family="embodied",
                        source_table="temporal_self_event",
                        source_ref=arousal.event_id,
                        occurred_at=obs_utc,
                        direction="negative",
                        magnitude=0.35 if (has_heat and has_gpu) else 0.25,
                        confidence=0.85,
                        label="embodied_strain_constraint",
                        detail={"reasons": ",".join(arousal.reasons), "no_extra_mob": True},
                    )
                )
            elif arousal.level == "engaged":
                items.append(
                    FeelingEvidenceItemV1(
                        evidence_id=f"embodied:engaged:{arousal.event_id}",
                        family="embodied",
                        source_table="temporal_self_event",
                        source_ref=arousal.event_id,
                        occurred_at=obs_utc,
                        direction="mobilizing",
                        magnitude=0.35,
                        confidence=0.90,
                        label="embodied_engaged",
                        detail={"arousal_level": arousal.level},
                    )
                )
            elif arousal.level == "idle":
                items.append(
                    FeelingEvidenceItemV1(
                        evidence_id=f"embodied:idle:{arousal.event_id}",
                        family="embodied",
                        source_table="temporal_self_event",
                        source_ref=arousal.event_id,
                        occurred_at=obs_utc,
                        direction="neutral",
                        magnitude=0.0,
                        confidence=0.95,
                        label="embodied_idle",
                        detail={"arousal_level": arousal.level},
                    )
                )
    else:
        warnings.append("arousal_missing")

    if body is not None:
        b_utc = utc(body.observed_at)
        b_age = (now_utc - b_utc).total_seconds()
        if b_age < -60.0:
            warnings.append("body_constraints_future")
        elif b_age > max_body_age_sec:
            warnings.append("body_constraints_stale")
        else:
            n_stuck = len(body.stuck_lanes)
            n_bind = len(body.binding_lanes)
            has_readable_lanes = body.readable_lane_count > 0 or n_stuck > 0 or n_bind > 0
            if not has_readable_lanes:
                warnings.append("body_constraints_unreadable")
            else:
                body_known = True
                if n_stuck > 0:
                    items.append(
                        FeelingEvidenceItemV1(
                            evidence_id=f"embodied:lanes_stuck:{body.tick_id}",
                            family="embodied",
                            source_table="physiology_state",
                            source_ref=body.tick_id,
                            occurred_at=b_utc,
                            direction="mobilizing",
                            magnitude=round(_clamp01(0.45 + 0.15 * (n_stuck - 1)), 4),
                            confidence=0.85,
                            label="lanes_stuck_at_ceiling",
                            detail={"stuck_lanes": ",".join(body.stuck_lanes)},
                        )
                    )
                elif n_bind > 0:
                    items.append(
                        FeelingEvidenceItemV1(
                            evidence_id=f"embodied:lanes_binding:{body.tick_id}",
                            family="embodied",
                            source_table="physiology_state",
                            source_ref=body.tick_id,
                            occurred_at=b_utc,
                            direction="mobilizing",
                            magnitude=round(_clamp01(0.22 + 0.08 * (n_bind - 1)), 4),
                            confidence=0.80,
                            label="lanes_binding",
                            detail={"binding_lanes": ",".join(body.binding_lanes)},
                        )
                    )
                elif not arousal_known:
                    # Arousal is missing/unknown, so slack lanes alone give partial, low-confidence rest.
                    items.append(
                        FeelingEvidenceItemV1(
                            evidence_id=f"embodied:lanes_slack:{body.tick_id}",
                            family="embodied",
                            source_table="physiology_state",
                            source_ref=body.tick_id,
                            occurred_at=b_utc,
                            direction="neutral",
                            magnitude=0.0,
                            confidence=0.45,
                            label="lanes_slack_only",
                            detail={"readable_lane_count": body.readable_lane_count},
                        )
                    )

    return items, (arousal_known or body_known), cabinet_hot_active, warnings


def extract_capability_evidence(
    changes: Sequence[FacultyChangeInput],
    now: datetime,
    *,
    window_sec: float = DEFAULT_CAPABILITY_WINDOW_SEC,
    half_life_sec: float = DEFAULT_CAPABILITY_HALF_LIFE_SEC,
) -> list[FeelingEvidenceItemV1]:
    """Extract capability degradation / recovery evidence from real ``faculty_status_changed`` flips.

    Keepalive rows (``keepalive=True`` or ``:at:`` event ids from ``orion/self_monitor/host.py``)
    are ignored so unchanged chronic statuses do not inject artificial 12-hour pulses.
    """
    now_utc = utc(now)
    latest_by_faculty: dict[str, FacultyChangeInput] = {}
    for ch in changes:
        if ch.keepalive or ":at:" in ch.event_id:
            continue
        ch_utc = utc(ch.occurred_at)
        age = (now_utc - ch_utc).total_seconds()
        if age < 0.0 or age > window_sec:
            continue
        prev = latest_by_faculty.get(ch.faculty_id)
        if prev is None or ch_utc > utc(prev.occurred_at):
            latest_by_faculty[ch.faculty_id] = ch

    items: list[FeelingEvidenceItemV1] = []
    for faculty_id in sorted(latest_by_faculty):
        ch = latest_by_faculty[faculty_id]
        ch_utc = utc(ch.occurred_at)
        age = (now_utc - ch_utc).total_seconds()
        decay = _decay(age, half_life_sec)
        to_st = (ch.to_status or "").strip().lower()
        from_st = (ch.from_status or "").strip().lower()
        if to_st == from_st:
            continue

        if to_st in BROKEN_FACULTY_STATUSES:
            mag = _clamp01(0.65 * decay)
            if mag >= 0.02:
                items.append(
                    FeelingEvidenceItemV1(
                        evidence_id=f"capability:broken:{ch.event_id}",
                        family="capability",
                        source_table="temporal_self_event",
                        source_ref=ch.event_id,
                        occurred_at=ch_utc,
                        direction="negative",
                        magnitude=round(mag, 4),
                        confidence=0.85,
                        label=f"faculty_broken:{faculty_id}",
                        detail={"faculty_id": faculty_id, "from": from_st, "to": to_st},
                    )
                )
        elif to_st in DEGRADED_FACULTY_STATUSES:
            mag = _clamp01(0.35 * decay)
            if mag >= 0.02:
                items.append(
                    FeelingEvidenceItemV1(
                        evidence_id=f"capability:degraded:{ch.event_id}",
                        family="capability",
                        source_table="temporal_self_event",
                        source_ref=ch.event_id,
                        occurred_at=ch_utc,
                        direction="negative",
                        magnitude=round(mag, 4),
                        confidence=0.75,
                        label=f"faculty_{to_st}:{faculty_id}",
                        detail={"faculty_id": faculty_id, "from": from_st, "to": to_st},
                    )
                )
        elif to_st in HEALTHY_FACULTY_STATUSES and (
            from_st in BROKEN_FACULTY_STATUSES or from_st in DEGRADED_FACULTY_STATUSES
        ):
            mag = _clamp01(0.45 * decay)
            if mag >= 0.02:
                items.append(
                    FeelingEvidenceItemV1(
                        evidence_id=f"capability:recovered:{ch.event_id}",
                        family="capability",
                        source_table="temporal_self_event",
                        source_ref=ch.event_id,
                        occurred_at=ch_utc,
                        direction="positive",
                        magnitude=round(mag, 4),
                        confidence=0.80,
                        label=f"faculty_recovered:{faculty_id}",
                        detail={"faculty_id": faculty_id, "from": from_st, "to": to_st},
                    )
                )
    return items


__all__ = [
    "ActOutcomeInput",
    "ArousalInput",
    "BROKEN_FACULTY_STATUSES",
    "BodyConstraintsInput",
    "CONSEQUENTIAL_SIGNAL_WEIGHTS",
    "DEFAULT_AROUSAL_MAX_AGE_SEC",
    "DEFAULT_CAPABILITY_HALF_LIFE_SEC",
    "DEFAULT_CAPABILITY_WINDOW_SEC",
    "DEFAULT_EXCLUDED_NEEDS",
    "DEFAULT_PREDICTIVE_HALF_LIFE_SEC",
    "DEFAULT_PREDICTIVE_WINDOW_SEC",
    "DEFAULT_RELATIONAL_HALF_LIFE_SEC",
    "DEFAULT_RELATIONAL_WINDOW_SEC",
    "DEFAULT_RELIEF_WINDOW_SEC",
    "DEGRADED_FACULTY_STATUSES",
    "FIXED_BASELINE_SIGNALS",
    "FacultyChangeInput",
    "HEALTHY_FACULTY_STATUSES",
    "IGNORED_OUTCOME_SOURCES",
    "NON_VALENCE_NEEDS",
    "PREDICTION_ERROR_DEADBAND",
    "RELIEF_BLIND_GATE",
    "RELIEF_BLIND_NO_ROWS",
    "ReliefRuleInput",
    "TurnChangeInput",
    "VALID_AROUSAL_LEVELS",
    "VARIABLE_FORECAST_SIGNALS",
    "VELOCITY_DEADBAND",
    "extract_capability_evidence",
    "extract_embodied_evidence",
    "extract_homeostatic_evidence",
    "extract_predictive_evidence",
    "extract_relational_evidence",
    "extract_relief_evidence",
]
