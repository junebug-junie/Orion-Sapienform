"""Core Feeling reducer: structured appraisals -> low-dimensional valence x activation readout.

Pure: no I/O, no clock. ``now`` is always passed in.

Projection rules:
- ``unknown`` never becomes ``0.0``. When neither always-on domain (``homeostatic_velocity``,
  ``embodied``) is known, ``CoreAffectReadoutV1.status == "unknown"`` with ``valence=None`` and
  ``activation=None``.
- ``mixed`` is explicit. When both ``positive_mass >= MIXED_MASS_THRESHOLD`` and
  ``negative_mass >= MIXED_MASS_THRESHOLD``, ``mixed=True`` and ``status="mixed"`` even when the
  difference ``positive_mass - negative_mass`` sits near zero.
- ``coverage`` counts all six families: known or ``no_recent_event`` reported, ``unread`` did not.
- ``classify_region`` is for human-facing pages only. Its word is on no frame, transition or cache.
"""

from __future__ import annotations

from datetime import datetime
from typing import Mapping, Optional, Sequence

from orion.feeling.appraisal import build_feeling_appraisal
from orion.feeling.baselines import (
    DEFAULT_MAX_STALE_SEC,
    DEFAULT_STAGNATION_FLOOR,
    DEFAULT_STAGNATION_WINDOW_SEC,
    DEFAULT_VELOCITY_WINDOW_SEC,
    NeedSnapshot,
    noisy_or,
    utc,
)
from orion.feeling.evidence import (
    ActOutcomeInput,
    ArousalInput,
    BodyConstraintsInput,
    DEFAULT_AROUSAL_MAX_AGE_SEC,
    DEFAULT_CAPABILITY_WINDOW_SEC,
    DEFAULT_PREDICTIVE_WINDOW_SEC,
    DEFAULT_RELATIONAL_WINDOW_SEC,
    DEFAULT_RELIEF_WINDOW_SEC,
    FacultyChangeInput,
    ReliefRuleInput,
    TurnChangeInput,
    extract_capability_evidence,
    extract_embodied_evidence,
    extract_homeostatic_evidence,
    extract_predictive_evidence,
    extract_relational_evidence,
    extract_relief_evidence,
)
from orion.schemas.feeling import (
    ALWAYS_ON_FAMILIES,
    CoreAffectReadoutV1,
    FeelingAppraisalV1,
    FeelingEvidenceFamily,
    FeelingEvidenceItemV1,
    FeelingFrameV1,
    QuadrantRegion,
)

BASELINE_VERSION = "v1"

# Domain weights for core-affect projection. Embodied strain has high activation weight and low
# valence weight so physical load mobilizes Orion without automatically marking them unhappy.
VALENCE_WEIGHTS: Mapping[FeelingEvidenceFamily, float] = {
    "homeostatic_velocity": 0.65,
    "predictive": 0.70,
    "relief": 0.45,
    "capability": 0.45,
    "relational": 0.30,
    "embodied": 0.25,
}
ACTIVATION_WEIGHTS: Mapping[FeelingEvidenceFamily, float] = {
    "embodied": 0.75,
    "homeostatic_velocity": 0.45,
    "predictive": 0.35,
    "relational": 0.40,
    "capability": 0.35,
    "relief": 0.15,
}

# PROVISIONAL bands, authored before any replay and not fitted. ACTIVATION_HIGH_BAND is about 1.6x the
# median activation of the replayed ticks that carried needs. replay_feeling.py --sensitivity prints how the shares move with each.
MIXED_MASS_THRESHOLD = 0.20
VALENCE_NEUTRAL_BAND = 0.12
ACTIVATION_HIGH_BAND = 0.45
MAX_EVIDENCE_ITEMS = 40


def classify_region(
    *,
    status: str,
    mixed: bool,
    valence: Optional[float],
    activation: Optional[float],
    neutral_band: float = VALENCE_NEUTRAL_BAND,
    high_band: float = ACTIVATION_HIGH_BAND,
) -> QuadrantRegion:
    """Human-readable observability region tag. Never an emotion claim for prompts."""
    if status == "unknown" or valence is None or activation is None:
        return "unknown"
    if mixed:
        return "mixed"
    if abs(valence) < neutral_band:
        return "neutral"
    if valence >= neutral_band:
        return "energized" if activation >= high_band else "settled"
    return "tense" if activation >= high_band else "low_energy"


def project_core_affect(appraisal: FeelingAppraisalV1) -> CoreAffectReadoutV1:
    """Project structured domain appraisals into the low-dimensional core-affect readout."""
    by_fam = appraisal.by_family()
    always_on_known = sum(1 for fam in ALWAYS_ON_FAMILIES if by_fam[fam].status == "known")
    reporting = sum(1 for dom in by_fam.values() if dom.status != "unread")
    coverage = round(reporting / len(by_fam), 4)

    if always_on_known == 0:
        return CoreAffectReadoutV1(
            valence=None,
            activation=None,
            positive_mass=0.0,
            negative_mass=0.0,
            mixed=False,
            confidence=0.0,
            coverage=0.0,
            status="unknown",
        )

    pos_terms: list[float] = []
    neg_terms: list[float] = []
    act_terms: list[float] = []
    conf_vals: list[float] = []

    for fam, dom in by_fam.items():
        if dom.status != "known":
            continue
        conf_vals.append(dom.confidence)
        if dom.positive > 0.0:
            pos_terms.append(VALENCE_WEIGHTS[fam] * dom.positive)
        if dom.negative > 0.0:
            neg_terms.append(VALENCE_WEIGHTS[fam] * dom.negative)
        if dom.mobilization > 0.0:
            act_terms.append(ACTIVATION_WEIGHTS[fam] * dom.mobilization)

    positive_mass = round(noisy_or(pos_terms), 4)
    negative_mass = round(noisy_or(neg_terms), 4)
    valence = round(max(-1.0, min(1.0, positive_mass - negative_mass)), 4)

    # Activation projects strictly from domain mobilization (no algebraic lift from valence mass),
    # keeping the two readout axes as decoupled as their underlying appraisals allow.
    activation = round(noisy_or(act_terms), 4)

    mixed = positive_mass >= MIXED_MASS_THRESHOLD and negative_mass >= MIXED_MASS_THRESHOLD
    if mixed:
        status = "mixed"
    elif always_on_known < len(ALWAYS_ON_FAMILIES):
        status = "partial"
    else:
        status = "known"

    base_conf = (sum(conf_vals) / len(conf_vals)) if conf_vals else 0.0
    confidence = round(min(1.0, max(0.0, base_conf * (0.5 + 0.5 * coverage))), 4)

    return CoreAffectReadoutV1(
        valence=valence,
        activation=activation,
        positive_mass=positive_mass,
        negative_mass=negative_mass,
        mixed=mixed,
        confidence=confidence,
        coverage=coverage,
        status=status,
    )


def reduce_feeling_frame(
    now: datetime,
    *,
    need_history: Sequence[NeedSnapshot] = (),
    relief_rules: Optional[Sequence[ReliefRuleInput]] = None,
    act_outcomes: Optional[Sequence[ActOutcomeInput]] = None,
    turn_changes: Optional[Sequence[TurnChangeInput]] = None,
    arousal: Optional[ArousalInput] = None,
    arousal_read_failures_today: Optional[int] = None,
    body_constraints: Optional[BodyConstraintsInput] = None,
    faculty_changes: Optional[Sequence[FacultyChangeInput]] = None,
    include_learning: bool = False,
    velocity_window_sec: float = DEFAULT_VELOCITY_WINDOW_SEC,
    max_need_stale_sec: float = DEFAULT_MAX_STALE_SEC,
    stagnation_window_sec: float = DEFAULT_STAGNATION_WINDOW_SEC,
    stagnation_floor: float = DEFAULT_STAGNATION_FLOOR,
    relief_window_sec: float = DEFAULT_RELIEF_WINDOW_SEC,
    predictive_window_sec: float = DEFAULT_PREDICTIVE_WINDOW_SEC,
    relational_window_sec: float = DEFAULT_RELATIONAL_WINDOW_SEC,
    max_arousal_age_sec: float = DEFAULT_AROUSAL_MAX_AGE_SEC,
    capability_window_sec: float = DEFAULT_CAPABILITY_WINDOW_SEC,
) -> FeelingFrameV1:
    """Pure end-to-end Feeling reduction for one timestamp ``now``.

    For the event families, None means the caller did not (or could not) read the source, so the
    family is ``unread``. An empty sequence means it was read and nothing was there.
    """
    now_utc = utc(now)

    # Extract embodied first so homeostatic_velocity knows whether cabinet_hot is already active.
    emb_items, emb_known, cabinet_hot_active, emb_warnings = extract_embodied_evidence(
        arousal,
        body_constraints,
        now_utc,
        max_arousal_age_sec=max_arousal_age_sec,
        max_body_age_sec=max_need_stale_sec,
    )
    hom_items, hom_known, hom_warnings = extract_homeostatic_evidence(
        need_history,
        now_utc,
        include_learning=include_learning,
        cabinet_hot_active=cabinet_hot_active,
        velocity_window_sec=velocity_window_sec,
        max_stale_sec=max_need_stale_sec,
        stagnation_window_sec=stagnation_window_sec,
        stagnation_floor=stagnation_floor,
    )
    rel_items, relief_blind_reason = extract_relief_evidence(
        act_outcomes or (),
        relief_rules or (),
        now_utc,
        window_sec=relief_window_sec,
        include_learning=include_learning,
    )
    if relief_rules is None:
        relief_blind_reason = "relief_table_unread"
    elif act_outcomes is None and relief_blind_reason is None:
        relief_blind_reason = "act_outcomes_unread"
    pred_items = extract_predictive_evidence(
        act_outcomes or (),
        now_utc,
        window_sec=predictive_window_sec,
    )
    turn_items = extract_relational_evidence(
        turn_changes or (),
        now_utc,
        window_sec=relational_window_sec,
    )
    cap_items = extract_capability_evidence(
        faculty_changes or (),
        now_utc,
        window_sec=capability_window_sec,
    )

    appraisal = build_feeling_appraisal(
        homeostatic_items=hom_items,
        homeostatic_known=hom_known,
        relief_items=rel_items,
        relief_blind_reason=relief_blind_reason,
        predictive_items=pred_items,
        relational_items=turn_items,
        embodied_items=emb_items,
        embodied_known=emb_known,
        capability_items=cap_items,
        predictive_known=act_outcomes is not None,
        relational_known=turn_changes is not None,
        capability_known=faculty_changes is not None,
    )
    readout = project_core_affect(appraisal)

    all_items: list[FeelingEvidenceItemV1] = [
        *hom_items,
        *rel_items,
        *pred_items,
        *turn_items,
        *emb_items,
        *cap_items,
    ]
    all_items.sort(
        key=lambda it: (-(it.magnitude * it.confidence), -it.occurred_at.timestamp(), it.evidence_id)
    )
    kept_items = all_items[:MAX_EVIDENCE_ITEMS]
    evidence_refs = list(dict.fromkeys(it.evidence_ref for it in kept_items))
    warnings = list(dict.fromkeys([*hom_warnings, *emb_warnings]))

    # Stamp actual arousal age only when the arousal reading itself was accepted (fresh & valid).
    arousal_accepted = arousal is not None and not any(w.startswith("arousal_") for w in emb_warnings)
    arousal_age_sec: Optional[float] = (
        max(0.0, round((now_utc - utc(arousal.observed_at)).total_seconds(), 3))
        if arousal_accepted and arousal is not None
        else None
    )

    return FeelingFrameV1(
        tick_id=f"feeling:{now_utc.isoformat()}",
        observed_at=now_utc,
        appraisal=appraisal,
        readout=readout,
        evidence=kept_items,
        evidence_refs=evidence_refs,
        baseline_version=BASELINE_VERSION,
        arousal_age_sec=arousal_age_sec,
        arousal_read_failures_today=arousal_read_failures_today,
        warnings=warnings,
    )


__all__ = [
    "ACTIVATION_HIGH_BAND",
    "ACTIVATION_WEIGHTS",
    "BASELINE_VERSION",
    "MAX_EVIDENCE_ITEMS",
    "MIXED_MASS_THRESHOLD",
    "VALENCE_NEUTRAL_BAND",
    "VALENCE_WEIGHTS",
    "classify_region",
    "project_core_affect",
    "reduce_feeling_frame",
]
