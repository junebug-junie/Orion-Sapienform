"""Orion Feeling primitives: grounded appraisal and valence x activation readout (pure, offline)."""

from orion.feeling.appraisal import appraise_domain, build_feeling_appraisal
from orion.feeling.baselines import NeedSnapshot, NeedTrajectory, need_trajectory
from orion.feeling.evidence import (
    ActOutcomeInput,
    ArousalInput,
    BodyConstraintsInput,
    CONSEQUENTIAL_SIGNAL_WEIGHTS,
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
from orion.feeling.news import (
    MAX_EVENTS_PER_DAY,
    MIN_GAP,
    RESERVED_FOR_NEWS,
    FeelingNewsState,
    feeling_news,
    seed_feeling_news_state,
)
from orion.feeling.reducer import (
    BASELINE_VERSION,
    MIXED_MASS_THRESHOLD,
    classify_region,
    project_core_affect,
    reduce_feeling_frame,
)

__all__ = [
    "ActOutcomeInput",
    "ArousalInput",
    "BASELINE_VERSION",
    "BodyConstraintsInput",
    "CONSEQUENTIAL_SIGNAL_WEIGHTS",
    "FacultyChangeInput",
    "FeelingNewsState",
    "MAX_EVENTS_PER_DAY",
    "MIN_GAP",
    "MIXED_MASS_THRESHOLD",
    "NeedSnapshot",
    "NeedTrajectory",
    "RESERVED_FOR_NEWS",
    "ReliefRuleInput",
    "TurnChangeInput",
    "appraise_domain",
    "build_feeling_appraisal",
    "classify_region",
    "extract_capability_evidence",
    "extract_embodied_evidence",
    "extract_homeostatic_evidence",
    "extract_predictive_evidence",
    "extract_relational_evidence",
    "extract_relief_evidence",
    "feeling_news",
    "need_trajectory",
    "project_core_affect",
    "reduce_feeling_frame",
    "seed_feeling_news_state",
]
