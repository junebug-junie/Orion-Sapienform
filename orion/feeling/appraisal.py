"""Domain appraisal aggregation for Feeling. Pure: no I/O, no clock.

Combines grounded ``FeelingEvidenceItemV1`` items per family into ``DomainAppraisalV1`` using
bounded noisy-OR per polarity (positive, negative, mobilization) so corroborating evidence adds
smoothly in ``[0, 1]`` without blowing up or washing out a strong single signal.
"""

from __future__ import annotations

from typing import Optional, Sequence

from orion.feeling.baselines import noisy_or
from orion.schemas.feeling import (
    DomainAppraisalV1,
    FeelingAppraisalV1,
    FeelingEvidenceFamily,
    FeelingEvidenceItemV1,
)

# How much a signed item also mobilizes. AUTHORED PRIORS, not measurements: the direction (bad news
# mobilizes more than good) follows the mobilization-minimization hypothesis (Taylor 1991), but no
# source or fit gives these two sizes. They put part of corr(|valence|, activation) in by hand, so
# scripts/analysis/replay_feeling.py also reports that correlation with both set to 0.
POSITIVE_MOBILIZATION_GAIN = 0.35
NEGATIVE_MOBILIZATION_GAIN = 0.55
POSITIVE_MOBILIZATION_FLOOR = 0.25


def appraise_domain(
    family: FeelingEvidenceFamily,
    items: Sequence[FeelingEvidenceItemV1],
    *,
    is_always_on: bool,
    source_known: bool = True,
    why_not_known: str = "",
) -> DomainAppraisalV1:
    """Aggregate one evidence family's items into a ``DomainAppraisalV1``."""
    if not source_known:
        return DomainAppraisalV1(
            family=family,
            status="unread",
            why=why_not_known or "source_unread",
        )

    if not items:
        if is_always_on:
            # No empty-shell "at_rest": an always-on domain with zero grounded evidence items is
            # unread/blind, never status="known" with confidence=1.0. Genuine calm always carries
            # an explicit grounded rest item (e.g. homeostatic:at_rest:<tick_id> or embodied:idle:<event_id>).
            return DomainAppraisalV1(
                family=family,
                status="unread",
                why="no_grounded_items",
            )
        return DomainAppraisalV1(
            family=family,
            status="no_recent_event",
            why=why_not_known or "no_recent_event",
        )

    pos_vals: list[float] = []
    neg_vals: list[float] = []
    mob_vals: list[float] = []
    confs: list[float] = []

    for item in items:
        eff = item.magnitude * item.confidence
        confs.append(item.confidence)
        if item.direction == "positive":
            pos_vals.append(eff)
            if eff >= POSITIVE_MOBILIZATION_FLOOR:
                mob_vals.append(eff * POSITIVE_MOBILIZATION_GAIN)
        elif item.direction == "negative":
            neg_vals.append(eff)
            # Items marked no_extra_mob (e.g. embodied_strain_constraint paired with embodied_strained)
            # avoid double-counting mobilization from the same underlying event.
            if not item.detail.get("no_extra_mob"):
                mob_vals.append(eff * NEGATIVE_MOBILIZATION_GAIN)
        elif item.direction == "mobilizing":
            mob_vals.append(eff)

    positive = round(noisy_or(pos_vals), 6)
    negative = round(noisy_or(neg_vals), 6)
    mobilization = round(noisy_or(mob_vals), 6)
    confidence = round(sum(confs) / len(confs), 6) if confs else 1.0

    # Rank domain explanation labels by strongest effective weight first (not alphabetical).
    ranked = sorted(
        (it for it in items if it.magnitude > 0.0),
        key=lambda it: (-(it.magnitude * it.confidence), it.label),
    )
    labels = list(dict.fromkeys(it.label for it in ranked))
    why = ",".join(labels[:4]) if labels else "at_rest"

    return DomainAppraisalV1(
        family=family,
        status="known",
        positive=positive,
        negative=negative,
        mobilization=mobilization,
        confidence=confidence,
        item_count=len(items),
        why=why,
    )


def build_feeling_appraisal(
    *,
    homeostatic_items: Sequence[FeelingEvidenceItemV1],
    homeostatic_known: bool,
    relief_items: Sequence[FeelingEvidenceItemV1],
    relief_blind_reason: Optional[str],
    predictive_items: Sequence[FeelingEvidenceItemV1],
    relational_items: Sequence[FeelingEvidenceItemV1],
    embodied_items: Sequence[FeelingEvidenceItemV1],
    embodied_known: bool,
    capability_items: Sequence[FeelingEvidenceItemV1],
    predictive_known: bool = True,
    relational_known: bool = True,
    capability_known: bool = True,
) -> FeelingAppraisalV1:
    """Assemble the full six-domain ``FeelingAppraisalV1``.

    ``relief_blind_reason`` names why the relief lane could not have reported at all (then it is
    ``unread``); None means it could, so an empty lane is a genuine ``no_recent_event``.
    """
    return FeelingAppraisalV1(
        homeostatic_velocity=appraise_domain(
            "homeostatic_velocity",
            homeostatic_items,
            is_always_on=True,
            source_known=homeostatic_known,
            why_not_known="physiology_needs_unread",
        ),
        relief=appraise_domain(
            "relief",
            relief_items,
            is_always_on=False,
            source_known=relief_blind_reason is None,
            why_not_known=relief_blind_reason or "no_recent_relief_act",
        ),
        predictive=appraise_domain(
            "predictive",
            predictive_items,
            is_always_on=False,
            source_known=predictive_known,
            why_not_known="no_recent_consequential_act" if predictive_known else "act_outcomes_unread",
        ),
        relational=appraise_domain(
            "relational",
            relational_items,
            is_always_on=False,
            source_known=relational_known,
            why_not_known="no_recent_user_turn" if relational_known else "turn_changes_unread",
        ),
        embodied=appraise_domain(
            "embodied",
            embodied_items,
            is_always_on=True,
            source_known=embodied_known,
            why_not_known="embodied_arousal_and_body_unread",
        ),
        capability=appraise_domain(
            "capability",
            capability_items,
            is_always_on=False,
            source_known=capability_known,
            why_not_known="no_recent_faculty_change" if capability_known else "faculty_changes_unread",
        ),
    )


__all__ = [
    "NEGATIVE_MOBILIZATION_GAIN",
    "POSITIVE_MOBILIZATION_FLOOR",
    "POSITIVE_MOBILIZATION_GAIN",
    "appraise_domain",
    "build_feeling_appraisal",
]
