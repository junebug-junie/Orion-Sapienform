"""Budgeted Feeling transitions ("feeling news"). Pure: no I/O, no clock.

Modeled directly on ``orion.regulation.strain_news`` so continuous Feeling state NEVER monopolizes
Attention. Only meaningful state transitions emit ``FeelingTransitionV1`` events, subject to:

1. ``MIN_GAP`` (30 min) between any two emitted transitions.
2. ``MAX_EVENTS_PER_DAY`` (8) per local day (``tz``), with ``RESERVED_FOR_NEWS`` (2) slots held
   for real shifts (``onset``, ``escalation``, ``valence_shift``, ``relief``) — ``stagnation``
   reminders and ``recovered`` notices cannot spend the last 2 slots.
3. Hysteresis:
   - Mid-episode shifts (``relief``, ``valence_shift``) are measured against the last ANNOUNCED
     episode valence/activation (not the previous 2-minute tick), preventing chatter around a
     threshold.
   - Entering ``mixed`` triggers ``valence_shift`` only once per episode and only when both
     opposing masses clear ``MIXED_NEWS_THRESHOLD`` (0.25, above the 0.20 readout flag).
   - Returning to calm requires holding calm for ``RECOVERY_HOLD`` (20 min).
4. Unknown frames never emit transitions and never clear an open episode.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, tzinfo
from typing import Iterable, Optional, Tuple

from orion.feeling.baselines import utc
from orion.schemas.feeling import (
    FeelingFrameV1,
    FeelingTransitionKind,
    FeelingTransitionV1,
)

MIN_GAP = timedelta(minutes=30)
MAX_EVENTS_PER_DAY = 8
RESERVED_FOR_NEWS = 2
RECOVERY_HOLD = timedelta(minutes=20)
STAGNATION_REMINDER_INTERVAL = timedelta(hours=4)

# Salience thresholds for entering / holding a Feeling episode.
SALIENT_ACTIVATION = 0.60
SALIENT_VALENCE = 0.30
MIXED_NEWS_THRESHOLD = 0.25
CALM_ACTIVATION = 0.30
CALM_VALENCE = 0.12

# Change thresholds for mid-episode transitions (anchored to last announced episode state).
ESCALATION_ACTIVATION_JUMP = 0.25
ESCALATION_NEGATIVE_JUMP = 0.25
VALENCE_SHIFT_SWING = 0.40
RELIEF_VALENCE_THRESHOLD = 0.20

HIGH_PRIORITY_KINDS: frozenset[FeelingTransitionKind] = frozenset(
    {"onset", "escalation", "valence_shift", "relief"}
)


@dataclass(frozen=True)
class FeelingNewsState:
    """Minimal carry-over state across Feeling ticks."""

    day: Optional[date] = None
    events_today: int = 0
    last_event_at: Optional[datetime] = None
    in_episode: bool = False
    episode_since: Optional[datetime] = None
    episode_peak_activation: float = 0.0
    episode_min_valence: float = 0.0
    episode_mixed_announced: bool = False
    # Anchored to the last emitted transition (or onset) so slow drift / boundary flicker cannot chatter.
    announced_valence: Optional[float] = None
    announced_activation: Optional[float] = None
    last_valence: Optional[float] = None
    last_activation: Optional[float] = None
    calm_since: Optional[datetime] = None
    last_stagnation_at: Optional[datetime] = None
    # Diagnostic counters (not persisted; used by offline replay so caps never hide true rates).
    suppressed_by_gap: int = 0
    suppressed_by_cap: int = 0


def local_day(now: datetime, tz: tzinfo) -> date:
    return utc(now).astimezone(tz).date()


def _is_salient(frame: FeelingFrameV1) -> bool:
    r = frame.readout
    if r.status == "unknown" or r.valence is None or r.activation is None:
        return False
    strong_mixed = r.mixed and r.positive_mass >= MIXED_NEWS_THRESHOLD and r.negative_mass >= MIXED_NEWS_THRESHOLD
    return strong_mixed or r.activation >= SALIENT_ACTIVATION or abs(r.valence) >= SALIENT_VALENCE


def _is_calm(frame: FeelingFrameV1) -> bool:
    r = frame.readout
    if r.status == "unknown" or r.valence is None or r.activation is None:
        return False
    return (not r.mixed) and r.activation < CALM_ACTIVATION and abs(r.valence) < CALM_VALENCE


def _causes_and_summary(frame: FeelingFrameV1, kind: FeelingTransitionKind) -> tuple[list[str], str]:
    causes = list(dict.fromkeys(it.label for it in frame.evidence if it.magnitude > 0.0))[:6]
    r = frame.readout
    val_str = "unknown" if r.valence is None else f"{r.valence:+.2f}"
    act_str = "unknown" if r.activation is None else f"{r.activation:.2f}"
    cause_text = ", ".join(causes[:3]) if causes else "steady baseline"
    summary = f"feeling {kind}: valence={val_str}, activation={act_str} ({r.status}; {cause_text})"
    return causes, summary


def _budget_check(
    state: FeelingNewsState,
    now_utc: datetime,
    kind: FeelingTransitionKind,
) -> Optional[str]:
    """Returns None if allowed, or 'gap' / 'cap' naming why the transition was suppressed."""
    if state.last_event_at is not None and (now_utc - state.last_event_at) < MIN_GAP:
        return "gap"
    cap = MAX_EVENTS_PER_DAY if kind in HIGH_PRIORITY_KINDS else (MAX_EVENTS_PER_DAY - RESERVED_FOR_NEWS)
    if state.events_today >= cap:
        return "cap"
    return None


def feeling_news(
    prev: Optional[FeelingNewsState],
    frame: FeelingFrameV1,
    tz: tzinfo,
) -> Tuple[FeelingNewsState, Optional[FeelingTransitionV1]]:
    """Advance Feeling news state by one frame; returns ``(next_state, optional_transition)``."""
    now_utc = utc(frame.observed_at)
    today = local_day(now_utc, tz)
    state = prev or FeelingNewsState()

    if state.day != today:
        state = replace(state, day=today, events_today=0)

    r = frame.readout
    if r.status == "unknown" or r.valence is None or r.activation is None:
        return state, None

    salient = _is_salient(frame)
    calm = _is_calm(frame)
    strong_mixed = r.mixed and r.positive_mass >= MIXED_NEWS_THRESHOLD and r.negative_mass >= MIXED_NEWS_THRESHOLD
    chosen: Optional[FeelingTransitionKind] = None

    if not state.in_episode:
        if salient:
            chosen = "onset"
    else:
        if calm:
            calm_since = state.calm_since or now_utc
            state = replace(state, calm_since=calm_since)
            if (now_utc - calm_since) >= RECOVERY_HOLD:
                chosen = "recovered"
        else:
            state = replace(state, calm_since=None)
            anchor_v = state.announced_valence if state.announced_valence is not None else 0.0
            delta_v = r.valence - anchor_v

            if anchor_v <= -0.15 and r.valence >= RELIEF_VALENCE_THRESHOLD and delta_v >= VALENCE_SHIFT_SWING:
                chosen = "relief"
            elif (
                (
                    # Genuine polarity reversal across neutral (not mere decay back toward 0.0).
                    (anchor_v >= 0.15 and r.valence <= -0.20)
                    or (anchor_v <= -0.15 and r.valence >= 0.20)
                )
                and abs(delta_v) >= VALENCE_SHIFT_SWING
            ) or (strong_mixed and not state.episode_mixed_announced):
                chosen = "valence_shift"
            elif (
                (r.activation - state.episode_peak_activation) >= ESCALATION_ACTIVATION_JUMP
                or (state.episode_min_valence - r.valence) >= ESCALATION_NEGATIVE_JUMP
            ):
                chosen = "escalation"
            elif (
                r.valence <= -0.20
                and state.episode_since is not None
                and (now_utc - state.episode_since) >= STAGNATION_REMINDER_INTERVAL
                and (
                    state.last_stagnation_at is None
                    or (now_utc - state.last_stagnation_at) >= STAGNATION_REMINDER_INTERVAL
                )
            ):
                chosen = "stagnation"

    if chosen is None:
        next_state = replace(state, last_valence=r.valence, last_activation=r.activation)
        if state.in_episode:
            next_state = replace(
                next_state,
                episode_peak_activation=max(state.episode_peak_activation, r.activation),
                episode_min_valence=min(state.episode_min_valence, r.valence),
            )
        return next_state, None

    blocked = _budget_check(state, now_utc, chosen)
    if blocked is not None:
        next_state = replace(
            state,
            suppressed_by_gap=state.suppressed_by_gap + (1 if blocked == "gap" else 0),
            suppressed_by_cap=state.suppressed_by_cap + (1 if blocked == "cap" else 0),
            last_valence=r.valence,
            last_activation=r.activation,
        )
        if chosen == "recovered":
            # Recovery clears the episode cleanly even when budget suppresses the notice.
            return (
                replace(
                    next_state,
                    in_episode=False,
                    episode_since=None,
                    episode_peak_activation=0.0,
                    episode_min_valence=0.0,
                    episode_mixed_announced=False,
                    announced_valence=None,
                    announced_activation=None,
                    calm_since=None,
                    last_stagnation_at=None,
                ),
                None,
            )
        if state.in_episode:
            next_state = replace(
                next_state,
                episode_peak_activation=max(state.episode_peak_activation, r.activation),
                episode_min_valence=min(state.episode_min_valence, r.valence),
            )
        return next_state, None

    causes, summary = _causes_and_summary(frame, chosen)
    new_count = state.events_today + 1
    transition = FeelingTransitionV1(
        transition_id=f"feeling_tx:{chosen}:{now_utc.isoformat()}",
        kind=chosen,
        at=now_utc,
        valence=r.valence,
        activation=r.activation,
        prev_valence=state.announced_valence if state.in_episode else state.last_valence,
        prev_activation=state.announced_activation if state.in_episode else state.last_activation,
        mixed=r.mixed,
        region=r.region,
        events_today=new_count,
        causes=causes,
        evidence_refs=list(frame.evidence_refs[:10]),
        summary=summary,
    )

    if chosen == "recovered":
        next_state = replace(
            state,
            events_today=new_count,
            last_event_at=now_utc,
            in_episode=False,
            episode_since=None,
            episode_peak_activation=0.0,
            episode_min_valence=0.0,
            episode_mixed_announced=False,
            announced_valence=None,
            announced_activation=None,
            calm_since=None,
            last_stagnation_at=None,
            last_valence=r.valence,
            last_activation=r.activation,
        )
    elif chosen == "onset":
        next_state = replace(
            state,
            events_today=new_count,
            last_event_at=now_utc,
            in_episode=True,
            episode_since=now_utc,
            episode_peak_activation=r.activation,
            episode_min_valence=r.valence,
            episode_mixed_announced=strong_mixed,
            announced_valence=r.valence,
            announced_activation=r.activation,
            calm_since=None,
            last_stagnation_at=None,
            last_valence=r.valence,
            last_activation=r.activation,
        )
    else:
        next_state = replace(
            state,
            events_today=new_count,
            last_event_at=now_utc,
            episode_peak_activation=max(state.episode_peak_activation, r.activation),
            episode_min_valence=min(state.episode_min_valence, r.valence),
            episode_mixed_announced=state.episode_mixed_announced or strong_mixed,
            announced_valence=r.valence,
            announced_activation=r.activation,
            last_stagnation_at=now_utc if chosen == "stagnation" else state.last_stagnation_at,
            last_valence=r.valence,
            last_activation=r.activation,
        )

    return next_state, transition


def seed_feeling_news_state(
    transitions: Iterable[FeelingTransitionV1],
    tz: tzinfo,
) -> FeelingNewsState:
    """Rebuild ``FeelingNewsState`` from persisted ``FeelingTransitionV1`` rows after a restart."""
    ordered = sorted(transitions, key=lambda tx: utc(tx.at))
    state = FeelingNewsState()
    for tx in ordered:
        at_utc = utc(tx.at)
        tx_day = local_day(at_utc, tz)
        events_today = (state.events_today + 1) if state.day == tx_day else 1
        val = tx.valence if tx.valence is not None else 0.0
        act = tx.activation if tx.activation is not None else 0.0
        if tx.kind == "recovered":
            state = FeelingNewsState(
                day=tx_day,
                events_today=events_today,
                last_event_at=at_utc,
                in_episode=False,
                episode_since=None,
                episode_peak_activation=0.0,
                episode_min_valence=0.0,
                episode_mixed_announced=False,
                announced_valence=None,
                announced_activation=None,
                last_valence=tx.valence,
                last_activation=tx.activation,
            )
        elif tx.kind == "onset":
            state = FeelingNewsState(
                day=tx_day,
                events_today=events_today,
                last_event_at=at_utc,
                in_episode=True,
                episode_since=at_utc,
                episode_peak_activation=act,
                episode_min_valence=val,
                episode_mixed_announced=tx.mixed,
                announced_valence=tx.valence,
                announced_activation=tx.activation,
                last_valence=tx.valence,
                last_activation=tx.activation,
            )
        else:
            state = FeelingNewsState(
                day=tx_day,
                events_today=events_today,
                last_event_at=at_utc,
                in_episode=True,
                episode_since=state.episode_since or at_utc,
                episode_peak_activation=max(state.episode_peak_activation, act),
                episode_min_valence=min(state.episode_min_valence, val),
                episode_mixed_announced=state.episode_mixed_announced or tx.mixed,
                announced_valence=tx.valence,
                announced_activation=tx.activation,
                last_valence=tx.valence,
                last_activation=tx.activation,
                last_stagnation_at=at_utc if tx.kind == "stagnation" else state.last_stagnation_at,
            )
    return state


__all__ = [
    "CALM_ACTIVATION",
    "CALM_VALENCE",
    "ESCALATION_ACTIVATION_JUMP",
    "ESCALATION_NEGATIVE_JUMP",
    "FeelingNewsState",
    "HIGH_PRIORITY_KINDS",
    "MAX_EVENTS_PER_DAY",
    "MIN_GAP",
    "MIXED_NEWS_THRESHOLD",
    "RECOVERY_HOLD",
    "RELIEF_VALENCE_THRESHOLD",
    "RESERVED_FOR_NEWS",
    "SALIENT_ACTIVATION",
    "SALIENT_VALENCE",
    "STAGNATION_REMINDER_INTERVAL",
    "VALENCE_SHIFT_SWING",
    "feeling_news",
    "local_day",
    "seed_feeling_news_state",
]
