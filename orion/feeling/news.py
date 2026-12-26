"""Budgeted Feeling transitions ("feeling news"). Pure: no I/O, no clock.

Modeled directly on ``orion.regulation.strain_news`` so continuous Feeling state NEVER monopolizes
Attention. Only meaningful state transitions emit ``FeelingTransitionV1`` events, subject to:

1. ``MIN_GAP`` (30 min) between any two emitted transitions.
2. ``MAX_EVENTS_PER_DAY`` (8) per local day (``tz``), with ``RESERVED_FOR_NEWS`` (2) slots held
   for acute shifts (``onset``, ``escalation``, ``valence_shift``, ``valence_up``) — chronic
   ``stagnation`` reminders and ``recovered`` notices cannot spend the last 2 slots (deliberate
   priority ordering mirroring ``strain_news.py`` so chronic reminders never crowd out sudden shifts).
3. Cap-blocked vs. gap-blocked ``onset`` (matching ``strain_news.py``, Orion Round 3 Q1/Q2):
   - A gap-blocked ``onset`` stays pending (short <=30 min wait is still fresh news).
   - A cap-blocked ``onset`` is DROPPED for news AND opens the episode silently (``in_episode=True``)
     so (a) yesterday's cap-blocked spell cannot emit a stale ``onset`` after local midnight,
     (b) suppressed episodes are counted once rather than once per 2-minute tick, and
     (c) ``negative_since`` is preserved so chronic spells are not starved of ``stagnation`` notices.
4. Hysteresis & restart parity:
   - Mid-episode shifts (``valence_up``, ``valence_shift``) and escalations (``escalation``) are
     anchored strictly to the last ANNOUNCED episode state (updated only when a transition emits,
     never silently ratcheted on non-emitting ticks).
   - Negative escalation requires negative valence (``<= -0.20``) dropping at least
     ``ESCALATION_NEGATIVE_JUMP`` below ``min(0.0, episode_min_valence)`` — positive decay toward
     neutral never fires ``escalation``.
   - Entering ``mixed`` triggers ``valence_shift`` at most once per episode.
   - ``stagnation`` requires continuous negative valence (``<= -0.20``) for at least
     ``STAGNATION_REMINDER_INTERVAL`` (4 h), tracked via ``negative_since`` across all known ticks.
   - Returning to calm requires holding calm for ``RECOVERY_HOLD`` (20 min).
5. Unknown frames never emit transitions and never clear an open episode.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, tzinfo
from typing import Iterable, Mapping, Optional, Tuple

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
CALM_ACTIVATION = 0.30
CALM_VALENCE = 0.12

# Change thresholds for mid-episode transitions (anchored to last announced episode state).
ESCALATION_ACTIVATION_JUMP = 0.25
ESCALATION_NEGATIVE_JUMP = 0.25
NEGATIVE_ESCALATION_FLOOR = -0.20
VALENCE_SHIFT_SWING = 0.40
VALENCE_UP_THRESHOLD = 0.20

HIGH_PRIORITY_KINDS: frozenset[FeelingTransitionKind] = frozenset(
    {"onset", "escalation", "valence_shift", "valence_up"}
)


@dataclass(frozen=True)
class FeelingNewsConfig:
    """Configurable thresholds for ``feeling_news`` (defaults match module constants).

    When ``config`` is omitted, ``feeling_news`` reads the module-level constants so offline
    sensitivity sweeps remain compatible. Live shadow runtime passes a ``FeelingNewsConfig``
    populated from service settings (no global mutation).
    """

    min_gap: timedelta = MIN_GAP
    max_events_per_day: int = MAX_EVENTS_PER_DAY
    reserved_for_news: int = RESERVED_FOR_NEWS
    recovery_hold: timedelta = RECOVERY_HOLD
    stagnation_reminder_interval: timedelta = STAGNATION_REMINDER_INTERVAL
    salient_activation: float = SALIENT_ACTIVATION
    salient_valence: float = SALIENT_VALENCE
    calm_activation: float = CALM_ACTIVATION
    calm_valence: float = CALM_VALENCE
    escalation_activation_jump: float = ESCALATION_ACTIVATION_JUMP
    escalation_negative_jump: float = ESCALATION_NEGATIVE_JUMP
    negative_escalation_floor: float = NEGATIVE_ESCALATION_FLOOR
    valence_shift_swing: float = VALENCE_SHIFT_SWING
    valence_up_threshold: float = VALENCE_UP_THRESHOLD


def _default_news_config() -> FeelingNewsConfig:
    return FeelingNewsConfig(
        min_gap=MIN_GAP,
        max_events_per_day=MAX_EVENTS_PER_DAY,
        reserved_for_news=RESERVED_FOR_NEWS,
        recovery_hold=RECOVERY_HOLD,
        stagnation_reminder_interval=STAGNATION_REMINDER_INTERVAL,
        salient_activation=SALIENT_ACTIVATION,
        salient_valence=SALIENT_VALENCE,
        calm_activation=CALM_ACTIVATION,
        calm_valence=CALM_VALENCE,
        escalation_activation_jump=ESCALATION_ACTIVATION_JUMP,
        escalation_negative_jump=ESCALATION_NEGATIVE_JUMP,
        negative_escalation_floor=NEGATIVE_ESCALATION_FLOOR,
        valence_shift_swing=VALENCE_SHIFT_SWING,
        valence_up_threshold=VALENCE_UP_THRESHOLD,
    )


@dataclass(frozen=True)
class FeelingNewsState:
    """Minimal carry-over state across Feeling ticks."""

    day: Optional[date] = None
    events_today: int = 0
    last_event_at: Optional[datetime] = None
    in_episode: bool = False
    episode_since: Optional[datetime] = None
    # Announced peak/trough across emitted transitions in this episode (restart-faithful).
    episode_peak_activation: float = 0.0
    episode_min_valence: float = 0.0
    episode_mixed_announced: bool = False
    announced_valence: Optional[float] = None
    announced_activation: Optional[float] = None
    last_valence: Optional[float] = None
    last_activation: Optional[float] = None
    calm_since: Optional[datetime] = None
    negative_since: Optional[datetime] = None
    last_stagnation_at: Optional[datetime] = None
    # Diagnostic counters (not persisted; used by offline replay so caps never hide true rates).
    # Tick counters count every blocked tick; *_events count distinct contiguous blocked transitions;
    # suppressed_cap_onsets counts distinct episodes whose onset was dropped by the daily cap.
    suppressed_by_gap: int = 0
    suppressed_by_cap: int = 0
    suppressed_gap_events: int = 0
    suppressed_cap_events: int = 0
    suppressed_cap_onsets: int = 0
    suppressed_cap_stagnations: int = 0
    suppressed_gap_stagnations: int = 0
    # Distinct blocked changes, by kind. The tick counters above still count every blocked tick.
    suppressed_cap_by_kind: dict[str, int] = field(default_factory=dict)
    suppressed_gap_by_kind: dict[str, int] = field(default_factory=dict)
    last_blocked_key: Optional[str] = None


def _bump_kind(counts: Mapping[str, int], kind: str) -> dict[str, int]:
    out = {str(k): int(v or 0) for k, v in dict(counts).items()}
    out[kind] = out.get(kind, 0) + 1
    return out


def _kind_map(raw: object) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    return {str(k): int(v or 0) for k, v in raw.items()}


def local_day(now: datetime, tz: tzinfo) -> date:
    return utc(now).astimezone(tz).date()


def _is_salient(frame: FeelingFrameV1, cfg: FeelingNewsConfig) -> bool:
    r = frame.readout
    if r.status == "unknown" or r.valence is None or r.activation is None:
        return False
    return r.mixed or r.activation >= cfg.salient_activation or abs(r.valence) >= cfg.salient_valence


def _is_calm(frame: FeelingFrameV1, cfg: FeelingNewsConfig) -> bool:
    r = frame.readout
    if r.status == "unknown" or r.valence is None or r.activation is None:
        return False
    return (not r.mixed) and r.activation < cfg.calm_activation and abs(r.valence) < cfg.calm_valence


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
    cfg: FeelingNewsConfig,
) -> Optional[str]:
    """Returns None if allowed, or 'gap' / 'cap' naming why the transition was suppressed."""
    if state.last_event_at is not None and (now_utc - state.last_event_at) < cfg.min_gap:
        return "gap"
    low_cap = max(0, cfg.max_events_per_day - cfg.reserved_for_news)
    cap = cfg.max_events_per_day if kind in HIGH_PRIORITY_KINDS else low_cap
    if state.events_today >= cap:
        return "cap"
    return None


def feeling_news(
    prev: Optional[FeelingNewsState],
    frame: FeelingFrameV1,
    tz: tzinfo,
    *,
    config: Optional[FeelingNewsConfig] = None,
) -> Tuple[FeelingNewsState, Optional[FeelingTransitionV1]]:
    """Advance Feeling news state by one frame; returns ``(next_state, optional_transition)``."""
    cfg = config if config is not None else _default_news_config()
    now_utc = utc(frame.observed_at)
    today = local_day(now_utc, tz)
    state = prev or FeelingNewsState()

    if state.day is None or today > state.day:
        state = replace(state, day=today, events_today=0, last_blocked_key=None)

    r = frame.readout
    if r.status == "unknown" or r.valence is None or r.activation is None:
        return state, None

    salient = _is_salient(frame, cfg)
    calm = _is_calm(frame, cfg)
    # Track negative_since continuously across all known ticks while valence <= negative_escalation_floor so neither
    # gap-deferred nor cap-dropped onsets lose the start time of a chronic negative spell.
    neg_since = (state.negative_since or now_utc) if r.valence <= cfg.negative_escalation_floor else None
    chosen: Optional[FeelingTransitionKind] = None

    if not state.in_episode:
        if salient:
            chosen = "onset"
    else:
        if calm:
            calm_since = state.calm_since or now_utc
            state = replace(state, calm_since=calm_since)
            if (now_utc - calm_since) >= cfg.recovery_hold:
                chosen = "recovered"
        else:
            state = replace(state, calm_since=None)
            anchor_v = state.announced_valence if state.announced_valence is not None else 0.0
            delta_v = r.valence - anchor_v

            act_escalated = (r.activation - state.episode_peak_activation) >= cfg.escalation_activation_jump
            neg_ref = min(0.0, state.episode_min_valence)
            neg_escalated = (
                r.valence <= cfg.negative_escalation_floor
                and (neg_ref - r.valence) >= cfg.escalation_negative_jump
            )

            if anchor_v <= -0.15 and r.valence >= cfg.valence_up_threshold and delta_v >= cfg.valence_shift_swing:
                chosen = "valence_up"
            elif (
                (anchor_v >= 0.15 and r.valence <= cfg.negative_escalation_floor and abs(delta_v) >= cfg.valence_shift_swing)
                or (r.mixed and not state.episode_mixed_announced)
            ):
                chosen = "valence_shift"
            elif act_escalated or neg_escalated:
                chosen = "escalation"
            elif (
                neg_since is not None
                and (now_utc - neg_since) >= cfg.stagnation_reminder_interval
                and (
                    state.last_stagnation_at is None
                    or (now_utc - state.last_stagnation_at) >= cfg.stagnation_reminder_interval
                )
            ):
                chosen = "stagnation"

    if chosen is None:
        return (
            replace(
                state,
                last_valence=r.valence,
                last_activation=r.activation,
                negative_since=neg_since,
                last_blocked_key=None,
            ),
            None,
        )

    blocked = _budget_check(state, now_utc, chosen, cfg)
    if blocked is not None:
        block_key = f"{blocked}:{chosen}"
        is_new_blocked_event = state.last_blocked_key != block_key
        next_state = replace(
            state,
            suppressed_by_gap=state.suppressed_by_gap + (1 if blocked == "gap" else 0),
            suppressed_by_cap=state.suppressed_by_cap + (1 if blocked == "cap" else 0),
            suppressed_gap_events=state.suppressed_gap_events + (1 if (blocked == "gap" and is_new_blocked_event) else 0),
            suppressed_cap_events=state.suppressed_cap_events + (1 if (blocked == "cap" and is_new_blocked_event) else 0),
            suppressed_cap_stagnations=state.suppressed_cap_stagnations
            + (1 if (blocked == "cap" and chosen == "stagnation" and is_new_blocked_event) else 0),
            suppressed_gap_stagnations=state.suppressed_gap_stagnations
            + (1 if (blocked == "gap" and chosen == "stagnation" and is_new_blocked_event) else 0),
            suppressed_cap_by_kind=(
                _bump_kind(state.suppressed_cap_by_kind, chosen)
                if blocked == "cap" and is_new_blocked_event
                else dict(state.suppressed_cap_by_kind)
            ),
            suppressed_gap_by_kind=(
                _bump_kind(state.suppressed_gap_by_kind, chosen)
                if blocked == "gap" and is_new_blocked_event
                else dict(state.suppressed_gap_by_kind)
            ),
            last_blocked_key=block_key,
            last_valence=r.valence,
            last_activation=r.activation,
            negative_since=neg_since,
        )
        if chosen == "recovered":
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
                    negative_since=None,
                    last_stagnation_at=None,
                    last_blocked_key=None,
                ),
                None,
            )
        if chosen == "onset" and blocked == "cap":
            # Drop cap-blocked onset (matching strain_news.py: a day-old onset is not news) and
            # open the episode silently so it neither re-proposes every tick nor fires after midnight,
            # while still tracking negative_since for chronic stagnation.
            return (
                replace(
                    next_state,
                    in_episode=True,
                    episode_since=now_utc,
                    episode_peak_activation=r.activation,
                    episode_min_valence=r.valence,
                    episode_mixed_announced=r.mixed,
                    announced_valence=r.valence,
                    announced_activation=r.activation,
                    calm_since=None,
                    negative_since=neg_since,
                    last_stagnation_at=None,
                    suppressed_cap_onsets=state.suppressed_cap_onsets + 1,
                    last_blocked_key=None,
                ),
                None,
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
        events_today=new_count,
        causes=causes,
        evidence_refs=list(frame.evidence_refs[:10]),
        domain_statuses={fam: dom.status for fam, dom in frame.appraisal.by_family().items()},
        arousal_age_sec=frame.arousal_age_sec,
        arousal_read_failures_today=frame.arousal_read_failures_today,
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
            negative_since=None,
            last_stagnation_at=None,
            last_blocked_key=None,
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
            episode_mixed_announced=r.mixed,
            announced_valence=r.valence,
            announced_activation=r.activation,
            calm_since=None,
            negative_since=neg_since,
            last_stagnation_at=None,
            last_blocked_key=None,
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
            episode_mixed_announced=state.episode_mixed_announced or r.mixed,
            announced_valence=r.valence,
            announced_activation=r.activation,
            negative_since=neg_since,
            last_stagnation_at=now_utc if chosen == "stagnation" else state.last_stagnation_at,
            last_blocked_key=None,
            last_valence=r.valence,
            last_activation=r.activation,
        )

    return next_state, transition


def seed_feeling_news_state(
    transitions: Iterable[FeelingTransitionV1],
    tz: tzinfo,
    *,
    config: Optional[FeelingNewsConfig] = None,
) -> FeelingNewsState:
    """Rebuild ``FeelingNewsState`` from persisted ``FeelingTransitionV1`` rows after a restart."""
    cfg = config if config is not None else _default_news_config()
    ordered = sorted(transitions, key=lambda tx: utc(tx.at))
    state = FeelingNewsState()
    for tx in ordered:
        at_utc = utc(tx.at)
        tx_day = local_day(at_utc, tz)
        events_today = (state.events_today + 1) if state.day == tx_day else 1
        val = tx.valence if tx.valence is not None else 0.0
        act = tx.activation if tx.activation is not None else 0.0
        is_neg = tx.valence is not None and tx.valence <= cfg.negative_escalation_floor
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
                negative_since=None,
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
                negative_since=at_utc if is_neg else None,
            )
        else:
            was_in_ep = state.in_episode
            state = FeelingNewsState(
                day=tx_day,
                events_today=events_today,
                last_event_at=at_utc,
                in_episode=True,
                episode_since=state.episode_since or at_utc,
                episode_peak_activation=max(state.episode_peak_activation, act) if was_in_ep else act,
                episode_min_valence=min(state.episode_min_valence, val) if was_in_ep else val,
                episode_mixed_announced=state.episode_mixed_announced or tx.mixed,
                announced_valence=tx.valence,
                announced_activation=tx.activation,
                last_valence=tx.valence,
                last_activation=tx.activation,
                negative_since=(state.negative_since or at_utc) if is_neg else None,
                last_stagnation_at=at_utc if tx.kind == "stagnation" else state.last_stagnation_at,
            )
    return state


def serialize_news_state(state: FeelingNewsState) -> dict:
    """Compact JSON-safe dict for LangGraph checkpoint persistence across steps and midnight."""
    def _iso(dt: Optional[datetime]) -> Optional[str]:
        return None if dt is None else utc(dt).isoformat()

    return {
        "day": None if state.day is None else state.day.isoformat(),
        "events_today": int(state.events_today),
        "last_event_at": _iso(state.last_event_at),
        "in_episode": bool(state.in_episode),
        "episode_since": _iso(state.episode_since),
        "episode_peak_activation": float(state.episode_peak_activation),
        "episode_min_valence": float(state.episode_min_valence),
        "episode_mixed_announced": bool(state.episode_mixed_announced),
        "announced_valence": state.announced_valence,
        "announced_activation": state.announced_activation,
        "last_valence": state.last_valence,
        "last_activation": state.last_activation,
        "calm_since": _iso(state.calm_since),
        "negative_since": _iso(state.negative_since),
        "last_stagnation_at": _iso(state.last_stagnation_at),
        "suppressed_by_gap": int(state.suppressed_by_gap),
        "suppressed_by_cap": int(state.suppressed_by_cap),
        "suppressed_gap_events": int(state.suppressed_gap_events),
        "suppressed_cap_events": int(state.suppressed_cap_events),
        "suppressed_cap_onsets": int(state.suppressed_cap_onsets),
        "suppressed_cap_stagnations": int(state.suppressed_cap_stagnations),
        "suppressed_gap_stagnations": int(state.suppressed_gap_stagnations),
        "last_blocked_key": state.last_blocked_key,
    }


def deserialize_news_state(raw: Optional[dict]) -> Optional[FeelingNewsState]:
    """Rebuild ``FeelingNewsState`` from a checkpoint dict; returns None if absent or malformed."""
    if not isinstance(raw, dict):
        return None

    def _parse_dt(val: object) -> Optional[datetime]:
        if val is None:
            return None
        if isinstance(val, datetime):
            return utc(val)
        return utc(datetime.fromisoformat(str(val).replace("Z", "+00:00")))

    def _parse_opt_float(val: object) -> Optional[float]:
        return None if val is None else float(val)

    try:
        raw_day = raw.get("day")
        parsed_day = date.fromisoformat(str(raw_day)) if raw_day else None
        return FeelingNewsState(
            day=parsed_day,
            events_today=int(raw.get("events_today") or 0),
            last_event_at=_parse_dt(raw.get("last_event_at")),
            in_episode=bool(raw.get("in_episode", False)),
            episode_since=_parse_dt(raw.get("episode_since")),
            episode_peak_activation=float(raw.get("episode_peak_activation") or 0.0),
            episode_min_valence=float(raw.get("episode_min_valence") or 0.0),
            episode_mixed_announced=bool(raw.get("episode_mixed_announced", False)),
            announced_valence=_parse_opt_float(raw.get("announced_valence")),
            announced_activation=_parse_opt_float(raw.get("announced_activation")),
            last_valence=_parse_opt_float(raw.get("last_valence")),
            last_activation=_parse_opt_float(raw.get("last_activation")),
            calm_since=_parse_dt(raw.get("calm_since")),
            negative_since=_parse_dt(raw.get("negative_since")),
            last_stagnation_at=_parse_dt(raw.get("last_stagnation_at")),
            suppressed_by_gap=int(raw.get("suppressed_by_gap") or 0),
            suppressed_by_cap=int(raw.get("suppressed_by_cap") or 0),
            suppressed_gap_events=int(raw.get("suppressed_gap_events") or 0),
            suppressed_cap_events=int(raw.get("suppressed_cap_events") or 0),
            suppressed_cap_onsets=int(raw.get("suppressed_cap_onsets") or 0),
            suppressed_cap_stagnations=int(raw.get("suppressed_cap_stagnations") or 0),
            suppressed_gap_stagnations=int(raw.get("suppressed_gap_stagnations") or 0),
            last_blocked_key=None if raw.get("last_blocked_key") is None else str(raw["last_blocked_key"]),
        )
    except Exception:  # noqa: BLE001 -- corrupted checkpoint falls back to Postgres seed
        return None


__all__ = [
    "CALM_ACTIVATION",
    "CALM_VALENCE",
    "ESCALATION_ACTIVATION_JUMP",
    "ESCALATION_NEGATIVE_JUMP",
    "FeelingNewsConfig",
    "FeelingNewsState",
    "HIGH_PRIORITY_KINDS",
    "MAX_EVENTS_PER_DAY",
    "MIN_GAP",
    "NEGATIVE_ESCALATION_FLOOR",
    "RECOVERY_HOLD",
    "VALENCE_UP_THRESHOLD",
    "RESERVED_FOR_NEWS",
    "SALIENT_ACTIVATION",
    "SALIENT_VALENCE",
    "STAGNATION_REMINDER_INTERVAL",
    "VALENCE_SHIFT_SWING",
    "deserialize_news_state",
    "feeling_news",
    "local_day",
    "seed_feeling_news_state",
    "serialize_news_state",
]
