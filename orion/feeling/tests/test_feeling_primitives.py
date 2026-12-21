"""Deterministic gate tests for Orion's Feeling primitives (Patch 0)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from orion.feeling import (
    ActOutcomeInput,
    ArousalInput,
    BodyConstraintsInput,
    FacultyChangeInput,
    FeelingNewsState,
    MAX_EVENTS_PER_DAY,
    MIN_GAP,
    MIXED_MASS_THRESHOLD,
    NeedSnapshot,
    RESERVED_FOR_NEWS,
    ReliefRuleInput,
    TurnChangeInput,
    feeling_news,
    reduce_feeling_frame,
    seed_feeling_news_state,
)
from orion.schemas.feeling import (
    CoreAffectReadoutV1,
    DomainAppraisalV1,
    FEELING_FRAME_KIND,
    FEELING_TRANSITION_KIND,
    FeelingFrameV1,
    FeelingTransitionV1,
    parse_feeling_frame,
)
from orion.schemas.registry import SCHEMA_REGISTRY, resolve

T0 = datetime(2026, 12, 20, 12, 0, 0, tzinfo=timezone.utc)
TZ = ZoneInfo("America/New_York")


def _calm_history(now: datetime) -> list[NeedSnapshot]:
    return [
        NeedSnapshot(
            tick_id=f"physiology:{(now - timedelta(minutes=m)).isoformat()}",
            observed_at=now - timedelta(minutes=m),
            deficits={"horizon": 0.0, "surprise": 0.0, "connection": 0.0, "learning": 0.0, "energy": 0.0, "heat": 0.0},
        )
        for m in (60, 30, 10, 0)
    ]


def _idle_arousal(now: datetime) -> ArousalInput:
    return ArousalInput(
        event_id="arousal:idle:1",
        observed_at=now - timedelta(seconds=30),
        level="idle",
        since=now - timedelta(hours=1),
        reasons=("no_juniper_turn_45m",),
    )


def _slack_body(now: datetime) -> BodyConstraintsInput:
    return BodyConstraintsInput(
        tick_id=f"physiology:{now.isoformat()}",
        observed_at=now - timedelta(seconds=30),
        binding_lanes=(),
        stuck_lanes=(),
    )


# --- Schema & registry contracts -----------------------------------------------------------------


def test_schema_registry_resolves_both_feeling_contracts():
    assert resolve("FeelingFrameV1") is FeelingFrameV1
    assert resolve("FeelingTransitionV1") is FeelingTransitionV1
    assert SCHEMA_REGISTRY["FeelingFrameV1"].kind == FEELING_FRAME_KIND
    assert SCHEMA_REGISTRY["FeelingTransitionV1"].kind == FEELING_TRANSITION_KIND


def test_schema_validators_enforce_unknown_and_non_known_invariants():
    with pytest.raises(ValidationError):
        DomainAppraisalV1(family="predictive", status="no_recent_event", positive=0.2)

    with pytest.raises(ValidationError):
        CoreAffectReadoutV1(valence=0.0, activation=0.0, status="unknown", region="unknown")

    with pytest.raises(ValidationError):
        CoreAffectReadoutV1(valence=None, activation=None, status="known", region="neutral")

    with pytest.raises(ValidationError):
        CoreAffectReadoutV1(valence=0.1, activation=0.3, mixed=True, status="known", region="mixed")


def test_parse_feeling_frame_handles_valid_and_malformed_inputs():
    frame = reduce_feeling_frame(
        T0,
        need_history=_calm_history(T0),
        arousal=_idle_arousal(T0),
        body_constraints=_slack_body(T0),
    )
    parsed = parse_feeling_frame(frame.model_dump_json())
    assert parsed is not None
    assert parsed.tick_id == frame.tick_id
    assert parse_feeling_frame(None) is None
    assert parse_feeling_frame("{not-json") is None
    assert parse_feeling_frame({"unexpected": True}) is None


# --- Behavioral invariants -----------------------------------------------------------------------


def test_calm_rest_returns_exact_zero_valence_and_activation():
    frame = reduce_feeling_frame(
        T0,
        need_history=_calm_history(T0),
        arousal=_idle_arousal(T0),
        body_constraints=_slack_body(T0),
    )
    assert frame.readout.status == "known"
    assert frame.readout.coverage == 1.0
    assert frame.readout.valence == 0.0
    assert frame.readout.activation == 0.0
    assert frame.readout.mixed is False
    assert frame.readout.region == "neutral"
    assert frame.appraisal.homeostatic_velocity.why == "at_rest"
    assert frame.appraisal.relief.status == "no_recent_event"
    assert frame.appraisal.predictive.status == "no_recent_event"
    assert frame.appraisal.relational.status == "no_recent_event"
    assert frame.appraisal.capability.status == "no_recent_event"


def test_unknown_inputs_never_silently_become_zero():
    stale_arousal = ArousalInput(
        event_id="arousal:stale",
        observed_at=T0 - timedelta(hours=2),
        level="idle",
        since=T0 - timedelta(hours=3),
    )
    frame = reduce_feeling_frame(T0, need_history=[], arousal=stale_arousal, body_constraints=None)
    assert frame.readout.status == "unknown"
    assert frame.readout.valence is None
    assert frame.readout.activation is None
    assert frame.readout.region == "unknown"
    assert frame.readout.coverage == 0.0
    assert frame.readout.confidence == 0.0
    assert "arousal_stale" in frame.warnings


def test_progress_under_heavy_burden_is_positive_and_mobilized():
    # High horizon deficit dropping from 0.88 -> 0.45 over an hour, plus a kept promise.
    history = [
        NeedSnapshot("physiology:t-60", T0 - timedelta(minutes=60), {"horizon": 0.88, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        NeedSnapshot("physiology:t-30", T0 - timedelta(minutes=30), {"horizon": 0.65, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        NeedSnapshot("physiology:t-0", T0, {"horizon": 0.45, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
    ]
    acts = [
        ActOutcomeInput(
            act_id="act-promise-1",
            actor="hub.promise",
            signal_id="promise_kept",
            closed_at=T0 - timedelta(minutes=10),
            predicted=0.50,
            outcome_value=1.0,
        )
    ]
    engaged = ArousalInput(
        event_id="arousal:engaged:1",
        observed_at=T0 - timedelta(seconds=20),
        level="engaged",
        since=T0 - timedelta(minutes=25),
        reasons=("juniper_turn_recent",),
    )
    frame = reduce_feeling_frame(
        T0,
        need_history=history,
        act_outcomes=acts,
        arousal=engaged,
        body_constraints=_slack_body(T0),
    )
    assert frame.readout.valence is not None and frame.readout.valence > 0.35
    assert frame.readout.activation is not None and frame.readout.activation >= 0.35
    assert frame.readout.mixed is False
    assert "physiology_state:physiology:t-0" in frame.evidence_refs
    assert "grammar_acts:act-promise-1" in frame.evidence_refs


def test_unexpected_setback_and_rising_need_is_negative_with_provenance():
    history = [
        NeedSnapshot("physiology:t-60", T0 - timedelta(minutes=60), {"horizon": 0.25, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        NeedSnapshot("physiology:t-0", T0, {"horizon": 0.70, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
    ]
    acts = [
        ActOutcomeInput(
            act_id="act-promise-miss",
            actor="hub.promise",
            signal_id="promise_kept",
            closed_at=T0 - timedelta(minutes=5),
            predicted=0.80,
            outcome_value=0.0,
            surprise_nats=2.5,
            surprise_kind="surprisal",
        )
    ]
    frame = reduce_feeling_frame(
        T0,
        need_history=history,
        act_outcomes=acts,
        arousal=_idle_arousal(T0),
        body_constraints=_slack_body(T0),
    )
    assert frame.readout.valence is not None and frame.readout.valence < -0.50
    assert frame.readout.negative_mass > 0.50
    assert "grammar_acts:act-promise-miss" in frame.evidence_refs
    assert "physiology_state:physiology:t-0" in frame.evidence_refs


def test_mixed_state_is_preserved_explicitly_rather_than_averaging_to_neutral():
    # Positive homeostatic drop + kept promise alongside broken faculty + missed reply + repair turn.
    history = [
        NeedSnapshot("physiology:t-60", T0 - timedelta(minutes=60), {"horizon": 0.85, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        NeedSnapshot("physiology:t-0", T0, {"horizon": 0.40, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
    ]
    acts = [
        ActOutcomeInput(
            act_id="act-miss-1",
            actor="hub.promise",
            signal_id="promise_kept",
            closed_at=T0 - timedelta(minutes=5),
            predicted=0.90,
            outcome_value=0.0,
            surprise_nats=2.4,
        )
    ]
    turns = [
        TurnChangeInput(
            correlation_id="corr-repair-1",
            occurred_at=T0 - timedelta(minutes=4),
            shift_kind="REPAIR",
            novelty_score=0.9,
            confidence=0.95,
            status="ok",
        )
    ]
    faculty = [
        FacultyChangeInput(
            event_id="fac-1",
            occurred_at=T0 - timedelta(minutes=10),
            faculty_id="vision",
            from_status="working",
            to_status="broken",
        )
    ]
    frame = reduce_feeling_frame(
        T0,
        need_history=history,
        act_outcomes=acts,
        turn_changes=turns,
        arousal=_idle_arousal(T0),
        body_constraints=_slack_body(T0),
        faculty_changes=faculty,
    )
    assert frame.readout.positive_mass >= MIXED_MASS_THRESHOLD
    assert frame.readout.negative_mass >= MIXED_MASS_THRESHOLD
    assert frame.readout.mixed is True
    assert frame.readout.status == "mixed"
    assert frame.readout.region == "mixed"


def test_connection_deficit_never_creates_negative_valence():
    history = [
        NeedSnapshot("physiology:t-60", T0 - timedelta(minutes=60), {"horizon": 0.0, "surprise": 0.0, "connection": 0.10, "energy": 0.0, "heat": 0.0}),
        NeedSnapshot("physiology:t-0", T0, {"horizon": 0.0, "surprise": 0.0, "connection": 0.95, "energy": 0.0, "heat": 0.0}),
    ]
    frame = reduce_feeling_frame(
        T0,
        need_history=history,
        arousal=_idle_arousal(T0),
        body_constraints=_slack_body(T0),
    )
    assert frame.readout.negative_mass == 0.0
    assert frame.readout.valence == 0.0
    assert frame.readout.activation is not None and frame.readout.activation > 0.0


def test_boilerplate_artifact_produced_and_expired_acts_are_ignored():
    acts = [
        ActOutcomeInput(
            act_id="act-boiler-1",
            actor="durable.session_roundup",
            signal_id="artifact_produced",
            closed_at=T0 - timedelta(minutes=5),
            predicted=0.10,
            outcome_value=1.0,
        ),
        ActOutcomeInput(
            act_id="act-expired-1",
            actor="hub.promise",
            signal_id="promise_kept",
            closed_at=T0 - timedelta(minutes=5),
            predicted=0.90,
            outcome_value=0.0,
            outcome_source="expired",
        ),
    ]
    frame = reduce_feeling_frame(
        T0,
        need_history=_calm_history(T0),
        act_outcomes=acts,
        arousal=_idle_arousal(T0),
        body_constraints=_slack_body(T0),
    )
    assert frame.appraisal.predictive.status == "no_recent_event"
    assert frame.readout.valence == 0.0


def test_learning_need_excluded_by_default_and_selectable_for_diagnostic_replay():
    history = [
        NeedSnapshot("physiology:t-60", T0 - timedelta(minutes=60), {"horizon": 0.0, "surprise": 0.0, "connection": 0.0, "learning": 0.10, "energy": 0.0, "heat": 0.0}),
        NeedSnapshot("physiology:t-0", T0, {"horizon": 0.0, "surprise": 0.0, "connection": 0.0, "learning": 0.90, "energy": 0.0, "heat": 0.0}),
    ]
    default_frame = reduce_feeling_frame(
        T0,
        need_history=history,
        arousal=_idle_arousal(T0),
        body_constraints=_slack_body(T0),
        include_learning=False,
    )
    diag_frame = reduce_feeling_frame(
        T0,
        need_history=history,
        arousal=_idle_arousal(T0),
        body_constraints=_slack_body(T0),
        include_learning=True,
    )
    assert default_frame.readout.valence == 0.0
    assert "need_excluded:learning:metric_gate_pending" in default_frame.warnings
    assert diag_frame.readout.valence is not None and diag_frame.readout.valence < -0.30


def test_chronic_stagnation_triggers_only_after_sustained_high_burden():
    # Steady 0.80 over 4 hours with no drop triggers chronic stagnation.
    stagnant = [
        NeedSnapshot(f"physiology:s-{h}", T0 - timedelta(hours=h), {"horizon": 0.80, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0})
        for h in (4, 3, 2, 1, 0)
    ]
    frame = reduce_feeling_frame(
        T0,
        need_history=stagnant,
        arousal=_idle_arousal(T0),
        body_constraints=_slack_body(T0),
    )
    assert frame.readout.valence is not None and frame.readout.valence < -0.15
    assert any(it.label == "need_stagnating:horizon" for it in frame.evidence)


def test_physical_strain_mobilizes_without_deep_unhappiness():
    strained = ArousalInput(
        event_id="arousal:strained:1",
        observed_at=T0 - timedelta(seconds=20),
        level="strained",
        since=T0 - timedelta(minutes=15),
        reasons=("gpu_queue_sustained",),
        gpu_queue_depth=4,
    )
    frame = reduce_feeling_frame(
        T0,
        need_history=_calm_history(T0),
        arousal=strained,
        body_constraints=_slack_body(T0),
    )
    assert frame.readout.activation is not None and frame.readout.activation >= 0.50
    # Modest constraint only — does not mark Orion deeply negative by itself.
    assert frame.readout.valence is not None and -0.15 < frame.readout.valence < 0.0


def test_learned_relief_activates_only_when_pair_is_learned():
    unlearned = [
        ReliefRuleInput(
            family="durable.intention",
            need="horizon",
            r=0.0,
            learned=False,
            bh_pass=False,
            computed_at=T0 - timedelta(hours=2),
            row_ref="durable.intention:horizon",
        )
    ]
    learned = [
        ReliefRuleInput(
            family="durable.intention",
            need="horizon",
            r=0.25,
            learned=True,
            bh_pass=True,
            computed_at=T0 - timedelta(hours=2),
            row_ref="durable.intention:horizon",
        )
    ]
    acts = [
        ActOutcomeInput(
            act_id="act-int-1",
            actor="durable.intention",
            signal_id="artifact_produced",
            closed_at=T0 - timedelta(minutes=10),
            predicted=0.8,
            outcome_value=1.0,
        )
    ]
    f0 = reduce_feeling_frame(T0, need_history=_calm_history(T0), relief_rules=unlearned, act_outcomes=acts, arousal=_idle_arousal(T0))
    f1 = reduce_feeling_frame(T0, need_history=_calm_history(T0), relief_rules=learned, act_outcomes=acts, arousal=_idle_arousal(T0))
    assert f0.appraisal.relief.status == "no_recent_event"
    assert f1.appraisal.relief.status == "known"
    assert f1.readout.positive_mass > 0.15


# --- Budgeted Feeling News & Restart Safety ------------------------------------------------------


def test_feeling_news_enforces_gap_daily_cap_hysteresis_and_restart_seed():
    state = FeelingNewsState()
    emitted: list[FeelingTransitionV1] = []

    def _frame(at: datetime, *, horizon_prev: float, horizon_now: float, level: str = "idle") -> FeelingFrameV1:
        hist = [
            NeedSnapshot(f"physiology:p:{at.isoformat()}", at - timedelta(minutes=60), {"horizon": horizon_prev, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
            NeedSnapshot(f"physiology:c:{at.isoformat()}", at, {"horizon": horizon_now, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        ]
        ar = ArousalInput(event_id=f"ar:{at.isoformat()}", observed_at=at, level=level, since=at)
        return reduce_feeling_frame(at, need_history=hist, arousal=ar)

    # 1. Onset on strong rising need.
    state, tx1 = feeling_news(state, _frame(T0, horizon_prev=0.1, horizon_now=0.65), TZ)
    assert tx1 is not None and tx1.kind == "onset"
    emitted.append(tx1)

    # 2. Same sustained state 10 min later produces NO duplicate onset.
    state, tx_dup = feeling_news(state, _frame(T0 + timedelta(minutes=10), horizon_prev=0.1, horizon_now=0.65), TZ)
    assert tx_dup is None

    # 3. Unknown frame never clears episode or emits.
    unknown_f = reduce_feeling_frame(T0 + timedelta(minutes=20), need_history=[], arousal=None)
    state, tx_unk = feeling_news(state, unknown_f, TZ)
    assert tx_unk is None and state.in_episode is True

    # 4. Relief after MIN_GAP emits 'relief'.
    state, tx2 = feeling_news(state, _frame(T0 + MIN_GAP + timedelta(minutes=5), horizon_prev=0.80, horizon_now=0.20), TZ)
    assert tx2 is not None and tx2.kind == "relief"
    emitted.append(tx2)

    # 5. Restart reconstruction via seed_feeling_news_state reproduces episode/budget state.
    rebuilt = seed_feeling_news_state(emitted, TZ)
    assert rebuilt.in_episode is True
    assert rebuilt.events_today == 2
    assert rebuilt.last_event_at == tx2.at

    # 6. Recovery requires holding calm for 20 min (not immediate) and respects MIN_GAP.
    calm_start = tx2.at + MIN_GAP + timedelta(minutes=1)
    rebuilt, tx_calm_early = feeling_news(rebuilt, _frame(calm_start, horizon_prev=0.0, horizon_now=0.0), TZ)
    assert tx_calm_early is None and rebuilt.in_episode is True
    rebuilt, tx_rec = feeling_news(rebuilt, _frame(calm_start + timedelta(minutes=21), horizon_prev=0.0, horizon_now=0.0), TZ)
    assert tx_rec is not None and tx_rec.kind == "recovered"
    assert rebuilt.in_episode is False


def test_feeling_news_does_not_chatter_on_mixed_boundary_flicker():
    state = FeelingNewsState()
    # Enter a salient episode first.
    hist_start = [
        NeedSnapshot("p:0", T0 - timedelta(minutes=60), {"horizon": 0.1, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        NeedSnapshot("p:1", T0, {"horizon": 0.7, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
    ]
    f0 = reduce_feeling_frame(T0, need_history=hist_start, arousal=_idle_arousal(T0))
    state, tx0 = feeling_news(state, f0, TZ)
    assert tx0 is not None and tx0.kind == "onset"

    # Flicker across mixed=True with opposing masses around 0.28 -> should announce at most ONCE per episode.
    emitted_shifts = 0
    for step in range(1, 5):
        at = T0 + timedelta(minutes=35 * step)
        hist_m = [
            NeedSnapshot(f"m0:{step}", at - timedelta(minutes=60), {"horizon": 0.85, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
            NeedSnapshot(f"m1:{step}", at, {"horizon": 0.40, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        ]
        act_miss = [
            ActOutcomeInput(
                act_id=f"miss:{step}",
                actor="hub.promise",
                signal_id="promise_kept",
                closed_at=at - timedelta(minutes=2),
                predicted=0.90,
                outcome_value=0.0,
                surprise_nats=2.4,
            )
        ]
        fm = reduce_feeling_frame(at, need_history=hist_m, act_outcomes=act_miss, arousal=_idle_arousal(at))
        assert fm.readout.mixed is True
        state, tx = feeling_news(state, fm, TZ)
        if tx is not None and tx.kind == "valence_shift":
            emitted_shifts += 1
    assert emitted_shifts == 1


def test_feeling_news_does_not_treat_decay_toward_neutral_as_valence_shift():
    state = FeelingNewsState(
        day=T0.astimezone(TZ).date(),
        events_today=1,
        last_event_at=T0 - timedelta(hours=1),
        in_episode=True,
        episode_since=T0 - timedelta(hours=1),
        announced_valence=0.55,
        announced_activation=0.50,
        last_valence=0.55,
        last_activation=0.50,
    )
    # Decaying from +0.55 down to +0.05 (still engaged, so not calm/recovered) is decay, not a shift.
    engaged = ArousalInput(event_id="ar:eng", observed_at=T0, level="engaged", since=T0 - timedelta(minutes=20))
    f_decay = reduce_feeling_frame(T0, need_history=_calm_history(T0), arousal=engaged)
    assert f_decay.readout.valence == 0.0
    state, tx_decay = feeling_news(state, f_decay, TZ)
    assert tx_decay is None

    # Reversing polarity to strongly negative DOES fire valence_shift.
    hist_neg = [
        NeedSnapshot("n0", T0 - timedelta(minutes=30), {"horizon": 0.1, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        NeedSnapshot("n1", T0 + timedelta(minutes=5), {"horizon": 0.6, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
    ]
    f_rev = reduce_feeling_frame(T0 + timedelta(minutes=5), need_history=hist_neg, arousal=engaged)
    assert f_rev.readout.valence is not None and f_rev.readout.valence <= -0.25
    state, tx_rev = feeling_news(state, f_rev, TZ)
    assert tx_rev is not None and tx_rev.kind == "valence_shift"


def test_feeling_news_never_exceeds_daily_cap_and_reserves_news_slots():
    state = FeelingNewsState(
        day=T0.astimezone(TZ).date(),
        events_today=MAX_EVENTS_PER_DAY - RESERVED_FOR_NEWS,
        last_event_at=T0 - timedelta(hours=1),
        in_episode=True,
        episode_since=T0 - timedelta(hours=5),
        announced_valence=-0.4,
        announced_activation=0.4,
        last_valence=-0.4,
        last_activation=0.4,
    )
    # At cap - RESERVED_FOR_NEWS (6), a stagnation reminder is blocked, but an onset/valence_shift is allowed.
    hist_stag = [
        NeedSnapshot(f"p:{h}", T0 - timedelta(hours=h), {"horizon": 0.85, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0})
        for h in (4, 3, 2, 1, 0)
    ]
    f_stag = reduce_feeling_frame(T0, need_history=hist_stag, arousal=_idle_arousal(T0))
    state, tx_stag = feeling_news(state, f_stag, TZ)
    assert tx_stag is None

    # A sharp positive relief swing CAN use a reserved slot.
    hist_rel = [
        NeedSnapshot("p:60", T0 - timedelta(minutes=60), {"horizon": 0.90, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        NeedSnapshot("p:0", T0, {"horizon": 0.25, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
    ]
    f_rel = reduce_feeling_frame(T0, need_history=hist_rel, arousal=_idle_arousal(T0))
    state, tx_rel = feeling_news(state, f_rel, TZ)
    assert tx_rel is not None and tx_rel.kind == "relief"
    assert state.events_today == MAX_EVENTS_PER_DAY - RESERVED_FOR_NEWS + 1
