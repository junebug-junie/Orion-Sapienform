"""Deterministic gate tests for Orion's Feeling primitives (Patch 0)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import get_args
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
    need_trajectory,
    reduce_feeling_frame,
    seed_feeling_news_state,
)
from orion.feeling import appraisal as feeling_appraisal_mod
from orion.schemas.feeling import (
    CoreAffectReadoutV1,
    DomainAppraisalV1,
    FEELING_FRAME_KIND,
    FEELING_TRANSITION_KIND,
    FeelingAppraisalV1,
    FeelingEvidenceItemV1,
    FeelingFrameV1,
    FeelingTransitionKind,
    FeelingTransitionV1,
    QuadrantRegion,
    parse_feeling_frame,
)
from orion.schemas.registry import SCHEMA_REGISTRY, resolve
from scripts.analysis import audit_arousal_readers, replay_feeling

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


def _slack_body(now: datetime, *, readable_lane_count: int = 8) -> BodyConstraintsInput:
    return BodyConstraintsInput(
        tick_id=f"physiology:{now.isoformat()}",
        observed_at=now - timedelta(seconds=30),
        binding_lanes=(),
        stuck_lanes=(),
        readable_lane_count=readable_lane_count,
    )


# --- Schema & registry contracts -----------------------------------------------------------------


def test_schema_registry_resolves_both_feeling_contracts():
    assert resolve("FeelingFrameV1") is FeelingFrameV1
    assert resolve("FeelingTransitionV1") is FeelingTransitionV1
    assert SCHEMA_REGISTRY["FeelingFrameV1"].kind == FEELING_FRAME_KIND
    assert SCHEMA_REGISTRY["FeelingTransitionV1"].kind == FEELING_TRANSITION_KIND


def test_schema_validators_enforce_unknown_mixed_family_and_finite_invariants():
    with pytest.raises(ValidationError):
        DomainAppraisalV1(family="predictive", status="no_recent_event", positive=0.2)

    with pytest.raises(ValidationError):
        DomainAppraisalV1(family="predictive", status="no_recent_event", item_count=1)

    with pytest.raises(ValidationError):
        CoreAffectReadoutV1(valence=0.0, activation=0.0, status="unknown")

    with pytest.raises(ValidationError):
        CoreAffectReadoutV1(valence=None, activation=None, positive_mass=0.2, status="unknown")

    with pytest.raises(ValidationError):
        CoreAffectReadoutV1(valence=None, activation=None, status="known")

    # No quadrant word can be put on the stored/cached/served contract at all.
    with pytest.raises(ValidationError):
        CoreAffectReadoutV1(valence=0.1, activation=0.3, status="known", region="neutral")

    with pytest.raises(ValidationError):
        CoreAffectReadoutV1(valence=0.1, activation=0.3, mixed=True, status="known")

    with pytest.raises(ValidationError):
        CoreAffectReadoutV1(valence=0.1, activation=0.3, mixed=False, status="mixed")

    with pytest.raises(ValidationError):
        FeelingEvidenceItemV1(
            evidence_id="bad:nan",
            family="predictive",
            source_table="grammar_acts",
            source_ref="act-1",
            occurred_at=T0,
            direction="positive",
            magnitude=0.5,
            confidence=0.8,
            label="test",
            detail={"bad": float("nan")},
        )

    # Slot/family mismatch in FeelingAppraisalV1 must fail validation.
    wrong = DomainAppraisalV1(family="capability", status="no_recent_event")
    with pytest.raises(ValidationError):
        FeelingAppraisalV1(
            homeostatic_velocity=wrong,
            relief=DomainAppraisalV1(family="relief", status="no_recent_event"),
            predictive=DomainAppraisalV1(family="predictive", status="no_recent_event"),
            relational=DomainAppraisalV1(family="relational", status="no_recent_event"),
            embodied=DomainAppraisalV1(family="embodied", status="unread"),
            capability=DomainAppraisalV1(family="capability", status="no_recent_event"),
        )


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


def test_calm_rest_returns_exact_zero_with_grounded_evidence_and_no_empty_shell():
    frame = reduce_feeling_frame(
        T0,
        need_history=_calm_history(T0),
        arousal=_idle_arousal(T0),
        body_constraints=_slack_body(T0),
        relief_rules=[],
        act_outcomes=[],
        turn_changes=[],
        faculty_changes=[],
    )
    assert frame.readout.status == "known"
    # Five of six families reported. Relief could not have: it has no rule rows.
    assert frame.readout.coverage == pytest.approx(5 / 6, abs=1e-4)
    assert frame.readout.valence == 0.0
    assert frame.readout.activation == 0.0
    assert frame.readout.mixed is False
    # Genuine calm carries openable grounded rest items (never an empty shell).
    assert frame.appraisal.homeostatic_velocity.item_count == 1
    assert any(it.label == "homeostatic_at_rest" for it in frame.evidence)
    assert any(ref.startswith("physiology_state:") for ref in frame.evidence_refs)
    assert any(ref.startswith("temporal_self_event:") for ref in frame.evidence_refs)
    assert (frame.appraisal.relief.status, frame.appraisal.relief.why) == ("unread", "no_rows")
    assert frame.appraisal.predictive.status == "no_recent_event"
    assert frame.appraisal.relational.status == "no_recent_event"
    assert frame.appraisal.capability.status == "no_recent_event"

    # Empty items on an always-on domain must read unread, never known/at_rest (Orion Q4).
    from orion.feeling.appraisal import appraise_domain

    blind = appraise_domain("embodied", [], is_always_on=True, source_known=True)
    assert blind.status == "unread"
    assert blind.why == "no_grounded_items"
    assert blind.confidence == 0.0


def test_unknown_inputs_and_unreadable_lanes_never_silently_become_zero():
    stale_arousal = ArousalInput(
        event_id="arousal:stale",
        observed_at=T0 - timedelta(hours=2),
        level="idle",
        since=T0 - timedelta(hours=3),
    )
    unreadable_body = BodyConstraintsInput(
        tick_id="phys:unreadable",
        observed_at=T0 - timedelta(seconds=10),
        binding_lanes=(),
        stuck_lanes=(),
        readable_lane_count=0,
    )
    frame = reduce_feeling_frame(T0, need_history=[], arousal=stale_arousal, body_constraints=unreadable_body)
    assert frame.readout.status == "unknown"
    assert frame.readout.valence is None
    assert frame.readout.activation is None
    assert frame.readout.coverage == 0.0
    assert frame.readout.confidence == 0.0
    assert "arousal_stale" in frame.warnings
    assert "body_constraints_unreadable" in frame.warnings

    # Unrecognized arousal level must also read unknown, never at_rest.
    bad_arousal = ArousalInput(event_id="ar:bad", observed_at=T0, level="bogus", since=T0)
    f_bad = reduce_feeling_frame(T0, need_history=[], arousal=bad_arousal, body_constraints=None)
    assert f_bad.readout.status == "unknown"
    assert "arousal_invalid:bogus" in f_bad.warnings

    # Future-stamped arousal / body emit explicit *_future warnings.
    fut_arousal = ArousalInput(event_id="ar:fut", observed_at=T0 + timedelta(minutes=5), level="idle", since=T0)
    fut_body = BodyConstraintsInput(tick_id="phys:fut", observed_at=T0 + timedelta(minutes=5), readable_lane_count=4)
    f_fut = reduce_feeling_frame(T0, need_history=[], arousal=fut_arousal, body_constraints=fut_body)
    assert f_fut.readout.status == "unknown"
    assert "arousal_future" in f_fut.warnings
    assert "body_constraints_future" in f_fut.warnings


def test_slack_lanes_without_arousal_gives_partial_low_confidence_not_full_confidence():
    frame = reduce_feeling_frame(T0, need_history=[], arousal=None, body_constraints=_slack_body(T0))
    assert frame.readout.status == "partial"
    assert frame.appraisal.embodied.confidence == pytest.approx(0.45)
    assert frame.readout.confidence < 0.50


def test_non_utc_aware_datetime_normalizes_tick_id_to_utc():
    ny_time = datetime(2026, 12, 20, 7, 0, 0, tzinfo=TZ)  # == 12:00:00+00:00
    f_ny = reduce_feeling_frame(ny_time, need_history=_calm_history(T0), arousal=_idle_arousal(T0))
    f_utc = reduce_feeling_frame(T0, need_history=_calm_history(T0), arousal=_idle_arousal(T0))
    assert f_ny.tick_id == f_utc.tick_id == "feeling:2026-12-20T12:00:00+00:00"


def test_progress_under_heavy_burden_is_positive_and_mobilized():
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
    assert frame.readout.activation is not None and frame.readout.activation >= 0.25
    assert frame.readout.mixed is False
    assert "physiology_state:physiology:t-0" in frame.evidence_refs
    assert "grammar_acts:act-promise-1" in frame.evidence_refs
    # promise_kept has authored constant predicted=0.5 -> labeled outcome_realized with basis_kind=outcome_vs_baseline.
    pred_it = next(it for it in frame.evidence if it.family == "predictive")
    assert pred_it.label == "outcome_realized:promise_kept"
    assert pred_it.detail["basis_kind"] == "outcome_vs_baseline"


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


def test_real_faculty_statuses_recovery_miscalibrated_and_keepalive_filtering():
    # Real FacultyStatus vocabulary from orion/schemas/self_monitor.py:
    # broken, unreliable, miscalibrated, reliable, unknown.
    recovered = [
        FacultyChangeInput(
            event_id="fac-rec-1",
            occurred_at=T0 - timedelta(minutes=10),
            faculty_id="act.dream.cycle.make",
            from_status="broken",
            to_status="reliable",
        )
    ]
    f_rec = reduce_feeling_frame(T0, need_history=_calm_history(T0), arousal=_idle_arousal(T0), faculty_changes=recovered)
    assert f_rec.appraisal.capability.status == "known"
    assert f_rec.appraisal.capability.positive > 0.25
    assert any(it.label == "faculty_recovered:act.dream.cycle.make" for it in f_rec.evidence)

    miscal = [
        FacultyChangeInput(
            event_id="fac-miscal-1",
            occurred_at=T0 - timedelta(minutes=10),
            faculty_id="act.hub.outreach.say",
            from_status="reliable",
            to_status="miscalibrated",
        ),
        # Keepalive row (:at: and keepalive=True) MUST be ignored.
        FacultyChangeInput(
            event_id="fac-keepalive:at:2026-12-20T11:55:00Z",
            occurred_at=T0 - timedelta(minutes=5),
            faculty_id="act.vision.ask",
            from_status="unreliable",
            to_status="unreliable",
            keepalive=True,
        ),
    ]
    f_mis = reduce_feeling_frame(T0, need_history=_calm_history(T0), arousal=_idle_arousal(T0), faculty_changes=miscal)
    assert f_mis.appraisal.capability.status == "known"
    assert f_mis.appraisal.capability.negative > 0.15
    assert [it.label for it in f_mis.evidence if it.family == "capability"] == ["faculty_miscalibrated:act.hub.outreach.say"]


def test_mixed_state_is_preserved_explicitly_rather_than_averaging_to_neutral():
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
            from_status="reliable",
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


def test_non_finite_floats_are_sanitized_cleanly():
    acts = [
        ActOutcomeInput(
            act_id="act-inf",
            actor="hub.promise",
            signal_id="promise_kept",
            closed_at=T0 - timedelta(minutes=5),
            predicted=0.5,
            outcome_value=0.0,
            surprise_nats=float("inf"),
        )
    ]
    turns = [
        TurnChangeInput(
            correlation_id="turn-nan",
            occurred_at=T0 - timedelta(minutes=5),
            shift_kind="STANCE",
            novelty_score=float("nan"),
            confidence=float("nan"),
            status="ok",
        )
    ]
    ar = ArousalInput(
        event_id="ar:nan",
        observed_at=T0,
        level="strained",
        since=T0,
        reasons=("gpu_queue_sustained",),
        cabinet_temp_c=float("nan"),
    )
    frame = reduce_feeling_frame(T0, need_history=_calm_history(T0), act_outcomes=acts, turn_changes=turns, arousal=ar)
    # Serializes cleanly with zero NaN/inf leaks and no spurious inf surprise boost.
    parsed = parse_feeling_frame(frame.model_dump_json())
    assert parsed is not None
    pred_it = next(it for it in parsed.evidence if it.family == "predictive")
    assert pred_it.detail["surprise_nats"] is None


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


def test_chronic_stagnation_is_monotonic_when_worsening_and_rejects_telemetry_blackouts():
    # 1. Steady 0.85 -> 0.899 (stagnating) vs 0.85 -> 0.900 (rising while stagnating):
    # worsening MUST be at least as negative as staying flat (monotonicity regression test).
    hist_flat = [
        NeedSnapshot(f"s:{h}", T0 - timedelta(hours=h), {"horizon": 0.85, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0})
        for h in (4, 3, 2, 1)
    ] + [NeedSnapshot("s:0", T0, {"horizon": 0.899, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0})]
    hist_worse = hist_flat[:-1] + [
        NeedSnapshot("s:0w", T0, {"horizon": 0.900, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0})
    ]
    f_flat = reduce_feeling_frame(T0, need_history=hist_flat, arousal=_idle_arousal(T0))
    f_worse = reduce_feeling_frame(T0, need_history=hist_worse, arousal=_idle_arousal(T0))
    assert f_flat.readout.valence is not None and f_worse.readout.valence is not None
    assert f_worse.readout.valence <= f_flat.readout.valence
    assert any(it.label == "need_rising_while_stagnating:horizon" for it in f_worse.evidence)

    # 2. A 3.8-hour telemetry blackout inside a 4-hour window must NOT trigger sustained_high.
    blackout = [
        NeedSnapshot("b:1", T0 - timedelta(hours=3, minutes=55), {"horizon": 0.85}),
        NeedSnapshot("b:2", T0 - timedelta(hours=3, minutes=50), {"horizon": 0.85}),
        NeedSnapshot("b:3", T0, {"horizon": 0.85}),
    ]
    traj = need_trajectory(blackout, "horizon", T0)
    assert traj is not None and traj.sustained_high is False


def test_heat_and_cabinet_hot_are_not_double_counted():
    hist_hot = [
        NeedSnapshot("h:60", T0 - timedelta(minutes=60), {"horizon": 0.0, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.20}),
        NeedSnapshot("h:0", T0, {"horizon": 0.0, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.80}),
    ]
    ar_hot = ArousalInput(
        event_id="ar:hot",
        observed_at=T0 - timedelta(seconds=10),
        level="strained",
        since=T0 - timedelta(minutes=10),
        reasons=("cabinet_hot",),
        cabinet_temp_c=34.2,
    )
    frame = reduce_feeling_frame(T0, need_history=hist_hot, arousal=ar_hot, body_constraints=_slack_body(T0))
    assert "heat_deduped_against_cabinet_hot" in frame.warnings
    assert frame.appraisal.homeostatic_velocity.negative == 0.0
    assert frame.appraisal.embodied.mobilization > 0.50

    # Cooling relief still registers positively even while cabinet_hot was recently latched.
    hist_cool = [
        NeedSnapshot("c:60", T0 - timedelta(minutes=60), {"horizon": 0.0, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.90}),
        NeedSnapshot("c:0", T0, {"horizon": 0.0, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.30}),
    ]
    f_cool = reduce_feeling_frame(T0, need_history=hist_cool, arousal=ar_hot, body_constraints=_slack_body(T0))
    assert f_cool.appraisal.homeostatic_velocity.positive > 0.30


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
    assert frame.readout.valence is not None and -0.15 < frame.readout.valence < 0.0


def test_learned_relief_deduplicates_batches_and_activates_only_when_learned():
    old_and_new = [
        ReliefRuleInput("durable.intention", "horizon", r=0.30, learned=True, bh_pass=True, computed_at=T0 - timedelta(days=2), row_ref="old"),
        ReliefRuleInput("durable.intention", "horizon", r=0.0, learned=False, bh_pass=False, computed_at=T0 - timedelta(hours=2), row_ref="new"),
    ]
    learned = [
        ReliefRuleInput("durable.intention", "horizon", r=0.25, learned=True, bh_pass=True, computed_at=T0 - timedelta(hours=2), row_ref="durable.intention:horizon")
    ]
    acts = [
        ActOutcomeInput("act-int-1", "durable.intention", "artifact_produced", T0 - timedelta(minutes=10), 0.8, 1.0)
    ]
    f_dedup = reduce_feeling_frame(T0, need_history=_calm_history(T0), relief_rules=old_and_new, act_outcomes=acts, arousal=_idle_arousal(T0))
    f_learn = reduce_feeling_frame(T0, need_history=_calm_history(T0), relief_rules=learned, act_outcomes=acts, arousal=_idle_arousal(T0))
    # Rows exist but no pair passes the learner's gate: known-blind by name, not a quiet week.
    assert (f_dedup.appraisal.relief.status, f_dedup.appraisal.relief.why) == ("unread", "gate_not_satisfied")
    f_quiet = reduce_feeling_frame(T0, need_history=_calm_history(T0), relief_rules=learned, act_outcomes=[], arousal=_idle_arousal(T0))
    assert (f_quiet.appraisal.relief.status, f_quiet.appraisal.relief.why) == ("no_recent_event", "no_recent_relief_act")
    assert f_learn.appraisal.relief.status == "known"
    assert f_learn.readout.positive_mass > 0.15


# --- Budgeted Feeling News & Restart Safety ------------------------------------------------------


def _step_frame(at: datetime, *, horizon_prev: float, horizon_now: float, level: str = "idle") -> FeelingFrameV1:
    hist = [
        NeedSnapshot(f"physiology:p:{at.isoformat()}", at - timedelta(minutes=60), {"horizon": horizon_prev, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        NeedSnapshot(f"physiology:c:{at.isoformat()}", at, {"horizon": horizon_now, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
    ]
    ar = ArousalInput(event_id=f"ar:{at.isoformat()}", observed_at=at, level=level, since=at)
    return reduce_feeling_frame(at, need_history=hist, arousal=ar)


def test_feeling_news_enforces_gap_daily_cap_hysteresis_and_restart_seed():
    state = FeelingNewsState()
    emitted: list[FeelingTransitionV1] = []

    state, tx1 = feeling_news(state, _step_frame(T0, horizon_prev=0.1, horizon_now=0.65), TZ)
    assert tx1 is not None and tx1.kind == "onset"
    emitted.append(tx1)

    state, tx_dup = feeling_news(state, _step_frame(T0 + timedelta(minutes=10), horizon_prev=0.1, horizon_now=0.65), TZ)
    assert tx_dup is None

    unknown_f = reduce_feeling_frame(T0 + timedelta(minutes=20), need_history=[], arousal=None)
    state, tx_unk = feeling_news(state, unknown_f, TZ)
    assert tx_unk is None and state.in_episode is True

    state, tx2 = feeling_news(state, _step_frame(T0 + MIN_GAP + timedelta(minutes=5), horizon_prev=0.80, horizon_now=0.20), TZ)
    assert tx2 is not None and tx2.kind == "valence_up"
    emitted.append(tx2)

    rebuilt = seed_feeling_news_state(emitted, TZ)
    assert rebuilt.in_episode is True
    assert rebuilt.events_today == 2
    assert rebuilt.last_event_at == tx2.at
    assert rebuilt.episode_min_valence == state.episode_min_valence
    assert rebuilt.episode_peak_activation == state.episode_peak_activation

    calm_start = tx2.at + MIN_GAP + timedelta(minutes=1)
    rebuilt, tx_calm_early = feeling_news(rebuilt, _step_frame(calm_start, horizon_prev=0.0, horizon_now=0.0), TZ)
    assert tx_calm_early is None and rebuilt.in_episode is True
    rebuilt, tx_rec = feeling_news(rebuilt, _step_frame(calm_start + timedelta(minutes=21), horizon_prev=0.0, horizon_now=0.0), TZ)
    assert tx_rec is not None and tx_rec.kind == "recovered"
    assert rebuilt.in_episode is False


def test_positive_onset_fading_to_mild_positive_never_emits_escalation_or_shift():
    # Regression test for C2: enters episode via REAL positive onset (not hand-built state).
    state = FeelingNewsState()
    f_pos = _step_frame(T0, horizon_prev=0.90, horizon_now=0.30, level="engaged")
    assert f_pos.readout.valence is not None and f_pos.readout.valence > 0.45
    state, tx0 = feeling_news(state, f_pos, TZ)
    assert tx0 is not None and tx0.kind == "onset"

    # Mild positive fade (still positive, still engaged so not calm) -> MUST NOT emit escalation or shift.
    f_mild = _step_frame(T0 + timedelta(minutes=40), horizon_prev=0.30, horizon_now=0.18, level="engaged")
    assert f_mild.readout.valence is not None and 0.05 < f_mild.readout.valence < 0.25
    state, tx_fade = feeling_news(state, f_mild, TZ)
    assert tx_fade is None

    # Full polarity reversal to negative DOES emit valence_shift.
    f_neg = _step_frame(T0 + timedelta(minutes=80), horizon_prev=0.10, horizon_now=0.65, level="engaged")
    assert f_neg.readout.valence is not None and f_neg.readout.valence <= -0.25
    state, tx_rev = feeling_news(state, f_neg, TZ)
    assert tx_rev is not None and tx_rev.kind == "valence_shift"


def test_gradual_negative_ramp_fires_escalation_no_boiling_frog():
    # Regression test for C3: slow 2-min ramp from -0.35 down to -0.65 must fire escalation.
    state = FeelingNewsState()
    f0 = _step_frame(T0, horizon_prev=0.10, horizon_now=0.35)  # ~ -0.35
    state, tx0 = feeling_news(state, f0, TZ)
    assert tx0 is not None and tx0.kind == "onset"

    escalated = False
    for step in range(1, 25):
        at = T0 + timedelta(minutes=2 * step)
        # Smoothly ramp rising horizon + add a missed promise once past MIN_GAP.
        h_now = min(0.95, 0.35 + 0.015 * step)
        acts = []
        if step >= 16:
            acts = [
                ActOutcomeInput(
                    act_id=f"miss:{step}",
                    actor="hub.promise",
                    signal_id="promise_kept",
                    closed_at=at - timedelta(minutes=1),
                    predicted=0.85,
                    outcome_value=0.0,
                )
            ]
        hist = [
            NeedSnapshot(f"r0:{step}", at - timedelta(minutes=60), {"horizon": 0.10, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
            NeedSnapshot(f"r1:{step}", at, {"horizon": h_now, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        ]
        f = reduce_feeling_frame(at, need_history=hist, act_outcomes=acts, arousal=_idle_arousal(at))
        state, tx = feeling_news(state, f, TZ)
        if tx is not None and tx.kind == "escalation":
            escalated = True
            break
    assert escalated is True


def test_feeling_news_does_not_chatter_on_mixed_boundary_and_seeds_mid_episode():
    state = FeelingNewsState()
    f0 = _step_frame(T0, horizon_prev=0.1, horizon_now=0.7)
    state, tx0 = feeling_news(state, f0, TZ)
    assert tx0 is not None and tx0.kind == "onset"

    emitted_shifts = 0
    for step in range(1, 5):
        at = T0 + timedelta(minutes=35 * step)
        hist_m = [
            NeedSnapshot(f"m0:{step}", at - timedelta(minutes=60), {"horizon": 0.85, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
            NeedSnapshot(f"m1:{step}", at, {"horizon": 0.40, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        ]
        act_miss = [
            ActOutcomeInput(f"miss:{step}", "hub.promise", "promise_kept", at - timedelta(minutes=2), 0.90, 0.0, surprise_nats=2.4)
        ]
        fm = reduce_feeling_frame(at, need_history=hist_m, act_outcomes=act_miss, arousal=_idle_arousal(at))
        assert fm.readout.mixed is True
        state, tx = feeling_news(state, fm, TZ)
        if tx is not None and tx.kind == "valence_shift":
            emitted_shifts += 1
    assert emitted_shifts == 1

    # Mid-episode seed starting with a positive valence_up (no prior onset in window) initializes min_valence to tx.valence.
    mid_tx = FeelingTransitionV1(
        transition_id="feeling_tx:valence_up:mid",
        kind="valence_up",
        at=T0,
        valence=0.35,
        activation=0.40,
        mixed=False,
        events_today=1,
        causes=["need_dropping:horizon"],
        evidence_refs=["physiology_state:t0"],
        summary="feeling valence_up: valence=+0.35, activation=0.40",
    )
    seeded = seed_feeling_news_state([mid_tx], TZ)
    assert seeded.episode_min_valence == 0.35
    assert seeded.episode_peak_activation == 0.40


def test_no_quadrant_word_is_on_any_surface_orion_can_read():
    # Round 1 Q11, Round 2 Q10: the ban covers the frame (Patch 1 caches and serves it), not only the
    # transition, and "neutral" is as much an identity claim as "tense".
    assert "region" not in FeelingTransitionV1.model_fields
    assert "region" not in CoreAffectReadoutV1.model_fields
    assert "region" not in FeelingFrameV1.model_fields
    frame = _step_frame(T0, horizon_prev=0.1, horizon_now=0.7)
    _, tx = feeling_news(FeelingNewsState(), frame, TZ)
    assert tx is not None
    words = set(get_args(QuadrantRegion)) - {"mixed", "unknown"}  # those two are data statuses, not places
    assert "neutral" in words
    for dumped in (tx.model_dump_json(), frame.readout.model_dump_json()):
        assert not [w for w in words if w in dumped.lower()]
    # The frame's evidence may say direction="neutral" about one item. Nothing else may use these words.
    body = frame.model_dump(mode="json")
    for it in body["evidence"]:
        it.pop("direction")
    assert not [w for w in words if w in json.dumps(body).lower()]


def test_valence_up_is_not_named_relief_and_does_not_need_the_relief_lane():
    assert "relief" not in get_args(FeelingTransitionKind)
    state, _ = feeling_news(FeelingNewsState(), _step_frame(T0, horizon_prev=0.1, horizon_now=0.65), TZ)
    up = _step_frame(T0 + MIN_GAP + timedelta(minutes=5), horizon_prev=0.80, horizon_now=0.20)
    assert up.appraisal.relief.status == "unread"
    _, tx = feeling_news(state, up, TZ)
    assert tx is not None and tx.kind == "valence_up"
    assert tx.domain_statuses["relief"] == "unread"
    assert "relief" not in tx.summary and all("relief" not in c for c in tx.causes)


def test_coverage_counts_every_family_and_an_unread_source_is_not_a_quiet_one():
    base = dict(need_history=_calm_history(T0), arousal=_idle_arousal(T0), body_constraints=_slack_body(T0))
    omitted = reduce_feeling_frame(T0, **base)
    read_empty = reduce_feeling_frame(T0, **base, relief_rules=[], act_outcomes=[], turn_changes=[], faculty_changes=[])
    assert omitted.readout.status == read_empty.readout.status == "known"
    assert omitted.readout.coverage == pytest.approx(2 / 6, abs=1e-4)
    assert read_empty.readout.coverage == pytest.approx(5 / 6, abs=1e-4)
    assert omitted.readout.confidence < read_empty.readout.confidence
    assert omitted.appraisal.predictive.why == "act_outcomes_unread"
    assert omitted.appraisal.relief.why == "relief_table_unread"


def test_needs_less_tick_reads_partial_and_is_replayed():
    snaps = [NeedSnapshot("p:none", T0 - timedelta(minutes=60), {}), *_calm_history(T0)[-1:]]
    res = replay_feeling.run_replay(
        {"snapshots": snaps, "bodies": [_slack_body(T0 - timedelta(minutes=60)), _slack_body(T0)],
         "arousals": [_idle_arousal(T0 - timedelta(minutes=60))]},
        days=1, tz=TZ, include_learning=False,
    )
    assert res["ticks"] == 2
    assert res["status_counts_by_needs"] == {"with_needs": {"known": 1}, "without_needs": {"partial": 1}}


def test_replay_can_age_arousal_from_its_own_row():
    data = {
        "snapshots": _calm_history(T0)[-1:], "bodies": [_slack_body(T0)],
        "arousals": [ArousalInput("ar:old", T0 - timedelta(minutes=20), "engaged", T0 - timedelta(minutes=20))],
    }
    step = replay_feeling.run_replay(data, days=1, tz=TZ, include_learning=False)
    row = replay_feeling.run_replay(data, days=1, tz=TZ, include_learning=False, arousal_age="row")
    assert step["arousal_warnings"] == {} and step["activation"]["max"] > 0.0
    assert row["arousal_warnings"] == {"arousal_stale": 1} and row["activation"]["max"] == 0.0


def test_zeroed_mobilization_gains_leave_valence_alone_and_are_restored():
    data = {"snapshots": [
        NeedSnapshot("p:0", T0 - timedelta(minutes=60), {"horizon": 0.1}), NeedSnapshot("p:1", T0, {"horizon": 0.35}),
    ], "arousals": [_idle_arousal(T0)]}
    authored = replay_feeling.run_replay(data, days=1, tz=TZ, include_learning=False)
    bare = replay_feeling.replay_without_signed_item_gains(data, days=1, tz=TZ)
    assert authored["activation"]["max"] > 0.0 and bare["activation"]["max"] == 0.0
    assert authored["valence"] == bare["valence"]
    assert feeling_appraisal_mod.NEGATIVE_MOBILIZATION_GAIN == 0.55


def test_evidence_content_check_catches_rows_that_do_not_say_what_the_item_says():
    frame = reduce_feeling_frame(
        T0, need_history=_calm_history(T0), arousal=_idle_arousal(T0),
        act_outcomes=[ActOutcomeInput("act-1", "hub.promise", "promise_kept", T0 - timedelta(minutes=45), 0.5, 1.0)],
    )
    items = {it.label: it for it in frame.evidence}
    check = replay_feeling.check_item_content
    rest = items["homeostatic_at_rest"]
    low = {"needs": {"needs": [{"need": "horizon", "deficit": 0.1}, {"need": "learning", "deficit": 0.9}]}}
    high = {"needs": {"needs": [{"need": "horizon", "deficit": 0.7}]}}
    assert check(rest, T0, low) is None
    assert check(rest, T0, high) == "at_rest_but_high:horizon"
    assert check(rest, T0, {"needs": None}) == "at_rest_without_needs"
    assert check(rest, T0, None) == "row_missing"

    act = items["outcome_realized:promise_kept"]
    row = {"signal_id": "promise_kept", "predicted": 0.5, "outcome_value": 1.0, "surprise_nats": None,
           "closed_at": (T0 - timedelta(minutes=45)).isoformat()}
    assert check(act, T0, row) is None
    assert check(act, T0, {**row, "outcome_value": 0.8}) == "magnitude_differs"
    assert check(act, T0, {**row, "outcome_value": 0.0}) == "sign_differs"

    slack_frame = reduce_feeling_frame(T0, body_constraints=_slack_body(T0, readable_lane_count=1))
    slack = next(it for it in slack_frame.evidence if it.label == "lanes_slack_only")
    lane = lambda s: {"constraints": [{"constraint": "lane:chat", "price": {"bind_state": s}}]}  # noqa: E731
    assert check(slack, T0, lane("slack")) is None
    assert check(slack, T0, lane("no_reading")) == "readable_lanes_differ"
    assert check(slack, T0, lane("binding")) == "slack_but_bound"

    idle = items["embodied_idle"]
    assert check(idle, T0, {"label": "idle", "payload_json": {}}) is None
    assert check(idle, T0, {"label": "strained", "payload_json": {}}) == "level_differs"


def test_steady_heat_carried_by_embodied_is_not_called_at_rest():
    hot = [NeedSnapshot(f"p:{m}", T0 - timedelta(minutes=m), {"horizon": 0.0, "heat": 0.9}) for m in (60, 30, 0)]
    ar = ArousalInput("ar:hot", T0, "strained", T0 - timedelta(hours=1), ("cabinet_hot",))
    frame = reduce_feeling_frame(T0, need_history=hot, arousal=ar)
    labels = [it.label for it in frame.evidence if it.family == "homeostatic_velocity"]
    assert labels == ["homeostatic_rest_except_heat"]


def test_domain_weight_sensitivity_moves_valence_and_restores_the_live_weights():
    """Issue #5625: domain weights have no sweep yet. The sweep must not leave live math changed."""
    from orion.feeling import reducer as feeling_reducer_mod

    data = {"snapshots": [
        NeedSnapshot("p:0", T0 - timedelta(minutes=60), {"horizon": 0.1}), NeedSnapshot("p:1", T0, {"horizon": 0.7}),
    ], "arousals": [_idle_arousal(T0)]}
    live_v = dict(feeling_reducer_mod.VALENCE_WEIGHTS)
    live_a = dict(feeling_reducer_mod.ACTIVATION_WEIGHTS)
    rows = replay_feeling.run_domain_weight_sensitivity(data, days=1, tz=TZ)
    authored = next(r for r in rows if r["family"] is None)
    zero_homeo = next(r for r in rows if r["family"] == "homeostatic_velocity" and r["valence_weight"] == 0.0)
    doubled_homeo = next(
        r for r in rows
        if r["family"] == "homeostatic_velocity" and r["valence_weight"] == live_v["homeostatic_velocity"] * 2.0
    )
    zero_act = next(
        r for r in rows
        if r["family"] == "homeostatic_velocity" and r["activation_weight"] == 0.0
        and r["valence_weight"] == live_v["homeostatic_velocity"]
    )
    doubled_act = next(
        r for r in rows
        if r["family"] == "homeostatic_velocity"
        and r["activation_weight"] == live_a["homeostatic_velocity"] * 2.0
    )
    assert authored["valence"] != zero_homeo["valence"]
    assert doubled_homeo["valence"] != authored["valence"]
    assert zero_act["activation"] != authored["activation"]
    assert doubled_act["activation"] != authored["activation"]
    assert feeling_reducer_mod.VALENCE_WEIGHTS == live_v
    assert feeling_reducer_mod.ACTIVATION_WEIGHTS == live_a
    assert {r["family"] for r in rows if r["family"] is not None} == set(live_v)


def test_region_sensitivity_moves_only_the_labels():
    frames = [_step_frame(T0, horizon_prev=0.1, horizon_now=0.7), _step_frame(T0, horizon_prev=0.0, horizon_now=0.0)]
    rows = replay_feeling.run_region_sensitivity(frames)
    assert rows[0]["share_pct"] == {"low_energy": 50.0, "neutral": 50.0}
    low_bar = next(r for r in rows if r["high_band"] == 0.30)  # this frame's activation sits below 0.30 too
    assert low_bar["share_pct"] == rows[0]["share_pct"]
    strained = [_step_frame(T0, horizon_prev=0.1, horizon_now=0.7, level="engaged")]
    by_band = {r["high_band"]: r["share_pct"] for r in replay_feeling.run_region_sensitivity(strained)}
    assert by_band[0.30] == {"tense": 100.0} and by_band[0.60] == {"low_energy": 100.0}
    assert all(abs(sum(r["share_pct"].values()) - 100.0) < 0.2 for r in rows)


def test_relief_batch_at_has_zero_lookahead():
    # Orion Q6: a later learned batch must NEVER be applied to an earlier replay tick.
    b1_t = T0 - timedelta(days=2)
    b2_t = T0 - timedelta(hours=1)
    rules = [
        ReliefRuleInput("durable.intention", "horizon", 0.0, False, False, b1_t, "durable.intention:horizon"),
        ReliefRuleInput("durable.intention", "horizon", 0.30, True, True, b2_t, "durable.intention:horizon"),
    ]
    times, batches = replay_feeling.group_relief_batches(rules)
    before_b1 = replay_feeling.relief_batch_at(times, batches, b1_t - timedelta(minutes=1))
    at_early_tick = replay_feeling.relief_batch_at(times, batches, b1_t + timedelta(hours=1))
    at_late_tick = replay_feeling.relief_batch_at(times, batches, b2_t + timedelta(minutes=1))
    assert len(before_b1) == 0
    assert len(at_early_tick) == 1 and at_early_tick[0].learned is False
    assert len(at_late_tick) == 1 and at_late_tick[0].learned is True


def test_feeling_news_respects_daily_cap_and_reserved_slots():
    state = FeelingNewsState(
        day=T0.astimezone(TZ).date(),
        events_today=MAX_EVENTS_PER_DAY - RESERVED_FOR_NEWS,
        last_event_at=T0 - timedelta(hours=1),
        in_episode=True,
        episode_since=T0 - timedelta(hours=5),
        negative_since=T0 - timedelta(hours=5),
        announced_valence=-0.4,
        announced_activation=0.4,
        last_valence=-0.4,
        last_activation=0.4,
    )
    hist_stag = [
        NeedSnapshot(f"p:{h}", T0 - timedelta(hours=h), {"horizon": 0.85, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0})
        for h in (4, 3, 2, 1, 0)
    ]
    f_stag = reduce_feeling_frame(T0, need_history=hist_stag, arousal=_idle_arousal(T0))
    state, tx_stag = feeling_news(state, f_stag, TZ)
    assert tx_stag is None

    f_rel = _step_frame(T0, horizon_prev=0.90, horizon_now=0.25)
    state, tx_rel = feeling_news(state, f_rel, TZ)
    assert tx_rel is not None and tx_rel.kind == "valence_up"
    assert state.events_today == MAX_EVENTS_PER_DAY - RESERVED_FOR_NEWS + 1


def test_cap_blocked_onset_drops_news_opens_episode_silently_and_preserves_stagnation():
    # Orion Round 3 Q1 & Q2: cap-blocked onset must NOT re-propose every tick, must NOT emit a
    # stale onset after local midnight, and MUST preserve negative_since so stagnation can fire.
    late_evening = datetime(2026, 12, 20, 23, 0, 0, tzinfo=TZ).astimezone(timezone.utc)
    state = FeelingNewsState(
        day=late_evening.astimezone(TZ).date(),
        events_today=MAX_EVENTS_PER_DAY,
        last_event_at=late_evening - timedelta(hours=1),
        in_episode=False,
    )
    # 1. Cap-blocked onset at 23:00 local opens the episode silently and counts ONE suppressed onset.
    f0 = _step_frame(late_evening, horizon_prev=0.10, horizon_now=0.65)
    state, tx0 = feeling_news(state, f0, TZ)
    assert tx0 is None
    assert state.in_episode is True
    assert state.suppressed_cap_onsets == 1
    assert state.suppressed_cap_events == 1
    assert state.negative_since == late_evening

    # 2. Subsequent negative ticks before midnight do NOT re-propose onset or inflate suppressed_cap_onsets.
    for m in (10, 20, 30):
        at = late_evening + timedelta(minutes=m)
        state, tx = feeling_news(state, _step_frame(at, horizon_prev=0.10, horizon_now=0.65), TZ)
        assert tx is None
    assert state.suppressed_cap_onsets == 1
    assert state.suppressed_by_cap == 1

    # 3. After local midnight rollover (00:05 next day), yesterday's spell does NOT fire a stale onset!
    after_midnight = late_evening + timedelta(hours=1, minutes=5)
    state, tx_mid = feeling_news(state, _step_frame(after_midnight, horizon_prev=0.10, horizon_now=0.65), TZ)
    assert tx_mid is None
    assert state.events_today == 0

    # 4. At 4 hours continuous negative valence (03:05 next day), stagnation fires cleanly!
    at_4h = late_evening + timedelta(hours=4, minutes=5)
    state, tx_stag = feeling_news(state, _step_frame(at_4h, horizon_prev=0.10, horizon_now=0.65), TZ)
    assert tx_stag is not None and tx_stag.kind == "stagnation"


def test_arousal_age_and_failure_counter_stamped_on_frame_and_transition():
    # Orion Round 3 Q3: frame and transition carry live arousal age and failure counter when fresh,
    # and arousal_age_sec=None when arousal is stale/missing/unknown.
    fresh_ar = ArousalInput("ar:fresh", T0 - timedelta(seconds=45), "engaged", T0 - timedelta(minutes=10))
    f_fresh = reduce_feeling_frame(
        T0,
        need_history=[
            NeedSnapshot("p:60", T0 - timedelta(minutes=60), {"horizon": 0.1, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
            NeedSnapshot("p:0", T0, {"horizon": 0.7, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        ],
        arousal=fresh_ar,
        arousal_read_failures_today=2,
    )
    assert f_fresh.arousal_age_sec == pytest.approx(45.0)
    assert f_fresh.arousal_read_failures_today == 2
    _, tx = feeling_news(FeelingNewsState(), f_fresh, TZ)
    assert tx is not None
    assert tx.arousal_age_sec == pytest.approx(45.0)
    assert tx.arousal_read_failures_today == 2

    stale_ar = ArousalInput("ar:stale", T0 - timedelta(minutes=20), "engaged", T0 - timedelta(hours=1))
    f_stale = reduce_feeling_frame(T0, need_history=_calm_history(T0), arousal=stale_ar, arousal_read_failures_today=3)
    assert f_stale.arousal_age_sec is None
    assert f_stale.arousal_read_failures_today == 3


# --- Analysis script helper tests (DB-free) ------------------------------------------------------


def test_analysis_scripts_validate_days_and_sort_unsorted_replay_inputs():
    with pytest.raises(ValueError):
        replay_feeling.validate_days(0)
    with pytest.raises(ValueError):
        replay_feeling.validate_days(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        audit_arousal_readers.validate_days(-3)

    # Unsorted synthetic inputs still replay cleanly and deterministically.
    snaps = [
        NeedSnapshot("p:2", T0, {"horizon": 0.0, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        NeedSnapshot("p:1", T0 - timedelta(minutes=60), {"horizon": 0.0, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
    ]
    bodies = [
        _slack_body(T0),
        _slack_body(T0 - timedelta(minutes=60)),
    ]
    res = replay_feeling.run_replay(
        {
            "snapshots": snaps,
            "bodies": bodies,
            "arousals": [_idle_arousal(T0 - timedelta(minutes=60))],
            "faculties": [],
            "acts": [],
            "turns": [],
            "relief_rules": [],
        },
        days=1,
        tz=TZ,
        include_learning=False,
    )
    assert res["ticks"] == 2
    assert res["status_counts"] == {"known": 2, "partial": 0, "mixed": 0, "unknown": 0}
    assert res["valence"]["min"] == 0.0
    assert res["activation"]["min"] == 0.0


def test_the_replay_names_the_kind_that_was_blocked():
    """Orion's review of PR #5976: the live rollup counts blocked ticks and names no kind."""
    full = FeelingNewsState(day=T0.astimezone(TZ).date(), events_today=MAX_EVENTS_PER_DAY)
    onset, tx = feeling_news(full, _step_frame(T0, horizon_prev=0.1, horizon_now=0.65), TZ)
    assert tx is None and replay_feeling._newly_blocked(full, onset) == ["cap:onset"]

    calm = _step_frame(T0, horizon_prev=0.0, horizon_now=0.0)
    ending = replace(full, in_episode=True, calm_since=T0 - timedelta(minutes=30))
    ended, tx = feeling_news(ending, calm, TZ)
    assert tx is None and not ended.in_episode and replay_feeling._newly_blocked(ending, ended) == ["cap:recovered"]

    first = _step_frame(T0, horizon_prev=0.1, horizon_now=0.65)
    recent = FeelingNewsState(day=full.day, events_today=1, last_event_at=T0 - timedelta(minutes=5))
    waiting, tx = feeling_news(recent, first, TZ)
    assert tx is None and replay_feeling._newly_blocked(recent, waiting) == ["gap:onset"]
    again, _ = feeling_news(waiting, _step_frame(T0 + timedelta(minutes=2), horizon_prev=0.1, horizon_now=0.65), TZ)
    assert replay_feeling._newly_blocked(waiting, again) == []  # still the same one


def test_feeling_news_config_and_checkpoint_serialization_round_trip():
    from orion.feeling import FeelingNewsConfig, deserialize_news_state, serialize_news_state

    strict = FeelingNewsConfig(
        min_gap=timedelta(minutes=5),
        max_events_per_day=2,
        reserved_for_news=1,
        salient_valence=0.80,
        salient_activation=0.90,
    )
    f_med = _step_frame(T0, horizon_prev=0.10, horizon_now=0.65)
    # Default thresholds fire onset; strict config suppresses it without mutating module globals.
    _, tx_default = feeling_news(FeelingNewsState(), f_med, TZ)
    st_strict, tx_strict = feeling_news(FeelingNewsState(), f_med, TZ, config=strict)
    assert tx_default is not None and tx_default.kind == "onset"
    assert tx_strict is None and st_strict.in_episode is False

    # Checkpoint serialize -> JSON -> deserialize round-trips every field cleanly.
    st1, tx1 = feeling_news(FeelingNewsState(), f_med, TZ)
    assert tx1 is not None
    raw = json.loads(json.dumps(serialize_news_state(st1)))
    restored = deserialize_news_state(raw)
    assert restored == st1
    assert deserialize_news_state(None) is None
    assert deserialize_news_state({"day": "not-a-date"}) is None


def test_feeling_transition_stamps_domain_statuses_and_never_emits_banned_region_words():
    """Write-time guarantee (Orion PR #5635 r1 Q4 & Q8): every emitted FeelingTransitionV1 records
    per-domain status (known vs no_recent_event vs unread) and never contains quadrant region words
    in summary or causes."""
    import re
    from typing import get_args
    from orion.schemas.feeling import QuadrantRegion

    banned = set(get_args(QuadrantRegion)) - {"mixed", "unknown"}
    banned_re = re.compile(r"\b(?:" + "|".join(sorted(banned)) + r")\b", re.IGNORECASE)

    # Frame with relational read-empty (no_recent_event), predictive read-failed (unread), and
    # strong homeostatic rise + strained embodied (known).
    frame = reduce_feeling_frame(
        T0,
        need_history=[
            NeedSnapshot("p:1", T0 - timedelta(minutes=60), {"horizon": 0.05, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
            NeedSnapshot("p:2", T0, {"horizon": 0.70, "surprise": 0.0, "connection": 0.0, "energy": 0.0, "heat": 0.0}),
        ],
        relief_rules=[],
        act_outcomes=None,  # read failure -> predictive unread
        turn_changes=[],    # read succeeded, 0 rows -> relational no_recent_event
        arousal=ArousalInput(
            event_id="arousal_transition:2026-12-21T17:50:00+00:00:strained",
            observed_at=T0 - timedelta(seconds=10),
            level="strained",
            since=T0 - timedelta(minutes=10),
            reasons=("cabinet_hot",),
        ),
        body_constraints=_slack_body(T0),
        faculty_changes=[],
    )
    _, tx = feeling_news(FeelingNewsState(), frame, TZ)
    assert tx is not None
    assert tx.domain_statuses["homeostatic_velocity"] == "known"
    assert tx.domain_statuses["embodied"] == "known"
    assert tx.domain_statuses["relational"] == "no_recent_event"
    assert tx.domain_statuses["predictive"] == "unread"
    assert tx.domain_statuses["capability"] == "no_recent_event"
    assert not banned_re.search(tx.summary)
    assert all(not banned_re.search(c) for c in tx.causes)


def test_missing_feeling_numbers_write_no_reading_in_the_summary():
    """A stored feeling change with no valence or activation must not say unknown.

    feeling_news itself skips a missing reading, so this calls the summary writer
    that transition_row stores as the row label.
    """
    from orion.feeling.news import _causes_and_summary

    unknown_f = reduce_feeling_frame(T0, need_history=[], arousal=None)
    assert unknown_f.readout.valence is None and unknown_f.readout.activation is None
    _causes, summary = _causes_and_summary(unknown_f, "onset")
    assert "valence=no reading" in summary
    assert "activation=no reading" in summary
    assert "valence=unknown" not in summary
    assert "activation=unknown" not in summary
