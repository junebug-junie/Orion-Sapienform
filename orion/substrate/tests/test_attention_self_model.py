from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.schemas.attention_frame import (
    AttentionBroadcastProjectionV1,
    AttentionFrameV1,
    VoluntaryOverrideV1,
)
from orion.schemas.field_attention_frame import FieldAttentionFrameV1, FieldAttentionTargetV1
from orion.substrate.attention_self_model import (
    DEFAULT_BROADCAST_STALE_THRESHOLD_SEC,
    reduce_attention_self_model,
)

NOW = datetime(2026, 7, 18, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _one_probe_domain(request, monkeypatch):
    """No Active-Inference domain is live since node:substrate.execution was retired 2026-11-24
    (#3576): ACTIVE_INFERENCE_DOMAINS is empty. The domain machinery (filter, argmax, evidence)
    is still exercised here on one TEST-ONLY domain, "probe", in execution's old place.
    ``TestNoLiveDomain`` sees the real, empty set."""
    if request.cls is TestNoLiveDomain:
        return
    import orion.substrate.attention_self_model as asm

    monkeypatch.setattr(asm, "ACTIVE_INFERENCE_DOMAINS", frozenset({"probe"}))


class TestNoLiveDomain:
    """The real state since 2026-11-24: nothing is averaged, nothing is predicted, and the basis
    says why. Never a fabricated 1.0 (no surprise) or 0.0 (all surprise)."""

    def test_active_inference_domains_is_empty(self) -> None:
        from orion.substrate.attention_self_model import ACTIVE_INFERENCE_DOMAINS

        assert ACTIVE_INFERENCE_DOMAINS == frozenset()

    def test_a_lingering_execution_reading_is_unknown_not_confidence(self) -> None:
        from orion.substrate.attention_self_model import NO_ACTIVE_INFERENCE_DOMAINS_BASIS

        model = reduce_attention_self_model(
            None, None, now=NOW,
            prediction_error_by_domain={"execution": 0.0},
            prediction_error_trend_by_domain={"execution": 0.6},
        )
        assert model.prediction_error_confidence is None
        assert model.prediction_error_confidence_basis == NO_ACTIVE_INFERENCE_DOMAINS_BASIS
        assert model.prediction_error_by_domain is None
        assert model.predicted_shift is None

    def test_no_input_still_says_why_it_is_unknown(self) -> None:
        from orion.substrate.attention_self_model import NO_ACTIVE_INFERENCE_DOMAINS_BASIS

        model = reduce_attention_self_model(None, _field_frame(), now=NOW)
        assert model.prediction_error_confidence is None
        assert model.prediction_error_confidence_basis == NO_ACTIVE_INFERENCE_DOMAINS_BASIS


def _broadcast(
    *,
    generated_at: datetime = NOW,
    override: VoluntaryOverrideV1 | None = None,
    selected_open_loop_id: str = "loop-1",
) -> AttentionBroadcastProjectionV1:
    frame = AttentionFrameV1(generated_at=generated_at, voluntary_override=override)
    return AttentionBroadcastProjectionV1(
        generated_at=generated_at,
        frame=frame,
        selected_action_type="watch",
        selected_open_loop_id=selected_open_loop_id,
        selected_description="a dispatched open loop",
        attended_node_ids=["node-a", "node-b"],
        dwell_ticks=2,
        coalition_stability_score=0.8,
    )


def _override(**overrides: object) -> VoluntaryOverrideV1:
    base = dict(
        goal_artifact_id="goal-123",
        goal_drive_origin="curiosity",
        chosen_loop_id="loop-1",
        beat_loop_id="loop-2",
        chosen_bottom_up=0.4,
        beat_bottom_up=0.6,
        applied_bias=0.3,
        effort_spent=0.1,
    )
    base.update(overrides)
    return VoluntaryOverrideV1(**base)


def _field_frame(*, generated_at: datetime = NOW, overall_salience: float = 0.7) -> FieldAttentionFrameV1:
    target = FieldAttentionTargetV1(
        target_id="node-a",
        target_kind="node",
        salience_score=0.7,
        pressure_score=0.5,
        novelty_score=0.3,
        urgency_score=0.4,
        confidence_score=0.65,
    )
    return FieldAttentionFrameV1(
        frame_id="field-frame-1",
        generated_at=generated_at,
        source_field_tick_id="tick-1",
        source_field_generated_at=generated_at,
        overall_salience=overall_salience,
        dominant_targets=[target],
    )


def _prediction_error_by_domain(**overrides: float) -> dict[str, float]:
    base = {
        "probe": 0.0001,
        "transport": 0.0,
        "biometrics": 0.0459,
        "chat": 0.0,
        "route": 0.0,
    }
    base.update(overrides)
    return base


class TestVoluntaryOverridePresent:
    def test_override_present_narrates_top_down_reason(self) -> None:
        override = _override()
        broadcast = _broadcast(override=override)
        model = reduce_attention_self_model(broadcast, _field_frame(), now=NOW)

        assert model.attention_reason == "top_down_override"
        assert model.voluntary_override is not None
        assert model.voluntary_override.chosen_loop_id == "loop-1"
        assert "Top-down goal bias flipped the winner" in model.reason_narrative
        assert "loop-1" in model.reason_narrative
        assert "loop-2" in model.reason_narrative
        assert model.confidence == pytest.approx(0.8)
        assert model.confidence_basis.startswith("broadcast.coalition_stability_score")

    def test_override_absent_narrates_bottom_up_reason(self) -> None:
        broadcast = _broadcast(override=None)
        model = reduce_attention_self_model(broadcast, _field_frame(), now=NOW)

        assert model.attention_reason == "bottom_up_salience"
        assert model.voluntary_override is None
        assert "Pure bottom-up dispatch" in model.reason_narrative
        # 2026-09-04: this asserted "no active goal override" until that string
        # was found to be a cause the reducer had never checked -- emitted on
        # every bottom-up row (19,408 of 19,408 live) while being true for only
        # one of five real exits. `_broadcast()` builds a frame carrying no
        # recorded reason, exactly like every frame written before that patch,
        # so the honest narration is that the cause is unrecoverable rather
        # than a guess at which exit ran.
        assert "no active goal override" not in model.reason_narrative
        assert "unrecoverable" in model.reason_narrative


class TestCadenceMismatch:
    def test_fresh_broadcast_is_not_stale(self) -> None:
        broadcast = _broadcast(generated_at=NOW - timedelta(seconds=5))
        model = reduce_attention_self_model(broadcast, _field_frame(), now=NOW)

        assert model.broadcast_lane_stale is False
        assert model.broadcast_lane_age_sec == pytest.approx(5.0, abs=0.01)
        assert model.attention_reason == "bottom_up_salience"

    def test_stale_broadcast_is_distinct_from_nothing_salient(self) -> None:
        stale_age = DEFAULT_BROADCAST_STALE_THRESHOLD_SEC + 30.0
        broadcast = _broadcast(generated_at=NOW - timedelta(seconds=stale_age))
        model = reduce_attention_self_model(
            broadcast, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(),
        )

        assert model.broadcast_lane_stale is True
        assert model.broadcast_lane_age_sec == pytest.approx(stale_age, abs=0.01)
        # Distinct state: broadcast lane WAS present (a real snapshot exists)
        # but it's stale -- this must not be conflated with "no data at all".
        assert model.broadcast_lane_present is True
        assert model.attention_reason == "field_salience_only"
        assert "no new GWT-dispatch-lane activity" in model.reason_narrative

    def test_broadcast_from_the_future_relative_to_reference_tick_is_treated_as_absent(self) -> None:
        # The broadcast lane is a singleton upsert row (confirmed live
        # 2026-07-18: substrate_attention_broadcast_projection has exactly
        # one row, PK on projection_id). A historical replay tick that
        # predates the single available snapshot has no honest broadcast
        # data for that moment -- must not silently reuse a snapshot from
        # later in time as if it applied retroactively.
        broadcast = _broadcast(generated_at=NOW + timedelta(seconds=10))
        model = reduce_attention_self_model(broadcast, _field_frame(), now=NOW)

        assert model.broadcast_lane_present is False
        assert model.broadcast_lane_age_sec is None
        assert model.attention_reason == "field_salience_only"
        assert "no GWT-dispatch-lane data available" in model.reason_narrative


class TestPartialData:
    def test_all_none_is_no_data_not_a_crash(self) -> None:
        model = reduce_attention_self_model(None, None)

        assert model.attention_reason == "no_data"
        assert model.field_lane_present is False
        assert model.broadcast_lane_present is False
        assert model.voluntary_override is None
        assert model.reason_narrative == "No attention data available from either lane."

    def test_only_broadcast_present(self) -> None:
        broadcast = _broadcast(override=_override())
        model = reduce_attention_self_model(broadcast, None, now=NOW)

        assert model.field_lane_present is False
        assert model.attention_reason == "top_down_override"
        assert model.predicted_shift is None  # no trend data -> honestly absent, not invented

    def test_only_field_frame_present(self) -> None:
        model = reduce_attention_self_model(None, _field_frame(), now=NOW)

        assert model.broadcast_lane_present is False
        assert model.field_lane_present is True
        assert model.attention_reason == "field_salience_only"
        assert model.confidence_basis.startswith(
            "mean(field_attention_frame.dominant_targets"
        )

    def test_only_prediction_error_by_domain_present(self) -> None:
        model = reduce_attention_self_model(
            None, None, now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(),
        )

        assert model.field_lane_present is False
        assert model.attention_reason == "field_salience_only"
        assert model.confidence_basis.startswith("1 - mean(prediction_error)")

    def test_only_prediction_error_trend_present_is_not_no_data(self) -> None:
        """Regression guard (found in code review): trend-only input used to
        leave attention_reason == "no_data" (reason_narrative claiming "No
        attention data available from either lane") while predicted_shift
        was simultaneously populated with a real, substantive prediction --
        a self-contradictory output CLAUDE.md's "no empty-shell cognition"
        rule bans. Must now honestly reflect that real data is present."""
        model = reduce_attention_self_model(
            None, None, now=NOW,
            prediction_error_trend_by_domain={"probe": 0.3},
        )

        assert model.attention_reason != "no_data"
        assert model.predicted_shift is not None
        assert "No attention data available" not in model.reason_narrative


class TestPredictionErrorConfidence:
    def test_low_stable_prediction_error_yields_high_confidence(self) -> None:
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(),
        )
        # mean of {0.0001, 0.0, 0.0459, 0.0, 0.0} = 0.0092
        assert model.confidence == pytest.approx(1.0 - 0.0092, abs=1e-4)
        assert "5 domains" in model.confidence_basis
        assert "biometrics" in model.confidence_basis

    def test_several_domains_surprising_at_once_lowers_confidence(self) -> None:
        calm = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(),
        )
        surprised = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(
                probe=0.6, chat=0.5, route=0.4,
            ),
        )
        assert surprised.confidence < calm.confidence

    def test_confidence_never_goes_negative_at_extreme_error(self) -> None:
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(
                probe=5.0, transport=5.0, biometrics=5.0, chat=5.0, route=5.0,
            ),
        )
        assert model.confidence == pytest.approx(0.0)

    def test_empty_prediction_error_dict_falls_back_to_field_frame_confidence(self) -> None:
        """An empty dict (falsy) must behave exactly like omitting the
        argument -- no ZeroDivisionError from dividing by len({})."""
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain={},
        )
        assert model.confidence_basis.startswith("mean(field_attention_frame.dominant_targets")

    def test_negative_input_does_not_push_confidence_above_one(self) -> None:
        """Regression guard (found in code review): every real producer in
        prediction_error.py only ever emits non-negative values, but this
        function takes an arbitrary caller-supplied dict with no input-range
        assertion -- a negative value must not silently produce
        confidence > 1.0 (AttentionSelfModelV1.confidence's own declared
        range, which Pydantic v2 does not re-check on plain attribute
        assignment)."""
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(biometrics=-0.5),
        )
        assert model.confidence <= 1.0


class TestPredictedShift:
    def test_uses_real_prediction_error_trend_not_invented(self) -> None:
        model = reduce_attention_self_model(
            None, None, now=NOW,
            prediction_error_trend_by_domain={
                # (biometrics retired 2026-11-18, #3575): supplied, never chosen.
                "probe": 0.18, "biometrics": 0.5, "chat": -0.02,
            },
        )

        assert model.predicted_shift_basis == (
            "prediction_error_trend_by_domain (Active Inference, argmax by |trend|)"
        )
        assert "probe" in model.predicted_shift
        assert "rising" in model.predicted_shift

    def test_falling_trend_is_named_as_falling(self) -> None:
        model = reduce_attention_self_model(
            None, None, now=NOW,
            prediction_error_trend_by_domain={"probe": -0.3},
        )

        assert "probe" in model.predicted_shift
        assert "falling" in model.predicted_shift

    def test_no_trend_data_yields_no_prediction(self) -> None:
        model = reduce_attention_self_model(None, None, now=NOW)

        assert model.predicted_shift is None
        assert model.predicted_shift_basis == ""

    def test_all_zero_trend_yields_no_prediction(self) -> None:
        model = reduce_attention_self_model(
            None, None, now=NOW,
            prediction_error_trend_by_domain={"probe": 0.0, "chat": 0.0},
        )

        assert model.predicted_shift is None

    def test_retired_domain_cannot_win_the_argmax(self) -> None:
        """A domain outside ACTIVE_INFERENCE_DOMAINS is not eligible, however loud.

        2026-07-31: this argmax was unfiltered, so any key a caller supplied
        could become Orion's stated "what is about to shift". `transport` was
        in that dict on every live tick for five days after its producer write
        was killed. It never actually won -- only because a frozen node has a
        flat 0.0 trend. The moment such a node moved at all (a backfill, a
        one-off write, a replay) it would have outranked every real domain here.
        """
        model = reduce_attention_self_model(
            None, None, now=NOW,
            prediction_error_trend_by_domain={
                "transport": 0.9,      # retired: loudest, must be ignored
                "probe": 0.02,     # live: quiet, must still win
            },
        )

        assert model.predicted_shift is not None
        assert "probe" in model.predicted_shift
        assert "transport" not in model.predicted_shift

    def test_only_retired_domains_yields_no_prediction(self) -> None:
        """Filtered down to nothing is honestly absent, not a fallback.

        Same convention as `test_no_trend_data_yields_no_prediction` -- this
        reducer never invents a value when its inputs are all ineligible.
        """
        model = reduce_attention_self_model(
            None, None, now=NOW,
            prediction_error_trend_by_domain={"transport": 0.9, "harness_closure": -0.4},
        )

        assert model.predicted_shift is None
        assert model.predicted_shift_basis == ""

    def test_predicted_shift_computed_independent_of_attention_reason_branch(self) -> None:
        """The old self_state-driven predicted_shift was computed
        unconditionally, before the attention_reason branching -- the new
        trend-based version must preserve that positioning: it should be set
        even when a top_down_override wins the reason branch."""
        broadcast = _broadcast(override=_override())
        model = reduce_attention_self_model(
            broadcast, _field_frame(), now=NOW,
            prediction_error_trend_by_domain={"probe": 0.2},
        )

        assert model.attention_reason == "top_down_override"
        assert model.predicted_shift is not None
        assert "probe" in model.predicted_shift


class TestUnconditionalPredictionErrorConfidence:
    """`prediction_error_confidence`/`prediction_error_confidence_basis`
    (2026-07-24): additive, unconditional (mirrors predicted_shift's
    positioning), restricted to ACTIVE_INFERENCE_DOMAINS (excludes the
    confirmed-dead `transport` domain -- see
    docs/notes/2026-07-24-attention-reason-branch-starvation-finding.md)."""

    def test_computed_even_when_top_down_override_wins(self) -> None:
        # The pre-existing `confidence` field only populates in the
        # field_salience_only branch. This one must not share that gate.
        override = _override()
        broadcast = _broadcast(override=override)
        model = reduce_attention_self_model(
            broadcast, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(),
        )
        assert model.attention_reason == "top_down_override"
        assert model.prediction_error_confidence is not None
        assert "unconditional" in model.prediction_error_confidence_basis

    def test_computed_even_when_bottom_up_salience_wins(self) -> None:
        broadcast = _broadcast(override=None)
        model = reduce_attention_self_model(
            broadcast, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(),
        )
        assert model.attention_reason == "bottom_up_salience"
        assert model.prediction_error_confidence is not None

    def test_transport_excluded_from_domain_set(self) -> None:
        # {probe: 0.0001} (route, chat and biometrics, also supplied,
        # retired 2026-11; biometrics 2026-11-18, #3575) -> confidence = 0.9999.
        # If transport's guaranteed 0.0 leaked back in, the mean would drop
        # -- this test would fail.
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(),
        )
        assert model.prediction_error_confidence == pytest.approx(1.0 - 0.0001, abs=1e-4)
        assert "transport" not in model.prediction_error_confidence_basis
        assert "1 ACTIVE_INFERENCE_DOMAINS" in model.prediction_error_confidence_basis

    def test_only_transport_data_yields_honestly_absent_not_zero(self) -> None:
        # If the caller only ever has transport data (degenerate but
        # possible), filtering must yield None, not a fabricated 0.0/1.0.
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain={"transport": 0.0},
        )
        assert model.prediction_error_confidence is None
        assert model.prediction_error_confidence_basis == ""

    def test_none_prediction_error_by_domain_yields_none(self) -> None:
        model = reduce_attention_self_model(None, _field_frame(), now=NOW)
        assert model.prediction_error_confidence is None
        assert model.prediction_error_confidence_basis == ""

    def test_does_not_affect_the_existing_branch_gated_confidence_field(self) -> None:
        # Regression guard: the old field must keep its original unfiltered
        # (all-5-domains) formula, unchanged by this patch.
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(),
        )
        assert model.confidence == pytest.approx(1.0 - 0.0092, abs=1e-4)
        assert "5 domains" in model.confidence_basis
        # The two fields now genuinely differ because of the transport
        # exclusion -- confirms they are computed independently, not aliased.
        assert model.confidence != model.prediction_error_confidence

    def test_retired_bus_synaptic_and_route_are_excluded(self) -> None:
        # 2026-11 (PE suite rebuild step 5): bus_synaptic and route were
        # retired (chat 2026-11-13, step 6). Supplied anyway, they must not move the mean:
        # {probe: 0.0001} -> 0.9999 (biometrics retired 2026-11-18, #3575).
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(bus_synaptic=0.30, route=0.9, chat=0.8),
        )
        assert model.prediction_error_confidence == pytest.approx(1.0 - 0.0001, abs=1e-4)
        assert "bus_synaptic" not in model.prediction_error_confidence_basis
        assert "route" not in model.prediction_error_confidence_basis
        assert "chat" not in model.prediction_error_confidence_basis
        assert "biometrics" not in model.prediction_error_confidence_basis
        assert "1 ACTIVE_INFERENCE_DOMAINS" in model.prediction_error_confidence_basis

    def test_only_retired_domain_data_yields_honestly_absent(self) -> None:
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain={"bus_synaptic": 0.5, "route": 0.5},
        )
        assert model.prediction_error_confidence is None


class TestPredictionErrorByDomainExposed:
    """`prediction_error_by_domain` (2026-07-31): the per-domain inputs that
    composed `prediction_error_confidence` were computed every tick and then
    discarded once collapsed into that single mean -- exposing them lets the
    scalar explain itself instead of being the only surviving trace of its
    own inputs."""

    def test_mirrors_the_domains_that_composed_the_confidence_scalar(self) -> None:
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(),
        )
        assert model.prediction_error_by_domain == {
            "probe": 0.0001,  # (biometrics retired 2026-11-18, #3575)
        }

    def test_transport_excluded_even_when_supplied(self) -> None:
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(),
        )
        assert "transport" not in model.prediction_error_by_domain

    def test_none_when_confidence_is_none(self) -> None:
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain={"transport": 0.0},
        )
        assert model.prediction_error_confidence is None
        assert model.prediction_error_by_domain is None

    def test_none_when_no_prediction_error_data_supplied(self) -> None:
        model = reduce_attention_self_model(None, _field_frame(), now=NOW)
        assert model.prediction_error_by_domain is None


class TestPredictionErrorEvidenceByDomainExposed:
    """`prediction_error_evidence_by_domain` (2026-08-11): closes the
    retention gap PR #1547/#1551 shipped with -- `caused_by_event_ids` on
    the prediction-error receipt is real but prunes in 30 minutes
    (`ORION_RECEIPT_RETENTION_SUCCESS_MINUTES`). This field stamps the same
    evidence onto the self-model row instead, which already lives for days
    and already carries `prediction_error_by_domain`."""

    def test_mirrors_the_domains_that_composed_the_confidence_scalar(self) -> None:
        """This reducer is pure and no-I/O: whatever a caller supplies for a
        domain (including an explicit `[]`) is preserved verbatim, filtered
        only by domain membership in `prediction_error_by_domain`. Review
        finding, 2026-08-11: the real production caller
        (`services/orion-substrate-runtime/app/worker.py`) does NOT
        currently supply `[]` for a calm domain -- `_write_prediction_error_
        node()` omits the metadata key entirely when its own tick's
        evidence list is empty, so `prediction_error_evidence_by_domain`'s
        real key set is a SUBSET of `prediction_error_by_domain`'s (evidence
        only where there's something non-empty to show), not a full mirror.
        This test exercises the reducer's own handling of an explicit `[]`
        input as a defensive correctness case, not a claim about what the
        live caller actually produces today."""
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(),
            prediction_error_evidence_by_domain={
                "probe": ["gev_exec_1"],
                "transport": ["gev_transport_1"],
                "biometrics": ["gev_bio_1", "gev_bio_2"],
                "chat": [],
                "route": [],
            },
        )
        assert model.prediction_error_evidence_by_domain == {
            "probe": ["gev_exec_1"],  # (biometrics retired 2026-11-18, #3575)
        }

    def test_transport_excluded_even_when_supplied(self) -> None:
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(),
            prediction_error_evidence_by_domain={"transport": ["gev_transport_1"]},
        )
        assert model.prediction_error_evidence_by_domain is None or (
            "transport" not in model.prediction_error_evidence_by_domain
        )

    def test_none_when_confidence_is_none(self) -> None:
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain={"transport": 0.0},
            prediction_error_evidence_by_domain={"biometrics": ["gev_bio_1"]},
        )
        assert model.prediction_error_confidence is None
        assert model.prediction_error_evidence_by_domain is None

    def test_none_when_no_evidence_data_supplied(self) -> None:
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(),
        )
        assert model.prediction_error_confidence is not None
        assert model.prediction_error_evidence_by_domain is None

    def test_a_domain_never_appears_in_evidence_without_also_appearing_in_the_scalar_dict(
        self,
    ) -> None:
        """A domain present in the evidence dict but absent from
        prediction_error_by_domain must not leak into the output -- the
        evidence must never claim to explain a scalar that isn't there."""
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(probe=0.02),
            prediction_error_evidence_by_domain={
                "probe": ["gev_exec_1"],
                "chat": ["gev_chat_1"],
                "bus_synaptic": ["gev_bus_1"],
            },
        )
        assert model.prediction_error_evidence_by_domain == {"probe": ["gev_exec_1"]}


def test_reference_tick_defaults_to_field_frame_generated_at() -> None:
    field_frame = _field_frame(generated_at=NOW)
    model = reduce_attention_self_model(None, field_frame)

    assert model.generated_at == NOW


def test_reference_tick_falls_back_to_broadcast_when_no_field_frame() -> None:
    broadcast = _broadcast(generated_at=NOW)
    model = reduce_attention_self_model(broadcast, None)

    assert model.generated_at == NOW


def test_harness_closure_signal_argument_is_retired() -> None:
    """Retire step 3 (2026-11-11): node:substrate.harness_closure is gone, and so
    is the reducer argument that narrated it. No caller ever passed it."""
    with pytest.raises(TypeError):
        reduce_attention_self_model(  # type: ignore[call-arg]
            None, _field_frame(), now=NOW, harness_closure_signal={"prediction_error": 0.65}
        )
    model = reduce_attention_self_model(None, _field_frame(), now=NOW)
    assert "sustained prediction-error surprise" not in model.reason_narrative


class TestHeartbeatH1:
    """`heartbeat_mean_ratio`/`heartbeat_verdict`/`heartbeat_basis` (2026-07-29):
    additive, unconditional (same positioning as prediction_error_confidence),
    caller-supplied from orion-heartbeat's own `/h1` response shape."""

    def test_real_h1_payload_populates_fields(self) -> None:
        model = reduce_attention_self_model(
            None,
            _field_frame(),
            now=NOW,
            heartbeat_h1={
                "mean_ratio": 0.834,
                "std_ratio": 0.021,
                "bulk_penetration_depth": 0.55,
                "verdict": "redundant",
                "tick_count": 42,
            },
        )
        assert model.heartbeat_mean_ratio == pytest.approx(0.834, abs=1e-4)
        assert model.heartbeat_std_ratio == pytest.approx(0.021, abs=1e-4)
        assert model.heartbeat_bulk_penetration_depth == pytest.approx(0.55, abs=1e-4)
        assert model.heartbeat_verdict == "redundant"
        assert "orion-heartbeat" in model.heartbeat_basis
        assert "42" in model.heartbeat_basis

    def test_computed_even_when_top_down_override_wins(self) -> None:
        override = _override()
        broadcast = _broadcast(override=override)
        model = reduce_attention_self_model(
            broadcast,
            _field_frame(),
            now=NOW,
            heartbeat_h1={"mean_ratio": 0.5, "verdict": "mixed", "tick_count": 1},
        )
        assert model.attention_reason == "top_down_override"
        assert model.heartbeat_verdict == "mixed"

    def test_none_input_yields_honestly_absent_not_zero(self) -> None:
        model = reduce_attention_self_model(None, _field_frame(), now=NOW)
        assert model.heartbeat_mean_ratio is None
        assert model.heartbeat_verdict is None
        assert model.heartbeat_basis == ""

    def test_disabled_service_response_shape_yields_honestly_absent(self) -> None:
        # orion-heartbeat's own /h1 returns {"ok": false, "reason": ...}
        # before its first tick -- a caller that naively passes that whole
        # dict through must not have this reducer misread it as valid data.
        model = reduce_attention_self_model(
            None,
            _field_frame(),
            now=NOW,
            heartbeat_h1={"ok": False, "reason": "no_h1_computed_yet"},
        )
        assert model.heartbeat_mean_ratio is None
        assert model.heartbeat_verdict is None

    def test_missing_verdict_key_yields_honestly_absent(self) -> None:
        model = reduce_attention_self_model(
            None, _field_frame(), now=NOW, heartbeat_h1={"mean_ratio": 0.7}
        )
        assert model.heartbeat_mean_ratio is None
        assert model.heartbeat_verdict is None

    def test_unrecognized_verdict_string_yields_honestly_absent(self) -> None:
        model = reduce_attention_self_model(
            None,
            _field_frame(),
            now=NOW,
            heartbeat_h1={"mean_ratio": 0.7, "verdict": "not_a_real_verdict"},
        )
        assert model.heartbeat_verdict is None

    def test_non_dict_input_yields_honestly_absent(self) -> None:
        model = reduce_attention_self_model(None, _field_frame(), now=NOW, heartbeat_h1="oops")
        assert model.heartbeat_mean_ratio is None
        assert model.heartbeat_verdict is None

    def test_out_of_range_mean_ratio_is_clamped_not_passed_through(self) -> None:
        # Review finding: real orion-heartbeat always emits mean_ratio in
        # [0,1] (clamped at the source), but this extractor is a
        # general-purpose one over an arbitrary caller-supplied dict --
        # matches _aggregate_prediction_error_confidence's own clamp
        # precedent in this same file. Pydantic v2 does not re-check
        # Field(ge=0.0, le=1.0) on plain attribute assignment, so an
        # unclamped out-of-range value would otherwise silently violate
        # AttentionSelfModelV1.heartbeat_mean_ratio's own declared bound.
        model = reduce_attention_self_model(
            None,
            _field_frame(),
            now=NOW,
            heartbeat_h1={"mean_ratio": 1.5, "verdict": "redundant"},
        )
        assert model.heartbeat_mean_ratio == 1.0

        model_negative = reduce_attention_self_model(
            None,
            _field_frame(),
            now=NOW,
            heartbeat_h1={"mean_ratio": -0.3, "verdict": "concentrated"},
        )
        assert model_negative.heartbeat_mean_ratio == 0.0

    def test_non_finite_mean_ratio_yields_honestly_absent(self) -> None:
        model = reduce_attention_self_model(
            None,
            _field_frame(),
            now=NOW,
            heartbeat_h1={"mean_ratio": float("nan"), "verdict": "redundant"},
        )
        assert model.heartbeat_mean_ratio is None
        assert model.heartbeat_verdict is None

    def test_bool_mean_ratio_yields_honestly_absent(self) -> None:
        # bool is a subclass of int in Python -- must not be accepted as a
        # real mean_ratio value.
        model = reduce_attention_self_model(
            None,
            _field_frame(),
            now=NOW,
            heartbeat_h1={"mean_ratio": True, "verdict": "redundant"},
        )
        assert model.heartbeat_mean_ratio is None
        assert model.heartbeat_verdict is None

    def test_does_not_affect_prediction_error_confidence(self) -> None:
        # Regression guard: the two additive signals are independent --
        # supplying one must not perturb the other.
        model = reduce_attention_self_model(
            None,
            _field_frame(),
            now=NOW,
            prediction_error_by_domain=_prediction_error_by_domain(),
            heartbeat_h1={"mean_ratio": 0.9, "verdict": "redundant", "tick_count": 5},
        )
        assert model.prediction_error_confidence is not None
        assert model.heartbeat_mean_ratio == pytest.approx(0.9, abs=1e-4)

    def test_optional_profile_observables_absent_still_populates_verdict(self) -> None:
        model = reduce_attention_self_model(
            None,
            _field_frame(),
            now=NOW,
            heartbeat_h1={"mean_ratio": 0.82, "verdict": "redundant", "tick_count": 1},
        )
        assert model.heartbeat_verdict == "redundant"
        assert model.heartbeat_std_ratio is None
        assert model.heartbeat_bulk_penetration_depth is None

    def test_invalid_optional_observables_do_not_block_verdict(self) -> None:
        model = reduce_attention_self_model(
            None,
            _field_frame(),
            now=NOW,
            heartbeat_h1={
                "mean_ratio": 0.82,
                "std_ratio": "not-a-number",
                "bulk_penetration_depth": float("nan"),
                "verdict": "redundant",
            },
        )
        assert model.heartbeat_verdict == "redundant"
        assert model.heartbeat_std_ratio is None
        assert model.heartbeat_bulk_penetration_depth is None

    def test_proprioception_fields_copy_and_basis_names_dark_seats(self) -> None:
        model = reduce_attention_self_model(
            None,
            _field_frame(),
            now=NOW,
            heartbeat_h1={
                "mean_ratio": 0.9,
                "verdict": "mixed",
                "tick_count": 12,
                "dark_seats": ["orion-cortex-exec", "orion-hub"],
                "organ_fire_counts": {"orion-bus": 4, "orion-cortex-exec": 0},
                "organ_distinctness": 0.4,
                "smear": 0.12,
                "smeared": False,
            },
        )
        assert model.heartbeat_dark_seats == ["orion-cortex-exec", "orion-hub"]
        assert model.heartbeat_organ_fire_counts == {
            "orion-bus": 4,
            "orion-cortex-exec": 0,
        }
        assert model.heartbeat_organ_distinctness == pytest.approx(0.4)
        assert model.heartbeat_smear == pytest.approx(0.12)
        assert model.heartbeat_smeared is False
        assert "dark_seats=orion-cortex-exec,orion-hub" in model.heartbeat_basis
        assert "mean_ratio" not in model.heartbeat_basis

    def test_missing_proprioception_still_populates_verdict(self) -> None:
        model = reduce_attention_self_model(
            None,
            _field_frame(),
            now=NOW,
            heartbeat_h1={"mean_ratio": 0.82, "verdict": "redundant", "tick_count": 1},
        )
        assert model.heartbeat_verdict == "redundant"
        assert model.heartbeat_dark_seats == []
        assert model.heartbeat_organ_fire_counts == {}
        assert model.heartbeat_organ_distinctness is None
        assert model.heartbeat_smear is None
        assert model.heartbeat_smeared is None
        assert "dark_seats=untracked" in model.heartbeat_basis

    def test_all_lit_seats_basis_says_none_not_untracked(self) -> None:
        model = reduce_attention_self_model(
            None,
            _field_frame(),
            now=NOW,
            heartbeat_h1={
                "mean_ratio": 0.9,
                "verdict": "mixed",
                "tick_count": 8,
                "dark_seats": [],
                "organ_fire_counts": {
                    "orion-hub": 2,
                    "orion-biometrics": 1,
                    "orion-cortex-exec": 3,
                    "orion-bus": 1,
                    "orion-cortex-orch": 1,
                },
            },
        )
        assert model.heartbeat_dark_seats == []
        assert "dark_seats=none" in model.heartbeat_basis

    def test_invalid_proprioception_does_not_block_verdict(self) -> None:
        model = reduce_attention_self_model(
            None,
            _field_frame(),
            now=NOW,
            heartbeat_h1={
                "mean_ratio": 0.7,
                "verdict": "mixed",
                "dark_seats": ["orion-hub", 12],
                "organ_fire_counts": "nope",
                "organ_distinctness": float("nan"),
                "smear": True,
                "smeared": "yes",
            },
        )
        assert model.heartbeat_verdict == "mixed"
        assert model.heartbeat_dark_seats == []
        assert model.heartbeat_organ_fire_counts == {}
        assert model.heartbeat_organ_distinctness is None
        assert model.heartbeat_smear is None
        assert model.heartbeat_smeared is None


def test_no_winner_broadcast_does_not_narrate_a_dispatch() -> None:
    """Used to read "Pure bottom-up dispatch: 'None' selected by salience alone"."""
    frame = AttentionFrameV1(generated_at=NOW)
    broadcast = AttentionBroadcastProjectionV1(
        generated_at=NOW, frame=frame, selected_action_type="none",
        selected_open_loop_id=None, attended_node_ids=[], dwell_ticks=0,
        coalition_stability_score=0.3,
    )
    model = reduce_attention_self_model(broadcast, _field_frame(), now=NOW)
    assert model.attention_reason == "bottom_up_salience"
    assert model.reason_narrative.startswith("No winner this tick")
    assert "'None'" not in model.reason_narrative


def test_no_winner_with_unreadable_sources_says_so() -> None:
    frame = AttentionFrameV1(
        generated_at=NOW,
        debug={"world_first": {"absent_sources": ["node:substrate.execution", "world:chat"]}},
    )
    broadcast = AttentionBroadcastProjectionV1(
        generated_at=NOW, frame=frame, selected_action_type="none",
        selected_open_loop_id=None, attended_node_ids=[], dwell_ticks=0,
        coalition_stability_score=0.3,
    )
    model = reduce_attention_self_model(broadcast, _field_frame(), now=NOW)
    assert "2 source(s) could not be read" in model.reason_narrative


def test_unread_source_mask_in_instrument_claim_matches_the_emitter() -> None:
    """The narrative_diversity claim in the sentience instruments manifest masks
    the unread-source list with `could not be read: [^)]*`. That regex only works
    while this emitter closes the list with ")". Bind them: two ticks with
    different unread sources (including more than the 4 named) must mask to the
    same shape, and the manifest must still carry the exact regex mirrored here.
    """
    import re
    from pathlib import Path

    import yaml

    manifest = Path(__file__).resolve().parents[3] / "orion" / "sentience_striving_program" / "instruments.yaml"
    doc = yaml.safe_load(manifest.read_text())
    sql = next(
        c["sql"]
        for inst in doc["instruments"]
        for c in inst.get("claims", [])
        if c["id"] == "narrative_diversity"
    )
    # Read every mask straight out of the claim's SQL, in the order Postgres
    # applies them (innermost regexp_replace first == first in the text), so
    # dropping, editing or reordering any mask in the YAML changes what this
    # test computes. SQL string literals double their quotes; undo that.
    lit = r"'((?:[^']|'')*)'"
    masks = [
        (pat.replace("''", "'"), rep.replace("''", "'"))
        for pat, rep in re.findall(lit + r",\s*" + lit + r",\s*'g'", sql)
    ]
    assert masks == [
        ("could not be read: [^)]*", "could not be read: <sources>"),
        ("'[^']*'", "<id>"),
        (r"[-+]?[0-9]+(\.[0-9]+)?", "#"),
    ]

    def shape(text: str) -> str:
        for pat, rep in masks:
            text = re.sub(pat, rep, text)
        return text

    def narrative(absent: list[str]) -> str:
        frame = AttentionFrameV1(generated_at=NOW, debug={"world_first": {"absent_sources": absent}})
        broadcast = AttentionBroadcastProjectionV1(
            generated_at=NOW, frame=frame, selected_action_type="none",
            selected_open_loop_id=None, attended_node_ids=[], dwell_ticks=0,
            coalition_stability_score=0.3,
        )
        return reduce_attention_self_model(broadcast, _field_frame(), now=NOW).reason_narrative

    a = narrative(["node:substrate.perception", "node:substrate.perception_walkway"])
    b = narrative(["world:chat", "node:x", "node:y", "node:z", "node:w"])
    assert "could not be read: " in a and "could not be read: " in b
    assert shape(a) == shape(b)
    assert "node:" not in shape(a) and "world:" not in shape(b)
    # The id and number masks must bite on this emitter too: the narrative
    # carries a coalition number, so masking must change the text.
    assert "#" in shape(a)
