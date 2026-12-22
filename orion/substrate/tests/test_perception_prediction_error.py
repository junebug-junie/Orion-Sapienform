"""Unit tests for the camera raw frame-change magnitude (``1 - cos`` against the
stream's embedding EWMA). The clipped-z ``score`` stage was deleted in PE retire
step 5b (issue #3851); ``score`` is always ``None`` and ``raw_surprise`` is the
input to camera scene change stage 1.
"""

from __future__ import annotations

import math

from orion.substrate.prediction_error import (
    PerceptionEmbeddingBaseline,
    _DomainEwmaBaseline,
    perception_prediction_error,
)


def test_cold_start_seeds_baseline_and_reports_no_raw() -> None:
    baseline = PerceptionEmbeddingBaseline()
    result = perception_prediction_error([1.0, 0.0], baseline)
    assert result.score is None
    assert result.raw_surprise is None
    assert result.baseline.embedding_ewma == (1.0, 0.0)
    assert result.baseline.n == 1


def test_empty_embedding_reports_no_raw_and_leaves_baseline_untouched() -> None:
    baseline = PerceptionEmbeddingBaseline(embedding_ewma=(1.0, 0.0), n=3)
    result = perception_prediction_error([], baseline)
    assert result.score is None
    assert result.raw_surprise is None
    assert result.baseline is baseline


def test_identical_embedding_is_zero_raw_surprise() -> None:
    baseline = PerceptionEmbeddingBaseline(embedding_ewma=(1.0, 0.0), n=1)
    result = perception_prediction_error([1.0, 0.0], baseline)
    assert result.score is None
    assert result.raw_surprise == 0.0
    assert result.baseline.embedding_ewma == (1.0, 0.0)
    assert result.baseline.n == 2
    # surprise EWMA is frozen (z-score stage deleted); not updated from raw.
    assert result.baseline.surprise == baseline.surprise


def test_orthogonal_embedding_is_maximal_raw_surprise() -> None:
    baseline = PerceptionEmbeddingBaseline(embedding_ewma=(1.0, 0.0), n=1)
    result = perception_prediction_error([0.0, 1.0], baseline)
    assert result.score is None
    assert result.raw_surprise == 1.0
    assert result.baseline.embedding_ewma == (0.8, 0.2)
    assert result.baseline.n == 2


def test_45_degree_embedding_gives_hand_computed_partial_raw_surprise() -> None:
    cos = math.cos(math.pi / 4)
    embedding = (cos, math.sqrt(1.0 - cos * cos))
    baseline = PerceptionEmbeddingBaseline(embedding_ewma=(1.0, 0.0), n=1)
    result = perception_prediction_error(list(embedding), baseline)
    assert result.score is None
    assert abs(result.raw_surprise - (1.0 - cos)) < 1e-12


def test_dimension_mismatch_reseeds_baseline_and_reports_no_raw() -> None:
    baseline = PerceptionEmbeddingBaseline(embedding_ewma=(1.0, 0.0), n=5)
    result = perception_prediction_error([1.0, 0.0, 0.0], baseline)
    assert result.score is None
    assert result.raw_surprise is None
    assert result.baseline.embedding_ewma == (1.0, 0.0, 0.0)
    assert result.baseline.n == 1


def test_dimension_mismatch_drops_stale_surprise_calibration() -> None:
    warm = PerceptionEmbeddingBaseline(
        embedding_ewma=(1.0, 0.0),
        n=500,
        surprise=_DomainEwmaBaseline(ewma=0.1, variance=0.002, n=499),
    )
    result = perception_prediction_error([1.0, 0.0, 0.0], warm)
    assert result.score is None
    assert result.baseline.surprise == _DomainEwmaBaseline()


def test_zero_vector_against_real_baseline_reports_no_raw_and_no_mutation() -> None:
    baseline = PerceptionEmbeddingBaseline(embedding_ewma=(1.0, 0.0), n=4)
    result = perception_prediction_error([0.0, 0.0], baseline)
    assert result.score is None
    assert result.raw_surprise is None
    assert result.baseline is baseline


def test_zero_vector_at_cold_start_does_not_seed_a_degenerate_baseline() -> None:
    baseline = PerceptionEmbeddingBaseline()
    result = perception_prediction_error([0.0, 0.0], baseline)
    assert result.baseline is baseline
    assert result.baseline.n == 0
    second = perception_prediction_error([1.0, 0.0], result.baseline)
    assert second.baseline.embedding_ewma == (1.0, 0.0)
    assert second.baseline.n == 1


def test_raw_surprise_never_exceeds_one_or_drops_below_zero() -> None:
    baseline = PerceptionEmbeddingBaseline(embedding_ewma=(1.0, 0.0), n=1)
    result = perception_prediction_error([-1.0, 0.0], baseline)
    assert result.raw_surprise == 1.0


def test_baseline_json_round_trip() -> None:
    baseline = PerceptionEmbeddingBaseline(embedding_ewma=(0.8, 0.2, -0.1), n=7)
    restored = PerceptionEmbeddingBaseline.from_json_dict(baseline.to_json_dict())
    assert restored == baseline


def test_baseline_json_round_trip_includes_scalar_surprise_fields() -> None:
    baseline = PerceptionEmbeddingBaseline(
        embedding_ewma=(0.8, 0.2, -0.1),
        n=7,
        surprise=_DomainEwmaBaseline(ewma=0.042, variance=0.0013, n=6),
    )
    restored = PerceptionEmbeddingBaseline.from_json_dict(baseline.to_json_dict())
    assert restored == baseline


def test_baseline_from_json_dict_tolerates_missing_scalar_surprise_key() -> None:
    restored = PerceptionEmbeddingBaseline.from_json_dict(
        {"embedding_ewma": [1.0, 0.0], "n": 3}
    )
    assert restored == PerceptionEmbeddingBaseline(embedding_ewma=(1.0, 0.0), n=3)


def test_baseline_from_json_dict_tolerates_malformed_payload() -> None:
    assert PerceptionEmbeddingBaseline.from_json_dict({}) == PerceptionEmbeddingBaseline()
    assert PerceptionEmbeddingBaseline.from_json_dict(
        {"embedding_ewma": "not-a-list", "n": "not-an-int"}
    ) == PerceptionEmbeddingBaseline()


def test_raw_surprise_is_none_when_no_comparison_happens() -> None:
    cold = PerceptionEmbeddingBaseline()
    assert perception_prediction_error([1.0, 0.0], cold).raw_surprise is None
    assert perception_prediction_error([], cold).raw_surprise is None
    warm = PerceptionEmbeddingBaseline(embedding_ewma=(1.0, 0.0, 0.0), n=3)
    assert perception_prediction_error([1.0, 0.0], warm).raw_surprise is None


def test_clipped_z_score_constants_are_gone() -> None:
    import orion.substrate.prediction_error as pe

    assert not hasattr(pe, "_PERCEPTION_PREDICTION_ERROR_MIN_VARIANCE")
    assert not hasattr(pe, "_PERCEPTION_PREDICTION_ERROR_ZSCORE_SATURATION")
