"""Layer 1 V2 publish path: no BH gate, top 50 by P(real), claim_kind=observed_lead."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from orion.schemas.causal_geometry import CAUSAL_GEOMETRY_CLAIM_OBSERVED_LEAD
from orion.substrate.causal_geometry_engine import (
    DirectionResult,
    PairResult,
    _apply_fdr_correction,
    _assign_bh_qvalues,
    build_edges,
    build_edges_v2,
    compute_pairwise_results,
    p_real_from_pvalue,
)

NOW = datetime(2026, 12, 6, tzinfo=timezone.utc)


def _pair(a: str, b: str, p: float, r: float = 0.4, n: int = 80) -> PairResult:
    result = PairResult(a, b, n_lag0=n)
    xs = np.ones(n)
    ys = np.ones(n) * r
    result.winner = DirectionResult(a, b, 0, r, n, xs, ys)
    result.p_value = p
    return result


def test_p_real_from_pvalue_is_one_minus_p() -> None:
    assert p_real_from_pvalue(0.0) == 1.0
    assert p_real_from_pvalue(0.25) == 0.75
    assert p_real_from_pvalue(1.0) == 0.0


def test_build_edges_v2_publishes_pairs_bh_would_drop() -> None:
    results = [_pair("body:cpu", "mind:turns", p=0.4, r=0.2)]
    v2 = build_edges_v2(results, window_start=NOW, window_end=NOW, top_n=50)
    assert len(v2) == 1
    assert v2[0].significance == 0.6
    assert v2[0].claim_kind == CAUSAL_GEOMETRY_CLAIM_OBSERVED_LEAD

    fdr_copy = [_pair("body:cpu", "mind:turns", p=0.4, r=0.2)]
    _apply_fdr_correction(fdr_copy, alpha=0.05)
    v1 = build_edges(fdr_copy, window_start=NOW, window_end=NOW)
    assert v1 == []


def test_build_edges_v2_top50_sorted_by_p_real_no_bh() -> None:
    results = [_pair(f"a{i}", f"b{i}", p=0.5 + i * 0.001, r=0.1) for i in range(60)]
    results.append(_pair("body:cpu", "mind:turns", p=1e-6, r=0.9))
    edges = build_edges_v2(results, window_start=NOW, window_end=NOW, top_n=50)
    assert len(edges) == 50
    assert edges[0].source_id == "body:cpu"
    assert edges[0].target_id == "mind:turns"
    assert edges[0].claim_kind == CAUSAL_GEOMETRY_CLAIM_OBSERVED_LEAD
    assert edges[0].significance == p_real_from_pvalue(1e-6)
    p_reals = [e.significance for e in edges]
    assert p_reals == sorted(p_reals, reverse=True)
    assert all(e.claim_kind == CAUSAL_GEOMETRY_CLAIM_OBSERVED_LEAD for e in edges)
    assert all(e.bh_q is not None and 0.0 <= e.bh_q <= 1.0 for e in edges)


def test_assign_bh_qvalues_stays_in_unit_interval() -> None:
    results = [_pair("a", "b", p=0.001), _pair("c", "d", p=0.04), _pair("e", "f", p=0.9)]
    _assign_bh_qvalues(results)
    assert all(r.bh_q is not None and 0.0 <= r.bh_q <= 1.0 for r in results)
    by_p = sorted(results, key=lambda r: r.p_value)
    assert by_p[0].bh_q <= by_p[-1].bh_q


def test_pairwise_deadline_in_the_past_returns_no_pairs() -> None:
    import time

    buckets = {f"c{i}": {j: float(j) for j in range(40)} for i in range(6)}
    planned = 6 * 5 // 2
    results = compute_pairwise_results(buckets, min_samples=30, deadline_monotonic=time.monotonic() - 1)
    assert len(results) < planned
