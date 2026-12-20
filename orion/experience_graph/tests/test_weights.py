"""Unit tests for PMI surprise weights, hub-cost traversal, and A2 acceptance checks."""

from __future__ import annotations

import math
import pytest

from orion.experience_graph.weights import (
    DEFAULT_HUB_NODES,
    EdgeRecord,
    ExperienceGraph,
    KIND_PRIORS,
    PMI_MIN_COOCCURRENCE,
    UPTAKE_UNKNOWN,
    compute_pair_weights,
    edge_weight,
    heldout_cite_ranking,
    hub_penalty,
    isolated_node_report,
    pmi_lower_bound,
)
from orion.schemas.working_context import ORIGIN_BACKFILL, ORIGIN_EARNED


def test_edge_weight_uses_prior_below_5_and_pmi_at_or_above_5():
    # Below 5 co-occurrences -> falls back to kind prior (R19)
    for k in range(PMI_MIN_COOCCURRENCE):
        w, basis = edge_weight("cites", pair_count=k, count_a=10, count_b=10, total_events=1000)
        assert basis == "prior"
        assert w == KIND_PRIORS["cites"]

    w_follow, basis_f = edge_weight("followed", pair_count=4, count_a=10, count_b=10, total_events=1000)
    assert basis_f == "prior" and w_follow == KIND_PRIORS["followed"]

    # At >= 5 co-occurrences -> uses PMI lower bound
    w_pmi, basis_pmi = edge_weight("cites", pair_count=10, count_a=12, count_b=12, total_events=1000)
    assert basis_pmi == "pmi"
    assert w_pmi == pytest.approx(pmi_lower_bound(10, 12, 12, 1000))
    assert w_pmi > 1.0  # strong specific association


def test_pmi_penalizes_ubiquitous_hubs_and_rare_pair_uncertainty():
    # Specific pair vs hub pair with identical pair_count=10
    specific = pmi_lower_bound(pair_count=10, count_a=12, count_b=12, total_events=1000)
    hub_pair = pmi_lower_bound(pair_count=10, count_a=900, count_b=12, total_events=1000)
    assert specific > hub_pair
    assert hub_pair < 0.0  # less co-occurrence than chance once hub frequency is accounted for

    # Clamped to strictly positive min_weight so 1 / weight stays finite
    w_hub, basis = edge_weight("about", pair_count=10, count_a=900, count_b=12, total_events=1000, min_weight=0.05)
    assert basis == "pmi"
    assert w_hub == pytest.approx(0.05)

    # Higher support at the same PMI ratio yields tighter lower bound (higher weight)
    low_support = pmi_lower_bound(pair_count=5, count_a=5, count_b=5, total_events=500)
    high_support = pmi_lower_bound(pair_count=50, count_a=50, count_b=50, total_events=5000)
    assert high_support > low_support


def test_compute_pair_weights_reweights_repeated_pairs_and_skips_self_loops():
    edges = [
        EdgeRecord("concept:a", "concept:b", "about"),
        EdgeRecord("concept:a", "concept:b", "about"),
        EdgeRecord("concept:a", "concept:b", "about"),
        EdgeRecord("concept:a", "concept:b", "about"),
        EdgeRecord("concept:b", "concept:a", "about"),  # 5th co-occurrence (unordered)
        EdgeRecord("concept:c", "concept:d", "followed"),  # only 1 co-occurrence -> prior
        EdgeRecord("concept:self", "concept:self", "about"),  # self-loop skipped
    ]
    # Add background events so PMI is meaningfully positive for the 5x pair
    edges += [EdgeRecord(f"chat_turn:t{i}", f"concept:bg{i}", "about") for i in range(100)]

    weighted = compute_pair_weights(edges)
    assert len(weighted) == len(edges) - 1

    ab_entries = [(e, b) for e, b in weighted if {e.from_ref, e.to_ref} == {"concept:a", "concept:b"}]
    assert len(ab_entries) == 5
    assert all(b == "pmi" and e.weight > 1.0 for e, b in ab_entries)

    cd_entries = [(e, b) for e, b in weighted if {e.from_ref, e.to_ref} == {"concept:c", "concept:d"}]
    assert len(cd_entries) == 1
    assert cd_entries[0][1] == "prior"
    assert cd_entries[0][0].weight == KIND_PRIORS["followed"]


def test_hub_penalty_routes_around_high_degree_hubs():
    # Two paths between start and goal:
    # 1) 2-hop path through high-degree hub "person:orion" (degree 50)
    # 2) 3-hop path through specific low-degree nodes (degree 2 each)
    edges = [
        EdgeRecord("dream_day:d1", "person:orion", "about", weight=1.0),
        EdgeRecord("person:orion", "reading_turn:r1", "about", weight=1.0),
        EdgeRecord("dream_day:d1", "concept:owls", "about", weight=1.0),
        EdgeRecord("concept:owls", "referent:barn-owl", "same_concept", weight=1.0),
        EdgeRecord("referent:barn-owl", "reading_turn:r1", "about", weight=1.0),
    ]
    # Give person:orion 48 other unrelated edges so its degree is 50
    edges += [EdgeRecord("person:orion", f"chat_turn:bg{i}", "about", weight=1.0) for i in range(48)]

    g = ExperienceGraph(edges)
    assert g.degree("person:orion") == 50
    assert hub_penalty(50) == pytest.approx(math.log(50))
    assert hub_penalty(1) == 0.0

    # Without hub penalty (hub_alpha=0), the 2-hop hub path wins (cost 2.0 vs 3.0)
    no_pen = g.weighted_distance("dream_day:d1", "reading_turn:r1", hub_alpha=0.0)
    assert no_pen is not None
    assert no_pen.path == ("dream_day:d1", "person:orion", "reading_turn:r1")

    # With default hub penalty (hub_alpha=1.0):
    #   hub path cost = 1 + ln(50) + 1 ~= 5.91
    #   specific path cost = 1 + ln(2) + 1 + ln(2) + 1 ~= 4.39
    with_pen = g.weighted_distance("dream_day:d1", "reading_turn:r1", hub_alpha=1.0)
    assert with_pen is not None
    assert with_pen.path == ("dream_day:d1", "concept:owls", "referent:barn-owl", "reading_turn:r1")
    assert with_pen.hops == 3


def test_a2_three_hop_acceptance_check_without_orion_or_juniper_hubs():
    # A dream, a read, and a curiosity finding about the same subject ("barometer")
    # connected via subject nodes within <= 3 hops without touching Orion or Juniper.
    subject_edges = [
        EdgeRecord("dream_day:2026-12-20", "memory_episode:m-baro", "cites", weight=1.0),
        EdgeRecord("memory_episode:m-baro", "referent:barometer", "about", weight=1.0),
        EdgeRecord("reading_turn:r-baro", "referent:barometer", "about", weight=1.0),
        EdgeRecord("curiosity_run:c-baro", "referent:barometer", "about", weight=1.0),
        # Also linked via Orion/Juniper hubs (must be ignored by exclusion)
        EdgeRecord("dream_day:2026-12-20", "person:orion", "about", weight=2.0),
        EdgeRecord("person:orion", "reading_turn:r-baro", "about", weight=2.0),
        EdgeRecord("curiosity_run:c-baro", "person:juniper", "about", weight=2.0),
        EdgeRecord("person:juniper", "reading_turn:r-baro", "about", weight=2.0),
    ]
    g = ExperienceGraph(subject_edges)
    triplet = ("dream_day:2026-12-20", "reading_turn:r-baro", "curiosity_run:c-baro")
    assert g.within_hops_excluding_hubs(triplet, max_hops=3, excluded_hubs=DEFAULT_HUB_NODES) is True

    # If ONLY connected through Orion/Juniper hubs, the check MUST fail.
    hub_only = ExperienceGraph(
        [
            EdgeRecord("dream_day:2026-12-20", "person:orion", "about", weight=2.0),
            EdgeRecord("person:orion", "reading_turn:r-baro", "about", weight=2.0),
            EdgeRecord("person:orion", "curiosity_run:c-baro", "about", weight=2.0),
        ]
    )
    assert hub_only.within_hops_excluding_hubs(triplet, max_hops=3, excluded_hubs=DEFAULT_HUB_NODES) is False

    # Review fix: excluded_nodes must also reject start == goal when that node is excluded
    assert g.weighted_distance("person:orion", "person:orion", excluded_nodes=DEFAULT_HUB_NODES) is None
    assert g.weighted_distance("dream_day:2026-12-20", "dream_day:2026-12-20", excluded_nodes=DEFAULT_HUB_NODES).hops == 0


def test_max_hops_does_not_get_shadowed_by_cheaper_longer_path():
    # Path A: start -> m1 -> m2 -> goal (3 hops, very cheap because weight=10)
    # Path B: start -> x -> goal (2 hops, more expensive because weight=0.5)
    g = ExperienceGraph(
        [
            EdgeRecord("start:1", "m:1", "cites", weight=10.0),
            EdgeRecord("m:1", "m:2", "cites", weight=10.0),
            EdgeRecord("m:2", "goal:1", "cites", weight=10.0),
            EdgeRecord("start:1", "x:1", "cites", weight=0.5),
            EdgeRecord("x:1", "goal:1", "cites", weight=0.5),
        ]
    )
    bounded = g.weighted_distance("start:1", "goal:1", max_hops=2, hub_alpha=0.0)
    assert bounded is not None
    assert bounded.hops == 2
    assert bounded.path == ("start:1", "x:1", "goal:1")


def test_isolated_node_report_separates_earned_all_and_uptake_unknown():
    experiences = [f"chat_turn:t{i}" for i in range(10)]
    edges = [
        # 8 experiences connected by earned edges
        *[EdgeRecord(f"chat_turn:t{i}", "referent:topic", "about", origin=ORIGIN_EARNED) for i in range(8)],
        # 9th connected ONLY by backfill (counts in all-edges, NOT earned -> R19/R26)
        EdgeRecord("chat_turn:t8", "referent:topic", "about", origin=ORIGIN_BACKFILL + "memory"),
        # 10th has only an uptake_unknown edge -> counted apart, connects neither (R25)
        EdgeRecord("chat_turn:t9", "referent:topic", "cites", origin=ORIGIN_EARNED, uptake=UPTAKE_UNKNOWN),
    ]

    rep = isolated_node_report(experiences, edges, max_isolated_share=0.10)
    assert rep.total_experiences == 10
    assert rep.isolated_earned == 2  # t8 (backfill-only) and t9 (uptake_unknown)
    assert rep.isolated_earned_share == pytest.approx(0.20)
    assert rep.isolated_all == 1  # t9 only
    assert rep.isolated_all_share == pytest.approx(0.10)
    assert rep.uptake_unknown_edges == 1
    assert rep.passed is False  # 0.20 >= 0.10 (earned-only decides pass/fail)

    # Now add earned edges for t8 and t9 -> 0% earned isolated -> passes (< 10%)
    edges_pass = edges + [
        EdgeRecord("chat_turn:t8", "referent:topic2", "about", origin=ORIGIN_EARNED),
        EdgeRecord("chat_turn:t9", "referent:topic2", "about", origin=ORIGIN_EARNED),
    ]
    rep_pass = isolated_node_report(experiences, edges_pass, max_isolated_share=0.10)
    assert rep_pass.isolated_earned == 0
    assert rep_pass.isolated_earned_share == 0.0
    assert rep_pass.passed is True


def test_heldout_cite_ranking_beats_time_shuffled_pairs():
    # Two clusters: topic A (a1..a3) and topic B (b1..b3)
    g = ExperienceGraph(
        [
            EdgeRecord("chat_turn:a1", "referent:alpha", "about", weight=2.0),
            EdgeRecord("chat_turn:a2", "referent:alpha", "about", weight=2.0),
            EdgeRecord("reading_turn:a3", "referent:alpha", "about", weight=2.0),
            EdgeRecord("chat_turn:b1", "referent:beta", "about", weight=2.0),
            EdgeRecord("chat_turn:b2", "referent:beta", "about", weight=2.0),
            EdgeRecord("reading_turn:b3", "referent:beta", "about", weight=2.0),
            # Weak bridge between clusters
            EdgeRecord("referent:alpha", "referent:beta", "followed", weight=0.2),
        ]
    )
    heldout = [("chat_turn:a1", "reading_turn:a3"), ("chat_turn:b1", "reading_turn:b3")]
    shuffled = [("chat_turn:a1", "reading_turn:b3"), ("chat_turn:b1", "reading_turn:a3")]

    report = heldout_cite_ranking(g, heldout, shuffled)
    assert report.passed is True
    assert report.auc == pytest.approx(1.0)
    assert report.heldout_median_distance < report.shuffled_median_distance
