"""Unit tests for PMI surprise weights, hub-cost traversal, and A2 acceptance checks."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import pytest

from orion.experience_graph.weights import (
    DEFAULT_HUB_NODES,
    EdgeRecord,
    ExperienceGraph,
    KIND_PRIORS,
    PMI_HISTORY_WINDOW_DAYS,
    PMI_MIN_COOCCURRENCE,
    PMI_RECENT_WINDOW_DAYS,
    STAGE_A_KIND_PRIORS,
    UPTAKE_TAKEN_UP,
    UPTAKE_UNKNOWN,
    compute_pair_weights,
    edge_weight,
    heldout_cite_ranking,
    hub_penalty,
    hub_refs_from_person_rows,
    isolated_node_report,
    load_hub_refs,
    pmi_lower_bound,
)
from orion.schemas.working_context import ORIGIN_BACKFILL, ORIGIN_EARNED

REPO_ROOT = Path(__file__).resolve().parents[3]
STAGE_A_PATH = REPO_ROOT / "services" / "orion-durable-runs" / "app" / "experience_graph.py"


class _FakeMappings:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def all(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def mappings(self) -> _FakeMappings:
        return _FakeMappings(self._rows)


class _FakeConn:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.calls: list[str] = []
        self._rows = rows

    def execute(self, stmt: Any, _params: Any = None) -> _FakeResult:
        self.calls.append(str(stmt))
        return _FakeResult(self._rows)


def _read_stage_a_kind_prior() -> dict[str, float]:
    tree = ast.parse(STAGE_A_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "KIND_PRIOR":
                    val = ast.literal_eval(node.value)
                    assert isinstance(val, dict)
                    return val
    raise AssertionError("KIND_PRIOR not found in Stage A experience_graph.py")


def test_kind_priors_align_with_stage_a_and_fail_closed_on_unknown_kind():
    stage_a_priors = _read_stage_a_kind_prior()
    assert STAGE_A_KIND_PRIORS == stage_a_priors
    for kind, val in stage_a_priors.items():
        assert KIND_PRIORS[kind] == val

    assert PMI_HISTORY_WINDOW_DAYS == 180
    assert PMI_RECENT_WINDOW_DAYS == 28

    # Unlisted edge kinds must fail closed instead of silently receiving 1.0
    with pytest.raises(ValueError, match="unknown edge kind"):
        edge_weight("unregistered_kind", pair_count=1, count_a=5, count_b=5, total_events=100)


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


def test_edge_record_uptake_defaults_to_unknown_and_is_counted_apart():
    # R25: edges loaded without an uptake column must default to UPTAKE_UNKNOWN, never silently known
    default_edge = EdgeRecord("chat_turn:t1", "referent:owl", "about", origin=ORIGIN_EARNED)
    none_edge = EdgeRecord("chat_turn:t2", "referent:owl", "about", origin=ORIGIN_EARNED, uptake=None)
    known_edge = EdgeRecord("chat_turn:t3", "referent:owl", "about", origin=ORIGIN_EARNED, uptake=UPTAKE_TAKEN_UP)

    assert default_edge.uptake == UPTAKE_UNKNOWN

    g_strict = ExperienceGraph([default_edge, none_edge, known_edge], exclude_uptake_unknown=True)
    assert g_strict.edge_count == 1
    assert g_strict.uptake_unknown_skipped == 2

    g_raw = ExperienceGraph([default_edge, none_edge, known_edge], exclude_uptake_unknown=False)
    assert g_raw.edge_count == 3
    assert g_raw.uptake_unknown_skipped == 0

    rep = isolated_node_report(["chat_turn:t1", "chat_turn:t2", "chat_turn:t3"], [default_edge, none_edge, known_edge])
    assert rep.total_experiences == 3
    assert rep.uptake_unknown_edges == 2
    assert rep.isolated_earned == 2  # t1 and t2 have unknown uptake -> not credited as connected
    assert rep.passed is False


def test_load_hub_refs_and_person_rows_expand_live_uuid_formats():
    live_rows = [
        {
            "person_id": "referent-b96fc90e-0f16-5e40-a3eb-9807cc38e968",
            "display_name": "Juniper",
            "role": "interlocutor",
            "status": "active",
        },
        {
            "person_id": "referent-cf46c536-83a6-5dcb-978a-8aac8bca8639",
            "display_name": "Orion",
            "role": "self",
            "status": "active",
        },
        {
            "person_id": "person-0123e9f0-b69d-5518-88c9-382355bc85f6",
            "display_name": "Gracie",
            "role": "other",
            "status": "active",
        },
        {
            "person_id": "person-99999999-0000-0000-0000-000000000000",
            "display_name": "Orion",
            "role": "self",
            "status": "not_a_person",
        },
    ]

    conn = _FakeConn(live_rows)
    hubs = load_hub_refs(conn)
    assert "FROM person" in conn.calls[0]

    # Live experience_edge double-prefix form, canonical person form, and bare R21 referent form
    assert "referent:referent-b96fc90e-0f16-5e40-a3eb-9807cc38e968" in hubs
    assert "person:referent-b96fc90e-0f16-5e40-a3eb-9807cc38e968" in hubs
    assert "referent:b96fc90e-0f16-5e40-a3eb-9807cc38e968" in hubs
    assert "referent:referent-cf46c536-83a6-5dcb-978a-8aac8bca8639" in hubs
    assert "person:referent-cf46c536-83a6-5dcb-978a-8aac8bca8639" in hubs
    assert "referent:cf46c536-83a6-5dcb-978a-8aac8bca8639" in hubs
    # Other people and inactive rows excluded
    assert "person:person-0123e9f0-b69d-5518-88c9-382355bc85f6" not in hubs
    assert "person:person-99999999-0000-0000-0000-000000000000" not in hubs

    # Also handles person-<uuid> hub rows when role is self/interlocutor
    person_uuid_hubs = hub_refs_from_person_rows(
        [{"person_id": "person-11111111-2222-3333-4444-555555555555", "display_name": "Juniper", "role": "interlocutor", "status": "active"}]
    )
    assert "person:person-11111111-2222-3333-4444-555555555555" in person_uuid_hubs
    assert "person:11111111-2222-3333-4444-555555555555" in person_uuid_hubs
    assert "referent:person-11111111-2222-3333-4444-555555555555" in person_uuid_hubs


def test_hub_penalty_routes_around_high_degree_hubs():
    # Two paths between start and goal:
    # 1) 2-hop path through high-degree live-UUID hub Orion (degree 50)
    # 2) 3-hop path through specific low-degree nodes (degree 2 each)
    orion_hub = "referent:referent-cf46c536-83a6-5dcb-978a-8aac8bca8639"
    edges = [
        EdgeRecord("dream_day:d1", orion_hub, "about", weight=1.0, uptake=UPTAKE_TAKEN_UP),
        EdgeRecord(orion_hub, "reading_turn:r1", "about", weight=1.0, uptake=UPTAKE_TAKEN_UP),
        EdgeRecord("dream_day:d1", "concept:owls", "about", weight=1.0, uptake=UPTAKE_TAKEN_UP),
        EdgeRecord("concept:owls", "referent:barn-owl", "same_concept", weight=1.0, uptake=UPTAKE_TAKEN_UP),
        EdgeRecord("referent:barn-owl", "reading_turn:r1", "about", weight=1.0, uptake=UPTAKE_TAKEN_UP),
    ]
    # Give Orion hub 48 other unrelated edges so its degree is 50
    edges += [
        EdgeRecord(orion_hub, f"chat_turn:bg{i}", "about", weight=1.0, uptake=UPTAKE_TAKEN_UP)
        for i in range(48)
    ]

    g = ExperienceGraph(edges)
    assert g.degree(orion_hub) == 50
    assert hub_penalty(50) == pytest.approx(math.log(50))
    assert hub_penalty(1) == 0.0

    # Without hub penalty (hub_alpha=0), the 2-hop hub path wins (cost 2.0 vs 3.0)
    no_pen = g.weighted_distance("dream_day:d1", "reading_turn:r1", hub_alpha=0.0)
    assert no_pen is not None
    assert no_pen.path == ("dream_day:d1", orion_hub, "reading_turn:r1")

    # With default hub penalty (hub_alpha=1.0):
    #   hub path cost = 1 + ln(50) + 1 ~= 5.91
    #   specific path cost = 1 + ln(2) + 1 + ln(2) + 1 ~= 4.39
    with_pen = g.weighted_distance("dream_day:d1", "reading_turn:r1", hub_alpha=1.0)
    assert with_pen is not None
    assert with_pen.path == ("dream_day:d1", "concept:owls", "referent:barn-owl", "reading_turn:r1")
    assert with_pen.hops == 3


def test_a2_three_hop_acceptance_check_without_live_uuid_orion_or_juniper_hubs():
    orion_ref = "referent:referent-cf46c536-83a6-5dcb-978a-8aac8bca8639"
    juniper_ref = "referent:referent-b96fc90e-0f16-5e40-a3eb-9807cc38e968"
    live_hubs = hub_refs_from_person_rows(
        [
            {"person_id": "referent-cf46c536-83a6-5dcb-978a-8aac8bca8639", "display_name": "Orion", "role": "self", "status": "active"},
            {"person_id": "referent-b96fc90e-0f16-5e40-a3eb-9807cc38e968", "display_name": "Juniper", "role": "interlocutor", "status": "active"},
        ]
    )

    subject_edges = [
        EdgeRecord("dream_day:2026-12-20", "memory_episode:m-baro", "cites", weight=1.0, uptake=UPTAKE_TAKEN_UP),
        EdgeRecord("memory_episode:m-baro", "referent:barometer", "about", weight=1.0, uptake=UPTAKE_TAKEN_UP),
        EdgeRecord("reading_turn:r-baro", "referent:barometer", "about", weight=1.0, uptake=UPTAKE_TAKEN_UP),
        EdgeRecord("curiosity_run:c-baro", "referent:barometer", "about", weight=1.0, uptake=UPTAKE_TAKEN_UP),
        # Also linked via real live-UUID Orion/Juniper hubs (must be excluded)
        EdgeRecord("dream_day:2026-12-20", orion_ref, "about", weight=2.0, uptake=UPTAKE_TAKEN_UP),
        EdgeRecord(orion_ref, "reading_turn:r-baro", "about", weight=2.0, uptake=UPTAKE_TAKEN_UP),
        EdgeRecord("curiosity_run:c-baro", juniper_ref, "about", weight=2.0, uptake=UPTAKE_TAKEN_UP),
        EdgeRecord(juniper_ref, "reading_turn:r-baro", "about", weight=2.0, uptake=UPTAKE_TAKEN_UP),
    ]
    g = ExperienceGraph(subject_edges)
    triplet = ("dream_day:2026-12-20", "reading_turn:r-baro", "curiosity_run:c-baro")
    rep = g.within_hops_excluding_hubs(triplet, max_hops=3, hub_nodes=live_hubs)
    assert rep.passed is True
    assert rep.refs_count == 3
    assert rep.pairs_checked == 3
    assert rep.pairs_within_hops == 3
    assert rep.matched_hubs_in_graph == 2

    # If ONLY connected through live-UUID Orion/Juniper hubs, the check MUST fail.
    hub_only = ExperienceGraph(
        [
            EdgeRecord("dream_day:2026-12-20", orion_ref, "about", weight=2.0, uptake=UPTAKE_TAKEN_UP),
            EdgeRecord(orion_ref, "reading_turn:r-baro", "about", weight=2.0, uptake=UPTAKE_TAKEN_UP),
            EdgeRecord(orion_ref, "curiosity_run:c-baro", "about", weight=2.0, uptake=UPTAKE_TAKEN_UP),
        ]
    )
    fail_rep = hub_only.within_hops_excluding_hubs(triplet, max_hops=3, hub_nodes=live_hubs)
    assert fail_rep.passed is False
    assert fail_rep.pairs_checked == 3
    assert fail_rep.pairs_within_hops == 0
    assert fail_rep.matched_hubs_in_graph == 1

    # Calling with default legacy slugs against a live-UUID graph warns clearly that 0 hubs matched
    with pytest.warns(UserWarning, match="DEFAULT_HUB_NODES matched 0 nodes"):
        warn_rep = hub_only.within_hops_excluding_hubs(triplet, max_hops=3)
    assert warn_rep.matched_hubs_in_graph == 0

    # Calling with an explicitly-passed EMPTY hub set (e.g. load_hub_refs after person.role drift)
    # MUST fail closed on a non-empty graph unless allow_empty_hubs=True is set explicitly.
    with pytest.warns(UserWarning, match="hub_nodes is empty"):
        empty_hub_rep = hub_only.within_hops_excluding_hubs(triplet, max_hops=3, hub_nodes=frozenset())
    assert empty_hub_rep.passed is False
    assert empty_hub_rep.reason == "empty_hub_set"
    assert empty_hub_rep.excluded_hubs_count == 0
    assert empty_hub_rep.matched_hubs_in_graph == 0

    opt_in_rep = hub_only.within_hops_excluding_hubs(
        triplet, max_hops=3, hub_nodes=frozenset(), allow_empty_hubs=True
    )
    assert opt_in_rep.passed is True

    # Explicitly-passed non-empty hub_nodes matching 0 graph nodes also warns (no silent drift)
    with pytest.warns(UserWarning, match="hub_nodes matched 0 nodes"):
        drift_rep = hub_only.within_hops_excluding_hubs(triplet, max_hops=3, hub_nodes={"referent:missing"})
    assert drift_rep.matched_hubs_in_graph == 0

    # Excluded nodes also reject start == goal
    assert g.weighted_distance(orion_ref, orion_ref, excluded_nodes=live_hubs) is None
    assert g.weighted_distance("dream_day:2026-12-20", "dream_day:2026-12-20", excluded_nodes=live_hubs).hops == 0


def test_acceptance_reports_fail_closed_on_empty_inputs():
    iso_empty = isolated_node_report([], [])
    assert iso_empty.passed is False
    assert iso_empty.total_experiences == 0
    assert iso_empty.reason == "empty_input"

    g = ExperienceGraph([])
    hop_empty = g.within_hops_excluding_hubs([], hub_nodes=DEFAULT_HUB_NODES)
    assert hop_empty.passed is False
    assert hop_empty.refs_count == 0
    assert hop_empty.pairs_checked == 0
    assert hop_empty.reason == "insufficient_refs"

    hop_single = g.within_hops_excluding_hubs(["dream_day:d1"], hub_nodes=DEFAULT_HUB_NODES)
    assert hop_single.passed is False
    assert hop_single.refs_count == 1
    assert hop_single.pairs_checked == 0
    assert hop_single.reason == "insufficient_refs"

    rank_empty = heldout_cite_ranking(g, [], [])
    assert rank_empty.passed is False
    assert rank_empty.heldout_count == 0
    assert rank_empty.shuffled_count == 0
    assert rank_empty.reason == "empty_input"


def test_max_hops_does_not_get_shadowed_by_cheaper_longer_path():
    # Path A: start -> m1 -> m2 -> goal (3 hops, very cheap because weight=10)
    # Path B: start -> x -> goal (2 hops, more expensive because weight=0.5)
    g = ExperienceGraph(
        [
            EdgeRecord("start:1", "m:1", "cites", weight=10.0, uptake=UPTAKE_TAKEN_UP),
            EdgeRecord("m:1", "m:2", "cites", weight=10.0, uptake=UPTAKE_TAKEN_UP),
            EdgeRecord("m:2", "goal:1", "cites", weight=10.0, uptake=UPTAKE_TAKEN_UP),
            EdgeRecord("start:1", "x:1", "cites", weight=0.5, uptake=UPTAKE_TAKEN_UP),
            EdgeRecord("x:1", "goal:1", "cites", weight=0.5, uptake=UPTAKE_TAKEN_UP),
        ]
    )
    bounded = g.weighted_distance("start:1", "goal:1", max_hops=2, hub_alpha=0.0)
    assert bounded is not None
    assert bounded.hops == 2
    assert bounded.path == ("start:1", "x:1", "goal:1")


def test_isolated_node_report_separates_earned_all_and_uptake_unknown():
    experiences = [f"chat_turn:t{i}" for i in range(10)]
    edges = [
        # 8 experiences connected by earned edges with known uptake
        *[
            EdgeRecord(f"chat_turn:t{i}", "referent:topic", "about", origin=ORIGIN_EARNED, uptake=UPTAKE_TAKEN_UP)
            for i in range(8)
        ],
        # 9th connected ONLY by backfill (counts in all-edges, NOT earned -> R19/R26)
        EdgeRecord("chat_turn:t8", "referent:topic", "about", origin=ORIGIN_BACKFILL + "memory", uptake=UPTAKE_TAKEN_UP),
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

    # Now add earned edges with known uptake for t8 and t9 -> 0% earned isolated -> passes (< 10%)
    edges_pass = edges + [
        EdgeRecord("chat_turn:t8", "referent:topic2", "about", origin=ORIGIN_EARNED, uptake=UPTAKE_TAKEN_UP),
        EdgeRecord("chat_turn:t9", "referent:topic2", "about", origin=ORIGIN_EARNED, uptake=UPTAKE_TAKEN_UP),
    ]
    rep_pass = isolated_node_report(experiences, edges_pass, max_isolated_share=0.10)
    assert rep_pass.isolated_earned == 0
    assert rep_pass.isolated_earned_share == 0.0
    assert rep_pass.passed is True
    assert rep_pass.reason is None


def test_heldout_cite_ranking_beats_time_shuffled_pairs():
    # Two clusters: topic A (a1..a3) and topic B (b1..b3)
    g = ExperienceGraph(
        [
            EdgeRecord("chat_turn:a1", "referent:alpha", "about", weight=2.0, uptake=UPTAKE_TAKEN_UP),
            EdgeRecord("chat_turn:a2", "referent:alpha", "about", weight=2.0, uptake=UPTAKE_TAKEN_UP),
            EdgeRecord("reading_turn:a3", "referent:alpha", "about", weight=2.0, uptake=UPTAKE_TAKEN_UP),
            EdgeRecord("chat_turn:b1", "referent:beta", "about", weight=2.0, uptake=UPTAKE_TAKEN_UP),
            EdgeRecord("chat_turn:b2", "referent:beta", "about", weight=2.0, uptake=UPTAKE_TAKEN_UP),
            EdgeRecord("reading_turn:b3", "referent:beta", "about", weight=2.0, uptake=UPTAKE_TAKEN_UP),
            # Weak bridge between clusters
            EdgeRecord("referent:alpha", "referent:beta", "followed", weight=0.2, uptake=UPTAKE_TAKEN_UP),
        ]
    )
    heldout = [("chat_turn:a1", "reading_turn:a3"), ("chat_turn:b1", "reading_turn:b3")]
    shuffled = [("chat_turn:a1", "reading_turn:b3"), ("chat_turn:b1", "reading_turn:a3")]

    report = heldout_cite_ranking(g, heldout, shuffled)
    assert report.passed is True
    assert report.reason is None
    assert report.auc == pytest.approx(1.0)
    assert report.heldout_median_distance < report.shuffled_median_distance
