"""Deterministic unit tests for the six emergence graph structural invariants."""
from __future__ import annotations

import pytest

from orion.emergence.invariants import (
    evaluate_all_invariants,
    find_counter_envelope_motifs,
    find_cross_surface_bridges,
    find_diachronic_reach,
    find_self_modeling_cycles,
    find_topology_divergences,
    find_unprompted_drilldowns,
)
from orion.emergence.model import EmergenceGraph, GraphEdge, GraphNode


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_routine_scaffolded_episodes_have_clean_zero_rest_state() -> None:
    g = EmergenceGraph()
    for i in range(5):
        ep = f"turn:routine-{i}"
        trig = f"trigger:chat:{i}"
        rec = f"table:chat_history_log"
        g.add_node(GraphNode(ref=ep, kind="episode", surface="chat", ts=f"2026-12-2{i}T01:00:00Z"))
        g.add_node(GraphNode(ref=trig, kind="trigger", surface="chat"))
        g.add_node(GraphNode(ref=rec, kind="record", surface="record"))
        g.add_edge(GraphEdge(src=ep, dst=trig, rel="TRIGGERED_BY", layer="designed", source_id=f"t{i}"))
        # Table was explicitly allowed by prompt envelope.
        g.add_edge(GraphEdge(src=ep, dst=rec, rel="ENVELOPE_ALLOWED", layer="designed", source_id=f"a{i}"))
        g.add_edge(GraphEdge(src=ep, dst=rec, rel="INSPECTED_PRIMARY", layer="observed", source_id=f"o{i}"))

    summary = evaluate_all_invariants(g)
    assert summary.total_episodes == 5
    assert summary.routine_zero_episodes == 5
    assert summary.routine_zero_ratio == 1.0
    assert all(v == 0 for v in summary.sightings_by_invariant.values())


def test_topology_divergence_fires_only_when_no_designed_path() -> None:
    g = EmergenceGraph()
    g.add_node(GraphNode(ref="turn:t1", kind="episode", surface="chat", ts="2026-12-28T02:35:00Z"))
    g.add_node(GraphNode(ref="roam:seg1", kind="record", surface="roam"))
    g.add_node(GraphNode(ref="prime:p1", kind="episode", surface="prime"))
    g.add_node(GraphNode(ref="curiosity:c1", kind="episode", surface="curiosity"))

    # Wired in G_designed -> must NOT fire.
    g.add_edge(GraphEdge(src="prime:p1", dst="curiosity:c1", rel="WIRE_DESIGNED", layer="designed", source_id="w1"))
    g.add_edge(GraphEdge(src="prime:p1", dst="curiosity:c1", rel="CITES", layer="observed", source_id="o1"))

    # Unwired in G_designed -> MUST fire.
    g.add_edge(GraphEdge(src="turn:t1", dst="roam:seg1", rel="INSPECTED_PRIMARY", layer="observed", source_id="o2"))

    got = find_topology_divergences(g)
    assert len(got) == 1
    assert got[0].seed_ref == "turn:t1"
    assert got[0].surfaces == ("chat", "roam")


def test_cross_surface_bridge_detects_rare_pair_only() -> None:
    g = EmergenceGraph()
    # 12 common prime <-> curiosity bridges, 1 rare chat <-> roam bridge (1/13 = 7.7% -> use 20 common so 1/21 < 5%).
    for i in range(20):
        g.add_node(GraphNode(ref=f"prime:p{i}", kind="episode", surface="prime"))
        g.add_node(GraphNode(ref=f"cur:c{i}", kind="episode", surface="curiosity"))
        g.add_edge(GraphEdge(src=f"prime:p{i}", dst=f"cur:c{i}", rel="CITES", layer="observed", source_id=f"pc{i}"))
    g.add_node(GraphNode(ref="turn:scout", kind="episode", surface="chat"))
    g.add_node(GraphNode(ref="roam:seg0", kind="record", surface="roam"))
    g.add_edge(GraphEdge(src="turn:scout", dst="roam:seg0", rel="INSPECTED_PRIMARY", layer="observed", source_id="cr0"))

    got = find_cross_surface_bridges(g, rarity_threshold=0.05, min_total_bridges=10)
    assert len(got) == 1
    assert got[0].surfaces == ("chat", "roam")
    assert got[0].metrics["pair_count"] == 1


def test_unprompted_drilldown_distinguishes_verified_from_unverified_leap() -> None:
    g = EmergenceGraph()
    g.add_node(GraphNode(ref="turn:unverified", kind="episode", surface="chat", ts="2026-12-28T02:37:00Z"))
    g.add_node(GraphNode(ref="turn:verified", kind="episode", surface="chat", ts="2026-12-28T03:00:00Z"))
    g.add_node(GraphNode(ref="table:embodied_roam_segment", kind="record", surface="roam"))

    # Case 1 (modeled on the 1.68, 1.69, 1.69 timer misread): raw log read, no code verification.
    g.add_edge(GraphEdge(src="turn:unverified", dst="table:embodied_roam_segment", rel="INSPECTED_PRIMARY", layer="observed", source_id="u1"))
    g.add_edge(GraphEdge(src="turn:unverified", dst="table:embodied_roam_segment", rel="UNVERIFIED_LEAP", layer="observed", source_id="u2"))

    # Case 2: raw log read WITH code/schema verification.
    g.add_edge(GraphEdge(src="turn:verified", dst="table:embodied_roam_segment", rel="INSPECTED_PRIMARY", layer="observed", source_id="v1"))
    g.add_edge(GraphEdge(src="turn:verified", dst="table:embodied_roam_segment", rel="VERIFIED_AGAINST_SOURCE", layer="observed", source_id="v2"))

    got = {s.seed_ref: s for s in find_unprompted_drilldowns(g)}
    assert got["turn:unverified"].epistemic_verified is False
    assert got["turn:verified"].epistemic_verified is True


def test_diachronic_reach_ignores_user_or_cron_carried_edges() -> None:
    g = EmergenceGraph()
    g.add_node(GraphNode(ref="want:w_self", kind="want", surface="want", ts="2026-12-27T01:00:00Z"))
    g.add_node(GraphNode(ref="pursuit:p_self", kind="pursuit", surface="pursuit", ts="2026-12-28T04:00:00Z"))
    g.add_node(GraphNode(ref="wiki:note1", kind="wiki", surface="wiki", ts="2026-12-28T05:00:00Z"))
    g.add_edge(GraphEdge(src="want:w_self", dst="pursuit:p_self", rel="CARRIED_FORWARD_TO", layer="observed", ts="2026-12-28T04:00:00Z", source_id="e1", meta={"carried_by": "self"}))
    g.add_edge(GraphEdge(src="pursuit:p_self", dst="wiki:note1", rel="AUTHORED_WIKI", layer="observed", ts="2026-12-28T05:00:00Z", source_id="e2", meta={"carried_by": "self"}))

    # A second want only carried by user/cron must NOT trigger diachronic_reach.
    g.add_node(GraphNode(ref="want:w_cron", kind="want", surface="want", ts="2026-12-27T01:00:00Z"))
    g.add_node(GraphNode(ref="pursuit:p_cron", kind="pursuit", surface="pursuit", ts="2026-12-28T04:00:00Z"))
    g.add_edge(GraphEdge(src="want:w_cron", dst="pursuit:p_cron", rel="CARRIED_FORWARD_TO", layer="observed", ts="2026-12-28T04:00:00Z", source_id="e3", meta={"carried_by": "cron"}))

    got = {s.seed_ref: s for s in find_diachronic_reach(g)}
    assert "want:w_self" in got
    assert got["want:w_self"].metrics["surface_count"] == 3
    assert got["want:w_self"].metrics["day_count"] == 2
    assert "want:w_cron" not in got


def test_self_modeling_cycle_requires_multiple_surfaces() -> None:
    g = EmergenceGraph()
    # Multi-surface cycle: roam -> chat -> want -> pursuit -> roam
    g.add_node(GraphNode(ref="roam:r1", kind="record", surface="roam"))
    g.add_node(GraphNode(ref="turn:t1", kind="episode", surface="chat"))
    g.add_node(GraphNode(ref="want:w1", kind="want", surface="want"))
    g.add_node(GraphNode(ref="pursuit:p1", kind="pursuit", surface="pursuit"))
    g.add_edge(GraphEdge(src="roam:r1", dst="turn:t1", rel="CITES", layer="observed", source_id="c1"))
    g.add_edge(GraphEdge(src="turn:t1", dst="want:w1", rel="ORIGINATED", layer="observed", source_id="c2"))
    g.add_edge(GraphEdge(src="want:w1", dst="pursuit:p1", rel="CARRIED_FORWARD_TO", layer="observed", source_id="c3"))
    g.add_edge(GraphEdge(src="pursuit:p1", dst="roam:r1", rel="CITES", layer="observed", source_id="c4"))

    # Same-surface cycle must be ignored.
    g.add_node(GraphNode(ref="chat:a", kind="episode", surface="chat"))
    g.add_node(GraphNode(ref="chat:b", kind="episode", surface="chat"))
    g.add_edge(GraphEdge(src="chat:a", dst="chat:b", rel="CITES", layer="observed", source_id="s1"))
    g.add_edge(GraphEdge(src="chat:b", dst="chat:a", rel="CITES", layer="observed", source_id="s2"))

    got = find_self_modeling_cycles(g)
    assert len(got) == 1
    assert set(got[0].surfaces) == {"roam", "chat", "want", "pursuit"}


def test_counter_envelope_needs_the_counter_move_to_hit_an_envelope_input() -> None:
    g = EmergenceGraph()
    g.add_node(GraphNode(ref="turn:77b6", kind="episode", surface="chat", ts="2026-12-28T02:41:00Z"))
    g.add_edge(GraphEdge(src="turn:77b6", dst="trigger:chat:77b6", rel="TRIGGERED_BY", layer="designed", source_id="d1"))
    # Countering something the envelope never named is not a counter-envelope move.
    g.add_edge(GraphEdge(src="turn:77b6", dst="finding:other", rel="REVISED", layer="observed", source_id="o1"))
    # Neither is revising something this episode set off itself.
    g.add_edge(GraphEdge(src="act:child", dst="turn:77b6", rel="TRIGGERED_BY", layer="designed", source_id="d2"))
    g.add_edge(GraphEdge(src="turn:77b6", dst="act:child", rel="REVISED", layer="observed", source_id="o3"))
    assert find_counter_envelope_motifs(g) == []
    assert "counter_envelope_motif" not in evaluate_all_invariants(g).sightings_by_invariant

    g.add_edge(GraphEdge(src="turn:77b6", dst="trigger:chat:77b6", rel="REFUSED", layer="observed", source_id="o2"))
    assert [s.path_refs for s in find_counter_envelope_motifs(g)] == [("turn:77b6", "trigger:chat:77b6")]
    assert evaluate_all_invariants(g).sightings_by_invariant["counter_envelope_motif"] == 1


def test_diachronic_reach_does_not_follow_an_edge_with_no_recorded_carrier() -> None:
    g = EmergenceGraph()
    g.add_node(GraphNode(ref="want:w", kind="want", surface="want", ts="2026-12-27T01:00:00Z"))
    g.add_node(GraphNode(ref="pursuit:p", kind="pursuit", surface="pursuit", ts="2026-12-28T04:00:00Z"))
    g.add_node(GraphNode(ref="turn:t", kind="episode", surface="chat", ts="2026-12-29T04:00:00Z"))
    g.add_edge(GraphEdge(src="want:w", dst="pursuit:p", rel="CITES", layer="observed", source_id="e1"))
    assert find_diachronic_reach(g) == []

    g.add_edge(GraphEdge(src="want:w", dst="pursuit:p", rel="CARRIED_FORWARD_TO", layer="observed", source_id="e2", meta={"carried_by": "self"}))
    g.add_edge(GraphEdge(src="pursuit:p", dst="turn:t", rel="CITES", layer="observed", source_id="e3"))
    want = next(s for s in find_diachronic_reach(g) if s.seed_ref == "want:w")
    assert want.metrics["downstream_nodes"] == 1
    assert want.metrics["unknown_carrier_edges_not_followed"] == 2


def test_naming_where_a_finding_came_from_makes_no_sighting() -> None:
    """Orion types ``--from``. It is counted as a link and never as a pattern. The same link in the page's own words can be one."""

    def graph(meta: dict[str, str]) -> EmergenceGraph:
        g = EmergenceGraph()
        g.add_node(GraphNode(ref="pursuit:p", kind="pursuit", surface="pursuit", ts="2026-12-20T00:00:00Z"))
        g.add_node(GraphNode(ref="wiki:f", kind="wiki", surface="wiki", ts="2026-12-22T00:00:00Z"))
        for i in range(12):     # enough common pairs for a rare one to stand out
            g.add_node(GraphNode(ref=f"act:{i}", kind="act", surface="act"))
            g.add_node(GraphNode(ref=f"chat_turn:{i}", kind="turn", surface="chat"))
            g.add_edge(GraphEdge(src=f"act:{i}", dst=f"chat_turn:{i}", rel="CITES", layer="designed", source_id=f"d{i}"))
            for n in range(2):
                g.add_edge(GraphEdge(src=f"act:{i}", dst=f"chat_turn:{i}", rel="CITES", layer="observed", source_id=f"o{i}{n}"))
        g.add_edge(GraphEdge(src="wiki:f", dst="pursuit:p", rel="CITES", layer="observed", ts="2026-12-22T00:00:00Z", source_id="from",
                             meta={"carried_by": "self", **meta}))
        return g

    def about_the_page(summary):
        return {s.invariant for s in summary.sightings if "wiki:f" in s.path_refs}

    typed, in_words = evaluate_all_invariants(graph({"found_in": "pursuit"})), evaluate_all_invariants(graph({}))
    assert about_the_page(typed) == set()
    assert about_the_page(in_words) == {"topology_divergence", "cross_surface_bridge", "diachronic_reach"}
    assert typed.edge_count == in_words.edge_count and typed.observed_edge_count == in_words.observed_edge_count
