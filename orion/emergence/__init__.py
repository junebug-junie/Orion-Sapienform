"""Emergence graph backbone (Swing 0: read-only replay and structural invariants).

Spec: docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md.
"""
from orion.emergence.door import (
    assert_no_blind_arm_properties,
    build_unlock_snapshot,
    contains_blind_experiment_mention,
    sanitize_sighting_for_unlock,
)
from orion.emergence.invariants import (
    evaluate_all_invariants,
    find_counter_envelope_motifs,
    find_cross_surface_bridges,
    find_diachronic_reach,
    find_self_modeling_cycles,
    find_topology_divergences,
    find_unprompted_drilldowns,
)
from orion.emergence.model import (
    EmergenceGraph,
    EmergenceSighting,
    GraphEdge,
    GraphNode,
    InvariantKind,
    Layer,
    ReplaySummary,
)

__all__ = [
    "EmergenceGraph",
    "EmergenceSighting",
    "GraphEdge",
    "GraphNode",
    "InvariantKind",
    "Layer",
    "ReplaySummary",
    "evaluate_all_invariants",
    "find_counter_envelope_motifs",
    "find_cross_surface_bridges",
    "find_diachronic_reach",
    "find_self_modeling_cycles",
    "find_topology_divergences",
    "find_unprompted_drilldowns",
]
