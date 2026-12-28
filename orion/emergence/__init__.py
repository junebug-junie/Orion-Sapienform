"""Emergence graph backbone (Swing 0: read-only replay and structural invariants).

Spec: docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md.
"""
from orion.emergence.invariants import (
    FALKOR_CYPHER_INVARIANTS,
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
    "FALKOR_CYPHER_INVARIANTS",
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
