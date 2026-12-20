"""Layer A2 experience graph seams: unified kind:id refs, surprise (PMI) weighting,
hub-cost traversal, and feature-flagged FalkorDB projection.

Spec: docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md
(Layer A2; rules R19, R21, R25, R26, R31).

Builds on Stage A (`experience_edge`, `orion/refs.py`, `orion/working_context/strength.py`)
without duplicating link writers or altering `orion/refs.py`'s Prime-facing `RefKind` contract.
"""

from orion.experience_graph.projection import (
    DEFAULT_EXPERIENCE_GRAPH,
    FALKOR_ENABLED_ENV,
    FORBIDDEN_TARGET_GRAPHS,
    MAX_MEMORY_GROWTH_BYTES,
    ProjectionSyncResult,
    build_batch_upsert_cypher,
    edge_row_to_params,
    is_falkor_projection_enabled,
    sync_edges_to_falkor,
)
from orion.experience_graph.refs import (
    ExperienceRef,
    KindSpec,
    RefResolution,
    RefResolverRegistry,
    canonicalize_ref,
    format_ref,
    kind_spec,
    known_kinds,
    parse_ref,
)
from orion.experience_graph.weights import (
    DEFAULT_HUB_ALPHA,
    DEFAULT_HUB_NODES,
    KIND_PRIORS,
    PMI_MIN_COOCCURRENCE,
    EdgeRecord,
    ExperienceGraph,
    HoldoutRankingReport,
    IsolatedNodeReport,
    PathResult,
    compute_pair_weights,
    edge_weight,
    heldout_cite_ranking,
    hub_penalty,
    isolated_node_report,
    pmi_lower_bound,
)

__all__ = [
    "DEFAULT_EXPERIENCE_GRAPH",
    "DEFAULT_HUB_ALPHA",
    "DEFAULT_HUB_NODES",
    "EdgeRecord",
    "ExperienceGraph",
    "ExperienceRef",
    "FALKOR_ENABLED_ENV",
    "FORBIDDEN_TARGET_GRAPHS",
    "HoldoutRankingReport",
    "IsolatedNodeReport",
    "KIND_PRIORS",
    "KindSpec",
    "MAX_MEMORY_GROWTH_BYTES",
    "PMI_MIN_COOCCURRENCE",
    "PathResult",
    "ProjectionSyncResult",
    "RefResolution",
    "RefResolverRegistry",
    "build_batch_upsert_cypher",
    "canonicalize_ref",
    "compute_pair_weights",
    "edge_row_to_params",
    "edge_weight",
    "format_ref",
    "heldout_cite_ranking",
    "hub_penalty",
    "is_falkor_projection_enabled",
    "isolated_node_report",
    "kind_spec",
    "known_kinds",
    "parse_ref",
    "pmi_lower_bound",
    "sync_edges_to_falkor",
]
