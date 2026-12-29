"""Data model for the two-layer emergence graph (G_designed overlaid with G_observed)."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Optional

Layer = Literal["designed", "observed"]
InvariantKind = Literal[
    "topology_divergence",
    "cross_surface_bridge",
    "unprompted_drilldown",
    "diachronic_reach",
    "self_modeling_cycle",
    "counter_envelope_motif",
]


@dataclass(frozen=True)
class GraphNode:
    """One canonical node in the emergence graph (``kind:id`` ref)."""

    ref: str
    kind: str
    surface: str
    ts: Optional[str] = None
    label: str = ""
    source_table: str = ""
    source_id: str = ""
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphEdge:
    """One typed directed edge carrying its layer (``designed`` or ``observed``)."""

    src: str
    dst: str
    rel: str
    layer: Layer
    ts: Optional[str] = None
    source_table: str = ""
    source_id: str = ""
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EmergenceSighting:
    """One non-squishy structural sighting with deterministic scaffolding receipts alongside surplus."""

    invariant: InvariantKind
    seed_ref: str
    surfaces: tuple[str, ...]
    path_refs: tuple[str, ...]
    ts: Optional[str]
    scaffolding_account: str
    surplus_summary: str
    epistemic_verified: Optional[bool] = None
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "invariant": self.invariant,
            "seed_ref": self.seed_ref,
            "surfaces": list(self.surfaces),
            "path_refs": list(self.path_refs),
            "ts": self.ts,
            "scaffolding_account": self.scaffolding_account,
            "surplus_summary": self.surplus_summary,
            "epistemic_verified": self.epistemic_verified,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class ReplaySummary:
    """Aggregate report from running all six structural invariants on an EmergenceGraph."""

    node_count: int
    edge_count: int
    designed_edge_count: int
    observed_edge_count: int
    nodes_by_surface: Mapping[str, int]
    total_episodes: int
    routine_zero_episodes: int
    routine_zero_ratio: float
    sightings_by_invariant: Mapping[str, int]
    sightings: tuple[EmergenceSighting, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_count": self.node_count,
            "edge_count": self.edge_count,
            "designed_edge_count": self.designed_edge_count,
            "observed_edge_count": self.observed_edge_count,
            "nodes_by_surface": dict(self.nodes_by_surface),
            "total_episodes": self.total_episodes,
            "routine_zero_episodes": self.routine_zero_episodes,
            "routine_zero_ratio": round(self.routine_zero_ratio, 4),
            "sightings_by_invariant": dict(self.sightings_by_invariant),
            "sightings": [s.to_dict() for s in self.sightings],
        }


class EmergenceGraph:
    """In-memory two-layer directed multigraph mirroring FalkorDB ``orion_emergence``."""

    def __init__(self) -> None:
        self.nodes: dict[str, GraphNode] = {}
        self.edges: list[GraphEdge] = []
        self._edge_keys: set[tuple[str, str, str, str, str]] = set()
        self._out: dict[str, list[GraphEdge]] = defaultdict(list)
        self._in: dict[str, list[GraphEdge]] = defaultdict(list)
        self._designed_surface_adj: dict[str, set[str]] = defaultdict(set)
        self.excluded_refs: set[str] = set()

    def add_node(self, node: GraphNode) -> None:
        existing = self.nodes.get(node.ref)
        if existing is None:
            self.nodes[node.ref] = node
            return
        # Prefer richer metadata / non-unknown surface / non-empty label when merging.
        merged_surface = node.surface if existing.surface in ("", "unknown") and node.surface else existing.surface
        merged_label = existing.label or node.label
        merged_ts = existing.ts or node.ts
        merged_meta = {**dict(existing.meta), **dict(node.meta)}
        self.nodes[node.ref] = GraphNode(
            ref=existing.ref,
            kind=existing.kind if existing.kind != "unknown" else node.kind,
            surface=merged_surface,
            ts=merged_ts,
            label=merged_label,
            source_table=existing.source_table or node.source_table,
            source_id=existing.source_id or node.source_id,
            meta=merged_meta,
        )
        # If an edge arrived before this node (e.g., child before parent), backfill designed surface wires now.
        if existing.surface in ("", "unknown") and merged_surface not in ("", "unknown"):
            for e in self._out.get(node.ref, ()):
                if e.layer == "designed":
                    s_dst = self.nodes[e.dst].surface
                    if s_dst not in ("", "unknown"):
                        self._designed_surface_adj[merged_surface].add(s_dst)
            for e in self._in.get(node.ref, ()):
                if e.layer == "designed":
                    s_src = self.nodes[e.src].surface
                    if s_src not in ("", "unknown"):
                        self._designed_surface_adj[s_src].add(merged_surface)

    def ensure_node(self, ref: str, *, kind: str = "unknown", surface: str = "unknown", ts: Optional[str] = None) -> None:
        if ref not in self.nodes:
            inferred_kind = kind if kind != "unknown" else (ref.split(":", 1)[0] if ":" in ref else "unknown")
            self.add_node(GraphNode(ref=ref, kind=inferred_kind, surface=surface, ts=ts))

    def add_edge(self, edge: GraphEdge) -> None:
        key = (edge.src, edge.dst, edge.rel, edge.layer, edge.source_id)
        if key in self._edge_keys:
            return
        self._edge_keys.add(key)
        self.ensure_node(edge.src, ts=edge.ts)
        self.ensure_node(edge.dst, ts=edge.ts)
        self.edges.append(edge)
        self._out[edge.src].append(edge)
        self._in[edge.dst].append(edge)
        if edge.layer == "designed":
            s_src = self.nodes[edge.src].surface
            s_dst = self.nodes[edge.dst].surface
            if s_src and s_dst and s_src != "unknown" and s_dst != "unknown":
                self._designed_surface_adj[s_src].add(s_dst)

    def out_edges(self, ref: str, *, layer: Optional[Layer] = None, rel: Optional[str] = None) -> list[GraphEdge]:
        return [
            e
            for e in self._out.get(ref, ())
            if (layer is None or e.layer == layer) and (rel is None or e.rel == rel)
        ]

    def in_edges(self, ref: str, *, layer: Optional[Layer] = None, rel: Optional[str] = None) -> list[GraphEdge]:
        return [
            e
            for e in self._in.get(ref, ())
            if (layer is None or e.layer == layer) and (rel is None or e.rel == rel)
        ]

    def has_designed_path(self, src: str, dst: str, *, max_hops: int = 4) -> bool:
        """True if ``dst`` is reachable from ``src`` in ``G_designed`` within ``max_hops``."""
        if src == dst:
            return True
        seen = {src}
        q: deque[tuple[str, int]] = deque([(src, 0)])
        while q:
            cur, depth = q.popleft()
            if depth >= max_hops:
                continue
            for e in self._out.get(cur, ()):
                if e.layer != "designed":
                    continue
                if e.dst == dst:
                    return True
                if e.dst not in seen:
                    seen.add(e.dst)
                    q.append((e.dst, depth + 1))
        return False

    def has_designed_surface_wire(self, surface_a: str, surface_b: str) -> bool:
        """True if a direct designed wire connects ``surface_a`` to ``surface_b``."""
        return surface_b in self._designed_surface_adj.get(surface_a, ())

    def to_falkor_cypher_batches(self) -> tuple[list[tuple[str, dict[str, Any]]], list[tuple[str, dict[str, Any]]]]:
        """Generate parameterized FalkorDB Cypher statements for shadow export."""
        node_stmts: list[tuple[str, dict[str, Any]]] = []
        for n in self.nodes.values():
            node_stmts.append((
                "MERGE (n:EmergenceNode {ref: $ref}) "
                "SET n.kind = $kind, n.surface = $surface, n.ts = $ts, "
                "n.label = $label, n.source_table = $source_table, n.source_id = $source_id",
                {
                    "ref": n.ref,
                    "kind": n.kind,
                    "surface": n.surface,
                    "ts": n.ts or "",
                    "label": n.label[:240],
                    "source_table": n.source_table,
                    "source_id": n.source_id,
                },
            ))
        edge_stmts: list[tuple[str, dict[str, Any]]] = []
        for e in self.edges:
            rel_safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in e.rel.upper()) or "RELATED"
            if not rel_safe[0].isalpha():
                rel_safe = "R_" + rel_safe
            edge_stmts.append((
                f"MATCH (a:EmergenceNode {{ref: $src}}), (b:EmergenceNode {{ref: $dst}}) "
                f"MERGE (a)-[r:{rel_safe} {{layer: $layer, source_id: $source_id}}]->(b) "
                f"SET r.ts = $ts, r.source_table = $source_table",
                {
                    "src": e.src,
                    "dst": e.dst,
                    "layer": e.layer,
                    "source_id": e.source_id,
                    "ts": e.ts or "",
                    "source_table": e.source_table,
                },
            ))
        return node_stmts, edge_stmts
