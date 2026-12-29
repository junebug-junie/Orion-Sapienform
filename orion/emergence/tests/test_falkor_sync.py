"""Unit tests for FalkorDB emergence sync guards and Swing 1 Pydantic schema contracts."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from orion.emergence.falkor_sync import (
    DEFAULT_EMERGENCE_GRAPH,
    format_cypher_param_header,
    format_cypher_value,
    sanitize_cypher_rel,
    sync_emergence_graph_to_falkor,
    validate_emergence_graph_name,
)
from orion.emergence.invariants import evaluate_all_invariants
from orion.emergence.model import EmergenceGraph, GraphEdge, GraphNode
from orion.emergence.projector import project_causal_geometry, surface_for_ref
from orion.schemas.emergence import (
    EMERGENCE_PROJECTOR_RUN_KIND,
    EMERGENCE_SIGHTING_KIND,
    EmergenceProjectorRunV1,
    EmergenceSightingV1,
    deterministic_sighting_id,
)
from orion.schemas.registry import SCHEMA_REGISTRY, resolve


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)


class _FakeFalkorClient:
    def __init__(self, *, index_error: Exception | None = None) -> None:
        self.commands: list[tuple[object, ...]] = []
        self._index_error = index_error

    def execute_command(self, *args: object) -> list[object]:
        self.commands.append(args)
        if self._index_error is not None and len(args) >= 3 and "CREATE INDEX" in str(args[2]):
            raise self._index_error
        return []

    def info(self, section: str = "memory") -> dict[str, int]:
        return {"used_memory_rss": 12_000_000, "used_memory": 10_000_000}


def test_graph_name_guard_allows_only_emergence_and_shadow_names() -> None:
    assert validate_emergence_graph_name("orion_emergence") == DEFAULT_EMERGENCE_GRAPH
    assert validate_emergence_graph_name("orion_emergence_shadow_test") == "orion_emergence_shadow_test"
    assert validate_emergence_graph_name("orion_emergence_replay_30d") == "orion_emergence_replay_30d"
    for bad in ("orion_bus_synapse", "orion_substrate", "self_atlas", "orion_worldview", "", "orion"):
        with pytest.raises(ValueError, match="refused target FalkorDB graph"):
            validate_emergence_graph_name(bad)


def test_cypher_param_formatter_uses_unquoted_map_keys_and_escapes_control_chars() -> None:
    encoded = format_cypher_value([{"ref": "turn:1", "label": 'line1\nline2\t"q"\\x', "ok": True, "n": None}])
    assert encoded == '[{ref: "turn:1", label: "line1\\nline2\\t\\"q\\"\\\\x", ok: true, n: null}]'
    assert '{"ref":' not in encoded
    header = format_cypher_param_header({"gen": "g1", "rows": [{"ref": "a"}]})
    assert header.startswith('CYPHER gen="g1" rows=[{ref: "a"}] ')
    assert sanitize_cypher_rel("99_weird-rel") == "R_99_WEIRD_REL"
    assert sanitize_cypher_rel("originated") == "ORIGINATED"


def test_sync_batches_nodes_edges_with_valid_cypher_and_prunes_stale_generation() -> None:
    g = EmergenceGraph()
    g.add_node(GraphNode(ref="turn:t1", kind="episode", surface="chat", ts="2026-12-28T02:00:00Z", label="a\nb"))
    g.add_node(GraphNode(ref="want:w1", kind="want", surface="want", ts="2026-12-28T02:05:00Z"))
    g.add_edge(GraphEdge(src="turn:t1", dst="want:w1", rel="ORIGINATED", layer="observed", source_id="e1"))

    client = _FakeFalkorClient(index_error=RuntimeError("Attribute already indexed"))
    res = sync_emergence_graph_to_falkor(
        g,
        client,
        graph_name="orion_emergence",
        prune_stale=True,
        sync_generation="gen_fixed123",
    )
    assert res.graph_name == "orion_emergence"
    assert res.nodes_written == 2
    assert res.edges_written == 1
    assert res.pruned_stale is True
    queries = [str(c[2]) for c in client.commands if len(c) >= 3]
    merge_node = next(q for q in queries if "MERGE (n:EmergenceNode" in q)
    assert '{ref: "turn:t1"' in merge_node
    assert '{"ref":' not in merge_node
    assert 'label: "a\\nb"' in merge_node
    assert any("MERGE (a)-[r:ORIGINATED" in q and "gen_fixed123" in q for q in queries)
    assert any("DELETE r" in q and "gen_fixed123" in q for q in queries)
    assert any("DETACH DELETE n" in q and "gen_fixed123" in q for q in queries)


def test_sync_fails_closed_on_empty_graph_and_propagates_real_index_errors() -> None:
    empty = EmergenceGraph()
    client = _FakeFalkorClient()
    res = sync_emergence_graph_to_falkor(empty, client, prune_stale=True)
    assert res.nodes_written == 0
    assert res.pruned_stale is False
    assert client.commands == []

    g = EmergenceGraph()
    g.add_node(GraphNode(ref="turn:t1", kind="episode", surface="chat"))
    bad_client = _FakeFalkorClient(index_error=ConnectionError("ACL denied"))
    with pytest.raises(ConnectionError, match="ACL denied"):
        sync_emergence_graph_to_falkor(g, bad_client)


def test_sync_enforces_memory_growth_guard_before_pruning() -> None:
    g = EmergenceGraph()
    g.add_node(GraphNode(ref="turn:t1", kind="episode", surface="chat"))
    client = _FakeFalkorClient()
    readings = iter([100, 100 + 500])
    with pytest.raises(MemoryError, match="exceeded cap"):
        sync_emergence_graph_to_falkor(
            g,
            client,
            prune_stale=True,
            max_memory_growth_bytes=100,
            memory_bytes_fn=lambda: next(readings),
        )
    # Must abort BEFORE issuing DELETE/prune commands.
    assert not any("DELETE" in str(c[2]) for c in client.commands if len(c) >= 3)


def test_schemas_registered_in_both_registries_and_forbid_extra() -> None:
    assert resolve("EmergenceSightingV1") is EmergenceSightingV1
    assert resolve("EmergenceProjectorRunV1") is EmergenceProjectorRunV1
    assert SCHEMA_REGISTRY["EmergenceSightingV1"].kind == EMERGENCE_SIGHTING_KIND
    assert SCHEMA_REGISTRY["EmergenceProjectorRunV1"].kind == EMERGENCE_PROJECTOR_RUN_KIND

    sid1 = deterministic_sighting_id("diachronic_reach", "want:w1", ("want:w1", "pursuit:p1"))
    sid2 = deterministic_sighting_id("diachronic_reach", "want:w1", ["want:w1", "pursuit:p1"])
    assert sid1 == sid2 and sid1.startswith("ems_")

    with pytest.raises(ValidationError):
        EmergenceSightingV1(
            sighting_id=sid1,
            run_id="emg_test",
            invariant="diachronic_reach",
            seed_ref="want:w1",
            scaffolding_account="none",
            surplus_summary="propagated",
            unexpected_field=True,  # type: ignore[call-arg]
        )


def test_physical_causal_leads_and_topic_foundry_normalization() -> None:
    assert surface_for_ref("topic_foundry_model:foo:v1") == "topic_foundry"
    g = EmergenceGraph()
    project_causal_geometry(
        g,
        [
            {
                "snapshot_id": "s1",
                "generated_at": "2026-12-28T05:00:00Z",
                "divergence": [
                    {"source_id": "body:power", "target_id": "body:thermal", "status": "observed_only", "observed_strength": 0.4}
                ],
            }
        ],
    )
    g.add_node(GraphNode(ref="turn:t1", kind="episode", surface="chat"))
    g.add_node(GraphNode(ref="roam:r1", kind="record", surface="roam"))
    g.add_edge(GraphEdge(src="turn:t1", dst="roam:r1", rel="CITES", layer="observed", source_id="cog1"))

    summary = evaluate_all_invariants(g)
    by_kind = {s.seed_ref: s.metrics.get("domain_kind") for s in summary.sightings if s.invariant == "topology_divergence"}
    assert by_kind["channel:body:power"] == "physical"
    assert by_kind["turn:t1"] == "cognitive"
