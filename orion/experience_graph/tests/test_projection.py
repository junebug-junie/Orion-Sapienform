"""Unit tests for the feature-flagged FalkorDB experience-graph projection (Layer A2 / R21 / R31)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

import pytest

from orion.experience_graph.projection import (
    BATCH_UPSERT_CYPHER,
    CREATE_REF_INDEX_CYPHER,
    DEFAULT_EXPERIENCE_GRAPH,
    FALKOR_ENABLED_ENV,
    PRUNE_STALE_EDGES_CYPHER,
    PRUNE_STALE_NODES_CYPHER,
    build_batch_upsert_cypher,
    edge_row_to_params,
    falkor_memory_bytes_reader,
    is_falkor_projection_enabled,
    sync_edges_to_falkor,
)
from orion.graph.falkor_client import RecordingFalkorClient


def _sample_rows():
    ts = datetime(2026, 12, 20, 6, 0, tzinfo=timezone.utc)
    return [
        {
            "from_ref": "memory_episode:m-1",
            "to_ref": "fenced|entity|referent-owl",  # R21 alias canonicalized cleanly
            "kind": "about",
            "weight": 1.25,
            "evidence_ref": "episode_memory_referent:m-1:owl",
            "written_by": "memory",
            "origin": "earned",
            "observed_at": ts,
        },
        {
            "from_ref": "dream_day:2026-12-20",
            "to_ref": "memory_episode:m-1",
            "kind": "cites",
            "weight": 1.0,
            "evidence_ref": "dream_day:2026-12-20",
            "written_by": "held",
            "origin": "earned",
            "observed_at": ts,
        },
    ]


class _FailOnNthQueryClient(RecordingFalkorClient):
    def __init__(self, fail_on_call: int) -> None:
        super().__init__()
        self._fail_on_call = fail_on_call

    def graph_query(self, cypher: str, params: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
        super().graph_query(cypher, params)
        if len(self.calls) == self._fail_on_call:
            raise RuntimeError("simulated mid-batch FalkorDB failure")
        return []


def test_feature_flag_defaults_off_and_executes_zero_queries():
    assert is_falkor_projection_enabled({}) is False
    assert is_falkor_projection_enabled({FALKOR_ENABLED_ENV: "false"}) is False
    assert is_falkor_projection_enabled({FALKOR_ENABLED_ENV: "true"}) is True

    client = RecordingFalkorClient()
    res = sync_edges_to_falkor(client, _sample_rows(), enabled=False)
    assert res.enabled is False
    assert res.skipped_reason == "feature_flag_disabled"
    assert res.edges_projected == 0
    assert res.batches == 0
    assert client.calls == []


def test_r21_refuses_targeting_orion_substrate():
    client = RecordingFalkorClient()
    with pytest.raises(ValueError, match="orion_substrate"):
        sync_edges_to_falkor(client, _sample_rows(), enabled=True, graph_name="orion_substrate")
    assert client.calls == []

    # Also refuses when client itself is bound to orion_substrate or a mismatched graph
    bound_substrate = RecordingFalkorClient()
    bound_substrate._graph_name = "orion_substrate"  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="orion_substrate"):
        sync_edges_to_falkor(bound_substrate, _sample_rows(), enabled=True, graph_name="orion_experience")
    assert bound_substrate.calls == []

    bound_other = RecordingFalkorClient()
    bound_other._graph_name = "some_other_graph"  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="does not match"):
        sync_edges_to_falkor(bound_other, _sample_rows(), enabled=True, graph_name="orion_experience")
    assert bound_other.calls == []


def test_parameterized_cypher_no_string_interpolation_of_untrusted_values():
    client = RecordingFalkorClient()
    untrusted_row = {
        "from_ref": "chat_turn:t1",
        "to_ref": "concept:weird",
        "kind": "about",
        "weight": 1.0,
        "evidence_ref": "ev'; MATCH (n) DETACH DELETE n; //",
        "written_by": "cites",
        "origin": "earned",
        "observed_at": "2026-12-20T06:00:00+00:00",
    }
    res = sync_edges_to_falkor(client, [untrusted_row], enabled=True, sync_generation="gen-1")
    assert res.edges_projected == 1
    assert res.sync_generation == "gen-1"
    assert res.pruned_stale is False
    assert len(client.calls) == 1
    cypher, params = client.calls[0]
    assert cypher == build_batch_upsert_cypher() == BATCH_UPSERT_CYPHER
    assert "DETACH DELETE" not in cypher
    assert params["sync_generation"] == "gen-1"
    assert params["rows"][0]["evidence_ref"] == untrusted_row["evidence_ref"]
    # A row not re-weighted by compute_pair_weights is labelled "stored", never passed off as PMI.
    assert params["rows"][0]["weight_basis"] == "stored"
    assert "r.weight_basis = row.weight_basis" in cypher


def test_safe_rebuild_upserts_all_batches_before_pruning_stale_generation():
    client = RecordingFalkorClient()
    rows = _sample_rows() + [
        # Invalid ref -> skipped
        {"from_ref": "bad ref", "to_ref": "concept:x", "kind": "about", "weight": 1.0, "evidence_ref": "e"},
        # Self-loop -> skipped
        {"from_ref": "concept:x", "to_ref": "concept:x", "kind": "about", "weight": 1.0, "evidence_ref": "e"},
        # Zero weight -> skipped
        {"from_ref": "concept:x", "to_ref": "concept:y", "kind": "about", "weight": 0.0, "evidence_ref": "e"},
    ]

    res = sync_edges_to_falkor(
        client,
        rows,
        enabled=True,
        graph_name=DEFAULT_EXPERIENCE_GRAPH,
        rebuild=True,
        ensure_index=True,
        batch_size=1,
        sync_generation="gen-42",
        memory_bytes_fn=lambda: 1000,
    )
    assert res.enabled is True
    assert res.graph_name == "orion_experience"
    assert res.rebuild is True
    assert res.edges_seen == 5
    assert res.edges_projected == 2
    assert res.edges_skipped == 3
    assert res.batches == 2
    assert res.sync_generation == "gen-42"
    assert res.pruned_stale is True

    # Safe sequence: CREATE INDEX -> batch 1 -> batch 2 -> PRUNE STALE EDGES -> PRUNE STALE NODES
    # Never deletes before upserting!
    assert [c[0] for c in client.calls] == [
        CREATE_REF_INDEX_CYPHER,
        BATCH_UPSERT_CYPHER,
        BATCH_UPSERT_CYPHER,
        PRUNE_STALE_EDGES_CYPHER,
        PRUNE_STALE_NODES_CYPHER,
    ]
    assert client.calls[1][1]["sync_generation"] == "gen-42"
    assert client.calls[2][1]["sync_generation"] == "gen-42"
    assert client.calls[3][1] == {"sync_generation": "gen-42"}
    assert client.calls[4][1] == {"sync_generation": "gen-42"}
    first_row = client.calls[1][1]["rows"][0]
    assert first_row["from_ref"] == "memory_episode:m-1"
    assert first_row["to_ref"] == "referent:owl"
    assert first_row["to_kind"] == "referent"
    assert first_row["to_id"] == "owl"


def test_safe_rebuild_never_prunes_on_mid_batch_error_or_memory_error_or_empty_input():
    # Rebuild without memory_bytes_fn (and without Redis _r handle) fails closed for R31
    no_mem_client = RecordingFalkorClient()
    with pytest.raises(ValueError, match="R31"):
        sync_edges_to_falkor(no_mem_client, _sample_rows(), enabled=True, rebuild=True)
    assert no_mem_client.calls == []

    # Mid-batch error on batch 2 -> zero delete/prune queries executed
    failing = _FailOnNthQueryClient(fail_on_call=2)
    with pytest.raises(RuntimeError, match="simulated mid-batch"):
        sync_edges_to_falkor(
            failing, _sample_rows(), enabled=True, rebuild=True, batch_size=1, memory_bytes_fn=lambda: 100
        )
    assert all("DELETE" not in cypher for cypher, _ in failing.calls)

    # R31 MemoryError during rebuild -> zero delete/prune queries executed
    mem_client = RecordingFalkorClient()
    readings = iter([100, 100 + 2048])
    with pytest.raises(MemoryError, match="R31 cap"):
        sync_edges_to_falkor(
            mem_client,
            _sample_rows(),
            enabled=True,
            rebuild=True,
            batch_size=1,
            memory_bytes_fn=lambda: next(readings),
            max_memory_growth_bytes=1024,
        )
    assert all("DELETE" not in cypher for cypher, _ in mem_client.calls)

    # Empty valid input with rebuild=True fails closed without wiping the graph
    empty_client = RecordingFalkorClient()
    res = sync_edges_to_falkor(empty_client, [], enabled=True, rebuild=True, memory_bytes_fn=lambda: 100)
    assert res.edges_projected == 0
    assert res.pruned_stale is False
    assert res.skipped_reason == "empty_input_rebuild_refused"
    assert empty_client.calls == []


def test_falkor_memory_bytes_reader_uses_redis_info_memory():
    class _FakeRedis:
        def __init__(self, payloads: list[dict[str, Any]]) -> None:
            self._payloads = list(payloads)

        def info(self, section: str = "") -> dict[str, Any]:
            assert section == "memory"
            return self._payloads.pop(0)

    client = RecordingFalkorClient()
    assert falkor_memory_bytes_reader(client) is None

    client._r = _FakeRedis([{"used_memory_rss": 500}, {"used_memory_rss": 600}, {"used_memory": 650}])  # type: ignore[attr-defined]
    res = sync_edges_to_falkor(client, _sample_rows(), enabled=True, rebuild=True, batch_size=10)
    assert res.memory_before_bytes == 500
    assert res.memory_after_bytes == 650
    assert res.pruned_stale is True


def test_edge_row_to_params_rejects_missing_evidence_or_kind():
    assert edge_row_to_params({"from_ref": "act:1", "to_ref": "act:2", "kind": "", "weight": 1.0, "evidence_ref": "e"}) is None
    assert edge_row_to_params({"from_ref": "act:1", "to_ref": "act:2", "kind": "caused", "weight": 1.0, "evidence_ref": ""}) is None
