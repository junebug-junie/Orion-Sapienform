"""Unit tests for the feature-flagged FalkorDB experience-graph projection (Layer A2 / R21 / R31)."""

from __future__ import annotations

from datetime import datetime, timezone
import pytest

from orion.experience_graph.projection import (
    BATCH_UPSERT_CYPHER,
    CLEAR_GRAPH_CYPHER,
    CREATE_REF_INDEX_CYPHER,
    DEFAULT_EXPERIENCE_GRAPH,
    FALKOR_ENABLED_ENV,
    build_batch_upsert_cypher,
    edge_row_to_params,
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

    # Review fix: also refuses when client itself is bound to orion_substrate or a mismatched graph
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
    res = sync_edges_to_falkor(client, [untrusted_row], enabled=True)
    assert res.edges_projected == 1
    assert len(client.calls) == 1
    cypher, params = client.calls[0]
    assert cypher == build_batch_upsert_cypher() == BATCH_UPSERT_CYPHER
    assert "DETACH DELETE" not in cypher
    assert params["rows"][0]["evidence_ref"] == untrusted_row["evidence_ref"]


def test_batch_upsert_full_rebuild_and_invalid_row_skipping():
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
    )
    assert res.enabled is True
    assert res.graph_name == "orion_experience"
    assert res.rebuild is True
    assert res.edges_seen == 5
    assert res.edges_projected == 2
    assert res.edges_skipped == 3
    assert res.batches == 2

    # Sequence: CLEAR -> CREATE INDEX -> batch 1 -> batch 2
    assert [c[0] for c in client.calls] == [
        CLEAR_GRAPH_CYPHER,
        CREATE_REF_INDEX_CYPHER,
        BATCH_UPSERT_CYPHER,
        BATCH_UPSERT_CYPHER,
    ]
    first_row = client.calls[2][1]["rows"][0]
    assert first_row["from_ref"] == "memory_episode:m-1"
    assert first_row["to_ref"] == "referent:owl"
    assert first_row["to_kind"] == "referent"
    assert first_row["to_id"] == "owl"


def test_r31_memory_growth_guardrail_aborts_sync():
    client = RecordingFalkorClient()
    readings = iter([100, 100 + 2048])  # grows by 2048 bytes, over cap=1024
    with pytest.raises(MemoryError, match="R31 cap"):
        sync_edges_to_falkor(
            client,
            _sample_rows(),
            enabled=True,
            batch_size=1,
            memory_bytes_fn=lambda: next(readings),
            max_memory_growth_bytes=1024,
        )


def test_edge_row_to_params_rejects_missing_evidence_or_kind():
    assert edge_row_to_params({"from_ref": "act:1", "to_ref": "act:2", "kind": "", "weight": 1.0, "evidence_ref": "e"}) is None
    assert edge_row_to_params({"from_ref": "act:1", "to_ref": "act:2", "kind": "caused", "weight": 1.0, "evidence_ref": ""}) is None
