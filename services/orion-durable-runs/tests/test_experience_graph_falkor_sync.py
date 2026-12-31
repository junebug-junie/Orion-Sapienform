"""Unit tests for Layer A2 PMI weighting and serialized FalkorDB sync (issue #5568)."""

from __future__ import annotations

import asyncio
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT), str(SERVICE_ROOT)]

from app.experience_graph import ExperienceGraphLoop  # noqa: E402
from app.experience_graph_falkor import (  # noqa: E402
    FALKOR_SYNC_ADVISORY_LOCK_KEY,
    apply_pmi_weights_to_edge_rows,
    sync_experience_graph_to_falkor,
)
from orion.experience_graph.projection import (  # noqa: E402
    BATCH_UPSERT_CYPHER,
    CREATE_REF_INDEX_CYPHER,
    PRUNE_STALE_EDGES_CYPHER,
    PRUNE_STALE_NODES_CYPHER,
)
from orion.graph.falkor_client import RecordingFalkorClient  # noqa: E402


class _FakeCursor:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self._rows = list(rows or [])

    async def fetchall(self) -> list[dict[str, Any]]:
        return list(self._rows)


class _FakeTx:
    async def __aenter__(self) -> "_FakeTx":
        return self

    async def __aexit__(self, *_args: object) -> bool:
        return False


class _FakeConn:
    def __init__(self, pool: "_FakePool") -> None:
        self._pool = pool

    def transaction(self) -> _FakeTx:
        return _FakeTx()

    async def execute(self, sql: str, params: dict[str, Any] | None = None) -> _FakeCursor:
        return self._pool.execute(sql, params or {})


class _FakeConnCM:
    def __init__(self, pool: "_FakePool") -> None:
        self._pool = pool

    async def __aenter__(self) -> _FakeConn:
        return _FakeConn(self._pool)

    async def __aexit__(self, *_args: object) -> bool:
        return False


class _FakePool:
    def __init__(self, *, lock_acquired: bool = True, edges: list[dict[str, Any]] | None = None) -> None:
        self.lock_acquired = lock_acquired
        self.edges = list(edges or [])
        self.lock_attempts: list[int] = []
        self.unlock_calls: list[int] = []
        self.queries: list[str] = []

    def connection(self) -> _FakeConnCM:
        return _FakeConnCM(self)

    def execute(self, sql: str, params: dict[str, Any]) -> _FakeCursor:
        s = sql.strip()
        self.queries.append(s)
        if "pg_try_advisory_lock" in s:
            self.lock_attempts.append(int(params["key"]))
            return _FakeCursor([{"locked": self.lock_acquired}])
        if "pg_advisory_unlock" in s:
            self.unlock_calls.append(int(params["key"]))
            return _FakeCursor([{"unlocked": True}])
        if s.startswith("SET LOCAL"):
            return _FakeCursor()
        if "FROM public.experience_edge" in s:
            return _FakeCursor(self.edges)
        raise AssertionError(f"unexpected SQL: {s}")


class _FakeRedisInfo:
    def __init__(self, rss_readings: list[int]) -> None:
        self._readings = list(rss_readings)
        self.calls = 0

    def info(self, section: str = "") -> dict[str, int]:
        assert section == "memory"
        self.calls += 1
        val = self._readings.pop(0) if len(self._readings) > 1 else self._readings[0]
        return {"used_memory_rss": val}


def _sample_edges_with_pmi_and_prior() -> list[dict[str, Any]]:
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    rows: list[dict[str, Any]] = []
    # 5 co-occurrences of (concept:oven, concept:heat) -> triggers PMI (>= 5)
    for i in range(5):
        rows.append(
            {
                "from_ref": "concept:oven",
                "to_ref": "concept:heat",
                "kind": "about",
                "weight": 1.0,
                "evidence_ref": f"ev:oven-heat-{i}",
                "written_by": "memory",
                "origin": "earned",
                "observed_at": now - timedelta(hours=i + 1),
            }
        )
    # 1 co-occurrence of (memory_episode:m1, referent:owl) -> stays at prior (< 5)
    rows.append(
        {
            "from_ref": "memory_episode:m1",
            "to_ref": "fenced|entity|referent-owl",  # R21 alias canonicalized before PMI
            "kind": "about",
            "weight": 1.0,
            "evidence_ref": "ev:m1-owl",
            "written_by": "memory",
            "origin": "earned",
            "observed_at": now - timedelta(hours=2),
        }
    )
    # Background distinct pairs so total_events is large enough for positive PMI on (oven, heat)
    for j in range(20):
        rows.append(
            {
                "from_ref": f"memory_episode:bg-{j}",
                "to_ref": f"referent:bg-{j}",
                "kind": "about",
                "weight": 1.0,
                "evidence_ref": f"ev:bg-{j}",
                "written_by": "memory",
                "origin": "earned",
                "observed_at": now - timedelta(days=1),
            }
        )
    return rows


def test_disabled_by_default_executes_zero_postgres_and_falkor_queries():
    pool = _FakePool(lock_acquired=True, edges=_sample_edges_with_pmi_and_prior())
    client = RecordingFalkorClient()
    res = asyncio.run(sync_experience_graph_to_falkor(pool, enabled=False, client=client))
    assert res.enabled is False
    assert res.skipped_reason == "feature_flag_disabled"
    assert pool.queries == []
    assert client.calls == []


def test_advisory_lock_acquired_runs_pmi_weights_and_falkor_sync_with_memory_reader(caplog):
    pool = _FakePool(lock_acquired=True, edges=_sample_edges_with_pmi_and_prior())
    client = RecordingFalkorClient()
    client._r = _FakeRedisInfo([10_000_000, 10_500_000, 10_600_000])  # type: ignore[attr-defined]

    caplog.set_level(logging.INFO, logger="orion-durable-runs.experience_graph_falkor")
    res = asyncio.run(
        sync_experience_graph_to_falkor(
            pool,
            now=datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc),
            enabled=True,
            client=client,
        )
    )

    assert pool.lock_attempts == [FALKOR_SYNC_ADVISORY_LOCK_KEY]
    assert pool.unlock_calls == [FALKOR_SYNC_ADVISORY_LOCK_KEY]
    assert res.enabled is True
    assert res.graph_name == "orion_experience"
    assert res.edges_projected == 26
    assert res.pmi_pairs == 1
    assert res.prior_pairs == 21
    assert res.pruned_stale is True
    assert res.memory_before_bytes == 10_000_000
    assert res.memory_after_bytes == 10_600_000

    # Safe rebuild order: CREATE INDEX -> BATCH UPSERT -> PRUNE EDGES -> PRUNE NODES
    assert [c[0] for c in client.calls] == [
        CREATE_REF_INDEX_CYPHER,
        BATCH_UPSERT_CYPHER,
        PRUNE_STALE_EDGES_CYPHER,
        PRUNE_STALE_NODES_CYPHER,
    ]
    # Verify PMI weight was computed (not left at 1.0 prior) for the repeated (oven, heat) pair
    projected_rows = client.calls[1][1]["rows"]
    oven_weights = [r["weight"] for r in projected_rows if r["from_ref"] == "concept:oven"]
    assert len(oven_weights) == 5
    assert all(w != 1.0 and w > 0.0 for w in oven_weights)
    # Every projected edge names its weight basis, so a prior-only graph cannot pass as weighted.
    assert all(r["weight_basis"] == "pmi" for r in projected_rows if r["from_ref"] == "concept:oven")
    # Rare pair stays at kind prior 1.0 with canonicalized referent ref
    owl_rows = [r for r in projected_rows if r["from_ref"] == "memory_episode:m1"]
    assert len(owl_rows) == 1
    assert owl_rows[0]["to_ref"] == "referent:owl"
    assert owl_rows[0]["weight"] == 1.0
    assert owl_rows[0]["weight_basis"] == "prior"

    # Verify structured log fields
    msgs = [r.getMessage() for r in caplog.records if "experience_graph_falkor_sync " in r.getMessage()]
    assert len(msgs) == 1
    msg = msgs[0]
    for token in (
        "edges_projected=26",
        "pmi_pairs=1",
        "prior_pairs=21",
        "memory_before_bytes=10000000",
        "memory_after_bytes=10600000",
    ):
        assert token in msg


def test_advisory_lock_busy_skips_cleanly_without_calling_falkor(caplog):
    pool = _FakePool(lock_acquired=False, edges=_sample_edges_with_pmi_and_prior())
    client = RecordingFalkorClient()

    caplog.set_level(logging.INFO, logger="orion-durable-runs.experience_graph_falkor")
    res = asyncio.run(
        sync_experience_graph_to_falkor(
            pool,
            now=datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc),
            enabled=True,
            client=client,
        )
    )

    assert res.enabled is True
    assert res.skipped_reason == "lock_busy"
    assert res.edges_projected == 0
    assert pool.lock_attempts == [FALKOR_SYNC_ADVISORY_LOCK_KEY]
    assert pool.unlock_calls == []
    assert client.calls == []
    assert any(
        "experience_graph_falkor_sync_skipped reason=lock_busy" in r.getMessage()
        for r in caplog.records
    )


def test_memory_error_stops_before_prune_and_releases_advisory_lock():
    pool = _FakePool(lock_acquired=True, edges=_sample_edges_with_pmi_and_prior())
    client = RecordingFalkorClient()
    # RSS jumps by 2048 bytes past a 1024-byte cap during batch upsert
    client._r = _FakeRedisInfo([1000, 1000 + 2048])  # type: ignore[attr-defined]

    with pytest.raises(MemoryError, match="R31 cap"):
        asyncio.run(
            sync_experience_graph_to_falkor(
                pool,
                now=datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc),
                enabled=True,
                client=client,
                max_memory_growth_bytes=1024,
            )
        )

    # Zero DELETE / prune queries executed on FalkorDB
    assert all("DELETE" not in cypher for cypher, _ in client.calls)
    # Postgres advisory lock STILL released in finally:
    assert pool.lock_attempts == [FALKOR_SYNC_ADVISORY_LOCK_KEY]
    assert pool.unlock_calls == [FALKOR_SYNC_ADVISORY_LOCK_KEY]


def test_apply_pmi_weights_filters_invalid_and_self_loop_rows_before_weighting():
    ts = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    rows = [
        {"from_ref": "concept:a", "to_ref": "concept:a", "kind": "about", "weight": 1.0, "evidence_ref": "e1", "observed_at": ts},
        {"from_ref": "not a ref", "to_ref": "concept:b", "kind": "about", "weight": 1.0, "evidence_ref": "e2", "observed_at": ts},
        {"from_ref": "concept:a", "to_ref": "concept:b", "kind": "about", "weight": 1.0, "evidence_ref": "e3", "observed_at": ts},
    ]
    weighted, pmi_pairs, prior_pairs = apply_pmi_weights_to_edge_rows(rows)
    assert len(weighted) == 1
    assert pmi_pairs == 0
    assert prior_pairs == 1


def test_experience_graph_loop_defaults_falkor_off():
    loop = ExperienceGraphLoop(pool=None, redis_getter=lambda: None)
    assert loop.falkor_enabled is False
    assert loop.health()["falkor_enabled"] is False
    assert loop.health()["last_falkor"] is None
