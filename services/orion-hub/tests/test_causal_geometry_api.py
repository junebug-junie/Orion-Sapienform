from __future__ import annotations

import json
import os
import sys
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pytest

os.environ.setdefault("CHANNEL_VOICE_TRANSCRIPT", "orion:voice:transcript")
os.environ.setdefault("CHANNEL_VOICE_LLM", "orion:voice:llm")
os.environ.setdefault("CHANNEL_VOICE_TTS", "orion:voice:tts")
os.environ.setdefault("CHANNEL_COLLAPSE_INTAKE", "orion:collapse:intake")
os.environ.setdefault("CHANNEL_COLLAPSE_TRIAGE", "orion:collapse:triage")

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
for candidate in (str(REPO_ROOT), str(HUB_ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)
hub_scripts_pkg = HUB_ROOT / "scripts" / "__init__.py"
if (
    "scripts" not in sys.modules
    or not str(getattr(sys.modules.get("scripts"), "__file__", "")).startswith(str(HUB_ROOT))
):
    spec = importlib.util.spec_from_file_location(
        "scripts",
        str(hub_scripts_pkg),
        submodule_search_locations=[str(HUB_ROOT / "scripts")],
    )
    if spec is not None and spec.loader is not None:
        module = importlib.util.module_from_spec(spec)
        sys.modules["scripts"] = module
        spec.loader.exec_module(module)

from scripts import api_routes


# --- Graceful degradation + live Postgres read: snapshot / history ---
#
# These endpoints now read from the `causal_geometry_snapshots` table (see
# services/orion-hub/scripts/api_routes.py::_causal_geometry_snapshot_payload /
# _causal_geometry_history_payload) via the same `app.state.memory_pg_pool` asyncpg pool the
# memory-cards routes use. We fake the pool/connection rather than hitting real Postgres.

@pytest.fixture
def hub_main():
    """Fresh import of scripts.main, taken *inside* the test.

    tests/conftest.py's autouse `_hub_service_isolation` fixture purges `scripts`/`scripts.*`
    from sys.modules before every test to keep the Hub package resolving correctly across test
    files. A module-level `import scripts.main` here would bind to a module object that gets
    evicted before the test body runs, so patching its `app.state` would have no effect on the
    `app` object `_causal_geometry_snapshot_payload`'s `from .main import app` actually resolves
    at call time. Importing fresh inside the test (after the autouse fixture's reset) keeps both
    in sync via sys.modules["scripts.main"].
    """

    import scripts.main as _hub_main

    return _hub_main


class _FakeConn:
    def __init__(self, *, fetchrow_result=None, fetch_result=None, raise_exc: BaseException | None = None):
        self._fetchrow_result = fetchrow_result
        self._fetch_result = fetch_result if fetch_result is not None else []
        self._raise_exc = raise_exc

    async def fetchrow(self, *_args, **_kwargs):
        if self._raise_exc is not None:
            raise self._raise_exc
        return self._fetchrow_result

    async def fetch(self, *_args, **_kwargs):
        if self._raise_exc is not None:
            raise self._raise_exc
        return self._fetch_result


class _FakeAcquireCtx:
    def __init__(self, conn: _FakeConn):
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, *_exc_info):
        return False


class _FakePool:
    def __init__(self, conn: _FakeConn):
        self._conn = conn

    def acquire(self):
        return _FakeAcquireCtx(self._conn)


def _sample_row(snapshot_id: str = "snap-1") -> dict:
    now = datetime(2026, 7, 16, 12, 0, 0, tzinfo=timezone.utc)
    return {
        "snapshot_id": snapshot_id,
        "generated_at": now,
        "window_start": now,
        "window_end": now,
        "designed_topology_version": "v3",
        "insufficient_data": False,
        "edges": json.dumps(
            [
                {
                    "source_id": "a",
                    "target_id": "b",
                    "lag_sec": 1.0,
                    "strength": 0.5,
                    "significance": 0.9,
                    "n_samples": 10,
                    "window_start": now.isoformat(),
                    "window_end": now.isoformat(),
                }
            ]
        ),
        "divergence": json.dumps(
            [
                {
                    "source_id": "a",
                    "target_id": "b",
                    "observed_strength": 0.5,
                    "designed_weight": 0.4,
                    "delta": 0.1,
                    "status": "aligned",
                }
            ]
        ),
        "notes": json.dumps(["note-1"]),
    }


@pytest.mark.asyncio
async def test_snapshot_endpoint_degrades_gracefully_when_pool_unavailable(monkeypatch, hub_main) -> None:
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", None, raising=False)
    payload = await api_routes.api_causal_geometry_snapshot()
    assert "source" in payload
    assert "data" in payload
    assert payload["source"]["degraded"] is True
    assert payload["source"]["kind"] == "unavailable"
    assert payload["source"]["error"] == "memory_pg_pool_unavailable"
    assert payload["data"] is None


@pytest.mark.asyncio
async def test_history_endpoint_degrades_gracefully_when_pool_unavailable(monkeypatch, hub_main) -> None:
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", None, raising=False)
    payload = await api_routes.api_causal_geometry_history(limit=20)
    assert "source" in payload
    assert "data" in payload
    assert payload["source"]["degraded"] is True
    assert payload["source"]["kind"] == "unavailable"
    assert payload["source"]["error"] == "memory_pg_pool_unavailable"
    assert payload["data"] == []


@pytest.mark.asyncio
async def test_history_endpoint_respects_limit_query_bounds(monkeypatch, hub_main) -> None:
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", None, raising=False)
    payload = await api_routes.api_causal_geometry_history(limit=5)
    assert payload["source"]["query"]["limit"] == 5


@pytest.mark.asyncio
async def test_snapshot_endpoint_returns_real_row_from_pool(monkeypatch, hub_main) -> None:
    conn = _FakeConn(fetchrow_result=_sample_row("snap-live"))
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", _FakePool(conn), raising=False)

    payload = await api_routes.api_causal_geometry_snapshot()
    assert payload["source"]["degraded"] is False
    assert payload["source"]["kind"] == "postgres"
    assert payload["data"]["snapshot_id"] == "snap-live"
    assert payload["data"]["edges"] == [
        {
            "source_id": "a",
            "target_id": "b",
            "lag_sec": 1.0,
            "strength": 0.5,
            "significance": 0.9,
            "n_samples": 10,
            "window_start": "2026-07-16T12:00:00+00:00",
            "window_end": "2026-07-16T12:00:00+00:00",
        }
    ]
    assert payload["data"]["divergence"][0]["status"] == "aligned"
    assert payload["data"]["notes"] == ["note-1"]
    assert payload["data"]["designed_topology_version"] == "v3"
    assert payload["data"]["insufficient_data"] is False


@pytest.mark.asyncio
async def test_history_endpoint_returns_real_rows_from_pool(monkeypatch, hub_main) -> None:
    rows = [_sample_row("snap-1"), _sample_row("snap-2")]
    conn = _FakeConn(fetch_result=rows)
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", _FakePool(conn), raising=False)

    payload = await api_routes.api_causal_geometry_history(limit=20)
    assert payload["source"]["degraded"] is False
    assert payload["source"]["kind"] == "postgres"
    assert [item["snapshot_id"] for item in payload["data"]] == ["snap-1", "snap-2"]


@pytest.mark.asyncio
async def test_snapshot_endpoint_empty_table_is_degraded_with_honest_message(monkeypatch, hub_main) -> None:
    conn = _FakeConn(fetchrow_result=None)
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", _FakePool(conn), raising=False)

    payload = await api_routes.api_causal_geometry_snapshot()
    assert payload["source"]["degraded"] is True
    assert payload["source"]["error"] == "no causal-geometry snapshot persisted yet"
    assert payload["data"] is None


@pytest.mark.asyncio
async def test_history_endpoint_empty_table_is_not_degraded_returns_empty_list(monkeypatch, hub_main) -> None:
    conn = _FakeConn(fetch_result=[])
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", _FakePool(conn), raising=False)

    payload = await api_routes.api_causal_geometry_history(limit=20)
    assert payload["source"]["degraded"] is False
    assert payload["source"]["kind"] == "postgres"
    assert payload["data"] == []


@pytest.mark.asyncio
async def test_snapshot_endpoint_undefined_table_degrades_not_500(monkeypatch, hub_main) -> None:
    from asyncpg.exceptions import UndefinedTableError

    conn = _FakeConn(raise_exc=UndefinedTableError("relation \"causal_geometry_snapshots\" does not exist"))
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", _FakePool(conn), raising=False)

    payload = await api_routes.api_causal_geometry_snapshot()
    assert payload["source"]["degraded"] is True
    assert payload["source"]["kind"] == "unavailable"
    assert "does not exist yet" in payload["source"]["error"]
    assert payload["data"] is None


@pytest.mark.asyncio
async def test_history_endpoint_undefined_table_degrades_not_500(monkeypatch, hub_main) -> None:
    from asyncpg.exceptions import UndefinedTableError

    conn = _FakeConn(raise_exc=UndefinedTableError("relation \"causal_geometry_snapshots\" does not exist"))
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", _FakePool(conn), raising=False)

    payload = await api_routes.api_causal_geometry_history(limit=20)
    assert payload["source"]["degraded"] is True
    assert payload["source"]["kind"] == "unavailable"
    assert "does not exist yet" in payload["source"]["error"]
    assert payload["data"] == []


@pytest.mark.asyncio
async def test_snapshot_endpoint_unexpected_exception_degrades_never_raises(monkeypatch, hub_main) -> None:
    conn = _FakeConn(raise_exc=RuntimeError("connection reset by peer"))
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", _FakePool(conn), raising=False)

    payload = await api_routes.api_causal_geometry_snapshot()
    assert payload["source"]["degraded"] is True
    assert payload["source"]["kind"] == "unavailable"
    assert payload["source"]["error"] == "connection reset by peer"
    assert payload["data"] is None


@pytest.mark.asyncio
async def test_history_endpoint_unexpected_exception_degrades_never_raises(monkeypatch, hub_main) -> None:
    conn = _FakeConn(raise_exc=RuntimeError("connection reset by peer"))
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", _FakePool(conn), raising=False)

    payload = await api_routes.api_causal_geometry_history(limit=20)
    assert payload["source"]["degraded"] is True
    assert payload["source"]["kind"] == "unavailable"
    assert payload["source"]["error"] == "connection reset by peer"
    assert payload["data"] == []


@pytest.mark.asyncio
async def test_snapshot_endpoint_malformed_row_degrades_never_raises(monkeypatch, hub_main) -> None:
    """A row that fails to convert (e.g. an unexpected column type) must degrade, not 500.

    The row-to-dict transform happens after a successful query, so it must still be covered by
    the same never-500 contract -- not just the query call itself.
    """

    bad_row = _sample_row("snap-bad")
    bad_row["generated_at"] = "not-a-datetime"  # .isoformat() will raise AttributeError
    conn = _FakeConn(fetchrow_result=bad_row)
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", _FakePool(conn), raising=False)

    payload = await api_routes.api_causal_geometry_snapshot()
    assert payload["source"]["degraded"] is True
    assert payload["source"]["kind"] == "unavailable"
    assert payload["data"] is None


@pytest.mark.asyncio
async def test_history_endpoint_malformed_row_degrades_never_raises(monkeypatch, hub_main) -> None:
    bad_row = _sample_row("snap-bad")
    bad_row["generated_at"] = "not-a-datetime"  # .isoformat() will raise AttributeError
    conn = _FakeConn(fetch_result=[bad_row])
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", _FakePool(conn), raising=False)

    payload = await api_routes.api_causal_geometry_history(limit=20)
    assert payload["source"]["degraded"] is True
    assert payload["source"]["kind"] == "unavailable"
    assert payload["data"] == []


def _structure_row(structure_id: str = "wbs:2026-12-09T09:00:00+00:00") -> dict:
    now = datetime(2026, 12, 9, 9, tzinfo=timezone.utc)
    return {
        "structure_id": structure_id,
        "generated_at": now,
        "window_start": now,
        "window_end": now,
        "span_start": now,
        "insufficient_data": False,
        "body_coupling": json.dumps({"observed": 1.2, "z": 1.5, "p_real": 0.95, "channels": 16}),
        "body_mind_coupling": None,
        "source_row_counts": json.dumps({"orion_biometrics_summary": 100}),
        "notes": json.dumps([]),
    }


@pytest.mark.asyncio
async def test_structure_endpoint_returns_rows_newest_first(monkeypatch, hub_main) -> None:
    conn = _FakeConn(fetch_result=[_structure_row()])
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", _FakePool(conn), raising=False)
    payload = await api_routes.api_causal_geometry_structure(limit=48)
    assert payload["source"]["degraded"] is False and payload["source"]["kind"] == "postgres"
    row = payload["data"][0]
    assert row["structure_id"] == "wbs:2026-12-09T09:00:00+00:00"
    assert row["body_coupling"]["z"] == 1.5
    assert row["body_mind_coupling"] is None
    assert row["window_end"] == "2026-12-09T09:00:00+00:00"


@pytest.mark.asyncio
async def test_structure_endpoint_degrades_without_pool(monkeypatch, hub_main) -> None:
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", None, raising=False)
    payload = await api_routes.api_causal_geometry_structure(limit=48)
    assert payload["source"]["degraded"] is True and payload["data"] == []


@pytest.mark.asyncio
async def test_structure_endpoint_empty_table_is_honest_empty_list(monkeypatch, hub_main) -> None:
    conn = _FakeConn(fetch_result=[])
    monkeypatch.setattr(hub_main.app.state, "memory_pg_pool", _FakePool(conn), raising=False)
    payload = await api_routes.api_causal_geometry_structure(limit=48)
    assert payload["source"]["degraded"] is False and payload["data"] == []
