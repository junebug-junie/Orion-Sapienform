"""Tests for GET /api/biometrics/preview/* (Cognitive EKG toggle + deep-inspect modal)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]

# Required Hub Settings fields (no defaults) for import without a live .env.
for _key, _val in (
    ("CHANNEL_VOICE_TRANSCRIPT", "orion:voice:transcript"),
    ("CHANNEL_VOICE_LLM", "orion:voice:llm"),
    ("CHANNEL_VOICE_TTS", "orion:voice:tts"),
    ("CHANNEL_COLLAPSE_INTAKE", "orion:collapse:intake"),
    ("CHANNEL_COLLAPSE_TRIAGE", "orion:collapse:triage"),
):
    os.environ.setdefault(_key, _val)


def _ensure_hub_scripts_import_path() -> None:
    for key in list(sys.modules):
        if key == "scripts" or key.startswith("scripts."):
            del sys.modules[key]
    for p in (str(REPO_ROOT), str(HUB_ROOT)):
        try:
            sys.path.remove(p)
        except ValueError:
            pass
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(HUB_ROOT))


_ensure_hub_scripts_import_path()

from scripts import biometrics_preview_routes  # noqa: E402
from scripts.biometrics_node_client import BiometricsNodeClientError  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost/test")
    monkeypatch.setenv("POSTGRES_URI", "postgresql://test:test@localhost/test")
    monkeypatch.setattr(biometrics_preview_routes, "_history_query", None)
    monkeypatch.setattr(biometrics_preview_routes, "_history_multi_query", None)
    monkeypatch.setattr(biometrics_preview_routes, "_gpu_history_query", None)
    monkeypatch.setattr(biometrics_preview_routes, "_induction_engine_factory", None)
    app = FastAPI()
    app.include_router(biometrics_preview_routes.router)
    return TestClient(app)


# --- node validation --------------------------------------------------------


def test_atlas_returns_404_decommissioned(client):
    r = client.get("/api/biometrics/preview/snapshot?node=atlas")
    assert r.status_code == 404
    assert r.json()["detail"]["error"] == "node_decommissioned"


def test_unknown_node_returns_404_unknown(client):
    r = client.get("/api/biometrics/preview/snapshot?node=not-a-node")
    assert r.status_code == 404
    assert r.json()["detail"]["error"] == "unknown_node"


def test_node_is_case_insensitive(client, monkeypatch):
    async def fake_snapshot(node):
        assert node == "athena"
        return {"nodes": {"athena": {"status": "ok"}}}

    monkeypatch.setattr(
        biometrics_preview_routes.biometrics_node_client, "fetch_snapshot", fake_snapshot
    )
    r = client.get("/api/biometrics/preview/snapshot?node=ATHENA")
    assert r.status_code == 200
    assert r.json()["node"] == "athena"


# --- /snapshot ---------------------------------------------------------------


def test_snapshot_happy_path(client, monkeypatch):
    async def fake_snapshot(node):
        return {
            "nodes": {
                "athena": {
                    "status": "ok",
                    "reason": None,
                    "as_of": "2026-09-02T00:00:00Z",
                    "freshness_s": 3.1,
                    "summary": {"composites": {"strain": 0.2}},
                    "induction": {"gpu_util": {"level": 0.1}},
                }
            }
        }

    monkeypatch.setattr(
        biometrics_preview_routes.biometrics_node_client, "fetch_snapshot", fake_snapshot
    )
    r = client.get("/api/biometrics/preview/snapshot?node=athena")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["status"] == "ok"
    assert body["summary"]["composites"]["strain"] == pytest.approx(0.2)


def test_snapshot_node_unreachable_degrades_not_raises(client, monkeypatch):
    async def fake_snapshot(node):
        raise BiometricsNodeClientError("unreachable")

    monkeypatch.setattr(
        biometrics_preview_routes.biometrics_node_client, "fetch_snapshot", fake_snapshot
    )
    r = client.get("/api/biometrics/preview/snapshot?node=circe")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["error"] == "node_unreachable"


def test_snapshot_forwards_cluster_measurements_by_node(client, monkeypatch):
    """Athena's own /snapshot carries circe's proxied wattage in cluster.measurements_by_node
    (per-node, pre-aggregation) -- the route must pass it through under
    cluster_measurements_by_node so the frontend can read circe's watts without a fleet sum
    losing which machine drew how much."""

    async def fake_snapshot(node):
        return {
            "nodes": {"athena": {"status": "ok", "summary": {"composites": {"strain": 0.1}}}},
            "cluster": {
                "composite": {"strain": 0.1},
                "trend": {},
                "measurements_by_node": {
                    "athena": {"chassis_watts": 390.0},
                    "circe": {"chassis_watts": 512.0, "pdu_watts": 512.0},
                },
            },
        }

    monkeypatch.setattr(
        biometrics_preview_routes.biometrics_node_client, "fetch_snapshot", fake_snapshot
    )
    r = client.get("/api/biometrics/preview/snapshot?node=athena")
    assert r.status_code == 200
    body = r.json()
    assert body["cluster_measurements_by_node"]["athena"]["chassis_watts"] == pytest.approx(390.0)
    assert body["cluster_measurements_by_node"]["circe"]["chassis_watts"] == pytest.approx(512.0)


def test_snapshot_cluster_measurements_by_node_absent_is_none_not_zero(client, monkeypatch):
    """Circe's own /snapshot has no cluster aggregation (its PDU-proxy poller is empty) --
    absence must read as None, never as an empty dict that could be mistaken for 'measured
    nothing'."""

    async def fake_snapshot(node):
        return {"nodes": {"circe": {"status": "ok", "summary": {}}}}

    monkeypatch.setattr(
        biometrics_preview_routes.biometrics_node_client, "fetch_snapshot", fake_snapshot
    )
    r = client.get("/api/biometrics/preview/snapshot?node=circe")
    assert r.status_code == 200
    assert r.json()["cluster_measurements_by_node"] is None


# --- /history ------------------------------------------------------------


def test_history_unknown_channel_returns_400(client):
    r = client.get("/api/biometrics/preview/history?node=athena&channel=not_a_channel")
    assert r.status_code == 400


def test_history_invalid_window_returns_400(client):
    r = client.get("/api/biometrics/preview/history?node=athena&channel=strain&window=1h")
    assert r.status_code == 400


def test_history_happy_path(client, monkeypatch):
    from datetime import datetime, timezone

    async def rows(*, node, channel, column, hours):
        assert node == "athena"
        assert channel == "gpu_util"
        assert column == "pressures"
        assert hours == 24
        return [
            {"t": datetime(2026, 9, 2, 0, 0, 0, tzinfo=timezone.utc), "v": 0.1},
            {"t": datetime(2026, 9, 2, 0, 5, 0, tzinfo=timezone.utc), "v": 0.9},
        ]

    monkeypatch.setattr(biometrics_preview_routes, "_history_query", rows)
    r = client.get("/api/biometrics/preview/history?node=athena&channel=gpu_util")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["n_raw"] == 2
    assert len(body["series"]) == 2
    assert body["series"][0]["v"] == pytest.approx(0.1)


def test_history_chassis_watts_reads_from_measurements_column(client, monkeypatch):
    """chassis_watts is a raw-units channel living in the `measurements` JSONB column, not
    `pressures`/`composites` like every other known channel."""
    from datetime import datetime, timezone

    async def rows(*, node, channel, column, hours):
        assert channel == "chassis_watts"
        assert column == "measurements"
        return [{"t": datetime(2026, 9, 2, 0, 0, 0, tzinfo=timezone.utc), "v": 390.0}]

    monkeypatch.setattr(biometrics_preview_routes, "_history_query", rows)
    r = client.get("/api/biometrics/preview/history?node=athena&channel=chassis_watts")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["series"][0]["v"] == pytest.approx(390.0)


def test_history_db_failure_returns_ok_false(client, monkeypatch):
    async def failing(*, node, channel, column, hours):
        raise OSError("db unavailable")

    monkeypatch.setattr(biometrics_preview_routes, "_history_query", failing)
    r = client.get("/api/biometrics/preview/history?node=athena&channel=strain")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["series"] == []
    assert body["error"] == "history_unavailable"


# --- /history_multi ---------------------------------------------------------
#
# Added because the modal's "Trended" section originally called /history
# once per channel (up to 14 concurrent asyncpg connections per node-detail
# open, no pooling -- review finding, PR #2010 connection-ceiling history).
# One request, one connection, every channel back in one response.


def test_history_multi_unknown_channel_returns_400(client):
    r = client.get("/api/biometrics/preview/history_multi?node=athena&channels=strain,not_a_channel")
    assert r.status_code == 400
    assert "not_a_channel" in r.json()["detail"]["channels"]


def test_history_multi_empty_channels_returns_400(client):
    r = client.get("/api/biometrics/preview/history_multi?node=athena&channels=")
    assert r.status_code == 400


def test_history_multi_invalid_window_returns_400(client):
    r = client.get("/api/biometrics/preview/history_multi?node=athena&channels=strain&window=1h")
    assert r.status_code == 400


def test_history_multi_happy_path_one_connection_many_channels(client, monkeypatch):
    from datetime import datetime, timezone

    call_count = {"n": 0}

    async def rows(*, node, columns_by_channel, hours):
        call_count["n"] += 1
        assert node == "athena"
        assert columns_by_channel == {"strain": "composites", "gpu_util": "pressures"}
        assert hours == 24
        return [
            {"t": datetime(2026, 9, 2, 0, 0, 0, tzinfo=timezone.utc), "strain": 0.1, "gpu_util": None},
            {"t": datetime(2026, 9, 2, 0, 5, 0, tzinfo=timezone.utc), "strain": 0.2, "gpu_util": 0.9},
        ]

    monkeypatch.setattr(biometrics_preview_routes, "_history_multi_query", rows)
    r = client.get("/api/biometrics/preview/history_multi?node=athena&channels=strain,gpu_util")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    # exactly one query call regardless of channel count -- the whole point
    assert call_count["n"] == 1
    assert len(body["series"]["strain"]) == 2
    # gpu_util's first point was None -- absent, not zero-filled
    assert len(body["series"]["gpu_util"]) == 1
    assert body["series"]["gpu_util"][0]["v"] == pytest.approx(0.9)
    assert body["n_raw"]["strain"] == 2
    assert body["n_raw"]["gpu_util"] == 1


def test_history_multi_db_failure_returns_ok_false_for_every_channel(client, monkeypatch):
    async def failing(*, node, columns_by_channel, hours):
        raise OSError("db unavailable")

    monkeypatch.setattr(biometrics_preview_routes, "_history_multi_query", failing)
    r = client.get("/api/biometrics/preview/history_multi?node=athena&channels=strain,gpu_util")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["series"] == {"strain": [], "gpu_util": []}
    assert body["error"] == "history_unavailable"


# --- /induction ------------------------------------------------------------


def test_induction_reuses_shared_helper(client, monkeypatch):
    captured = {}

    def fake_latest(engine, nodes, **kwargs):
        captured["nodes"] = nodes
        return {"athena": {"gpu_util": {"level": 0.4, "trend": 0.1}}}

    monkeypatch.setattr(
        biometrics_preview_routes, "latest_biometrics_induction_by_node", fake_latest
    )
    monkeypatch.setattr(biometrics_preview_routes, "_induction_engine_factory", lambda: object())

    r = client.get("/api/biometrics/preview/induction?node=athena")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["metrics"]["gpu_util"]["level"] == pytest.approx(0.4)
    assert captured["nodes"] == ["athena"]


def test_induction_no_row_returns_ok_false_not_error(client, monkeypatch):
    monkeypatch.setattr(
        biometrics_preview_routes, "latest_biometrics_induction_by_node", lambda engine, nodes, **k: {}
    )
    monkeypatch.setattr(biometrics_preview_routes, "_induction_engine_factory", lambda: object())

    r = client.get("/api/biometrics/preview/induction?node=circe")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["metrics"] == {}


# --- /gpu ------------------------------------------------------------
# Stage 5.5: GPU lane labels come from the GPU pool's live state (Hub's pool feed),
# not from the deleted GPU_LANE_MAP_{ATHENA,CIRCE}_JSON keys.

from datetime import datetime, timedelta, timezone  # noqa: E402

_NOW = datetime(2026, 9, 29, 20, 0, 0, tzinfo=timezone.utc)


def _pool_state(**over: Any) -> dict[str, Any]:
    """A GpuPoolStateV1 payload shaped like the live one on 2026-09-29 (gpu2 on diffusion)."""
    state: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "observe",
        "config_digest": "d",
        "host": "circe",
        "cards": [
            {"card": "gpu0", "index": 0, "lent": True, "swapped_in": [], "swap_state": "idle"},
            {"card": "gpu1", "index": 1, "swapped_in": [], "swap_state": "idle"},
            {"card": "gpu2", "index": 2, "swapped_in": [], "swap_state": "idle"},
            {"card": "gpu3", "index": 3, "swapped_in": [], "swap_state": "idle"},
        ],
        "roles": [
            {"role": "chat", "cards": ["gpu0"], "status": "confirmed"},
            {"role": "agent", "cards": ["gpu1"], "status": "confirmed"},
            {"role": "agent-gpu2", "cards": ["gpu2"], "status": "unloaded"},
            {"role": "metacog", "cards": ["gpu3"], "status": "confirmed"},
            {"role": "fast", "cards": ["gpu3"], "status": "confirmed"},
            {"role": "world", "cards": ["gpu2"], "status": "static"},
            {"role": "diffusion", "cards": ["gpu2"], "status": "static"},
            {"role": "experiment", "cards": ["gpu0", "gpu1", "gpu2", "gpu3"], "status": "unloaded"},
        ],
    }
    state.update(over)
    return state


def _set_pool_state(monkeypatch, state: Any) -> None:
    routes = biometrics_preview_routes.gpu_pool_routes
    feed = routes.GpuPoolFeed()
    if state is not None:
        feed.absorb(routes.GPU_POOL_STATE_CHANNEL, state)
    monkeypatch.setattr(routes, "feed", feed)


def test_pool_labels_match_the_live_shape():
    labels, default = biometrics_preview_routes.lane_map_from_pool_state(
        "circe", _pool_state(generated_at=_NOW.isoformat()), now=_NOW
    )
    assert labels == {"0": "chat (lent)", "1": "agent", "2": "world, diffusion", "3": "metacog, fast"}
    assert default == "unassigned"


def test_multi_host_pool_labels_each_node_only_with_its_own_cards():
    """hecate's card is index 0 like circe's gpu0: each node gets only the cards whose host it is."""
    state = _pool_state(generated_at=_NOW.isoformat())
    state["cards"].append({"card": "hecate-gpu0", "index": 0, "host": "hecate", "lent": True,
                           "swapped_in": [], "swap_state": "idle"})
    state["roles"].append({"role": "agent-deep", "cards": ["hecate-gpu0"], "status": "confirmed"})
    lm = biometrics_preview_routes.lane_map_from_pool_state
    assert lm("circe", state, now=_NOW)[0]["0"] == "chat (lent)"
    assert lm("hecate", state, now=_NOW) == ({"0": "agent-deep (lent)"}, "unassigned")
    assert lm("athena", state, now=_NOW) == ({}, "unassigned")


def test_pool_labels_follow_a_swap():
    """27B loaded on gpu2: diffusion is evicted, so it is not on the card."""
    state = _pool_state(generated_at=_NOW.isoformat())
    for role in state["roles"]:
        if role["role"] == "agent-gpu2":
            role["status"] = "confirmed"
        if role["role"] == "diffusion":
            role["status"] = "evicted"
    state["cards"][2]["swapped_in"] = ["agent-gpu2"]
    labels, _ = biometrics_preview_routes.lane_map_from_pool_state("circe", state, now=_NOW)
    assert labels["2"] == "agent-gpu2, world"


def test_pool_labels_mark_unhealthy_and_in_flight_cards():
    state = _pool_state(generated_at=_NOW.isoformat())
    state["roles"][6]["status"] = "down"   # diffusion
    state["cards"][2].update(swap_state="loading", swap_role="agent-gpu2")
    labels, _ = biometrics_preview_routes.lane_map_from_pool_state("circe", state, now=_NOW)
    assert labels["2"] == "world, diffusion [down] [loading agent-gpu2]"
    del state["roles"][5]["status"]   # world: a row without a status is unknown, not "None"
    labels, _ = biometrics_preview_routes.lane_map_from_pool_state("circe", state, now=_NOW)
    assert labels["2"].startswith("world [unknown], diffusion [down]")


def test_pool_labels_never_guess():
    fresh = _NOW.isoformat()
    lm = biometrics_preview_routes.lane_map_from_pool_state
    # athena has no pool (non-goal): unassigned, as before
    assert lm("athena", _pool_state(generated_at=fresh), now=_NOW) == ({}, "unassigned")
    # no state / a pre-5.5 pool (no host, no index) / a stale state: unknown, not "unassigned"
    assert lm("circe", None, now=_NOW) == ({}, "no pool state")
    pre55 = _pool_state(generated_at=fresh)
    del pre55["host"]
    assert lm("circe", pre55, now=_NOW) == ({}, "no pool state")
    stale = (_NOW - timedelta(seconds=biometrics_preview_routes.POOL_STATE_MAX_AGE_SEC + 1)).isoformat()
    assert lm("circe", _pool_state(generated_at=stale), now=_NOW) == ({}, "no pool state")
    assert lm("circe", _pool_state(generated_at="garbage"), now=_NOW) == ({}, "no pool state")
    # a card whose YAML has no index is not labelled
    noidx = _pool_state(generated_at=fresh)
    del noidx["cards"][1]["index"]
    assert "1" not in lm("circe", noidx, now=_NOW)[0]


def test_gpu_route_without_pool_state_says_so(client, monkeypatch):
    async def fake_raw_recent(node, *, limit=10):
        return {"items": [{"timestamp": "t", "raw": {"gpu": {"gpus": [{"index": "2"}]}}}]}

    monkeypatch.setattr(
        biometrics_preview_routes.biometrics_node_client, "fetch_raw_recent", fake_raw_recent
    )
    _set_pool_state(monkeypatch, None)
    card = client.get("/api/biometrics/preview/gpu?node=circe").json()["gpus"][0]
    assert card["lane"] == "no pool state"
    assert card["lane_assigned"] is False


def test_static_lane_map_keys_are_gone():
    """Kill means kill: the hand-maintained keys are not a fallback."""
    from scripts.settings import settings

    assert not hasattr(settings, "GPU_LANE_MAP_ATHENA_JSON")
    assert not hasattr(settings, "GPU_LANE_MAP_CIRCE_JSON")
    assert not hasattr(biometrics_preview_routes, "_parse_lane_map")



def test_gpu_happy_path_with_lane_map_and_processes(client, monkeypatch):
    async def fake_raw_recent(node, *, limit=10):
        return {
            "items": [
                {
                    "timestamp": "2026-09-02T00:00:30Z",
                    "raw": {
                        "gpu": {
                            "gpus": [
                                {
                                    "index": "0",
                                    "name": "Tesla P4",
                                    "utilization_gpu": "9",
                                    "memory_used_mb": "600",
                                    "memory_total_mb": "7680",
                                    "power_draw_watts": "23.0",
                                    "processes": [{"pid": "1", "process_name": "python3"}],
                                }
                            ]
                        }
                    },
                },
                {
                    "timestamp": "2026-09-02T00:00:00Z",
                    "raw": {"gpu": {"gpus": [{"index": "0", "utilization_gpu": "8"}]}},
                },
            ]
        }

    monkeypatch.setattr(
        biometrics_preview_routes.biometrics_node_client, "fetch_raw_recent", fake_raw_recent
    )
    _set_pool_state(monkeypatch, _pool_state())

    r = client.get("/api/biometrics/preview/gpu?node=circe")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    card = body["gpus"][0]
    assert card["lane"] == "chat (lent)"
    assert card["lane_assigned"] is True
    assert card["processes"][0]["process_name"] == "python3"
    assert len(card["trend"]) == 2
    # trend is chronological (oldest first) for charting
    assert card["trend"][0]["utilization_gpu"] == "8"
    assert card["trend"][1]["utilization_gpu"] == "9"


def test_gpu_unmapped_index_renders_unassigned(client, monkeypatch):
    async def fake_raw_recent(node, *, limit=10):
        return {
            "items": [
                {
                    "timestamp": "2026-09-02T00:00:00Z",
                    "raw": {"gpu": {"gpus": [{"index": "6", "utilization_gpu": "95"}]}},
                }
            ]
        }

    monkeypatch.setattr(
        biometrics_preview_routes.biometrics_node_client, "fetch_raw_recent", fake_raw_recent
    )
    _set_pool_state(monkeypatch, _pool_state())

    r = client.get("/api/biometrics/preview/gpu?node=circe")
    assert r.status_code == 200
    # index 6 has no card in the pool YAML: never guessed
    assert r.json()["gpus"][0]["lane"] == "unassigned"
    assert r.json()["gpus"][0]["lane_assigned"] is False


def test_router_registered_on_api_routes():
    from scripts import api_routes

    paths = {getattr(route, "path", None) for route in api_routes.router.routes}
    assert "/api/biometrics/preview/snapshot" in paths
    assert "/api/biometrics/preview/gpu" in paths


# --------------------------------------------------------------------------
# Live-DB integration tests
# --------------------------------------------------------------------------
#
# Confirmed live 2026-09-02: query_channel_history_rows/
# query_multi_channel_history_rows originally cast the bound cutoff
# parameter as `$2::timestamptz`, which asyncpg rejects for a plain ISO
# string ("expected a datetime.date or datetime.datetime instance, got
# 'str'") -- every other test in this file mocks the DB layer (_history_query/
# _history_multi_query injected directly), so this asyncpg-level parameter-
# binding error was invisible to the suite and only surfaced against the
# real deployed database. These two tests hit the actual local Postgres
# (same one CLAUDE.md documents as directly queryable) so this class of bug
# fails the suite, not just a live curl after deploy.

import asyncio
import os

_LOCAL_DATABASE_URL = (
    os.getenv("ORION_TEST_PG_URI") or os.getenv("ORION_TEST_DATABASE_URL") or ""
).strip()


def test_preview_history_queries_bind_sql_writer_varchar_cutoff(monkeypatch):
    """Preview routes share the same TEXT timestamp column — ISO-Z must not return."""
    from datetime import datetime, timezone

    captured: dict[str, Any] = {}

    class FakeConnection:
        async def fetch(self, sql, *args):
            captured.setdefault("calls", []).append((sql, args))
            return []

    class FakePool:
        def acquire(self, timeout=None):
            class _Ctx:
                async def __aenter__(self_inner):
                    return FakeConnection()

                async def __aexit__(self_inner, *exc):
                    return False

            return _Ctx()

    async def fake_pool():
        return FakePool()

    now = datetime(2026, 9, 13, 3, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(biometrics_preview_routes, "_pg_pool", fake_pool)
    monkeypatch.setattr(biometrics_preview_routes, "_now_utc", lambda: now)

    asyncio.run(
        biometrics_preview_routes.query_channel_history_rows(
            node="athena", channel="strain", column="composites", hours=24
        )
    )
    asyncio.run(
        biometrics_preview_routes.query_multi_channel_history_rows(
            node="athena",
            columns_by_channel={"strain": "composites"},
            hours=24,
        )
    )
    asyncio.run(biometrics_preview_routes.query_gpu_history_rows(node="athena", hours=24))
    expected = "2026-09-12 03:00:00.000000+00"
    assert len(captured["calls"]) == 3
    for _sql, args in captured["calls"]:
        assert args[0] == "athena"
        assert args[1] == expected
        assert "T" not in args[1]
        assert args[1].endswith("+00")


def _local_postgres_reachable() -> bool:
    if not _LOCAL_DATABASE_URL:
        return False
    try:
        import asyncpg
    except ImportError:
        return False

    async def _try():
        conn = await asyncpg.connect(dsn=_LOCAL_DATABASE_URL, timeout=2)
        await conn.close()

    try:
        asyncio.run(_try())
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _local_postgres_reachable(), reason="local Postgres not reachable")
@pytest.mark.asyncio
async def test_query_channel_history_rows_against_real_postgres_does_not_raise(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", _LOCAL_DATABASE_URL)
    # Real asyncpg parameter binding, not the mocked _history_query seam --
    # this is the whole point: prove the query itself is valid SQL with
    # valid parameter types, whether or not any rows come back.
    rows = await biometrics_preview_routes.query_channel_history_rows(
        node="athena", channel="strain", column="composites", hours=24
    )
    assert isinstance(rows, list)


@pytest.mark.skipif(not _local_postgres_reachable(), reason="local Postgres not reachable")
@pytest.mark.asyncio
async def test_query_multi_channel_history_rows_against_real_postgres_does_not_raise(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", _LOCAL_DATABASE_URL)
    rows = await biometrics_preview_routes.query_multi_channel_history_rows(
        node="athena",
        columns_by_channel={"strain": "composites", "gpu_util": "pressures"},
        hours=24,
    )
    assert isinstance(rows, list)


@pytest.mark.skipif(not _local_postgres_reachable(), reason="local Postgres not reachable")
def test_history_endpoint_against_real_postgres_returns_ok_true(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", _LOCAL_DATABASE_URL)
    app = FastAPI()
    app.include_router(biometrics_preview_routes.router)
    tc = TestClient(app)
    r = tc.get("/api/biometrics/preview/history?node=athena&channel=strain&window=24h")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True, body  # was False with "history_unavailable" under the bug


@pytest.mark.skipif(not _local_postgres_reachable(), reason="local Postgres not reachable")
def test_history_multi_endpoint_against_real_postgres_returns_ok_true(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", _LOCAL_DATABASE_URL)
    app = FastAPI()
    app.include_router(biometrics_preview_routes.router)
    tc = TestClient(app)
    r = tc.get("/api/biometrics/preview/history_multi?node=athena&channels=strain,gpu_util&window=24h")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True, body  # was False with "history_unavailable" under the bug


# --- /induction: off the event loop, bounded, pooled engine ----------------
#
# Regression cover for the 2026-09-03 incident: `/induction` called the
# synchronous `latest_biometrics_induction_by_node` inline from an `async def`
# route. While that query ran, the hub's event loop was blocked and served
# nothing at all -- confirmed live, a request for a static JS file stalled
# 47-60s and four concurrent /induction calls pushed an unrelated endpoint
# from 8ms to 1.10s. Operator-visible symptom: "tabs take 30 seconds to load".


def test_induction_runs_off_the_event_loop(client, monkeypatch):
    """The blocking helper must execute on a worker thread, not the loop.

    Asserted by thread identity rather than by timing: a duration-based test
    would pass just as well against the blocking version on a fast enough
    query, which is exactly how this shipped unnoticed. `asyncio.to_thread`
    runs in a non-main thread; inline execution would run in the loop's
    thread, which under TestClient is the thread the portal is driving.
    """
    import asyncio
    import threading

    seen: dict[str, Any] = {}

    def fake_latest(engine, nodes, **kwargs):
        seen["thread"] = threading.current_thread()
        try:
            asyncio.get_running_loop()
            seen["on_loop"] = True
        except RuntimeError:
            seen["on_loop"] = False
        return {"athena": {"gpu_util": {"level": 0.4, "trend": 0.1}}}

    monkeypatch.setattr(
        biometrics_preview_routes, "latest_biometrics_induction_by_node", fake_latest
    )
    monkeypatch.setattr(biometrics_preview_routes, "_induction_engine_factory", lambda: object())

    r = client.get("/api/biometrics/preview/induction?node=athena")
    assert r.status_code == 200
    assert r.json()["ok"] is True
    # No running loop in the calling thread == not executing on the event loop.
    # This is the only assertion here that discriminates: under TestClient the
    # loop runs on a portal thread, so "not the main thread" was ALSO true of
    # the pre-fix inline call and proved nothing.
    assert seen["on_loop"] is False, "blocking query ran on the event loop"


def test_induction_slow_query_does_not_stall_the_loop(client, monkeypatch):
    """The loop must keep making progress WHILE the query is still running.

    An earlier version of this test counted `await asyncio.sleep(0)` ticks and
    asserted the count. That could not fail: if the loop were fully blocked the
    ticks would merely happen later and still total 20. Verified by
    reconstructing the pre-fix inline route -- it scored a clean 20/20.

    So assert on WHEN, not how many. Every tick is timestamped, and the test
    requires that ticks landed while the worker thread was inside its sleep.
    Under the pre-fix inline call no tick can land in that window, because the
    loop is inside the blocking call for the whole of it.
    """
    import asyncio
    import threading
    import time

    QUERY_SEC = 0.25
    entered = threading.Event()
    window: dict[str, float] = {}

    def slow_latest(engine, nodes, **kwargs):
        window["start"] = time.perf_counter()
        entered.set()
        time.sleep(QUERY_SEC)
        window["end"] = time.perf_counter()
        return {"athena": {"gpu_util": {"level": 0.4}}}

    monkeypatch.setattr(
        biometrics_preview_routes, "latest_biometrics_induction_by_node", slow_latest
    )
    monkeypatch.setattr(biometrics_preview_routes, "_induction_engine_factory", lambda: object())
    monkeypatch.setattr(
        biometrics_preview_routes.settings, "BIOMETRICS_INDUCTION_FETCH_TIMEOUT_SEC", 5.0
    )

    async def drive():
        route = biometrics_preview_routes.api_biometrics_preview_induction
        task = asyncio.ensure_future(route(node="athena"))
        while not entered.is_set():
            await asyncio.sleep(0.001)
        tick_times = []
        while not task.done():
            await asyncio.sleep(0.005)
            tick_times.append(time.perf_counter())
        return await task, tick_times

    body, tick_times = asyncio.run(drive())
    assert body["ok"] is True

    start, end = window["start"], window["end"]
    during = [t for t in tick_times if start < t < end]
    # A blocked loop cannot schedule anything between start and end. Require
    # several, not one, so a single boundary tick cannot carry the assertion.
    assert len(during) >= 5, (
        f"only {len(during)} loop ticks landed during the {QUERY_SEC}s query "
        f"({len(tick_times)} total) -- the loop was blocked"
    )


def test_induction_timeout_reports_absence_not_a_crash(client, monkeypatch):
    """Timing out renders as an honest absent reading, never a 500 or a zero."""
    import time

    def hanging_latest(engine, nodes, **kwargs):
        time.sleep(1.0)
        return {"athena": {"gpu_util": {"level": 0.4}}}

    monkeypatch.setattr(
        biometrics_preview_routes, "latest_biometrics_induction_by_node", hanging_latest
    )
    monkeypatch.setattr(biometrics_preview_routes, "_induction_engine_factory", lambda: object())
    monkeypatch.setattr(
        biometrics_preview_routes.settings, "BIOMETRICS_INDUCTION_FETCH_TIMEOUT_SEC", 0.05
    )

    r = client.get("/api/biometrics/preview/induction?node=athena")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["metrics"] == {}
    assert body["error"] == "induction_timeout"


def test_induction_engine_is_built_once_with_a_statement_timeout(monkeypatch):
    """Polled route: one engine for the process, not one per request.

    Also pins the statement_timeout GUC. Without it, a query that outlives the
    asyncio timeout keeps a Postgres backend (and its parallel workers) busy
    after the requester has already given up -- the asyncio timeout abandons
    the thread, it does not cancel the query.
    """
    built: list[dict[str, Any]] = []

    class _FakeEngine:
        pass

    def fake_create_engine(uri, **kwargs):
        built.append({"uri": uri, **kwargs})
        return _FakeEngine()

    import sqlalchemy

    monkeypatch.setattr(sqlalchemy, "create_engine", fake_create_engine)
    monkeypatch.setattr(biometrics_preview_routes, "_induction_engine_factory", None)
    monkeypatch.setattr(biometrics_preview_routes, "_INDUCTION_ENGINE", None)
    monkeypatch.setattr(biometrics_preview_routes, "_INDUCTION_ENGINE_URI", "")
    monkeypatch.setenv("POSTGRES_URI", "postgresql://test:test@localhost/test")
    monkeypatch.setattr(
        biometrics_preview_routes.settings, "BIOMETRICS_INDUCTION_STATEMENT_TIMEOUT_MS", 1234
    )

    first = biometrics_preview_routes._induction_engine()
    second = biometrics_preview_routes._induction_engine()

    assert first is second, "engine rebuilt per call on a polled route"
    assert len(built) == 1, f"create_engine called {len(built)} times, expected 1"
    assert "statement_timeout=1234" in built[0]["connect_args"]["options"]


def test_history_board_temp_reads_from_measurements_column(client, monkeypatch):
    """board_temp_c_max (motherboard chipset/VR heat, degrees C) is a raw-units channel in
    the `measurements` JSONB column, same as chassis_watts."""
    from datetime import datetime, timezone

    async def rows(*, node, channel, column, hours):
        assert channel == "board_temp_c_max"
        assert column == "measurements"
        return [{"t": datetime(2026, 10, 9, 0, 0, 0, tzinfo=timezone.utc), "v": 45.0}]

    monkeypatch.setattr(biometrics_preview_routes, "_history_query", rows)
    r = client.get("/api/biometrics/preview/history?node=circe&channel=board_temp_c_max")
    assert r.status_code == 200
    assert r.json()["series"][0]["v"] == pytest.approx(45.0)


# --- /gpu: temperature and a trend of every charted reading ---------------------------------


def _live_shaped_items() -> dict[str, Any]:
    """Two /raw/recent samples shaped like athena's on 2026-12-24: nvidia-smi text with a leading
    space, `gpu_index` / `gpu_name` / `temperature_gpu_c`, newest first."""
    def card(util: str, mem: str, watts: str, temp: str) -> dict[str, Any]:
        return {
            "gpu_index": "1", "gpu_name": " Tesla T10", "utilization_gpu": util,
            "memory_used_mb": mem, "memory_total_mb": " 16384", "power_draw_watts": watts,
            "temperature_gpu_c": temp, "power_limit_watts": " 150.00", "processes": [],
        }
    return {
        "items": [
            {"timestamp": "2026-12-24T11:40:28Z", "raw": {"gpu": {"gpus": [card(" 98", " 12505", " 100.52", " 78")]}}},
            {"timestamp": "2026-12-24T11:39:58Z", "raw": {"gpu": {"gpus": [card(" 5", " 12000", " 31.00", "[N/A]")]}}},
        ]
    }


def test_gpu_card_carries_temperature_and_power_limit_as_numbers():
    card = biometrics_preview_routes.gpu_cards_from_raw_recent(_live_shaped_items(), {})[0]
    assert card["index"] == "1"
    assert card["temperature_c"] == pytest.approx(78.0)
    assert card["power_limit_watts"] == pytest.approx(150.0)


def test_gpu_trend_holds_every_charted_reading_oldest_first_and_absent_is_not_zero():
    trend = biometrics_preview_routes.gpu_cards_from_raw_recent(_live_shaped_items(), {})[0]["trend"]
    assert [p["t"] for p in trend] == ["2026-12-24T11:39:58Z", "2026-12-24T11:40:28Z"]
    assert trend[1]["temperature_c"] == pytest.approx(78.0)
    assert trend[1]["memory_used_mb"] == pytest.approx(12505.0)
    assert trend[1]["power_draw_watts"] == pytest.approx(100.52)
    # nvidia-smi could not read the temperature on the older sample: absent, never 0
    assert trend[0]["temperature_c"] is None


def test_gpu_route_serves_hecate_and_the_full_fifty_minute_window(client, monkeypatch):
    asked: dict[str, Any] = {}

    async def fake_raw_recent(node, *, limit=10):
        asked.update(node=node, limit=limit)
        return _live_shaped_items()

    monkeypatch.setattr(
        biometrics_preview_routes.biometrics_node_client, "fetch_raw_recent", fake_raw_recent
    )
    _set_pool_state(monkeypatch, None)
    r = client.get("/api/biometrics/preview/gpu?node=hecate&limit=100")
    assert r.status_code == 200
    assert asked == {"node": "hecate", "limit": 100}
    assert r.json()["gpus"][0]["temperature_c"] == pytest.approx(78.0)
    assert client.get("/api/biometrics/preview/gpu?node=hecate&limit=101").status_code == 422


# --- /gpu_history ---------------------------------------------------------------------------

_HIST_NOW = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)


def _summary_row(minutes_ago: float, **measurements: Any) -> dict[str, Any]:
    at = _HIST_NOW - timedelta(minutes=minutes_ago)
    # sql-writer's TEXT form: space separator, "+00"
    return {"t": at.strftime("%Y-%m-%d %H:%M:%S.%f") + "+00", "m": measurements}


def test_gpu_history_averages_a_bucket_and_keeps_its_peak():
    # 24h / 288 points = 300 s buckets: the two rows at 60 s and 30 s ago share the last bucket
    rows = [
        _summary_row(1.0, gpu0_temp_c=60.0, gpu0_watts=100.0, gpu0_mem_used_mb=1024.0, gpu0_mem_total_mb=32768.0),
        _summary_row(0.5, gpu0_temp_c=80.0, gpu0_watts=200.0, gpu0_mem_used_mb=3072.0, gpu0_mem_total_mb=32768.0),
    ]
    cards, bucket_sec, _ = biometrics_preview_routes.gpu_history_from_rows(rows, hours=24, now=_HIST_NOW)
    assert bucket_sec == pytest.approx(300.0)
    assert [c["index"] for c in cards] == ["0"]
    card = cards[0]
    assert card["memory_total_mb"] == pytest.approx(32768.0)
    assert set(card["series"]) == {"temperature_c", "power_draw_watts", "memory_used_mb"}
    (point,) = card["series"]["temperature_c"]
    assert point["v"] == pytest.approx(70.0)
    assert point["max"] == pytest.approx(80.0)
    assert point["t"] == "2026-12-24T11:57:30Z"  # the middle of the last 5-minute bucket
    assert card["stats"]["temperature_c"] == {"min": 60.0, "max": 80.0}
    assert card["series"]["memory_used_mb"][0]["v"] == pytest.approx(2048.0)


def test_gpu_history_leaves_a_gap_for_an_outage_and_never_writes_a_zero():
    rows = [
        _summary_row(600.0, gpu0_temp_c=50.0),
        _summary_row(1.0, gpu0_temp_c=55.0),
        # this row has no temperature for card 0 at all, and a value that is not a number
        _summary_row(300.0, gpu0_watts="[N/A]", gpu1_temp_c=None),
    ]
    cards, _, _ = biometrics_preview_routes.gpu_history_from_rows(rows, hours=24, now=_HIST_NOW)
    assert [c["index"] for c in cards] == ["0"]  # card 1 never had a usable reading
    temps = cards[0]["series"]["temperature_c"]
    assert [p["v"] for p in temps] == [50.0, 55.0]  # two points ten hours apart, nothing between
    assert "power_draw_watts" not in cards[0]["series"]
    assert cards[0]["memory_total_mb"] is None


def test_gpu_history_reads_jsonb_handed_back_as_text_and_splits_cards():
    rows = [
        {"t": "2026-12-24 11:59:00.000000+00", "m": '{"gpu0_temp_c": 47, "gpu1_temp_c": 44, "gpu10_watts": 9}'},
        {"t": "2026-12-24 11:58:00.000000+00", "m": "not json"},
        {"t": "garbage", "m": {"gpu0_temp_c": 99}},
        {"t": "2026-12-24 11:57:00.000000+00", "m": None},
    ]
    cards, _, _ = biometrics_preview_routes.gpu_history_from_rows(rows, hours=24, now=_HIST_NOW)
    assert [c["index"] for c in cards] == ["0", "1", "10"]
    assert cards[0]["stats"]["temperature_c"] == {"min": 47.0, "max": 47.0}


def test_gpu_history_route_happy_path(client, monkeypatch):
    seen: dict[str, Any] = {}

    async def fake_query(*, node, hours):
        seen.update(node=node, hours=hours)
        return [_summary_row(1.0, gpu0_temp_c=61.0, gpu0_mem_total_mb=32768.0)]

    monkeypatch.setattr(biometrics_preview_routes, "_gpu_history_query", fake_query)
    monkeypatch.setattr(biometrics_preview_routes, "_now_utc", lambda: _HIST_NOW)
    r = client.get("/api/biometrics/preview/gpu_history?node=hecate&window=7d")
    assert r.status_code == 200
    body = r.json()
    assert seen == {"node": "hecate", "hours": 168}
    assert body["ok"] is True
    assert body["node"] == "hecate" and body["window"] == "7d"
    assert body["bucket_sec"] == pytest.approx(168 * 3600 / 288)
    assert body["cards"][0]["series"]["temperature_c"][0]["v"] == pytest.approx(61.0)


def test_gpu_history_route_says_unavailable_instead_of_failing(client, monkeypatch):
    async def boom(*, node, hours):
        raise RuntimeError("postgres down")

    monkeypatch.setattr(biometrics_preview_routes, "_gpu_history_query", boom)
    body = client.get("/api/biometrics/preview/gpu_history?node=circe").json()
    assert body == {"ok": False, "node": "circe", "window": "24h", "cards": [], "error": "history_unavailable"}


def test_gpu_history_points_sit_on_a_grid_so_an_empty_bucket_is_a_hole():
    # readings in the buckets 20 and 10 minutes back, none in the one between
    rows = [_summary_row(22.0, gpu0_temp_c=50.0), _summary_row(12.0, gpu0_temp_c=51.0), _summary_row(11.0, gpu0_temp_c=52.0)]
    cards, bucket_sec, _ = biometrics_preview_routes.gpu_history_from_rows(rows, hours=24, now=_HIST_NOW)
    times = [datetime.fromisoformat(p["t"].replace("Z", "+00:00")) for p in cards[0]["series"]["temperature_c"]]
    assert len(times) == 2
    assert (times[1] - times[0]).total_seconds() == pytest.approx(2 * bucket_sec)


def test_gpu_history_drops_a_row_from_the_future_and_never_exceeds_max_points():
    ahead = _summary_row(-25 * 60.0, gpu0_temp_c=99.0)  # a node clock 25 hours ahead
    every_30s = [_summary_row(i * 0.5, gpu0_temp_c=40.0) for i in range(0, 24 * 120 + 1)]
    cards, _, _ = biometrics_preview_routes.gpu_history_from_rows([ahead, *every_30s], hours=24, now=_HIST_NOW)
    temps = cards[0]["series"]["temperature_c"]
    assert len(temps) == biometrics_preview_routes.GPU_HISTORY_MAX_POINTS
    assert cards[0]["stats"]["temperature_c"]["max"] == 40.0
    assert max(p["t"] for p in temps) <= "2026-12-24T12:00:00Z"


def test_gpu_history_a_hole_stays_where_it_is_when_only_now_moves():
    rows = [_summary_row(m, gpu0_temp_c=40.0) for m in (1, 6, 11, 31, 36, 41, 46)]
    seen = []
    for sec in (0, 60, 120, 180, 240):
        cards, _, _ = biometrics_preview_routes.gpu_history_from_rows(
            rows, hours=24, now=_HIST_NOW + timedelta(seconds=sec)
        )
        seen.append([p["t"] for p in cards[0]["series"]["temperature_c"]])
    assert len(seen[0]) == 7
    assert all(times == seen[0] for times in seen)


def test_gpu_history_a_slightly_fast_clock_keeps_its_newest_reading_and_a_broken_one_is_logged(caplog):
    rows = [_summary_row(1.0, gpu0_temp_c=40.0), _summary_row(-0.5, gpu0_temp_c=70.0)]  # 30 s ahead
    cards, _, _ = biometrics_preview_routes.gpu_history_from_rows(rows, hours=24, now=_HIST_NOW)
    newest = cards[0]["series"]["temperature_c"][-1]
    assert newest["v"] == 70.0 and newest["t"] == "2026-12-24T12:00:00Z"  # drawn at now, not after it
    assert "clock runs ahead" not in caplog.text
    with caplog.at_level("WARNING"):
        cards, _, _ = biometrics_preview_routes.gpu_history_from_rows(
            [rows[0], _summary_row(-10.0, gpu0_temp_c=70.0)], hours=24, now=_HIST_NOW
        )
    assert cards[0]["stats"]["temperature_c"]["max"] == 40.0
    assert "left out 1 row(s)" in caplog.text


def test_gpu_history_route_counts_the_rows_of_a_node_whose_clock_is_broken(client, monkeypatch):
    async def all_ahead(*, node, hours):
        return [_summary_row(-10.0, gpu0_temp_c=70.0), _summary_row(-9.0, gpu0_temp_c=70.0)]

    monkeypatch.setattr(biometrics_preview_routes, "_gpu_history_query", all_ahead)
    monkeypatch.setattr(biometrics_preview_routes, "_now_utc", lambda: _HIST_NOW)
    body = client.get("/api/biometrics/preview/gpu_history?node=hecate").json()
    assert body["ok"] is True and body["cards"] == [] and body["clock_ahead_rows"] == 2


def test_gpu_history_route_with_no_rows_is_an_empty_answer_not_a_failure(client, monkeypatch):
    async def empty(*, node, hours):
        return []

    monkeypatch.setattr(biometrics_preview_routes, "_gpu_history_query", empty)
    body = client.get("/api/biometrics/preview/gpu_history?node=athena&window=3d").json()
    assert body["ok"] is True and body["cards"] == [] and "error" not in body


def test_gpu_history_route_rejects_a_bad_window_and_an_unknown_node(client):
    assert client.get("/api/biometrics/preview/gpu_history?node=athena&window=1y").status_code == 400
    assert client.get("/api/biometrics/preview/gpu_history?node=atlas").status_code == 404
