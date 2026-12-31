"""Unit tests for the AST/HOT self-model live tick, appended to the tail of
`_attention_broadcast_tick()` (docs/superpowers/specs/2026-07-29-ast-hot-
reducer-live-ticking-design.md).

Verifies: disabled by default (no-op, matching every other tick in this
file), fails open without breaking the broadcast tick's own existing writes,
persists a real AttentionSelfModelV1 built from the same graph snapshot the
broadcast tick already fetched (zero extra FalkorDB round-trip) plus one
cross-service field-lane read, and accumulates its own in-process trend
buffer across ticks.
"""

from __future__ import annotations

import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SUBSTRATE_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SUBSTRATE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUBSTRATE_ROOT))

from app.worker import BiometricsSubstrateWorker


@pytest.fixture(autouse=True)
def _probe_domain(monkeypatch):
    """No live Active-Inference domain is left since node:substrate.execution was retired
    2026-11-24 (#3576). The tick's PE plumbing is exercised on a test-only "probe" domain
    added to both the worker's node map and the reducer's domain set (patched in the
    globals the code actually reads: another test can re-import `app`)."""
    from orion.substrate import attention_self_model as asm

    g = BiometricsSubstrateWorker._brain_frame_prediction_error_and_evidence_by_domain.__globals__
    monkeypatch.setitem(g, "_PREDICTION_ERROR_DOMAIN_NODE_IDS",
                        {**g["_PREDICTION_ERROR_DOMAIN_NODE_IDS"], "node:substrate.probe": "probe"})
    monkeypatch.setattr(asm, "ACTIVE_INFERENCE_DOMAINS", frozenset(asm.ACTIVE_INFERENCE_DOMAINS | {"probe"}))


def _make_worker(
    monkeypatch, *, broadcast_enabled: bool = True, self_model_enabled: bool = True
) -> BiometricsSubstrateWorker:
    # Pins the pre-world-first competition (flag off). World-first is pinned
    # in test_worker_world_first_broadcast.py.
    monkeypatch.setenv("ATTENTION_WORLD_FIRST_ENABLED", "false")
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    monkeypatch.setenv(
        "ORION_ATTENTION_BROADCAST_ENABLED", "true" if broadcast_enabled else "false"
    )
    monkeypatch.setenv(
        "SUBSTRATE_ATTENTION_SELF_MODEL_TICK_ENABLED",
        "true" if self_model_enabled else "false",
    )
    import app.settings as settings_mod

    settings_mod._settings = None

    worker = BiometricsSubstrateWorker.__new__(BiometricsSubstrateWorker)
    worker._settings = settings_mod.get_settings()
    worker._substrate_graph_store = None
    worker._store = MagicMock()
    worker._store.get_latest_field_attention_frame.return_value = None
    worker._attention_self_model_trend_buffer = deque(
        maxlen=max(2, int(worker._settings.attention_self_model_trend_window_ticks))
    )
    return worker


def _pe_node(node_id: str, error: float) -> SimpleNamespace:
    # Fresh observed_at: nodes without one are omitted by the stale-reading rule.
    return SimpleNamespace(
        node_id=node_id,
        metadata={"prediction_error": error},
        temporal=SimpleNamespace(observed_at=datetime.now(timezone.utc)),
    )


def _fake_store(*extra_nodes: SimpleNamespace) -> MagicMock:
    nodes = {
        "node:hot": SimpleNamespace(
            node_id="node:hot",
            label="unresolved contradiction",
            metadata={"dynamic_pressure": 0.9},
            signals=SimpleNamespace(confidence=0.8),
        ),
    }
    for node in extra_nodes:
        nodes[node.node_id] = node
    fake_store = MagicMock()
    fake_store.snapshot.return_value = SimpleNamespace(
        nodes=nodes, scan_receipt=SimpleNamespace(complete=True)
    )
    return fake_store


def test_self_model_tick_disabled_by_default_is_noop(monkeypatch):
    worker = _make_worker(monkeypatch, self_model_enabled=False)
    fake_store = _fake_store()
    with patch(
        "orion.substrate.graphdb_store.build_substrate_store_from_env",
        return_value=fake_store,
    ):
        worker._attention_broadcast_tick()

    worker._store.save_attention_broadcast.assert_called_once()
    worker._store.save_attention_self_model.assert_not_called()


def test_self_model_tick_persists_real_model(monkeypatch):
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    fake_store = _fake_store(_pe_node("node:substrate.probe", 0.42))
    with patch(
        "orion.substrate.graphdb_store.build_substrate_store_from_env",
        return_value=fake_store,
    ):
        worker._attention_broadcast_tick()

    worker._store.save_attention_self_model.assert_called_once()
    call = worker._store.save_attention_self_model.call_args
    model = call.args[0]
    assert model.attention_reason in {"bottom_up_salience", "field_salience_only"}
    assert model.prediction_error_confidence is not None
    assert call.kwargs["retention_hours"] == (
        worker._settings.attention_self_model_log_retention_hours
    )


@pytest.mark.parametrize("complete", [True, False])
def test_5919_the_self_model_log_line_says_whether_the_graph_was_read(monkeypatch, caplog, complete):
    """The row is written either way, and it cannot say this itself (issue #5128)."""
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    fake_store = _fake_store(_pe_node("node:substrate.probe", 0.42))
    fake_store.snapshot.return_value.scan_receipt.complete = complete
    with patch(
        "orion.substrate.graphdb_store.build_substrate_store_from_env",
        return_value=fake_store,
    ), caplog.at_level("INFO"):
        worker._attention_broadcast_tick()
    worker._store.save_attention_self_model.assert_called_once()
    line = next(m for m in caplog.messages if "self_model_tick_completed" in m)
    assert f"graph_read_ok={complete}" in line


def test_self_model_generated_at_is_fresh_even_with_stale_field_frame(monkeypatch):
    """Regression, review finding 2026-07-29: reduce_attention_self_model()
    falls back to field_frame.generated_at for the model's own generated_at
    unless `now=` is passed explicitly. save_attention_self_model()'s dedup
    key is derived from generated_at (ON CONFLICT (model_id) DO NOTHING) --
    if the field lane ever stalls and get_latest_field_attention_frame()
    keeps returning the exact same stale row, an unfixed caller would
    compute the identical model_id every tick and every insert after the
    first would silently no-op, while this tick's own completion log kept
    firing every 30s looking perfectly healthy. Asserts two consecutive
    ticks against an IDENTICAL field_frame each get a distinct, wall-clock
    generated_at -- not the field lane's own frozen timestamp."""
    import time

    worker = _make_worker(monkeypatch, self_model_enabled=True)
    stale_field_frame = SimpleNamespace(
        generated_at=datetime(2000, 1, 1, tzinfo=timezone.utc),  # deliberately ancient/frozen
        overall_salience=0.4,
        dominant_targets=[],
    )
    worker._store.get_latest_field_attention_frame.return_value = stale_field_frame

    fake_store = _fake_store(_pe_node("node:substrate.probe", 0.3))
    with patch(
        "orion.substrate.graphdb_store.build_substrate_store_from_env",
        return_value=fake_store,
    ):
        worker._attention_broadcast_tick()
        time.sleep(0.01)
        worker._attention_broadcast_tick()

    assert worker._store.save_attention_self_model.call_count == 2
    first_model = worker._store.save_attention_self_model.call_args_list[0].args[0]
    second_model = worker._store.save_attention_self_model.call_args_list[1].args[0]
    assert first_model.generated_at != second_model.generated_at
    assert first_model.generated_at.year > 2020  # not the stale 2000-01-01 field_frame timestamp
    assert second_model.generated_at.year > 2020


def test_self_model_tick_reads_broadcast_lane_field_frame(monkeypatch):
    """The reducer's `broadcast` argument must be the exact same projection
    object the broadcast tick just persisted -- no second construction, no
    drift between what gets saved to the broadcast lane and what the
    self-model reducer reasons about."""
    # Isolate the attention ticks from the prediction-error history writers (on by default).
    monkeypatch.setenv("SUBSTRATE_WRITE_PREDICTION_ERROR_NODES", "false")
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    fake_store = _fake_store()
    with patch(
        "orion.substrate.graphdb_store.build_substrate_store_from_env",
        return_value=fake_store,
    ):
        worker._attention_broadcast_tick()

    broadcast_arg = worker._store.save_attention_broadcast.call_args.args[0]
    self_model_arg = worker._store.save_attention_self_model.call_args.args[0]
    assert self_model_arg.broadcast_selected_open_loop_id == broadcast_arg.selected_open_loop_id
    worker._store.get_latest_field_attention_frame.assert_called_once()


def test_self_model_tick_fails_open_without_breaking_broadcast_tick(monkeypatch):
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    worker._store.get_latest_field_attention_frame.side_effect = RuntimeError("db down")
    fake_store = _fake_store()
    with patch(
        "orion.substrate.graphdb_store.build_substrate_store_from_env",
        return_value=fake_store,
    ):
        worker._attention_broadcast_tick()  # must not raise

    worker._store.save_attention_broadcast.assert_called_once()
    worker._store.save_coalition_dwell.assert_called_once()
    worker._store.save_attention_broadcast_history.assert_called_once()
    worker._store.save_attention_self_model.assert_not_called()


def test_self_model_tick_never_calls_a_foreign_writer(monkeypatch):
    """Structural check for this doc's core safety property: the self-model
    tick must be read-only against every existing live input. Asserts the
    only new store call beyond the existing broadcast-tick writes is the one
    it exclusively owns."""
    # Isolate the attention ticks from the prediction-error history writers (on by default).
    monkeypatch.setenv("SUBSTRATE_WRITE_PREDICTION_ERROR_NODES", "false")
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    fake_store = _fake_store(_pe_node("node:substrate.probe", 0.1))
    with patch(
        "orion.substrate.graphdb_store.build_substrate_store_from_env",
        return_value=fake_store,
    ):
        worker._attention_broadcast_tick()

    existing_broadcast_writers = {
        "save_attention_broadcast",
        "save_coalition_dwell",
        "save_attention_broadcast_history",
    }
    called_methods = {
        name
        for name, args, kwargs in worker._store.mock_calls
        if not name.startswith("get_")
    }
    assert called_methods <= existing_broadcast_writers | {"save_attention_self_model"}


def test_trend_buffer_accumulates_across_ticks(monkeypatch):
    """`_get_substrate_graph_store()` caches the store object across ticks
    (matching real production behavior -- one store instance, many calls to
    its own `.snapshot()`), so this must patch `build_substrate_store_from_env`
    once and vary `.snapshot()`'s return value per call, not re-patch with a
    fresh store each iteration (which would only ever take effect on the
    first call, since later calls hit the already-cached store).

    Window explicitly set to 4 (>= the 4 ticks fired below) rather than relying
    on the real default -- this test asserts the buffer accumulates *up to* its
    configured size, a property independent of whatever
    SUBSTRATE_ATTENTION_SELF_MODEL_TREND_WINDOW_TICKS happens to default to
    (2026-08-19: default changed 10 -> 2, which would otherwise silently make
    this assert a stale buffer length instead of the real window size)."""
    monkeypatch.setenv("SUBSTRATE_ATTENTION_SELF_MODEL_TREND_WINDOW_TICKS", "4")
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    assert len(worker._attention_self_model_trend_buffer) == 0

    fake_store = MagicMock()
    fake_store.snapshot.side_effect = [
        _fake_store(_pe_node("node:substrate.probe", error)).snapshot.return_value
        for error in (0.1, 0.5, 0.9, 0.2)
    ]
    with patch(
        "orion.substrate.graphdb_store.build_substrate_store_from_env",
        return_value=fake_store,
    ):
        for _ in range(4):
            worker._attention_broadcast_tick()

    assert len(worker._attention_self_model_trend_buffer) == 4
    assert list(worker._attention_self_model_trend_buffer) == [
        {"probe": 0.1},
        {"probe": 0.5},
        {"probe": 0.9},
        {"probe": 0.2},
    ]
    # 4th call's model should carry a real, non-degenerate predicted_shift --
    # at least 2 snapshots must exist in the window before a trend is
    # computed at all (compute_prediction_error_trend's own contract).
    last_model = worker._store.save_attention_self_model.call_args.args[0]
    assert last_model.predicted_shift is not None
    assert "probe" in last_model.predicted_shift


def test_trend_buffer_respects_configured_maxlen(monkeypatch):
    monkeypatch.setenv("SUBSTRATE_ATTENTION_SELF_MODEL_TREND_WINDOW_TICKS", "3")
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    assert worker._attention_self_model_trend_buffer.maxlen == 3

    fake_store = MagicMock()
    fake_store.snapshot.side_effect = [
        _fake_store(_pe_node("node:substrate.probe", error)).snapshot.return_value
        for error in (0.1, 0.2, 0.3, 0.4, 0.5)
    ]
    with patch(
        "orion.substrate.graphdb_store.build_substrate_store_from_env",
        return_value=fake_store,
    ):
        for _ in range(5):
            worker._attention_broadcast_tick()

    assert len(worker._attention_self_model_trend_buffer) == 3
    assert list(worker._attention_self_model_trend_buffer) == [
        {"probe": 0.3},
        {"probe": 0.4},
        {"probe": 0.5},
    ]


def test_fetch_heartbeat_h1_disabled_by_default_returns_none(monkeypatch):
    """SUBSTRATE_HEARTBEAT_H1_URL unset (the default) must skip the request
    entirely, not attempt a call to an empty URL."""
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    assert worker._settings.heartbeat_h1_url == ""
    with patch("app.worker.requests.get") as mock_get:
        result = worker._fetch_heartbeat_h1()
    mock_get.assert_not_called()
    assert result is None


def test_fetch_heartbeat_h1_success_returns_h1_dict(monkeypatch):
    monkeypatch.setenv("SUBSTRATE_HEARTBEAT_H1_URL", "http://orion-athena-heartbeat:7251/h1")
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "ok": True,
        "h1": {"mean_ratio": 0.83, "verdict": "redundant", "tick_count": 7},
    }
    with patch("app.worker.requests.get", return_value=mock_response) as mock_get:
        result = worker._fetch_heartbeat_h1()

    mock_get.assert_called_once()
    assert mock_get.call_args.args[0] == "http://orion-athena-heartbeat:7251/h1"
    assert mock_get.call_args.kwargs["timeout"] == worker._settings.heartbeat_h1_fetch_timeout_sec
    mock_response.raise_for_status.assert_called_once()
    assert result == {"mean_ratio": 0.83, "verdict": "redundant", "tick_count": 7}


def test_fetch_heartbeat_h1_not_yet_computed_returns_none(monkeypatch):
    monkeypatch.setenv("SUBSTRATE_HEARTBEAT_H1_URL", "http://orion-athena-heartbeat:7251/h1")
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    mock_response = MagicMock()
    mock_response.json.return_value = {"ok": False, "reason": "no_h1_computed_yet"}
    with patch("app.worker.requests.get", return_value=mock_response):
        result = worker._fetch_heartbeat_h1()
    assert result is None


def test_fetch_heartbeat_h1_fails_open_on_non_2xx_status(monkeypatch):
    """orion-heartbeat container up but erroring (e.g. 500/503) -- arguably
    the most likely real failure mode, more likely than a hard connection
    failure."""
    monkeypatch.setenv("SUBSTRATE_HEARTBEAT_H1_URL", "http://orion-athena-heartbeat:7251/h1")
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = Exception("503 Service Unavailable")
    with patch("app.worker.requests.get", return_value=mock_response):
        result = worker._fetch_heartbeat_h1()
    assert result is None


def test_fetch_heartbeat_h1_non_dict_json_payload_returns_none(monkeypatch):
    monkeypatch.setenv("SUBSTRATE_HEARTBEAT_H1_URL", "http://orion-athena-heartbeat:7251/h1")
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    mock_response = MagicMock()
    mock_response.json.return_value = ["not", "a", "dict"]
    with patch("app.worker.requests.get", return_value=mock_response):
        result = worker._fetch_heartbeat_h1()
    assert result is None


def test_fetch_heartbeat_h1_fails_open_on_request_exception(monkeypatch):
    """orion-heartbeat being unreachable must never raise out of this method
    -- it's an additive, independently-owned service."""
    monkeypatch.setenv("SUBSTRATE_HEARTBEAT_H1_URL", "http://orion-athena-heartbeat:7251/h1")
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    with patch("app.worker.requests.get", side_effect=ConnectionError("unreachable")):
        result = worker._fetch_heartbeat_h1()
    assert result is None


def test_self_model_tick_persists_with_heartbeat_fields_when_available(monkeypatch):
    """End-to-end: a real heartbeat_h1 response reaches the persisted model's
    heartbeat_mean_ratio/heartbeat_verdict fields."""
    monkeypatch.setenv("SUBSTRATE_HEARTBEAT_H1_URL", "http://orion-athena-heartbeat:7251/h1")
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    fake_store = _fake_store(_pe_node("node:substrate.probe", 0.1))
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "ok": True,
        "h1": {
            "mean_ratio": 0.91,
            "std_ratio": 0.023,
            "bulk_penetration_depth": 0.67,
            "verdict": "redundant",
            "tick_count": 10,
        },
    }
    with patch(
        "orion.substrate.graphdb_store.build_substrate_store_from_env",
        return_value=fake_store,
    ), patch("app.worker.requests.get", return_value=mock_response):
        worker._attention_broadcast_tick()

    model = worker._store.save_attention_self_model.call_args.args[0]
    assert model.heartbeat_mean_ratio == pytest.approx(0.91, abs=1e-4)
    assert model.heartbeat_std_ratio == pytest.approx(0.023, abs=1e-4)
    assert model.heartbeat_bulk_penetration_depth == pytest.approx(0.67, abs=1e-4)
    assert model.heartbeat_verdict == "redundant"


def test_self_model_tick_still_persists_when_heartbeat_unreachable(monkeypatch):
    """orion-heartbeat being down must not block the self-model tick's own
    persist -- heartbeat fields simply stay honestly absent."""
    monkeypatch.setenv("SUBSTRATE_HEARTBEAT_H1_URL", "http://orion-athena-heartbeat:7251/h1")
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    fake_store = _fake_store(_pe_node("node:substrate.probe", 0.1))
    with patch(
        "orion.substrate.graphdb_store.build_substrate_store_from_env",
        return_value=fake_store,
    ), patch("app.worker.requests.get", side_effect=ConnectionError("unreachable")):
        worker._attention_broadcast_tick()  # must not raise

    worker._store.save_attention_self_model.assert_called_once()
    model = worker._store.save_attention_self_model.call_args.args[0]
    assert model.heartbeat_mean_ratio is None
    assert model.heartbeat_verdict is None


# --- attention schema surface ------------------------------------------------
# The self-model tick (sync, in a thread) projects an AttentionSchemaV1 into a
# one-slot handoff; the async broadcast loop publishes it on
# orion:attention:schema. orion/schemas/attention_schema.py.


def test_attention_surface_tick_projects_a_pending_row(monkeypatch):
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    worker._pending_attention_schema = None
    fake_store = _fake_store(_pe_node("node:substrate.probe", 0.42))
    with patch(
        "orion.substrate.graphdb_store.build_substrate_store_from_env",
        return_value=fake_store,
    ):
        worker._attention_broadcast_tick()

    row = worker._pending_attention_schema
    assert row is not None
    assert row.process == "substrate_attention"
    saved = worker._store.save_attention_self_model.call_args.args[0]
    assert row.attention_reason.startswith(saved.attention_reason)
    assert row.reason_narrative == saved.reason_narrative


def test_attention_surface_tick_disabled_leaves_no_pending_row(monkeypatch):
    worker = _make_worker(monkeypatch, self_model_enabled=False)
    worker._pending_attention_schema = None
    with patch(
        "orion.substrate.graphdb_store.build_substrate_store_from_env",
        return_value=_fake_store(),
    ):
        worker._attention_broadcast_tick()
    assert worker._pending_attention_schema is None


def test_attention_surface_loop_publishes_and_clears_the_pending_row(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    from orion.schemas.attention_schema import ATTENTION_SCHEMA_CHANNEL, ATTENTION_SCHEMA_KIND, AttentionSchemaV1

    worker = _make_worker(monkeypatch, self_model_enabled=True)
    worker._bus = AsyncMock()
    worker._pending_attention_schema = AttentionSchemaV1(
        entry_id="substrate-x", process="substrate_attention", attention_reason="no_data"
    )
    asyncio.run(worker._publish_pending_attention_schema())
    worker._bus.publish.assert_awaited_once()
    channel, envelope = worker._bus.publish.await_args.args
    assert channel == ATTENTION_SCHEMA_CHANNEL
    assert envelope.kind == ATTENTION_SCHEMA_KIND
    assert envelope.payload["entry_id"] == "substrate-x"
    assert str(envelope.correlation_id) == envelope.payload["correlation_id"]
    assert worker._pending_attention_schema is None

    # Nothing pending -> nothing published.
    asyncio.run(worker._publish_pending_attention_schema())
    worker._bus.publish.assert_awaited_once()


def test_attention_surface_publish_failure_is_logged_not_raised(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    from orion.schemas.attention_schema import AttentionSchemaV1

    worker = _make_worker(monkeypatch, self_model_enabled=True)
    worker._bus = AsyncMock()
    worker._bus.publish.side_effect = RuntimeError("bus down")
    worker._pending_attention_schema = AttentionSchemaV1(
        entry_id="substrate-y", process="substrate_attention", attention_reason="no_data"
    )
    asyncio.run(worker._publish_pending_attention_schema())  # must not raise
    assert worker._pending_attention_schema is None


def test_with_no_live_domain_a_lingering_execution_node_reads_unknown(monkeypatch):
    """The real sets are empty since node:substrate.execution was retired 2026-11-24 (#3576):
    a lingering execution node in the graph must not produce a confidence. It reads unknown
    (None) with a basis that says why, never a made-up 1.0 or 0.0."""
    monkeypatch.undo()
    from orion.substrate import attention_self_model as asm

    assert asm.ACTIVE_INFERENCE_DOMAINS == frozenset()
    worker = _make_worker(monkeypatch, self_model_enabled=True)
    fake_store = _fake_store(_pe_node("node:substrate.execution", 0.9))
    with patch(
        "orion.substrate.graphdb_store.build_substrate_store_from_env",
        return_value=fake_store,
    ):
        worker._attention_broadcast_tick()

    model = worker._store.save_attention_self_model.call_args.args[0]
    assert model.prediction_error_confidence is None
    assert model.prediction_error_by_domain is None
    assert model.predicted_shift is None
    assert model.prediction_error_confidence_basis == asm.NO_ACTIVE_INFERENCE_DOMAINS_BASIS
