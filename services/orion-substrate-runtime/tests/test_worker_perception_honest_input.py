"""Camera scene-change missing-input honesty (after PE retire step 5b / issue #3851).

Missing input (stale / warming) is written as a 0.0 placeholder marked
``prediction_error_missing_reason`` and never sampled into signal history.
The legacy clipped-z "latest frame score" path is gone; stage-2 rank_v2 is
covered in ``test_worker_scene_change.py``.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parents[3]
SUBSTRATE_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT, SUBSTRATE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import app.worker as worker_mod
from app.worker import (
    PERCEPTION_MISSING_NO_FRAME,
    PERCEPTION_MISSING_STALE,
    PERCEPTION_MISSING_WARMING,
    BiometricsSubstrateWorker,
)

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.substrate.prediction_error import PerceptionEmbeddingBaseline
from orion.substrate.prediction_error_freshness import (
    PREDICTION_ERROR_MISSING_REASON_KEY,
    STATUS_FRESH,
    STATUS_MISSING_INPUT,
    classify_reading,
    missing_input_reason,
)

ROOM = "node:substrate.perception"
_SOURCE = ServiceRef(name="vision-retina", version="0.1.0", node="athena")


def _message(stream: str, stream_id: str | None = None) -> dict:
    payload = {
        "artifact_id": "a1",
        "correlation_id": "c1",
        "task_type": "retina_fast",
        "device": "cuda:0",
        "inputs": {"camera_id": stream, "stream_id": stream_id or stream},
        "outputs": {"embedding": {"ref": "e", "path": "/tmp/e.npy", "dim": 2, "vector": [0.0, 1.0]}},
        "timing": {"latency_s": 0.1},
        "model_fingerprints": {},
    }
    envelope = BaseEnvelope(kind="vision.artifact.v1", source=_SOURCE, payload=payload)
    return {"type": "message", "data": OrionCodec().encode(envelope)}


def _worker() -> BiometricsSubstrateWorker:
    worker = BiometricsSubstrateWorker.__new__(BiometricsSubstrateWorker)
    worker._bus = MagicMock()
    worker._bus.codec = OrionCodec()
    worker._store = MagicMock()
    worker._store.get_latest_perception_embedding_baseline.return_value = PerceptionEmbeddingBaseline(
        embedding_ewma=(1.0, 0.0), n=10
    )
    worker._settings = MagicMock()
    worker._settings.perception_baseline_retention_days = 30.0
    worker._settings.enable_perception_prediction_error_tick = True
    worker._settings.perception_walkway_stream_ids = "walkway"
    worker._settings.perception_log_only_stream_ids = "doorbell"
    worker._write_signal_node = MagicMock()
    worker._last_perception_embedding_at = None
    worker._last_perception_stream_id = None
    worker._last_perception_embedding_vector = None
    worker._process_started_at = datetime.now(timezone.utc)
    return worker


def _write(worker, node_id: str) -> dict:
    calls = [c.kwargs for c in worker._write_signal_node.call_args_list if c.kwargs["node_id"] == node_id]
    return calls[-1]


def test_stale_tick_is_marked_missing_not_calm_zero() -> None:
    worker = _worker()
    worker._last_perception_embedding_at = datetime.now(timezone.utc) - timedelta(hours=2)
    worker._last_perception_stream_id = "cam0"
    worker._perception_prediction_error_tick()
    room = _write(worker, ROOM)
    assert room["value"] == 0.0
    assert room["missing_reason"] == PERCEPTION_MISSING_STALE
    worker._store.save_receipt.assert_not_called()


def test_warming_tick_is_marked_missing_not_calm_zero() -> None:
    worker = _worker()
    worker._last_perception_embedding_at = datetime.now(timezone.utc)
    worker._last_perception_stream_id = "cam0"
    worker._perception_prediction_error_tick()
    room = _write(worker, ROOM)
    assert room["value"] == 0.0
    assert room["missing_reason"] == PERCEPTION_MISSING_WARMING
    worker._store.save_receipt.assert_not_called()


def test_no_field_receipt_in_any_state() -> None:
    worker = _worker()
    worker._last_perception_embedding_at = datetime.now(timezone.utc) - timedelta(hours=2)
    worker._perception_prediction_error_tick()
    worker2 = _worker()
    worker2._handle_perception_prediction_error_message(_message("cam0"))
    worker2._perception_prediction_error_tick()
    for w in (worker, worker2):
        w._store.save_receipt.assert_not_called()
        assert ROOM in {c.kwargs["node_id"] for c in w._write_signal_node.call_args_list}


def test_receipt_builder_refuses_a_value_and_a_reason_together() -> None:
    import pytest

    now = datetime.now(timezone.utc)
    kwargs = dict(reducer_key="perception", node_id=ROOM, now=now)
    with pytest.raises(ValueError):
        worker_mod._prediction_error_receipt(prediction_error=0.0, missing_reason="stale", **kwargs)
    with pytest.raises(ValueError):
        worker_mod._prediction_error_receipt(prediction_error=0.5, missing_reason="warming", **kwargs)


def test_classify_reading_treats_missing_reason_as_missing_input() -> None:
    from types import SimpleNamespace

    now = datetime.now(timezone.utc)
    temporal = SimpleNamespace(observed_at=now)
    missing_node = SimpleNamespace(
        temporal=temporal,
        metadata={PREDICTION_ERROR_MISSING_REASON_KEY: PERCEPTION_MISSING_STALE},
    )
    fresh_node = SimpleNamespace(temporal=temporal, metadata={})
    status, _ = classify_reading(missing_node, now=now)
    assert status == STATUS_MISSING_INPUT
    assert missing_input_reason(missing_node) == PERCEPTION_MISSING_STALE
    status, _ = classify_reading(fresh_node, now=now)
    assert status == STATUS_FRESH


def test_missing_reason_constants_stay_stable() -> None:
    assert PERCEPTION_MISSING_STALE == "stale"
    assert PERCEPTION_MISSING_WARMING == "warming"
    assert PERCEPTION_MISSING_NO_FRAME == "no_scored_frame_since_last_tick"


def test_the_body_cars_view_feeds_no_node_by_default() -> None:
    """orion-body-roam tags its vision tasks stream_id body_car. Orion's own driving is not a change in the room."""
    from app.settings import Settings

    default = Settings.model_fields["perception_log_only_stream_ids"].default
    assert default == worker_mod._DEFAULT_PERCEPTION_LOG_ONLY_STREAM_IDS == "doorbell,body_car"
    here = Path(__file__).resolve().parents[1]
    assert "SUBSTRATE_PERCEPTION_LOG_ONLY_STREAM_IDS=doorbell,body_car\n" in (here / ".env_example").read_text()
    assert "${SUBSTRATE_PERCEPTION_LOG_ONLY_STREAM_IDS:-doorbell,body_car}" in (here / "docker-compose.yml").read_text()

    worker = _worker()
    worker._settings.perception_log_only_stream_ids = default
    worker._scene_change_observe = MagicMock()
    worker._handle_perception_prediction_error_message(_message("body_car"))
    assert worker._last_perception_embedding_vector is None and worker._last_perception_stream_id is None
    worker._scene_change_observe.assert_not_called()
    worker._settings.perception_log_only_stream_ids = "doorbell"  # a live .env that was never updated
    worker._handle_perception_prediction_error_message(_message("body_car"))
    assert worker._last_perception_stream_id is None
    worker._scene_change_observe.assert_not_called()
    # The car's retina: a plain camera_id beside stream_id orion-body.
    worker._handle_perception_prediction_error_message(_message("hermes-c920", "orion-body"))
    assert worker._last_perception_stream_id is None
    # Nor a stored row: from two neighbouring rows of the running average one look's embedding can be worked out.
    worker._store.save_perception_embedding_baseline.assert_not_called()
    worker._handle_perception_prediction_error_message(_message("cam0"))
    assert worker._last_perception_stream_id == "cam0"
    worker._store.save_perception_embedding_baseline.assert_called_once()
