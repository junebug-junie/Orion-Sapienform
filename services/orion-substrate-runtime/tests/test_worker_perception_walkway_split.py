"""The walkway camera feeds its own node and never the room node (2026-10-15).

After PE retire step 5b (issue #3851) each camera's raw 1-cos feeds its own
scene-change stage-1 window; the clipped-z score cache is gone. Isolation is
stream routing + separate stage-1 scorers, not separate cached z scores.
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

from app.worker import BiometricsSubstrateWorker, _parse_stream_ids

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.substrate.prediction_error import PerceptionEmbeddingBaseline

ROOM = "node:substrate.perception"
WALKWAY = "node:substrate.perception_walkway"
_SOURCE = ServiceRef(name="vision-retina", version="0.1.0", node="athena")


def _message(stream: str, vector: list[float]) -> dict:
    payload = {
        "artifact_id": "a1",
        "correlation_id": "c1",
        "task_type": "retina_fast",
        "device": "cuda:0",
        "inputs": {"camera_id": stream, "stream_id": stream},
        "outputs": {"embedding": {"ref": "emb:x", "path": "/tmp/e.npy", "dim": len(vector), "vector": vector}},
        "timing": {"latency_s": 0.1},
        "model_fingerprints": {},
    }
    envelope = BaseEnvelope(kind="vision.artifact.v1", source=_SOURCE, payload=payload)
    return {"type": "message", "data": OrionCodec().encode(envelope)}


def _worker(*, walkway_ids: str | None = "walkway", started_ago_sec: float = 0.0):
    worker = BiometricsSubstrateWorker.__new__(BiometricsSubstrateWorker)
    worker._bus = MagicMock()
    worker._bus.codec = OrionCodec()
    worker._store = MagicMock()
    worker._store.get_latest_perception_embedding_baseline.side_effect = (
        lambda _sid: PerceptionEmbeddingBaseline(embedding_ewma=(1.0, 0.0), n=10)
    )
    worker._settings = MagicMock()
    worker._settings.perception_baseline_retention_days = 30.0
    worker._settings.enable_perception_prediction_error_tick = True
    if walkway_ids is not None:
        worker._settings.perception_walkway_stream_ids = walkway_ids
    worker._write_signal_node = MagicMock()
    worker._last_perception_embedding_at = None
    worker._last_perception_stream_id = None
    worker._last_perception_embedding_vector = None
    worker._process_started_at = datetime.now(timezone.utc) - timedelta(seconds=started_ago_sec)
    return worker


def _writes(worker) -> dict[str, dict]:
    return {
        call.kwargs["node_id"]: call.kwargs
        for call in worker._write_signal_node.call_args_list
    }


def test_walkway_embedding_never_changes_the_room_cache() -> None:
    worker = _worker()
    worker._last_perception_embedding_at = datetime.now(timezone.utc)
    worker._last_perception_stream_id = "cam0"
    worker._last_perception_embedding_vector = [0.5, 0.5]

    worker._handle_perception_prediction_error_message(_message("walkway", [0.0, 1.0]))

    assert worker._last_perception_stream_id == "cam0"
    assert worker._last_perception_embedding_vector == [0.5, 0.5]
    walkway = worker._perception_walkway_state()
    assert walkway.stream_id == "walkway"
    scorers = worker._scene_change_scorers
    assert WALKWAY in scorers and "walkway" in scorers[WALKWAY].streams
    assert ROOM not in scorers


def test_room_embedding_never_changes_the_walkway_state() -> None:
    worker = _worker()
    walkway = worker._perception_walkway_state()
    walkway.embedding_at = datetime.now(timezone.utc)
    walkway.stream_id = "walkway"

    worker._handle_perception_prediction_error_message(_message("cam0", [0.0, 1.0]))

    assert walkway.stream_id == "walkway"
    assert worker._last_perception_stream_id == "cam0"
    assert worker._last_perception_embedding_vector == [0.0, 1.0]
    scorers = worker._scene_change_scorers
    assert ROOM in scorers and "cam0" in scorers[ROOM].streams
    assert WALKWAY not in scorers


def test_both_nodes_written_every_tick_without_receipts() -> None:
    worker = _worker()
    now = datetime.now(timezone.utc)
    worker._last_perception_embedding_at = now
    walkway = worker._perception_walkway_state()
    walkway.embedding_at = now

    for _ in range(3):
        worker._perception_prediction_error_tick()

    calls = [c.kwargs["node_id"] for c in worker._write_signal_node.call_args_list]
    assert calls.count(ROOM) == 3 and calls.count(WALKWAY) == 3
    worker._store.save_receipt.assert_not_called()
    assert _writes(worker)[WALKWAY]["reducer_key"] == "perception_walkway"
    assert "embedding_staleness" in _writes(worker)[WALKWAY]["extra_channels"]


def test_walkway_goes_stale_to_zero_while_room_stays_live() -> None:
    worker = _worker()
    now = datetime.now(timezone.utc)
    worker._last_perception_embedding_at = now
    walkway = worker._perception_walkway_state()
    walkway.embedding_at = now - timedelta(seconds=300)

    worker._perception_prediction_error_tick()
    writes = _writes(worker)
    assert writes[WALKWAY]["value"] == 0.0
    assert writes[WALKWAY]["extra_channels"]["embedding_staleness"] == 1.0
    assert writes[WALKWAY]["missing_reason"] == "stale"
    assert writes[ROOM]["extra_channels"]["embedding_staleness"] == 0.0
    # Room is fresh but stage-2 is cold → warming, not a stale carry of an old z.
    assert writes[ROOM]["missing_reason"] == "warming"


def test_walkway_never_seen_reads_stale_after_startup_grace_not_skipped() -> None:
    worker = _worker(started_ago_sec=600.0)
    worker._last_perception_embedding_at = datetime.now(timezone.utc)

    worker._perception_prediction_error_tick()
    writes = _writes(worker)
    assert writes[WALKWAY]["value"] == 0.0
    assert writes[WALKWAY]["extra_channels"]["embedding_staleness"] == 1.0


def test_walkway_still_warming_writes_zero() -> None:
    worker = _worker()
    walkway = worker._perception_walkway_state()
    walkway.embedding_at = datetime.now(timezone.utc)
    worker._perception_prediction_error_tick()
    assert _writes(worker)[WALKWAY]["value"] == 0.0
    assert _writes(worker)[WALKWAY]["missing_reason"] == "warming"


def test_walkway_write_failure_does_not_skip_the_room_node() -> None:
    worker = _worker()
    worker._last_perception_embedding_at = datetime.now(timezone.utc)
    walkway = worker._perception_walkway_state()
    walkway.embedding_at = datetime.now(timezone.utc)

    def _boom(**kwargs):
        if kwargs["node_id"] == WALKWAY:
            raise RuntimeError("boom")
        return True

    worker._write_signal_node.side_effect = _boom
    worker._perception_prediction_error_tick()
    assert ROOM in {c.kwargs["node_id"] for c in worker._write_signal_node.call_args_list}


def test_parse_stream_ids_splits_and_strips() -> None:
    assert _parse_stream_ids("walkway, doorbell ,", "walkway") == frozenset({"walkway", "doorbell"})
    assert _parse_stream_ids(None, "walkway") == frozenset({"walkway"})
