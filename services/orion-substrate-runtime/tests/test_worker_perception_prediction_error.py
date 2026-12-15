"""Unit tests for P2's perceptual prediction-error producer in `app/worker.py`
(docs/superpowers/specs/2026-08-12-perception-frontier-design.md):
`_handle_perception_prediction_error_message` (event-driven, scores a real
embedding-bearing vision artifact) and `_perception_prediction_error_tick`
(clock-driven companion, writes `node:substrate.perception` on a fixed
interval so silence still refreshes the node -- same shape as
`_vision_channel_tick`/`_bus_synaptic_tick`).

Uses the real OrionCodec to encode/decode a real raw-dict vision-artifact
payload (matching `_handle_vision_artifact_message`'s own test-free but
directly-inspected shape), mirroring
test_worker_codebase_delta_consumer.py's pattern -- store and
`_write_signal_node` mocked.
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

from app.worker import BiometricsSubstrateWorker

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.substrate.prediction_error import _DomainEwmaBaseline, PerceptionEmbeddingBaseline

_SOURCE = ServiceRef(name="vision-host", version="0.1.0", node="athena")


def _encode_artifact(payload: dict) -> dict:
    codec = OrionCodec()
    envelope = BaseEnvelope(kind="vision.artifact.v1", source=_SOURCE, payload=payload)
    return {"type": "message", "data": codec.encode(envelope)}


def _artifact_payload(*, camera_id: str = "cam0", vector=None) -> dict:
    outputs = {"objects": [{"label": "cup", "score": 0.9, "box_xyxy": [0, 0, 1, 1]}]}
    if vector is not None:
        outputs["embedding"] = {"ref": "emb:x", "path": "/tmp/e.npy", "dim": len(vector), "vector": vector}
    return {
        "artifact_id": "a1",
        "correlation_id": "c1",
        "task_type": "retina_fast",
        "device": "cuda:0",
        "inputs": {"camera_id": camera_id, "stream_id": "stream-1"},
        "outputs": outputs,
        "timing": {"latency_s": 0.1},
        "model_fingerprints": {},
    }


def _make_worker(*, baseline: PerceptionEmbeddingBaseline | None = None) -> tuple[BiometricsSubstrateWorker, MagicMock]:
    worker = BiometricsSubstrateWorker.__new__(BiometricsSubstrateWorker)
    worker._bus = MagicMock()
    worker._bus.codec = OrionCodec()
    fake_store = MagicMock()
    fake_store.get_latest_perception_embedding_baseline.return_value = (
        baseline or PerceptionEmbeddingBaseline()
    )
    worker._store = fake_store
    worker._settings = MagicMock()
    worker._settings.perception_baseline_retention_days = 30.0
    worker._settings.enable_perception_prediction_error_tick = True
    worker._write_signal_node = MagicMock()
    worker._last_perception_prediction_error = None
    worker._last_perception_embedding_at = None
    worker._last_perception_stream_id = None
    worker._last_perception_surprise_n = 0
    worker._process_started_at = datetime.now(timezone.utc)
    return worker, fake_store


# --- _handle_perception_prediction_error_message ----------------------------


def test_message_without_embedding_is_a_noop() -> None:
    worker, fake_store = _make_worker()
    worker._handle_perception_prediction_error_message(_encode_artifact(_artifact_payload(camera_id="cam0")))
    fake_store.get_latest_perception_embedding_baseline.assert_not_called()
    fake_store.save_perception_embedding_baseline.assert_not_called()
    assert worker._last_perception_embedding_at is None


def test_cold_start_message_seeds_baseline_and_caches_no_score() -> None:
    worker, fake_store = _make_worker()
    worker._handle_perception_prediction_error_message(
        _encode_artifact(_artifact_payload(camera_id="cam0", vector=[1.0, 0.0]))
    )
    fake_store.save_perception_embedding_baseline.assert_called_once()
    args, kwargs = fake_store.save_perception_embedding_baseline.call_args
    assert args[0] == "cam0"
    assert args[1].embedding_ewma == (1.0, 0.0)
    assert args[1].n == 1
    assert kwargs["retention_days"] == 30.0
    # No score yet on cold start -- must not fabricate one.
    assert worker._last_perception_prediction_error is None
    assert worker._last_perception_embedding_at is not None
    assert worker._last_perception_stream_id == "cam0"


def test_orthogonal_second_observation_feeds_scene_change_raw_surprise() -> None:
    """cos([1,0],[0,1]) = 0 -> raw_surprise = 1.0. Clipped-z score cache is
    gone (issue #3851); raw feeds scene-change stage 1 and surprise EWMA stays
    frozen on the stored baseline."""
    worker, fake_store = _make_worker(
        baseline=PerceptionEmbeddingBaseline(embedding_ewma=(1.0, 0.0), n=1)
    )
    worker._handle_perception_prediction_error_message(
        _encode_artifact(_artifact_payload(camera_id="cam0", vector=[0.0, 1.0]))
    )
    saved_args, _ = fake_store.save_perception_embedding_baseline.call_args
    assert saved_args[1].embedding_ewma == (0.8, 0.2)
    assert saved_args[1].n == 2
    assert saved_args[1].surprise == _DomainEwmaBaseline()  # frozen; not updated
    scorers = getattr(worker, "_scene_change_scorers", {})
    assert "node:substrate.perception" in scorers
    assert len(scorers["node:substrate.perception"].streams["cam0"]) == 1


def test_falls_back_to_stream_id_when_camera_id_absent() -> None:
    worker, fake_store = _make_worker()
    payload = _artifact_payload(camera_id="cam0", vector=[1.0, 0.0])
    del payload["inputs"]["camera_id"]
    worker._handle_perception_prediction_error_message(_encode_artifact(payload))
    args, _ = fake_store.save_perception_embedding_baseline.call_args
    assert args[0] == "stream-1"


def test_missing_camera_and_stream_id_falls_back_to_unknown() -> None:
    worker, fake_store = _make_worker()
    payload = _artifact_payload(camera_id="cam0", vector=[1.0, 0.0])
    payload["inputs"] = {}
    worker._handle_perception_prediction_error_message(_encode_artifact(payload))
    args, _ = fake_store.save_perception_embedding_baseline.call_args
    assert args[0] == "unknown"


# --- _perception_prediction_error_tick --------------------------------------


def test_tick_disabled_is_noop() -> None:
    worker, fake_store = _make_worker()
    worker._settings.enable_perception_prediction_error_tick = False
    worker._perception_prediction_error_tick()
    worker._write_signal_node.assert_not_called()
    fake_store.save_receipt.assert_not_called()


def test_tick_before_any_embedding_and_within_startup_grace_skips_write() -> None:
    worker, _ = _make_worker()
    worker._process_started_at = datetime.now(timezone.utc)  # fresh start, inside grace
    worker._perception_prediction_error_tick()
    worker._write_signal_node.assert_not_called()


def test_tick_with_fresh_embedding_but_cold_scene_change_writes_warming() -> None:
    """rank_v2 only (issue #3851): a fresh embedding with an empty stage-2
    window writes the warming placeholder, never a cached clipped-z score."""
    worker, fake_store = _make_worker()
    worker._last_perception_embedding_at = datetime.now(timezone.utc)
    worker._last_perception_stream_id = "cam0"
    worker._perception_prediction_error_tick()

    room_calls = [c.kwargs for c in worker._write_signal_node.call_args_list
                  if c.kwargs["node_id"] == "node:substrate.perception"]
    assert room_calls
    assert room_calls[0]["value"] == 0.0
    assert room_calls[0]["missing_reason"] == "warming"
    assert room_calls[0]["extra_channels"]["embedding_staleness"] == 0.0
    fake_store.save_receipt.assert_not_called()


def test_tick_zeroes_score_once_staleness_faults() -> None:
    """A stale reading must not outlive its own evidence."""
    worker, fake_store = _make_worker()
    worker._last_perception_embedding_at = datetime.now(timezone.utc) - timedelta(seconds=120)
    worker._perception_prediction_error_tick()

    room_calls = [c.kwargs for c in worker._write_signal_node.call_args_list
                  if c.kwargs["node_id"] == "node:substrate.perception"]
    assert room_calls
    assert room_calls[0]["value"] == 0.0
    assert room_calls[0]["extra_channels"]["embedding_staleness"] == 1.0
    assert room_calls[0]["missing_reason"] == "stale"
    fake_store.save_receipt.assert_not_called()


def test_tick_fails_open_on_unexpected_error() -> None:
    worker, _ = _make_worker()
    worker._last_perception_embedding_at = datetime.now(timezone.utc)
    worker._write_signal_node.side_effect = RuntimeError("boom")
    worker._perception_prediction_error_tick()  # must not raise


# --- task registration -------------------------------------------------------


def test_perception_tick_loop_is_always_registered_regardless_of_flag() -> None:
    """Mirrors _vision_channel_tick_loop/_bus_synaptic_tick_loop: the clock-
    driven tick loop is unconditional in start()'s base task list -- its own
    body no-ops when the flag is off, same shape asserted by
    test_tick_disabled_is_noop above."""
    import inspect

    source = inspect.getsource(BiometricsSubstrateWorker.start)
    assert "_perception_prediction_error_tick_loop" in source
    assert "_perception_prediction_error_listener_loop" in source
    assert "enable_perception_prediction_error_tick" in source


def test_rtsp_camera_id_keys_baseline_by_stream_name_not_url() -> None:
    """Regression (walkway spec 2026-09-22): orion-vision-edge published its
    RTSP source URL as camera_id, and this handler keyed on camera_id first,
    so the camera password landed in ~480k baseline rows. A URL-shaped
    camera_id now falls through to the stream name."""
    worker, store = _make_worker()
    payload = _artifact_payload(camera_id="rtsp://admin:Secr3t!@192.168.1.21:554/Preview_01_sub", vector=[1.0, 0.0])
    payload["inputs"]["stream_id"] = "cam0"
    worker._handle_perception_prediction_error_message(_encode_artifact(payload))
    store.get_latest_perception_embedding_baseline.assert_called_once_with("cam0")
    assert store.save_perception_embedding_baseline.call_args.args[0] == "cam0"
    assert worker._last_perception_stream_id == "cam0"


def test_plain_camera_id_still_wins_over_stream_id() -> None:
    """carbon publishes camera_id="carbon-webcam"; its warm baseline stays keyed there."""
    worker, store = _make_worker()
    payload = _artifact_payload(camera_id="carbon-webcam", vector=[1.0, 0.0])
    worker._handle_perception_prediction_error_message(_encode_artifact(payload))
    store.get_latest_perception_embedding_baseline.assert_called_once_with("carbon-webcam")
