"""Unit tests for the brain frame's prediction_error_by_domain extractor.

The field-channel-anomaly listener that shared this file retired 2026-12-02
(#4310); a guard below keeps it gone. Constructs the worker via __new__,
mirroring test_embodiment_c_hook.py.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

REPO_ROOT = Path(__file__).resolve().parents[3]
SUBSTRATE_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SUBSTRATE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUBSTRATE_ROOT))

from app.worker import BiometricsSubstrateWorker


def _make_worker(monkeypatch) -> BiometricsSubstrateWorker:
    monkeypatch.setenv("POSTGRES_URI", "postgresql://unused/unused")
    import app.settings as settings_mod

    settings_mod._settings = None

    worker = BiometricsSubstrateWorker.__new__(BiometricsSubstrateWorker)
    worker._settings = settings_mod.get_settings()
    worker._bus = MagicMock()
    return worker


def test_field_channel_anomaly_listener_is_retired(monkeypatch):
    worker = _make_worker(monkeypatch)
    assert not hasattr(BiometricsSubstrateWorker, "_field_channel_anomaly_listener_loop")
    assert not hasattr(BiometricsSubstrateWorker, "_cache_field_channel_anomaly_message")
    assert not hasattr(worker._settings, "field_channel_anomaly_score_channel")


def _node(node_id, prediction_error=None):
    return SimpleNamespace(node_id=node_id, metadata={"prediction_error": prediction_error})


def test_prediction_error_by_domain_reads_fixed_nodes(monkeypatch):
    worker = _make_worker(monkeypatch)
    # No live domain is left since node:substrate.execution was retired 2026-11-24 (#3576):
    # the map read is exercised on a test-only "probe" domain.
    # Patch the globals the method actually reads (another test can re-import `app`).
    g = BiometricsSubstrateWorker._brain_frame_prediction_error_and_evidence_by_domain.__globals__
    monkeypatch.setitem(g, "_PREDICTION_ERROR_DOMAIN_NODE_IDS",
                        {**g["_PREDICTION_ERROR_DOMAIN_NODE_IDS"], "node:substrate.probe": "probe"})
    nodes = [
        _node("node:substrate.probe", 0.001),
        _node("node:substrate.execution", 0.003),
        _node("node:substrate.biometrics", 0.002),
        _node("node:substrate.bus_synaptic", 1.0),
        _node("node:substrate.codebase", 0.65),  # not a recognized domain (deliberately)
        _node("sub-concept-seed-orion", None),  # unrelated node, no prediction_error
    ]
    out = worker._brain_frame_prediction_error_by_domain(nodes)
    # bus_synaptic retired 2026-11 (PE step 5), biometrics 2026-11-18 and execution 2026-11-24
    # (step 6): not domains any more.
    assert out == {"probe": 0.001}


def test_prediction_error_by_domain_empty_when_no_nodes(monkeypatch):
    worker = _make_worker(monkeypatch)
    assert worker._brain_frame_prediction_error_by_domain([]) == {}


def test_prediction_error_by_domain_skips_missing_values(monkeypatch):
    worker = _make_worker(monkeypatch)
    nodes = [_node("node:substrate.execution", None)]
    assert worker._brain_frame_prediction_error_by_domain(nodes) == {}
