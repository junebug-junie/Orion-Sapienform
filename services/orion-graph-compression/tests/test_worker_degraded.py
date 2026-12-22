import logging

import pytest
import asyncio
from unittest.mock import MagicMock, AsyncMock, patch


def _make_worker(enable=True):
    with patch("app.settings.get_settings") as mock_settings:
        s = MagicMock()
        s.enable_compression_runtime = enable
        s.compression_batch_size = 5
        s.compression_poll_interval_sec = 0.01
        s.compression_max_tokens_per_summary = 200
        s.compression_llm_budget_per_tick = 5000
        s.compression_max_age_sec = 86400
        s.compression_policy_path = "config/compression_policy.v1.yaml"
        s.rdf_store_query_url = "http://fuseki/query"
        s.rdf_store_update_url = "http://fuseki/update"
        s.rdf_store_user = "admin"
        s.rdf_store_pass = "orion"
        s.rdf_store_timeout_sec = 5.0
        s.graph_compression_substrate_falkor_enabled = False
        s.graph_compression_episodic_falkor_enabled = False
        s.cortex_request_channel = "orion:cortex:request"
        s.cortex_result_prefix = "orion:cortex:result"
        s.compression_llm_timeout_sec = 120.0
        s.channel_graph_compression_events = "orion:graph:compression:events"
        s.service_name = "orion-graph-compression"
        s.service_version = "0.1.0"
        mock_settings.return_value = s

        from app.worker import CompressionWorker
        store = MagicMock()
        bus = MagicMock()
        worker = CompressionWorker(store=store, bus=bus)
        return worker, store, bus


def test_worker_disabled_skips_tick():
    """When ENABLE_COMPRESSION_RUNTIME=false the tick does nothing."""
    worker, store, bus = _make_worker(enable=False)
    worker._tick()
    store.drain_stale_queue.assert_not_called()


def test_a_resting_model_host_leaves_the_queue_for_the_wake():
    """A region summarised during a rest would keep its structural stand-in for good."""
    worker, store, bus = _make_worker(enable=True)
    worker._rest = MagicMock(refresh_sync=lambda: frozenset({"circe"}))
    worker._tick()
    store.drain_stale_queue.assert_not_called()
    store.drain_stale_queue.return_value = []
    worker._rest = MagicMock(refresh_sync=lambda: frozenset({"hecate"}))
    worker._tick()
    store.drain_stale_queue.assert_called_once()


def test_worker_empty_federators_no_crash():
    """All federators returning [] must not raise — just skip region."""
    worker, store, bus = _make_worker(enable=True)

    store.drain_stale_queue.return_value = [
        {"id": 1, "region_id": None, "scope": "episodic", "reason": "test", "priority": 0}
    ]

    with patch("app.worker.EpisodicFederator") as mock_ep:
        instance = MagicMock()
        instance.fetch.return_value = []
        mock_ep.return_value = instance

        # Should complete without raising
        worker._tick()
        store.delete_stale_queue_items.assert_called_once_with([1])


def test_worker_budget_gate_halts_mid_batch():
    """If LLM token budget is 0, no summarization occurs but regions are still processed structurally."""
    worker, store, bus = _make_worker(enable=True)
    worker._settings.compression_llm_budget_per_tick = 0

    store.drain_stale_queue.return_value = [
        {"id": 1, "region_id": None, "scope": "episodic", "reason": "test", "priority": 0}
    ]

    # Federator returns some triples
    fake_triples = [("http://A", "http://rel", "http://B"), ("http://B", "http://rel", "http://C")]

    with patch("app.worker.EpisodicFederator") as mock_ep:
        mock_ep.return_value.fetch.return_value = fake_triples

        worker._tick()
        # Should have processed without calling LLM (structural fallback used)
        store.upsert_artifact.assert_called()


def test_substrate_scope_labels_clusters_hotspot_not_contradiction():
    """Substrate clusters must default to 'hotspot' so we don't spuriously flood
    substrate mutation pressure (which only fires for 'contradiction').

    SPARQL SubstrateFederator was retired 2026-07-23 (live-verified dead --
    frozen at 126 stale triples, zero active writers since PR #1153's Falkor
    cutover); FalkorSubstrateFederator is now the sole source, so this test
    exercises that path with the flag enabled instead."""
    worker, store, bus = _make_worker(enable=True)
    store.drain_stale_queue.return_value = [
        {"id": 1, "region_id": None, "scope": "substrate", "reason": "test", "priority": 0}
    ]
    triangle = [
        ("http://A", "http://rel", "http://B"),
        ("http://B", "http://rel", "http://C"),
        ("http://C", "http://rel", "http://A"),
    ]
    with patch("app.worker.EpisodicFederator") as mock_ep, \
         patch("app.worker.FalkorSubstrateFederator") as mock_falkor_sub, \
         patch("app.worker._app_settings.get_settings", return_value=_settings_mock(substrate_falkor=True)), \
         patch("app.writer.CompressionWriter") as mock_writer:
        mock_ep.return_value.fetch.return_value = []
        mock_falkor_sub.return_value.fetch.return_value = triangle
        mock_writer.return_value.write.return_value = True

        worker._tick()

        store.upsert_artifact.assert_called()
        kinds = {c.kwargs["kind"] for c in store.upsert_artifact.call_args_list}
        assert kinds == {"hotspot"}


def test_substrate_scope_produces_no_clusters_when_falkor_flag_off():
    """Regression for the SPARQL-federator retirement: with no SPARQL fallback
    left, a substrate stale item with the Falkor flag off must produce zero
    artifacts (not silently read already-confirmed-dead SPARQL data)."""
    worker, store, bus = _make_worker(enable=True)
    store.drain_stale_queue.return_value = [
        {"id": 1, "region_id": None, "scope": "substrate", "reason": "test", "priority": 0}
    ]
    with patch("app.worker.EpisodicFederator") as mock_ep, \
         patch("app.worker.FalkorSubstrateFederator") as mock_falkor_sub, \
         patch("app.worker._app_settings.get_settings", return_value=_settings_mock(substrate_falkor=False)):
        mock_ep.return_value.fetch.return_value = []

        worker._tick()

        mock_falkor_sub.assert_not_called()
        store.upsert_artifact.assert_not_called()


def _settings_mock(*, episodic_falkor=False, substrate_falkor=False):
    s = MagicMock()
    s.rdf_store_query_url = "http://fuseki/query"
    s.rdf_store_user = "admin"
    s.rdf_store_pass = "orion"
    s.rdf_store_timeout_sec = 5.0
    s.graph_compression_episodic_falkor_enabled = episodic_falkor
    s.graph_compression_substrate_falkor_enabled = substrate_falkor
    return s


def test_falkor_federators_not_called_when_flags_off():
    """Default (dark) state: Falkor federators must not be constructed at all.

    _process_scope re-fetches settings independently of self._settings (see
    worker.py line ~109), so the flags a test cares about must be patched via
    app.worker._app_settings.get_settings for the duration of the tick call,
    not via worker._settings (that only affects budget/poll-interval reads).
    """
    worker, store, bus = _make_worker(enable=True)
    store.drain_stale_queue.return_value = [
        {"id": 1, "region_id": None, "scope": "episodic", "reason": "test", "priority": 0},
        {"id": 2, "region_id": None, "scope": "substrate", "reason": "test", "priority": 0},
    ]
    with patch("app.worker.EpisodicFederator") as mock_ep, \
         patch("app.worker.FalkorEpisodicFederator") as mock_falkor_ep, \
         patch("app.worker.FalkorSubstrateFederator") as mock_falkor_sub, \
         patch("app.worker._app_settings.get_settings", return_value=_settings_mock()):
        mock_ep.return_value.fetch.return_value = []

        worker._tick()

        mock_falkor_ep.assert_not_called()
        mock_falkor_sub.assert_not_called()


def test_falkor_federators_unioned_with_sparql_when_flags_on():
    """When flags are on, Falkor triples add to (not replace) SPARQL triples."""
    worker, store, bus = _make_worker(enable=True)
    store.drain_stale_queue.return_value = [
        {"id": 1, "region_id": None, "scope": "episodic", "reason": "test", "priority": 0},
    ]
    sparql_triples = [
        ("http://A", "http://rel", "http://B"),
        ("http://B", "http://rel", "http://C"),
        ("http://C", "http://rel", "http://A"),
    ]
    falkor_triples = [
        ("turn-1", "MENTIONS_ENTITY", "Juniper"),
        ("turn-1", "HAS_TAG", "gpu"),
        ("turn-2", "HAS_TAG", "gpu"),
    ]
    from app.clustering.leiden import build_graph_from_triples as _real_build_graph

    captured: dict = {}

    def _capture_and_build(triples):
        captured["triples"] = set(triples)
        return _real_build_graph(triples)

    with patch("app.worker.EpisodicFederator") as mock_ep, \
         patch("app.worker.FalkorEpisodicFederator") as mock_falkor_ep, \
         patch("app.worker.build_graph_from_triples", side_effect=_capture_and_build), \
         patch("app.worker._app_settings.get_settings", return_value=_settings_mock(episodic_falkor=True)):
        mock_ep.return_value.fetch.return_value = sparql_triples
        mock_falkor_ep.return_value.fetch.return_value = falkor_triples

        worker._tick()

        mock_falkor_ep.return_value.fetch.assert_called_once()
        # Union, not replace: a bug that swapped triples instead of unioning
        # them would only ever show one side's edges in what actually got
        # clustered. Assert both sources' triples survived into the graph.
        assert captured["triples"] >= set(sparql_triples)
        assert captured["triples"] >= set(falkor_triples)
        store.upsert_artifact.assert_called()


def test_all_structural_after_an_llm_attempt_is_warned(caplog):
    """A tick that asked cortex and stored only structural rows must say so.

    Budget zero is not this case: no attempt was made, so structural is expected.
    """
    worker, store, bus = _make_worker(enable=True)
    worker._loop = object()
    store.drain_stale_queue.return_value = [
        {"id": 1, "region_id": None, "scope": "episodic", "reason": "test", "priority": 0}
    ]
    triangle = [
        ("http://A", "http://rel", "http://B"),
        ("http://B", "http://rel", "http://C"),
        ("http://C", "http://rel", "http://A"),
    ]

    def _structural(*_args, **_kwargs):
        return ("[structural] episodic community cluster: 3 nodes.", "structural")

    with patch("app.worker.EpisodicFederator") as mock_ep, \
         patch("app.writer.CompressionWriter") as mock_writer, \
         patch.object(worker, "_summarize_community", side_effect=_structural):
        mock_ep.return_value.fetch.return_value = triangle
        mock_writer.return_value.write.return_value = True
        with caplog.at_level(logging.INFO, logger="orion.graph-compression.worker"):
            worker._tick()

    assert "compression_summaries_all_structural" in caplog.text
    assert "summary_kind=structural" in caplog.text


def test_budget_zero_structural_is_not_an_llm_failure_warning(caplog):
    worker, store, bus = _make_worker(enable=True)
    worker._settings.compression_llm_budget_per_tick = 0
    worker._loop = object()
    store.drain_stale_queue.return_value = [
        {"id": 1, "region_id": None, "scope": "episodic", "reason": "test", "priority": 0}
    ]
    triangle = [
        ("http://A", "http://rel", "http://B"),
        ("http://B", "http://rel", "http://C"),
        ("http://C", "http://rel", "http://A"),
    ]
    with patch("app.worker.EpisodicFederator") as mock_ep, \
         patch("app.writer.CompressionWriter") as mock_writer:
        mock_ep.return_value.fetch.return_value = triangle
        mock_writer.return_value.write.return_value = True
        with caplog.at_level(logging.WARNING, logger="orion.graph-compression.worker"):
            worker._tick()

    assert "compression_summaries_all_structural" not in caplog.text
