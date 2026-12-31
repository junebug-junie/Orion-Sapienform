"""A curiosity run whose turn Orion refuses ends there. Any other failed turn is still retryable."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("langgraph")

from app import graph
from app.admitted_graph import is_deterministic


@pytest.mark.parametrize("error, final", [("turn_refused:I do not want to dig there.", True), ("no_final_frame", False)])
def test_only_orions_no_is_final(monkeypatch, error, final):
    async def fake_turn(_run_turn, _request):
        return SimpleNamespace(ok=False, text="", error=error, debug={}), {}

    brief = SimpleNamespace(prompt="p", fcc_model_label=None, timeout_sec=60.0, source_tag="t", urgent=None,
                            retrieval_query=None, focus=None, line="investigate")
    monkeypatch.setattr(graph, "timed_turn", fake_turn)
    monkeypatch.setattr(graph, "_brief", lambda _state: brief)
    monkeypatch.setattr(graph, "turn_correlation_id", lambda _state: "c-1")
    monkeypatch.setattr(graph, "_gpu_lease", lambda _state: None)
    node = graph.make_nodes(SimpleNamespace(run_turn=None))["harness_turn"]
    with pytest.raises(graph.HarnessTurnFailed) as caught:
        asyncio.run(node({"run_id": "r-1", "correlation_id": "c-1"}))
    assert is_deterministic(caught.value) is final
