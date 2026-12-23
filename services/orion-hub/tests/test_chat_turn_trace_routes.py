"""Fused correlation-first chat-turn trace lookup (join logic only).

Each of the five underlying sources (CognitionTraceCache, Grammar Atlas,
ExecutionTrajectoryProjectionV1, thought_decision, harness_turn_trace)
already has its own coverage elsewhere (test_cognition_trace_api.py,
test_grammar_atlas_api.py,
services/orion-sql-writer/tests/test_thought_decision_sql_shape.py,
services/orion-sql-writer/tests/test_harness_turn_trace_sql_shape.py). These
tests cover only the new logic this module adds: the join, the gap
reporting, and the route_signal_inferred labeling.
"""

from __future__ import annotations

import asyncio
import os

os.environ.setdefault("CHANNEL_VOICE_TRANSCRIPT", "orion:voice:transcript")
os.environ.setdefault("CHANNEL_VOICE_LLM", "orion:voice:llm")
os.environ.setdefault("CHANNEL_VOICE_TTS", "orion:voice:tts")
os.environ.setdefault("CHANNEL_COLLAPSE_INTAKE", "orion:collapse:intake")
os.environ.setdefault("CHANNEL_COLLAPSE_TRIAGE", "orion:collapse:triage")

import scripts.chat_turn_trace_routes as chat_turn_trace_routes


def _patch_sources(
    monkeypatch, *, cognition=None, grammar=None, execution=None, thought=None, harness_turn_trace=None
):
    async def _fake_cognition(_corr):
        return cognition

    async def _fake_grammar(_trace_id):
        return grammar

    def _fake_execution(_trace_id):
        return execution

    def _fake_thought(_corr):
        return thought

    def _fake_harness_turn_trace(_corr):
        return harness_turn_trace

    monkeypatch.setattr(chat_turn_trace_routes, "_load_cognition_trace", _fake_cognition)
    monkeypatch.setattr(chat_turn_trace_routes, "_load_grammar_trace", _fake_grammar)
    monkeypatch.setattr(chat_turn_trace_routes, "_load_execution_run", _fake_execution)
    monkeypatch.setattr(chat_turn_trace_routes, "_load_thought_decision", _fake_thought)
    monkeypatch.setattr(chat_turn_trace_routes, "_load_harness_turn_trace", _fake_harness_turn_trace)


def test_fused_trace_reports_all_gaps_when_nothing_found(monkeypatch) -> None:
    _patch_sources(monkeypatch)
    out = asyncio.run(chat_turn_trace_routes.get_fused_chat_turn_trace("corr-empty"))
    assert out["correlation_id"] == "corr-empty"
    assert out["sources"] == {}
    assert out["complete"] is False
    assert set(out["gaps"]) == {
        "no_cognition_trace",
        "no_grammar_trace",
        "no_execution_run_pressure_signal",
        "no_thought_decision",
        "no_harness_turn_trace",
    }
    assert out["route_signal_inferred"] == "none"


def test_fused_trace_classic_route_when_only_cognition_trace_present(monkeypatch) -> None:
    _patch_sources(monkeypatch, cognition={"verb": "chat_general"})
    out = asyncio.run(chat_turn_trace_routes.get_fused_chat_turn_trace("corr-classic"))
    assert out["sources"]["cognition_trace"] == {"verb": "chat_general"}
    assert out["complete"] is True
    assert out["route_signal_inferred"] == "classic_planrunner"
    assert "no_cognition_trace" not in out["gaps"]
    assert "no_grammar_trace" in out["gaps"]


def test_fused_trace_unified_turn_route_when_only_harness_sources_present(monkeypatch) -> None:
    _patch_sources(monkeypatch, grammar={"trace_id": "t1"}, execution={"step_count": 3})
    out = asyncio.run(chat_turn_trace_routes.get_fused_chat_turn_trace("corr-unified"))
    assert out["sources"]["grammar_trace"] == {"trace_id": "t1"}
    assert out["sources"]["execution_run"] == {"step_count": 3}
    assert out["route_signal_inferred"] == "unified_turn_harness"
    assert "no_cognition_trace" in out["gaps"]


def test_fused_trace_unified_turn_route_when_only_thought_decision_present(monkeypatch) -> None:
    _patch_sources(monkeypatch, thought={"disposition": "defer", "disposition_reasons": ["needs context"]})
    out = asyncio.run(chat_turn_trace_routes.get_fused_chat_turn_trace("corr-thought-only"))
    assert out["sources"]["thought_decision"]["disposition"] == "defer"
    assert out["route_signal_inferred"] == "unified_turn_harness"
    assert "no_grammar_trace" in out["gaps"]
    assert "no_execution_run_pressure_signal" in out["gaps"]


def test_fused_trace_unified_turn_route_when_only_harness_turn_trace_present(monkeypatch) -> None:
    _patch_sources(
        monkeypatch,
        harness_turn_trace={
            "correlation_id": "corr-htt",
            "run_artifact": {"final_text": "hi", "finalize_ran": True},
            "verdict_molecule": None,
            "outcome_molecule": None,
            "closure": None,
        },
    )
    out = asyncio.run(chat_turn_trace_routes.get_fused_chat_turn_trace("corr-htt"))
    assert out["sources"]["harness_turn_trace"]["run_artifact"]["finalize_ran"] is True
    assert out["route_signal_inferred"] == "unified_turn_harness"
    assert "no_harness_turn_trace" not in out["gaps"]
    assert "no_cognition_trace" in out["gaps"]


def test_fused_trace_ambiguous_when_both_paths_present(monkeypatch) -> None:
    _patch_sources(monkeypatch, cognition={"verb": "chat_general"}, grammar={"trace_id": "t1"})
    out = asyncio.run(chat_turn_trace_routes.get_fused_chat_turn_trace("corr-ambiguous"))
    assert out["route_signal_inferred"] == "ambiguous_both_paths_present"


def test_fused_trace_derives_harness_trace_id_from_correlation_id(monkeypatch) -> None:
    from orion.substrate.execution_loop.ids import cortex_exec_trace_id

    _patch_sources(monkeypatch)
    monkeypatch.setattr(chat_turn_trace_routes.settings, "NODE_NAME", "athena", raising=False)
    out = asyncio.run(chat_turn_trace_routes.get_fused_chat_turn_trace("corr-xyz"))
    assert out["harness_trace_id"] == cortex_exec_trace_id("athena", "corr-xyz", lane="harness_motor")


def test_load_grammar_trace_respects_grammar_atlas_enabled_gate(monkeypatch) -> None:
    """Regression: _load_grammar_trace reuses grammar_atlas_routes' query
    plumbing directly, bypassing _require_atlas_available() (which would
    raise HTTPException rather than degrade), so it must independently check
    GRAMMAR_ATLAS_ENABLED -- otherwise a disabled grammar atlas keeps being
    queried by this fused lookup even while every real /api/substrate/atlas/*
    route correctly refuses.
    """
    import app.settings as hub_app_settings

    class _FakeSettings:
        GRAMMAR_ATLAS_ENABLED = False

    monkeypatch.setattr(hub_app_settings, "get_settings", lambda: _FakeSettings())

    called = {"grammar_query": False}

    def _fail_if_called():
        called["grammar_query"] = True
        raise AssertionError("should not query grammar atlas when disabled")

    monkeypatch.setattr(chat_turn_trace_routes.grammar_atlas_routes, "_grammar_query", _fail_if_called)

    result = asyncio.run(chat_turn_trace_routes._load_grammar_trace("trace-id-1"))
    assert result is None
    assert called["grammar_query"] is False


def test_api_chat_turn_trace_route_returns_fused_body(monkeypatch) -> None:
    _patch_sources(monkeypatch, cognition={"verb": "chat_general"})
    out = asyncio.run(chat_turn_trace_routes.api_chat_turn_trace("corr-route"))
    assert out["correlation_id"] == "corr-route"
    assert out["route_signal_inferred"] == "classic_planrunner"


class _FakeResult:
    def __init__(self, row):
        self._row = row

    def mappings(self):
        return self

    def first(self):
        return self._row


class _FakeConn:
    def __init__(self, row, seen):
        self._row, self._seen = row, seen

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, stmt, params):
        self._seen.append(str(stmt))
        return _FakeResult(self._row)


class _FakeEngine:
    def __init__(self, row):
        self.row, self.seen = row, []

    def connect(self):
        return _FakeConn(self.row, self.seen)


def test_load_thought_decision_returns_day_citations(monkeypatch) -> None:
    """Temporal Self patch 4: the turn trace carries the stored citation check (UNVERIFIED label)."""
    from datetime import datetime

    row = {"event_id": "t-1", "correlation_id": "c-1", "session_id": "s-1", "created_at": datetime(2026, 10, 11, 23, 0),
           "imperative": "Stay.", "tone": "warm", "strain_refs": [], "stance_harness_slice": None,
           "disposition": "proceed", "disposition_reasons": [], "boundary_register": False,
           "repair_pressure_level": None, "trust_rupture_score": None,
           "day_citations": {"shown": 2, "cited_valid": [], "rejected_unknown": [], "uncited_day_sentences": 1,
                             "uncited_examples": ["Chat prediction error kept me busy."], "label": "UNVERIFIED",
                             "action": "kept"},
           "llm_profile": "brain", "producer": "stance_react_v1", "model_id": None}
    engine = _FakeEngine(row)
    monkeypatch.setattr(chat_turn_trace_routes, "_postgres_engine", lambda: engine)
    out = chat_turn_trace_routes._load_thought_decision("c-1")
    assert "day_citations" in engine.seen[0]
    assert out["day_citations"]["label"] == "UNVERIFIED"
    assert out["day_citations"]["uncited_day_sentences"] == 1


def test_every_source_is_read_under_the_attempt_that_wrote_the_saved_reply(monkeypatch) -> None:
    """Issue #5655: a durable chat turn has its own id per attempt; the caller only knows the message id."""
    _patch_sources(monkeypatch)
    asked: list[str] = []
    monkeypatch.setattr(chat_turn_trace_routes, "_saved_turn_id", lambda corr: {"m1": "t2"}.get(corr, corr))
    for name in ("_load_thought_decision", "_load_harness_turn_trace", "_load_execution_run"):
        monkeypatch.setattr(chat_turn_trace_routes, name, lambda corr: asked.append(corr))
    out = asyncio.run(chat_turn_trace_routes.get_fused_chat_turn_trace("m1"))
    assert (out["correlation_id"], out["turn_id"]) == ("m1", "t2")
    assert len(asked) == 3 and all("t2" in corr for corr in asked)
