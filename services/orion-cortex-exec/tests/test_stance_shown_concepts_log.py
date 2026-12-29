"""Which concepts a turn was given is in the log by id, so what Orion reasons from can be compared between turns (PR #6061, review 1)."""

from __future__ import annotations

import importlib.util
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

_guard = Path(__file__).resolve().parent / "_exec_import_guard.py"
_spec = importlib.util.spec_from_file_location("_exec_guard_boot_shown_concepts", _guard)
assert _spec and _spec.loader
_guard_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_guard_mod)
sys.path[:0] = [p for p in (str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parents[1])) if p not in sys.path]
_guard_mod.ensure_orion_cortex_exec_app()

from app import chat_stance  # noqa: E402
from orion.cognition.projection import project_unified_beliefs_for_mind  # noqa: E402
from orion.core.schemas.cognitive_substrate import (  # noqa: E402
    ConceptNodeV1, SubstrateProvenanceV1, SubstrateSignalBundleV1, SubstrateTemporalWindowV1,
)
from orion.substrate.relational.beliefs import AnchorBeliefSliceV1, UnifiedRelationalBeliefSetV1  # noqa: E402


def _concept(node_id: str, label: str, anchor: str = "orion", salience: float = 0.5) -> ConceptNodeV1:
    return ConceptNodeV1(
        node_id=node_id, label=label, definition="private words", anchor_scope=anchor,
        temporal=SubstrateTemporalWindowV1(observed_at=datetime.now(timezone.utc)), signals=SubstrateSignalBundleV1(salience=salience, confidence=0.5),
        provenance=SubstrateProvenanceV1(authority="local_inferred", source_kind="t", source_channel="t", producer="t"))


def test_the_line_names_what_was_shown_by_id_and_never_by_its_words(caplog) -> None:
    concepts = [_concept(f"sub-{i}", f"secret label {i}", salience=i / 10) for i in range(8)]
    concepts.insert(1, _concept("sub-twin", "secret label 0", salience=0.0))    # the same words again: the first node counts
    concepts[3] = _concept("an id with secret words", "secret label 2", salience=0.2)
    beliefs = UnifiedRelationalBeliefSetV1(anchors={
        "orion": AnchorBeliefSliceV1(anchor="orion", concepts=concepts),
        "relationship": AnchorBeliefSliceV1(anchor="relationship", concepts=[_concept("rel-1", "secret us", "relationship")])})
    ctx = {"correlation_id": "c-1", "chat_cognitive_projection": project_unified_beliefs_for_mind(beliefs).model_dump(mode="json")}
    shown = chat_stance._project_concept_from_beliefs(beliefs, ctx)
    assert shown["self"] == [f"secret label {i}" for i in range(6)] and shown["relationship"] == ["secret us"]
    with caplog.at_level("INFO"):
        chat_stance._log_shown_concepts(ctx, beliefs, shown)
    [line] = [r.getMessage() for r in caplog.records]
    stance, projection = line.split(" stance=")[1].split(" projection=")
    assert line.startswith("stance_shown_concepts corr=c-1 source=graph ") and "secret" not in line and "private" not in line
    ids = stance.split(";")[0].removeprefix("self:").split(",")
    assert ids[:2] == ["sub-0", "sub-1"] and ids[2].startswith("h-") and ids[3:] == ["sub-3", "sub-4", "sub-5"]
    assert stance.endswith(";relationship:rel-1")
    assert projection.startswith("orion:sub-7,sub-6,sub-5,") and len(projection.split(";")[0].split(",")) == 6


def test_no_beliefs_and_a_broken_projection_cost_the_turn_nothing(caplog) -> None:
    with caplog.at_level("INFO"):
        chat_stance._log_shown_concepts({"correlation_id": "c-2"}, None, {"self": [], "tension": []})
        chat_stance._log_shown_concepts({"chat_cognitive_projection": {"anchors": "broken"}}, None, None)
    assert [r.getMessage() for r in caplog.records] == ["stance_shown_concepts corr=c-2 source=none stance=none projection=none",
                                                        "stance_shown_concepts_failed err=AttributeError"]


@pytest.mark.parametrize("beliefs", [None, UnifiedRelationalBeliefSetV1(anchors={"orion": AnchorBeliefSliceV1(anchor="orion", concepts=[])})])
def test_concepts_from_the_profiles_are_named_as_such_and_by_hash(beliefs, caplog) -> None:
    """The second source answers when the graph gave none: the line said ``stance=none`` for a turn that was given concepts."""
    shown = {"self": ["secret one", "secret two"], "relationship": [], "growth": [], "tension": ["secret three"]}
    with caplog.at_level("INFO"):
        chat_stance._log_shown_concepts({"correlation_id": "c-4"}, beliefs, shown)
        chat_stance._log_shown_concepts({"correlation_id": "c-4"}, beliefs, shown)
    [line, again] = [r.getMessage() for r in caplog.records]
    assert line == again and re.fullmatch(
        r"stance_shown_concepts corr=c-4 source=profile stance=self:h-\w{12},h-\w{12};tension:h-\w{12} projection=none", line)


def test_a_turn_with_no_graph_read_goes_on_without_beliefs_and_says_so(monkeypatch, caplog) -> None:
    """Past the ceiling for the last good read the store raises. The turn is still built, and passes no old concept off as current."""
    import asyncio

    from app.chat_stance_shared_spine import shared_unified_beliefs_for_stance
    from orion.cognition import projection_builder
    from orion.substrate.relational.layer import CognitiveUnificationLayer
    from orion.substrate.relational.registry import ProducerRegistryV1

    class _Down:
        def snapshot(self):
            raise RuntimeError("short_read")

    monkeypatch.setattr(projection_builder, "_UNIFICATION_LAYER", CognitiveUnificationLayer(registry=ProducerRegistryV1(producers=[]), store=_Down()))
    monkeypatch.setenv("CONCEPT_PROFILE_REPOSITORY_BACKEND", "local")
    monkeypatch.setenv("CONCEPT_STORE_PATH", "/nonexistent/profiles.json")

    async def _worker(fn, *a, **k):
        return shared_unified_beliefs_for_stance(*a) if fn is chat_stance._hydrate_and_unify_beliefs else fn(*a, **k)

    monkeypatch.setattr(chat_stance, "_run_on_stance_worker", _worker)
    monkeypatch.setattr(chat_stance, "_project_recent_dispatch_actions", lambda ctx: [])
    monkeypatch.setattr(chat_stance, "_load_autonomy_state", lambda ctx: {"state": None, "summary": chat_stance.summarize_autonomy_state(None), "debug": {}, "backend": None,
                                                                         "selected_subject": None, "repository_status": None})
    monkeypatch.setattr(chat_stance, "attention_frame_enabled", lambda: False)
    with caplog.at_level("INFO"):
        inputs = asyncio.run(chat_stance.build_chat_stance_inputs({"correlation_id": "c-5", "user_message": "hi"}))
    said = "\n".join(r.getMessage() for r in caplog.records)
    assert not any(inputs["concept_induction"].values())
    assert "unified_beliefs_for_context_failed error=short_read" in said and "corr=c-5 source=none stance=none projection=none" in said


def test_every_build_writes_the_line(monkeypatch, caplog) -> None:
    import asyncio

    beliefs = UnifiedRelationalBeliefSetV1(anchors={"orion": AnchorBeliefSliceV1(anchor="orion", concepts=[_concept("sub-1", "x")])})

    async def _worker(_fn, *_a, **_k):
        return beliefs

    def _far_enough(*_a):
        raise SystemError("far enough")

    monkeypatch.setattr(chat_stance, "_run_on_stance_worker", _worker)
    monkeypatch.setattr(chat_stance, "_project_social_from_beliefs", _far_enough)
    with caplog.at_level("INFO"), pytest.raises(SystemError):
        asyncio.run(chat_stance.build_chat_stance_inputs({"correlation_id": "c-3"}))
    assert "stance_shown_concepts corr=c-3 source=graph stance=self:sub-1 projection=none" in [r.getMessage() for r in caplog.records]
