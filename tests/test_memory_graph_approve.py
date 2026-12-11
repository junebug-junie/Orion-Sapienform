from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from orion.memory_graph.approve import approve_memory_graph_draft, preview_validate_only
from orion.memory_graph.dto import SuggestDraftV1
from orion.memory_graph.project import load_mapping


def test_postgres_failure_propagates_no_rdf_write_to_compensate(monkeypatch) -> None:
    """approve_memory_graph_draft is Postgres-only as of 2026-07-22 (see its
    docstring) -- the RDF graph store write + compensation logic were
    removed. On a Postgres failure, the exception must simply propagate;
    there is no longer an external write for a caller to roll back."""
    raw = json.loads(Path("tests/fixtures/memory_graph/joey_cats_draft.json").read_text(encoding="utf-8"))
    draft = SuggestDraftV1.model_validate(raw)
    pool = MagicMock()

    async def boom(*args, **kwargs):
        raise RuntimeError("pg down")

    async def _run() -> None:
        await approve_memory_graph_draft(
            draft,
            pool,
            named_graph_iri="https://x/ng",
        )

    with patch(
        "orion.memory_graph.approve.insert_cards_and_edges_batch",
        new_callable=AsyncMock,
        side_effect=boom,
    ):
        with pytest.raises(RuntimeError):
            asyncio.run(_run())


def test_approve_writes_only_to_postgres(monkeypatch) -> None:
    """No RDF/GraphDB module is imported or called -- approve.py has no
    dependency on Fuseki/GraphDB env config at all anymore."""
    raw = json.loads(Path("tests/fixtures/memory_graph/joey_cats_draft.json").read_text(encoding="utf-8"))
    draft = SuggestDraftV1.model_validate(raw)
    pool = MagicMock()

    async def _run():
        return await approve_memory_graph_draft(
            draft,
            pool,
            named_graph_iri="https://x/ng",
        )

    with patch(
        "orion.memory_graph.approve.insert_cards_and_edges_batch",
        new_callable=AsyncMock,
        return_value=["card-1"],
    ) as mock_insert:
        outcome = asyncio.run(_run())

    assert outcome.ok is True
    assert outcome.card_ids == ["card-1"]
    assert outcome.unresolved == []
    mock_insert.assert_awaited_once()
    edges = mock_insert.await_args.kwargs["edge_indices"]
    assert any(edge[2] == "co_occurs_with" for edge in edges)


def _custom_entity_base_mapping() -> dict:
    mapping = load_mapping()
    mapping["entity_iri_base"] = "https://custom.example/ns/mem/entity/"
    return mapping


def test_approve_keeps_feeling_link_when_mapping_base_is_not_the_default(monkeypatch) -> None:
    """The graph and the projector must share the mapping's entity base.

    A custom base on the projector alone used to miss every node, so the
    feeling-to-situation link was dropped.
    """
    raw = json.loads(Path("tests/fixtures/memory_graph/joey_cats_draft.json").read_text(encoding="utf-8"))
    raw["dispositions"][0].pop("id")
    draft = SuggestDraftV1.model_validate(raw)
    mapping = _custom_entity_base_mapping()
    monkeypatch.setattr("orion.memory_graph.approve.load_mapping", lambda: mapping)
    monkeypatch.setattr("orion.memory_graph.project.load_mapping", lambda: mapping)
    pool = MagicMock()

    async def _run():
        return await approve_memory_graph_draft(
            draft,
            pool,
            named_graph_iri="https://x/ng",
        )

    with patch(
        "orion.memory_graph.approve.insert_cards_and_edges_batch",
        new_callable=AsyncMock,
        return_value=["card-1"],
    ) as mock_insert:
        outcome = asyncio.run(_run())

    assert outcome.ok is True
    edges = mock_insert.await_args.kwargs["edge_indices"]
    assert any(edge[2] == "co_occurs_with" for edge in edges)


def test_preview_keeps_feeling_link_when_mapping_base_is_not_the_default(monkeypatch) -> None:
    raw = json.loads(Path("tests/fixtures/memory_graph/joey_cats_draft.json").read_text(encoding="utf-8"))
    raw["dispositions"][0].pop("id")
    draft = SuggestDraftV1.model_validate(raw)
    mapping = _custom_entity_base_mapping()
    monkeypatch.setattr("orion.memory_graph.approve.load_mapping", lambda: mapping)
    monkeypatch.setattr("orion.memory_graph.project.load_mapping", lambda: mapping)

    ok, violations, preview = preview_validate_only(draft)

    assert ok is True
    assert violations == []
    assert preview["edge_count"] == 1
    assert preview["unresolved"] == []
