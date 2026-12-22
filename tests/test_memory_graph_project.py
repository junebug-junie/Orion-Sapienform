from __future__ import annotations

import json
from pathlib import Path

from orion.core.contracts.memory_cards import MemoryCardCreateV1
from orion.memory_graph.dto import CardProjectionDefaultsV1, SuggestDraftV1
from orion.memory_graph.json_to_rdf import draft_to_graph
from orion.memory_graph.project import apply_card_projection_defaults, project_graph_to_cards


def test_project_situation_centric_yields_rich_active_cards() -> None:
    raw = json.loads(Path("tests/fixtures/memory_graph/joey_cats_draft.json").read_text(encoding="utf-8"))
    draft = SuggestDraftV1.model_validate(raw)
    g = draft_to_graph(draft)
    pack = project_graph_to_cards(g, draft)

    anchor_cards = [c for c in pack.creates if "anchor" in c.types]
    assert anchor_cards == []

    situation_cards = [c for c in pack.creates if c.title.startswith("Joey angered")]
    assert len(situation_cards) == 1
    card = MemoryCardCreateV1.model_validate(situation_cards[0].model_dump(mode="json"))
    assert card.status == "active"
    assert card.title
    assert card.summary
    assert card.still_true
    assert card.anchors
    assert "Joey" in card.anchors
    assert card.evidence
    assert card.subschema.get("memory_graph")
    assert card.priority == "high_recall"

    belief_cards = [c for c in pack.creates if "belief" in c.types]
    assert len(belief_cards) == 1
    assert "trust" in belief_cards[0].summary.lower() or "breed" in belief_cards[0].title.lower()

    assert pack.edge_indices


def test_project_situation_centric_multi_situation_no_entity_stubs() -> None:
    raw = json.loads(Path("tests/fixtures/memory_graph/pragmatic_take_draft.json").read_text(encoding="utf-8"))
    draft = SuggestDraftV1.model_validate(raw)
    g = draft_to_graph(draft)
    pack = project_graph_to_cards(g, draft)
    assert not [c for c in pack.creates if "anchor" in c.types]
    event_cards = [c for c in pack.creates if "event" in c.types]
    assert len(event_cards) == 2
    assert all(c.status == "active" for c in pack.creates)
    assert all(c.evidence for c in event_cards)


def test_project_entity_per_card_legacy_mode() -> None:
    raw = json.loads(Path("tests/fixtures/memory_graph/joey_cats_draft.json").read_text(encoding="utf-8"))
    draft = SuggestDraftV1.model_validate(raw)
    g = draft_to_graph(draft)
    mapping = {
        "projection_mode": "entity_per_card",
        "graph_approve_card_status": "pending_review",
        "entity_iri_base": "https://orion.example/ns/mem/entity/",
        "rdf_type_to_card_types": {
            "https://orion.local/ns/mem/v2026-05#Situation": ["event"],
            "https://orion.local/ns/mem/v2026-05#TypedEntity": ["anchor"],
            "https://orion.local/ns/mem/v2026-05#AffectiveDisposition": ["belief"],
        },
        "entity_kind_to_anchor_class": {"person": "person", "animal": "concept"},
        "predicate_to_edge_type": {},
    }
    pack = project_graph_to_cards(g, draft, mapping=mapping)
    assert any("anchor" in c.types for c in pack.creates)
    assert any(c.status == "pending_review" for c in pack.creates)


def _joey_draft() -> dict:
    return json.loads(Path("tests/fixtures/memory_graph/joey_cats_draft.json").read_text(encoding="utf-8"))


def _assert_one_disposition_edge(raw: dict) -> None:
    draft = SuggestDraftV1.model_validate(raw)
    pack = project_graph_to_cards(draft_to_graph(draft), draft)
    belief_i = next(i for i, card in enumerate(pack.creates) if "belief" in card.types)
    event_i = next(i for i, card in enumerate(pack.creates) if "event" in card.types)
    assert pack.creates[belief_i].title.startswith("Uncertain whether")
    assert "Joey" in (pack.creates[event_i].anchors or [])
    assert pack.edge_indices == [
        (belief_i, event_i, "co_occurs_with", {"source": "memory_graph_disposition"})
    ]
    assert not [card for card in pack.creates if "anchor" in card.types]


def test_missing_disposition_id_still_links_belief_to_situation() -> None:
    raw = _joey_draft()
    raw["dispositions"][0].pop("id")
    _assert_one_disposition_edge(raw)


def _project(raw: dict):
    draft = SuggestDraftV1.model_validate(raw)
    return project_graph_to_cards(draft_to_graph(draft), draft)


def _belief_edges(pack) -> dict[str, tuple]:
    event_i = next(i for i, card in enumerate(pack.creates) if "event" in card.types)
    out = {}
    for fi, ti, edge_type, _meta in pack.edge_indices:
        if edge_type != "co_occurs_with":
            continue
        out[pack.creates[fi].title] = (fi, ti, event_i)
    return out


def test_padded_polarity_still_links_its_belief_card() -> None:
    raw = _joey_draft()
    first = raw["dispositions"][0]
    first.pop("id")
    first["trustPolarity"] = " ambivalent"
    pack = _project(raw)
    edges = _belief_edges(pack)
    assert len(edges) == 1
    _title, (fi, ti, event_i) = next(iter(edges.items()))
    assert ti == event_i
    assert "belief" in pack.creates[fi].types


def test_space_only_polarity_twins_do_not_cross_link(caplog) -> None:
    raw = _joey_draft()
    first = raw["dispositions"][0]
    first.pop("id")
    first["description"] = "Clean polarity"
    first["trustPolarity"] = "ambivalent"
    second = dict(first)
    second["description"] = "Padded polarity"
    second["trustPolarity"] = " ambivalent"
    raw["dispositions"] = [first, second]
    with caplog.at_level("INFO", logger="orion.memory_graph.project"):
        pack = _project(raw)
    assert _belief_edges(pack) == {}
    unresolved = [r for r in caplog.records if "memory_graph_disposition_unresolved" in r.message]
    assert len(unresolved) == 2
    assert len(pack.unresolved) == 2
    assert {item["trust_polarity"] for item in pack.unresolved} == {"ambivalent"}


def test_missing_id_keeps_edge_beside_an_identified_disposition() -> None:
    raw = _joey_draft()
    first = raw["dispositions"][0]
    first["description"] = "Has an id"
    first["trustPolarity"] = "ambivalent"
    second = dict(first)
    second.pop("id")
    second["description"] = "No id"
    raw["dispositions"] = [first, second]
    pack = _project(raw)
    edges = _belief_edges(pack)
    assert set(edges) == {"Has an id", "No id"}
    assert edges["Has an id"][0] != edges["No id"][0]
    assert edges["No id"][1] == edges["No id"][2]


def test_absolute_iri_ids_still_link_belief_to_situation() -> None:
    def rewrite(value: object) -> object:
        if isinstance(value, str) and value.startswith("urn:uuid:"):
            return "https://example.test/id/" + value.removeprefix("urn:uuid:")
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        if isinstance(value, dict):
            return {key: rewrite(item) for key, item in value.items()}
        return value

    _assert_one_disposition_edge(rewrite(_joey_draft()))


def test_apply_card_projection_defaults_overrides_confidence() -> None:
    raw = json.loads(Path("tests/fixtures/memory_graph/joey_cats_draft.json").read_text(encoding="utf-8"))
    draft = SuggestDraftV1.model_validate(raw)
    g = draft_to_graph(draft)
    pack = project_graph_to_cards(g, draft)
    defaults = CardProjectionDefaultsV1(confidence="certain", priority="always_inject")
    merged = apply_card_projection_defaults(pack.creates, defaults)
    assert merged
    assert all(c.confidence == "certain" for c in merged)
    assert all(c.priority == "always_inject" for c in merged)
