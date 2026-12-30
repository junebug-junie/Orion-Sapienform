"""FalkorAnchorStanceStore: the unification layer's store, without a full-graph hydrate.

Regression for 2026-10-06: every Hub turn's stance build paid one complete
Falkor hydrate (5,051 nodes / 38,393 edges, 14 s measured read-only; live
build_ms 17316-28632) because the 30 s refresh ceiling had always lapsed.

Unit lane (always runs): scripted client, proves one bounded read and no page
scan. Equivalence lane: needs ``ORION_TEST_FALKOR_URI`` pointing at a
throwaway FalkorDB (never production -- it writes and deletes its own graph).
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

import pytest

from orion.core.schemas.cognitive_substrate import (
    ConceptNodeV1,
    EvidenceNodeV1,
    NodeRefV1,
    SubstrateEdgeV1,
    SubstrateProvenanceV1,
    SubstrateSignalBundleV1,
    SubstrateTemporalWindowV1,
)
from orion.substrate import falkor_anchor_store as anchor_mod
from orion.substrate.falkor_anchor_store import (
    ANCHOR_NODES_CYPHER,
    DEFAULT_STANCE_ANCHOR_SCOPES,
    FalkorAnchorStanceStore,
    build_unification_store_from_env,
)
from orion.substrate.falkor_store import FalkorSubstrateStore, FalkorSubstrateStoreConfig
from orion.substrate.relational.layer import CognitiveUnificationLayer
from orion.substrate.relational.registry import ProducerRegistryV1
from orion.substrate.store import InMemorySubstrateGraphStore

_NOW = datetime(2026, 10, 6, tzinfo=timezone.utc)


def _prov() -> SubstrateProvenanceV1:
    return SubstrateProvenanceV1(authority="local_inferred", source_kind="test", source_channel="test", producer="t")


def _signals(s: float = 0.5) -> SubstrateSignalBundleV1:
    return SubstrateSignalBundleV1(salience=s, confidence=0.5)


def _concept(node_id: str, anchor: str, s: float = 0.5) -> ConceptNodeV1:
    return ConceptNodeV1(
        node_id=node_id, label=f"label {node_id}", definition=f"def {node_id}", anchor_scope=anchor,
        temporal=SubstrateTemporalWindowV1(observed_at=_NOW), signals=_signals(s), provenance=_prov(),
    )


class _ScriptedClient:
    def __init__(self, responses=None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self._responses = responses or {}
        self.read_only = True

    def graph_query(self, cypher, params=None):
        self.calls.append((cypher, params))
        if cypher in (anchor_mod.BEST_CONCEPTS_CYPHER, anchor_mod.OLDEST_CONCEPTS_CYPHER, anchor_mod.NEWEST_NODE_CYPHER):
            return [{"object_id": r["object_id"]} for r in self._responses.get(ANCHOR_NODES_CYPHER, [])
                    if r["anchor_scope"] == params["anchor"]]
        if cypher == anchor_mod.CONCEPT_COUNTS_CYPHER:
            scopes = [r["anchor_scope"] for r in self._responses.get(ANCHOR_NODES_CYPHER, []) if r["node_kind"] == "concept"]
            return [{"anchor": scope, "concepts": scopes.count(scope)} for scope in sorted(set(scopes))]
        if cypher == anchor_mod.GRAPH_NODES_CYPHER and cypher not in self._responses:
            return [{"nodes": len(self._responses.get(ANCHOR_NODES_CYPHER, []))}]
        return list(self._responses.get(cypher, []))


class _NoHydrateWriter(FalkorSubstrateStore):
    def _hydrate_from_durable(self) -> None:  # pragma: no cover - must never run
        raise AssertionError("writer must never hydrate")


def _row(node_id: str, anchor: str, object_id: int) -> dict:
    return {
        "node_id": node_id, "node_kind": "concept", "identity_key": f"concept:{node_id}", "label": node_id,
        "anchor_scope": anchor, "observed_at": _NOW.isoformat(), "provenance_authority": "local_inferred",
        "provenance_source_kind": "test", "provenance_source_channel": "test", "provenance_producer": "t",
        "object_id": object_id,
    }


def _store(responses=None):
    read = _ScriptedClient(responses)
    write = _ScriptedClient()
    write.read_only = False
    writer = _NoHydrateWriter(FalkorSubstrateStoreConfig(uri="redis://unused"), client=write, hydrate=False)
    return FalkorAnchorStanceStore(read_client=read, writer=writer), read


def test_snapshot_is_one_bounded_read_with_no_page_scan() -> None:
    store, read = _store({ANCHOR_NODES_CYPHER: [_row("o1", "orion", 3), _row("j1", "juniper", 9)]})
    snap = store.snapshot()
    assert sorted(snap.nodes) == ["j1", "o1"]
    assert snap.edges == {}
    assert snap.node_identity_index == {"concept:o1": "o1", "concept:j1": "j1"}
    # Every read of ids has a limit, so FalkorDB's 10,000-row cap can not cut one short unseen. Then one read by id.
    *ids, (rows_cypher, rows_params), (kinds_cypher, _), (ranked_cypher, _) = read.calls
    assert (kinds_cypher, ranked_cypher) == (anchor_mod.KINDS_CYPHER, anchor_mod.RANKED_BY_CYPHER)    # once an hour, see below
    [counts] = [c for c, _ in ids if c == anchor_mod.CONCEPT_COUNTS_CYPHER]    # one row per scope
    ids = [(c, p) for c, p in ids if c != counts]
    assert len(ids) == 3 * len(DEFAULT_STANCE_ANCHOR_SCOPES) + 1 and all("LIMIT" in c for c, _ in ids)
    assert "world" not in {p.get("anchor") for _, p in ids}
    assert rows_cypher == ANCHOR_NODES_CYPHER and rows_params["object_ids"] == [3, 9]
    assert "world" not in rows_params["anchors"]
    assert "LIMIT $page_size" not in ANCHOR_NODES_CYPHER
    assert store.snapshot_calls == 1 and store.snapshot_ms_total >= 0.0


@pytest.mark.parametrize("wrong", [{"node_kind": "nonsense"}, {"observed_at": "not a time"}, {"evidence_refs_json": "{"}, {"label": ""}])
def test_bad_row_is_skipped_not_fatal(wrong) -> None:
    bad = dict(_row("x", "orion", 1), **wrong)
    store, _ = _store({ANCHOR_NODES_CYPHER: [bad, _row("o1", "orion", 2)]})
    assert list(store.snapshot().nodes) == ["o1"]


def test_a_write_is_asked_for_while_it_is_fresh_and_the_list_has_a_limit(monkeypatch) -> None:
    clock = [1000.0]
    monkeypatch.setattr(anchor_mod, "time", type("T", (), {"monotonic": staticmethod(lambda: clock[0]),
                                                           "perf_counter": staticmethod(lambda: clock[0])}))
    store, read = _store()
    for i in range(anchor_mod.OWN_WRITES_MAX + 1):
        store.upsert_node(identity_key=f"concept:w{i}", node=_concept(f"w{i}", "orion"))

    def asked() -> list[str]:
        read.calls.clear()
        store.snapshot()
        return [n for cypher, params in read.calls if cypher == anchor_mod.OWN_WRITES_CYPHER for n in params["node_ids"]]

    assert asked() == [f"w{i}" for i in range(1, anchor_mod.OWN_WRITES_MAX + 1)]    # the oldest one made room
    clock[0] += anchor_mod.OWN_WRITES_SEC + 1
    store.upsert_node(identity_key="concept:late", node=_concept("late", "orion"))
    assert asked() == ["late"]


def test_world_scope_is_refused() -> None:
    read, write = _ScriptedClient(), _ScriptedClient()
    writer = _NoHydrateWriter(FalkorSubstrateStoreConfig(uri="redis://unused"), client=write, hydrate=False)
    with pytest.raises(ValueError):
        FalkorAnchorStanceStore(read_client=read, writer=writer, anchor_scopes=("orion", "world"))


def test_layer_refuses_an_anchor_the_store_does_not_snapshot() -> None:
    store, _ = _store()
    layer = CognitiveUnificationLayer(registry=ProducerRegistryV1(producers=[]), store=store)
    with pytest.raises(ValueError, match="world"):
        layer.beliefs_for_stance(anchors=("orion", "world"), ctx={})
    beliefs = layer.beliefs_for_stance(anchors=("orion", "juniper"), ctx={})
    assert set(beliefs.anchors) == {"orion", "juniper"}


def test_factory_selects_anchor_store_only_for_falkor(monkeypatch) -> None:
    monkeypatch.setattr(anchor_mod, "ensure_substrate_indexes", lambda *a, **k: None)
    monkeypatch.setenv("SUBSTRATE_STORE_BACKEND", "falkor")
    monkeypatch.setenv("FALKORDB_URI", "redis://127.0.0.1:1")
    assert isinstance(build_unification_store_from_env(), FalkorAnchorStanceStore)
    monkeypatch.setenv("SUBSTRATE_STORE_BACKEND", "")
    assert isinstance(build_unification_store_from_env(), InMemorySubstrateGraphStore)


def test_cortex_exec_and_projection_layers_use_the_anchor_store(monkeypatch) -> None:
    """Both stance-path layer factories go through build_unification_store_from_env."""
    import inspect

    from orion.cognition import projection_builder

    assert "build_unification_store_from_env" in inspect.getsource(projection_builder.get_projection_unification_layer)
    path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "services", "orion-cortex-exec", "app", "chat_stance.py")
    src = open(os.path.abspath(path), encoding="utf-8").read()
    factory = src.split("def _get_unification_layer", 1)[1].split("\ndef ", 1)[0]
    assert "build_unification_store_from_env()" in factory


def test_a_write_of_this_process_is_asked_for_by_id_in_the_next_snapshot() -> None:
    store, read = _store()
    store.upsert_node(identity_key="concept:o9", node=_concept("o9", "orion", s=0.0))
    store.snapshot()
    [(_, params)] = [call for call in read.calls if call[0] == anchor_mod.OWN_WRITES_CYPHER]
    assert params["node_ids"] == ["o9"]


def test_concepts_are_the_only_kind_the_graph_stores_that_a_stance_shows() -> None:
    """The snapshot asks for concepts only. A goal or a tension that becomes durable would be left out without a word."""
    import typing

    from orion.core.schemas.cognitive_substrate import SubstrateNodeKindV1
    from orion.substrate.falkor_codec import decode_node

    shown = {"concept", "hypothesis", "tension", "goal", "drive", "state_snapshot", "event"}    # layer.py, AnchorBeliefSliceV1
    kinds = set(typing.get_args(SubstrateNodeKindV1))
    assert shown <= kinds

    def stored(kind: str) -> bool:
        try:
            return decode_node(dict(_row("x", "orion", 1), node_kind=kind)) is not None
        except Exception:  # noqa: BLE001 -- the codec knows the kind and wants more columns
            return True

    assert {k for k in shown if stored(k)} == {"concept"}


def test_a_stored_kind_that_no_read_covers_is_named_in_the_log(monkeypatch, caplog) -> None:
    now = [1000.0]
    monkeypatch.setattr(anchor_mod.time, "monotonic", lambda: now[0])
    store, read = _store({ANCHOR_NODES_CYPHER: [_row("o1", "orion", 1)],
                          anchor_mod.KINDS_CYPHER: [{"kind": "evidence", "stored": 7}, {"kind": "goal", "stored": 3}]})
    counted = lambda: sum(c == anchor_mod.KINDS_CYPHER for c, _ in read.calls)  # noqa: E731
    with caplog.at_level("INFO"):
        store.snapshot(), store.snapshot()
    assert counted() == 1, "not on every turn"
    [line] = [r for r in caplog.records if "falkor_anchor_unread_kinds" in r.message]
    assert line.levelname == "WARNING" and "missed={'goal': 3} never_shown={'evidence': 7} flat=0 without={}" in line.message
    now[0] += anchor_mod.UNREAD_KINDS_EVERY_SEC
    read._responses[anchor_mod.KINDS_CYPHER] = [{"kind": "evidence", "stored": 7}]
    caplog.clear()
    with caplog.at_level("INFO"):
        store.snapshot()
    [line] = [r for r in caplog.records if "falkor_anchor_unread_kinds" in r.message]
    assert counted() == 2 and line.levelname == "INFO"


def _ranked(concepts=200, salience=200, confidence=200, tier=1, anchor="orion") -> dict:
    return {"anchor": anchor, "concepts": concepts, "salience": salience, "confidence": confidence, "provenance_tier_rank": tier}


@pytest.mark.parametrize("ranked, said", [
    ([_ranked(), _ranked(50, 50, 50, 0, "juniper")], None),    # a tier on few concepts is normal
    ([_ranked(anchor_mod.NEW_GRAPH_NODES, 100, 100, 0)], None),    # a new graph may have none yet
    ([_ranked(salience=0)], "flat=200 without={'orion.salience': 200}"),
    ([_ranked(), _ranked(50, 50, 46, 0, "juniper")], "flat=4 without={'juniper.confidence': 4}"),
    ([_ranked(tier=0)], "flat=200 without={'all.provenance_tier_rank': 200}")])
def test_a_ranking_property_that_is_gone_is_a_warning_and_no_failed_read(ranked, said, caplog) -> None:
    store, _ = _store({ANCHOR_NODES_CYPHER: [_row("o1", "orion", 1)], anchor_mod.RANKED_BY_CYPHER: ranked})
    with caplog.at_level("INFO"):
        store.snapshot()
    [line] = [r for r in caplog.records if "falkor_anchor_unread_kinds" in r.message]
    assert (line.levelname, store.snapshot_failed_total) == ("WARNING" if said else "INFO", 0)
    assert line.message.endswith(said or "flat=0 without={}")


def test_the_count_of_unread_kinds_never_fails_a_snapshot() -> None:
    class _NoKinds(_ScriptedClient):
        def graph_query(self, cypher, params=None):
            if cypher == anchor_mod.KINDS_CYPHER:
                raise ConnectionError("falkor down")
            return super().graph_query(cypher, params)

    store = _store_with(_NoKinds({ANCHOR_NODES_CYPHER: [_row("o1", "orion", 1)]}))
    assert list(store.snapshot().nodes) == ["o1"] and store.snapshot_failed_total == 0


def test_every_kind_never_shown_is_one_the_layer_leaves_out() -> None:
    from orion.substrate.falkor_codec import DURABLE_NODE_KINDS

    assert set(DURABLE_NODE_KINDS) == {"concept"} | anchor_mod.KINDS_NEVER_SHOWN


def test_the_snapshot_reads_as_many_region_concepts_as_the_adapter_asks_for() -> None:
    from orion.substrate.relational.adapters.concept_induction_ctx import map_concept_induction_ctx_to_substrate

    asked: list[int] = []

    class _Region:
        def query_concept_region(self, *, limit_nodes, limit_edges):
            asked.append(limit_nodes)

    map_concept_induction_ctx_to_substrate({}, store=_Region())
    assert asked and asked[0] <= anchor_mod.CONCEPT_REGION_NODES


@pytest.mark.parametrize("fails", ["BEST_CONCEPTS_CYPHER", "OLDEST_CONCEPTS_CYPHER", "NEWEST_NODE_CYPHER", "CONCEPT_RANK_CYPHER", "ANCHOR_NODES_CYPHER"])
def test_one_failed_read_is_a_failed_snapshot_never_a_partial_one(fails) -> None:
    store, read = _store({ANCHOR_NODES_CYPHER: [_row("o1", "orion", 3), _row("j1", "juniper", 9)]})
    good, whole = store.snapshot(), read.graph_query

    def one_down(cypher, params=None):
        if cypher == getattr(anchor_mod, fails) and params.get("anchor", "juniper") == "juniper":
            raise ConnectionError("down")
        return whole(cypher, params)

    read.graph_query = one_down
    assert store.snapshot() is good and store.snapshot_failed_total == 1
    fresh, read = _store({ANCHOR_NODES_CYPHER: [_row("o1", "orion", 3)]})
    whole, read.graph_query = read.graph_query, one_down
    with pytest.raises(ConnectionError):
        fresh.snapshot()


# ── equivalence lane: real throwaway FalkorDB ───────────────────────────────

_FALKOR_URI = os.getenv("ORION_TEST_FALKOR_URI", "").strip()
live = pytest.mark.skipif(not _FALKOR_URI, reason="ORION_TEST_FALKOR_URI not set (throwaway FalkorDB)")


@pytest.fixture(scope="module")
def mixed_graph():
    from orion.graph.falkor_client import RedisGraphQueryClient

    graph_name = f"test_falkor_anchor_{uuid.uuid4().hex[:10]}"
    client = RedisGraphQueryClient(uri=_FALKOR_URI, graph_name=graph_name)
    writer = FalkorSubstrateStore(FalkorSubstrateStoreConfig(uri=_FALKOR_URI, graph_name=graph_name), client=client, hydrate=False)
    refs = []
    for i, anchor in enumerate(["orion"] * 12 + ["juniper"] * 3 + ["relationship"] * 2 + ["claude"] + ["world"] * 30):
        node = _concept(f"n{i:03d}", anchor, s=(i % 7) / 7)
        writer.upsert_node(identity_key=f"concept:{node.node_id}", node=node)
        refs.append(NodeRefV1(node_id=node.node_id, node_kind="concept"))
    for i in range(40):
        ev = EvidenceNodeV1(
            node_id=f"ev{i:03d}", evidence_type="chat_turn", content_ref=f"turn:{i}", anchor_scope="world",
            temporal=SubstrateTemporalWindowV1(observed_at=_NOW), signals=_signals(1.0), provenance=_prov(),
        )
        writer.upsert_node(identity_key=f"evidence:{ev.node_id}", node=ev)
        refs.append(NodeRefV1(node_id=ev.node_id, node_kind="evidence"))
    for i in range(300):
        src, dst = refs[(i * 7) % len(refs)], refs[(i * 13 + 1) % len(refs)]
        edge = SubstrateEdgeV1(
            edge_id=f"e{i:04d}", source=src, target=dst, predicate="associated_with",
            temporal=SubstrateTemporalWindowV1(observed_at=_NOW), salience=(i % 5) / 5, confidence=0.5,
            provenance=_prov(),
        )
        writer.upsert_edge(identity_key=f"{src.node_id}|{dst.node_id}|{i}", edge=edge)
    yield graph_name
    client._r.execute_command("GRAPH.DELETE", graph_name)


def _anchor_store(graph_name: str) -> FalkorAnchorStanceStore:
    from orion.graph.falkor_client import RedisGraphQueryClient

    return FalkorAnchorStanceStore(
        read_client=RedisGraphQueryClient(uri=_FALKOR_URI, graph_name=graph_name, read_only=True),
        writer=FalkorSubstrateStore(FalkorSubstrateStoreConfig(uri=_FALKOR_URI, graph_name=graph_name),
                                    client=RedisGraphQueryClient(uri=_FALKOR_URI, graph_name=graph_name), hydrate=False),
    )


def _stores(graph_name: str):
    full = FalkorSubstrateStore(FalkorSubstrateStoreConfig(uri=_FALKOR_URI, graph_name=graph_name))
    assert full.last_hydrate_ok is True
    return full, _anchor_store(graph_name)


@live
def test_anchor_snapshot_equals_hydrated_snapshot_per_scope(mixed_graph) -> None:
    full, anchor = _stores(mixed_graph)
    full_nodes = full.snapshot().nodes
    got = anchor.snapshot().nodes
    for scope in DEFAULT_STANCE_ANCHOR_SCOPES:
        want = {k: v for k, v in full_nodes.items() if v.anchor_scope == scope}
        have = {k: v for k, v in got.items() if v.anchor_scope == scope}
        assert have == want, scope
    assert not any(v.anchor_scope == "world" for v in got.values())


@live
def test_concept_region_and_beliefs_match_the_hydrated_store(mixed_graph) -> None:
    from orion.substrate.relational.adapters.concept_induction_ctx import map_concept_induction_ctx_to_substrate
    from orion.substrate.relational.registry import CONCEPT_INDUCED_EPHEMERAL, ProducerEntryV1

    full, anchor = _stores(mixed_graph)
    a = anchor.query_concept_region(limit_nodes=64, limit_edges=64)
    f = full.query_concept_region(limit_nodes=64, limit_edges=64)
    assert a.slice.nodes == f.slice.nodes and a.slice.edges == f.slice.edges and not a.degraded

    def _layer(store):
        registry = ProducerRegistryV1(producers=[ProducerEntryV1(
            producer_id="concept_induction", trust_tier=CONCEPT_INDUCED_EPHEMERAL, anchor_scopes=("orion",),
            freshness_ttl_sec=0, pull_on_cold=True,
            adapter_fn=lambda ctx, store=store: map_concept_induction_ctx_to_substrate(ctx, store=store),
        )])
        return CognitiveUnificationLayer(registry=registry, store=store)

    anchors = ("orion", "relationship", "juniper")
    want = _layer(full).beliefs_for_stance(anchors=anchors, ctx={})
    have = _layer(anchor).beliefs_for_stance(anchors=anchors, ctx={})
    for name in anchors:
        assert sorted(n.node_id for n in have.anchors[name].concepts) == sorted(n.node_id for n in want.anchors[name].concepts)
    assert have.cold_anchors == want.cold_anchors and have.degraded_producers == want.degraded_producers


@pytest.fixture(scope="module")
def crowded_graph():
    """More concepts in one scope than a snapshot reads, the best ones newest, with ties."""
    from orion.graph.falkor_client import RedisGraphQueryClient

    graph_name = f"test_falkor_anchor_{uuid.uuid4().hex[:10]}"
    client = RedisGraphQueryClient(uri=_FALKOR_URI, graph_name=graph_name)
    writer = FalkorSubstrateStore(FalkorSubstrateStoreConfig(uri=_FALKOR_URI, graph_name=graph_name), client=client, hydrate=False)
    for i in range(400):
        writer.upsert_node(identity_key=f"concept:c{i:03d}", node=_concept(f"c{i:03d}", "orion", s=(i // 4) / 100))
    yield graph_name
    client._r.execute_command("GRAPH.DELETE", graph_name)


@live
def test_a_crowded_scope_shows_what_a_full_read_would_show(crowded_graph) -> None:
    from orion.cognition.projection import project_unified_beliefs_for_mind

    full, anchor = _stores(crowded_graph)
    assert len(anchor.snapshot().nodes) < len(full.snapshot().nodes) == 400

    def _shown(store):
        layer = CognitiveUnificationLayer(registry=ProducerRegistryV1(producers=[]), store=store)
        beliefs = layer.beliefs_for_stance(anchors=("orion",), ctx={})
        items = project_unified_beliefs_for_mind(beliefs).anchors["orion"].items
        return [i.node_id for i in items], [n.node_id for n in beliefs.anchors["orion"].concepts][:6]

    best, first = _shown(anchor)
    assert (best, first) == _shown(full)
    assert best[0] == "c399" and first == [f"c00{i}" for i in range(6)]


def _graph_of(concepts):
    from orion.graph.falkor_client import RedisGraphQueryClient

    graph_name = f"test_falkor_anchor_{uuid.uuid4().hex[:10]}"
    client = RedisGraphQueryClient(uri=_FALKOR_URI, graph_name=graph_name)
    writer = FalkorSubstrateStore(FalkorSubstrateStoreConfig(uri=_FALKOR_URI, graph_name=graph_name), client=client, hydrate=False)
    for node in concepts:
        writer.upsert_node(identity_key=f"concept:{node.node_id}", node=node)
    return graph_name, lambda: client._r.execute_command("GRAPH.DELETE", graph_name)


def _mind_items(store, producers):
    from orion.cognition.projection import project_unified_beliefs_for_mind

    layer = CognitiveUnificationLayer(registry=ProducerRegistryV1(producers=producers(store)), store=store)
    beliefs = layer.beliefs_for_stance(anchors=("orion",), ctx={})
    return [(i.node_id, i.tier_rank) for i in project_unified_beliefs_for_mind(beliefs).anchors["orion"].items]


@live
def test_a_reread_concept_is_shown_once_with_its_stored_values() -> None:
    """The live graph's shape: thousands of concepts with one salience. The ranked ones are the last by label, the ones that
    concept_induction re-reads are the first by age, and older quiet ones fill the read by age."""
    from orion.substrate.relational.adapters.concept_induction_ctx import map_concept_induction_ctx_to_substrate
    from orion.substrate.relational.registry import CONCEPT_INDUCED_EPHEMERAL, ProducerEntryV1

    def producers(store):
        return [ProducerEntryV1(
            producer_id="concept_induction", trust_tier=CONCEPT_INDUCED_EPHEMERAL, anchor_scopes=("orion",), freshness_ttl_sec=0,
            pull_on_cold=True, adapter_fn=lambda ctx: map_concept_induction_ctx_to_substrate(ctx, store=store))]

    graph_name, drop = _graph_of([_concept(f"q{i:03d}", "orion", s=0.0) for i in range(80)]
                                 + [_concept(f"t{i:03d}", "orion", s=0.5) for i in range(300)])
    try:
        full, anchor = _stores(graph_name)
        want = _mind_items(full, producers)
        assert want == [(f"t{i}", None) for i in range(299, 293, -1)]
        assert _mind_items(anchor, producers) == want
    finally:
        drop()


@live
def test_the_newest_node_of_a_scope_is_read_whatever_its_kind() -> None:
    """The layer's first staleness check after a restart asks how old the newest node of the scope is."""
    from datetime import timedelta

    at = lambda n: SubstrateTemporalWindowV1(observed_at=_NOW + timedelta(hours=n))  # noqa: E731
    newest = EvidenceNodeV1(node_id="ev", evidence_type="chat_turn", content_ref="turn:1", anchor_scope="orion", temporal=at(500),
                            signals=_signals(0.0), provenance=_prov())
    concepts = [_concept(f"c{i:03d}", "orion").model_copy(update={"temporal": at(i)}) for i in range(150)]
    graph_name, drop = _graph_of([*concepts[:75], newest, *concepts[75:]])
    try:
        full, anchor = _stores(graph_name)
        got = anchor.snapshot().nodes
        assert "ev" in got and len(got) < len(full.snapshot().nodes)
        assert max(n.temporal.observed_at for n in got.values()) == at(500).observed_at
    finally:
        drop()


@live
def test_a_concept_without_a_confidence_ranks_as_it_is_shown() -> None:
    def _with(node_id, confidence):
        node = _concept(node_id, "orion")
        return node.model_copy(update={"signals": node.signals.model_copy(update={"confidence": confidence})})

    # The world concepts fill concept_induction's own ranking, so only the ranking of the scope can find "b".
    graph_name, drop = _graph_of([_concept(f"w{i:03d}", "world", s=1.0) for i in range(70)]
                                 + [_with(f"a{i:03d}", 0.3) for i in range(100)] + [_with("b", 0.0)]
                                 + [_with(f"c{i:03d}", 0.3) for i in range(100)])
    try:
        full, anchor = _stores(graph_name)
        want = _mind_items(full, lambda _store: [])
        assert want[0][0] == "b" and _mind_items(anchor, lambda _store: []) == want
    finally:
        drop()


@live
def test_falkor_ranks_concepts_in_the_order_the_reader_does() -> None:
    """The two sides of the seam: BEST_CONCEPTS_CYPHER picks the 64, projection.py ``_rank_items`` keeps six of them. Every mix of
    a missing, zero and real salience, confidence and tier, with labels that differ in case, accent and length."""
    import itertools

    from orion.cognition.projection import _item_from_node, _rank_items
    from orion.graph.falkor_client import RedisGraphQueryClient
    from orion.substrate.falkor_codec import decode_node

    mixes = list(itertools.product([None, 0.0, 0.5, 0.9], [None, 0.0, 0.3, 0.5, 1.0], [None, 0, 1, 3], ["b", "B", "é", "ba", "same", "same"]))
    graph_name, drop = _graph_of([_concept(f"n{i:03d}", "orion") for i in range(len(mixes))])
    try:
        client = RedisGraphQueryClient(uri=_FALKOR_URI, graph_name=graph_name)
        for i, (s, c, t, label) in enumerate(mixes):
            client.graph_query("MATCH (n:SubstrateNode {node_id: $id}) SET n.salience = $s, n.confidence = $c, n.provenance_tier_rank = $t, n.label = $l",
                               {"id": f"n{i:03d}", "s": s, "c": c, "t": t, "l": label})
        _, anchor = _stores(graph_name)
        ids = [r["object_id"] for r in client.graph_query(anchor_mod.BEST_CONCEPTS_CYPHER, {"anchor": "orion", "limit": len(mixes)})]
        rows = {r["object_id"]: r for r in anchor._query(ANCHOR_NODES_CYPHER, {"object_ids": ids, "anchors": ["orion"]},
                                                         (*anchor_mod.NATIVE_NODE_RETURN_FIELDS, "object_id"))}
        assert len(ids) == len(rows) == len(mixes)
        shown = lambda item: (item.salience, item.confidence, item.tier_rank or 99, item.label)  # noqa: E731
        falkor = [_item_from_node("orion", "concept", decode_node(rows[i])) for i in ids]
        reader = _rank_items([_item_from_node("orion", "concept", decode_node(rows[i])) for i in sorted(ids)])
        assert [shown(i) for i in falkor] == [shown(i) for i in reader]
        assert [i.node_id for i in falkor] == [i.node_id for i in reader], "full ties: the older node first, on both sides"
    finally:
        drop()


@live
def test_a_write_is_in_the_next_snapshot_however_low_it_ranks(crowded_graph) -> None:
    """The layer takes its second snapshot after the turn's producers wrote: that turn relies on seeing them."""
    _, anchor = _stores(crowded_graph)
    assert "c200" not in anchor.snapshot().nodes    # neither among the best nor among the oldest
    changed = _concept("c200", "orion", s=0.5).model_copy(update={"definition": "written this turn"})
    anchor.upsert_node(identity_key="concept:c200", node=changed)
    assert anchor.snapshot().nodes["c200"].definition == "written this turn"
    # A write by another process is seen as soon as it ranks: nothing here is cached.
    _, other = _stores(crowded_graph)
    other.upsert_node(identity_key="concept:c201", node=_concept("c201", "orion", s=1.0))
    assert "c201" in anchor.snapshot().nodes


class _FailingAfterFirst(_ScriptedClient):
    def __init__(self, responses) -> None:
        super().__init__(responses)
        self.fail = False

    def graph_query(self, cypher, params=None):
        if self.fail:
            raise ConnectionError("falkor down")
        return super().graph_query(cypher, params)


def _store_with(read):
    write = _ScriptedClient()
    write.read_only = False
    writer = _NoHydrateWriter(FalkorSubstrateStoreConfig(uri="redis://unused"), client=write, hydrate=False)
    return FalkorAnchorStanceStore(read_client=read, writer=writer)


def test_read_error_serves_last_good_snapshot() -> None:
    read = _FailingAfterFirst({ANCHOR_NODES_CYPHER: [_row("o1", "orion", 1)]})
    store = _store_with(read)
    first = store.snapshot()
    read.fail = True
    assert store.snapshot() is first
    assert store.snapshot_failed_total == 1


def _thirty() -> list[dict]:
    return [_row(f"o{i}", "orion", i) for i in range(30)] + [_row(f"j{i}", "juniper", 100 + i) for i in range(anchor_mod.SHRINK_FROM)] + [
        _row("c0", "claude", 201)]


def _big_graph(rows) -> dict:
    return {ANCHOR_NODES_CYPHER: rows, anchor_mod.GRAPH_NODES_CYPHER: [{"nodes": 32_324}]}


class _ShortReads(_ScriptedClient):
    """Answers every read, and after ``how`` is set with less than there is."""
    how = None

    def graph_query(self, cypher, params=None):
        rows = super().graph_query(cypher, params)
        if self.how is None or cypher in (anchor_mod.GRAPH_NODES_CYPHER, anchor_mod.KINDS_CYPHER):
            return rows
        if self.how == "nothing comes back for the ids":
            return [] if cypher == ANCHOR_NODES_CYPHER else rows
        if self.how == "a property has another name":
            return [{k: v for k, v in row.items() if k != "label"} for row in rows]
        if self.how == "the kind is spelled another way":
            return [] if cypher in (anchor_mod.BEST_CONCEPTS_CYPHER, anchor_mod.OLDEST_CONCEPTS_CYPHER, anchor_mod.CONCEPT_COUNTS_CYPHER) else rows
        if self.how == "no ids at all":
            return []
        if self.how == "a fifth is missing":
            return [row for row in rows if row["object_id"] % 5] if cypher == ANCHOR_NODES_CYPHER else rows
        if self.how == "a small scope can not be read":
            return [row for row in rows if row["object_id"] != 201] if cypher == ANCHOR_NODES_CYPHER else rows
        if self.how in ("a scope is gone", "a scope of one is gone"):
            gone = "juniper" if self.how == "a scope is gone" else "claude"
            if cypher == ANCHOR_NODES_CYPHER:
                return [row for row in rows if row["object_id"] in params["object_ids"]]
            return [] if (params or {}).get("anchor") == gone else [row for row in rows if row.get("anchor") != gone]
        assert self.how == "a scope holds less than half"    # and still names as many as it did: the reads have a limit
        return [dict(row, concepts=14) if row.get("anchor") == "orion" else row for row in rows]


_SHORT = ["nothing comes back for the ids", "a property has another name", "the kind is spelled another way", "no ids at all",
          "a fifth is missing", "a small scope can not be read", "a scope is gone", "a scope holds less than half"]


@pytest.mark.parametrize("how", _SHORT)
def test_a_short_read_is_a_failed_read_and_never_the_next_last_good(how, caplog) -> None:
    read = _ShortReads(_big_graph(_thirty()))
    store = _store_with(read)
    good = store.snapshot()
    read.how = how
    assert store.snapshot() is good and store.snapshot() is good
    assert (store.snapshot_calls, store.snapshot_failed_total, store.snapshot_short_total) == (1, 2, 2)
    assert "error=short_read " in caplog.text and "serving=last_good last_good_age_s=0 ceiling_s=900 failed_total=2 short_total=2" in caplog.text
    read.how = None
    assert store.snapshot() is not good and store.snapshot_calls == 2


@pytest.mark.parametrize("how", _SHORT[:6])
def test_a_short_first_read_raises_when_the_graph_is_not_new(how) -> None:
    read = _ShortReads(_big_graph(_thirty()))
    read.how = how
    store = _store_with(read)
    with pytest.raises(anchor_mod.ShortSnapshotRead):
        store.snapshot()
    assert store._last_good is None and store.snapshot_short_total == 1


def test_a_small_graph_of_which_nothing_comes_back_is_a_short_read() -> None:
    read = _ShortReads({ANCHOR_NODES_CYPHER: _thirty()[:3]})
    read.how = "nothing comes back for the ids"
    with pytest.raises(anchor_mod.ShortSnapshotRead):
        _store_with(read).snapshot()


def test_a_new_graph_may_be_empty() -> None:
    store, read = _store()
    assert store.snapshot().nodes == {} and store.snapshot().nodes == {} and store.snapshot_failed_total == 0
    read._responses[anchor_mod.GRAPH_NODES_CYPHER] = [{"nodes": anchor_mod.NEW_GRAPH_NODES}]
    assert store.snapshot().nodes == {}
    read._responses[anchor_mod.GRAPH_NODES_CYPHER] = [{"nodes": anchor_mod.NEW_GRAPH_NODES + 1}]
    assert store.snapshot().nodes == {} and store.snapshot_short_total == 1    # the empty one read a moment ago, and it is said


def test_a_node_deleted_between_two_reads_is_no_short_read() -> None:
    rows = _thirty()
    read = _ScriptedClient(_big_graph(rows))
    store = _store_with(read)
    ids = store._snapshot_object_ids()
    read._responses[ANCHOR_NODES_CYPHER] = rows[anchor_mod.MISSING_NODES:]
    store._snapshot_object_ids = lambda: ids
    assert len(store.snapshot().nodes) == len(rows) - anchor_mod.MISSING_NODES and store.snapshot_failed_total == 0


def test_world_concepts_of_the_region_read_need_not_come_back() -> None:
    from orion.substrate.falkor_direct import CONCEPT_RANK_CYPHER

    responses = _big_graph([_row("o1", "orion", 1)])
    responses[CONCEPT_RANK_CYPHER] = [{"object_id": 1000 + i} for i in range(64)]
    store, _ = _store(responses)
    assert list(store.snapshot().nodes) == ["o1"] and store.snapshot_failed_total == 0


@pytest.mark.parametrize("why", ["falkor down", "short"])
def test_the_last_good_read_is_served_only_while_it_is_young(why, monkeypatch, caplog) -> None:
    clock = [1000.0]
    monkeypatch.setattr(anchor_mod, "time", type("T", (), {"monotonic": staticmethod(lambda: clock[0]),
                                                           "perf_counter": staticmethod(lambda: clock[0])}))
    read = (_FailingAfterFirst if why == "falkor down" else _ShortReads)(_big_graph(_thirty()))
    store = _store_with(read)
    good = store.snapshot()
    read.fail, read.how = True, "no ids at all"
    clock[0] += anchor_mod.LAST_GOOD_SEC
    assert store.snapshot() is good and "serving=last_good last_good_age_s=900 " in caplog.text
    clock[0] += 1
    for _ in range(2):    # and it stays an honest failure, also at the next turn
        with pytest.raises((ConnectionError, anchor_mod.ShortSnapshotRead)):
            store.snapshot()
    assert "serving=too_old last_good_age_s=901 " in caplog.text
    # The turn is then built with no beliefs from the graph: the builder says so and passes none on.
    from orion.cognition import projection_builder

    monkeypatch.setattr(projection_builder, "_UNIFICATION_LAYER", CognitiveUnificationLayer(registry=ProducerRegistryV1(producers=[]), store=store))
    assert projection_builder.unified_beliefs_for_context({}) is None and "unified_beliefs_for_context_failed" in caplog.text
    read.fail, read.how = False, None
    assert store.snapshot() is not good


@pytest.mark.parametrize("quiet", [False, True])
def test_every_turn_reads_the_graph_first_so_a_good_one_answers_on_the_first_turn(quiet, monkeypatch, caplog) -> None:
    """After a restart there is no last good read, and after a quiet stretch it is too old. Neither matters while the graph answers.
    While it does not, each turn fails and tries again, and the first turn with the graph back has its beliefs."""
    clock = [1000.0]
    monkeypatch.setattr(anchor_mod, "time", type("T", (), {"monotonic": staticmethod(lambda: clock[0]),
                                                           "perf_counter": staticmethod(lambda: clock[0])}))
    read = _FailingAfterFirst(_big_graph(_thirty()))
    store = _store_with(read)
    if quiet:
        store.snapshot()
        clock[0] += 8 * 3600
        assert len(store.snapshot().nodes) == 41 and store.snapshot_failed_total == 0    # a quiet night, and the graph is there
        clock[0] += 8 * 3600
    read.fail = True
    for turn in (1, 2):
        with pytest.raises(ConnectionError):
            store.snapshot()
        assert store.snapshot_failed_total == turn    # asked again, never answered from memory
    assert caplog.text.count("serving=too_old last_good_age_s=28800" if quiet else "serving=none last_good_age_s=none") == 2
    read.fail = False
    assert len(store.snapshot().nodes) == 41


def test_a_scope_that_really_became_smaller_is_taken_as_it_is_after_the_ceiling(monkeypatch, caplog) -> None:
    clock = [1000.0]
    monkeypatch.setattr(anchor_mod, "time", type("T", (), {"monotonic": staticmethod(lambda: clock[0]),
                                                           "perf_counter": staticmethod(lambda: clock[0])}))
    read = _ShortReads(_big_graph(_thirty()))
    store = _store_with(read)
    good = store.snapshot()
    read.how = "a scope is gone"
    assert store.snapshot() is good
    clock[0] += anchor_mod.LAST_GOOD_SEC + 1
    assert {n.anchor_scope for n in store.snapshot().nodes.values()} == {"orion", "claude"}
    assert "falkor_anchor_snapshot_smaller_accepted short_read scope juniper holds 0 concepts, at the last good read 10" in caplog.text


def test_one_deleted_concept_does_not_cost_the_other_scopes_their_read(caplog) -> None:
    """Live, the scopes claude and relationship hold one concept each."""
    read = _ShortReads(_big_graph(_thirty()))
    store = _store_with(read)
    store.snapshot()
    read.how = "a scope of one is gone"
    assert len(store.snapshot().nodes) == 40 and store.snapshot_failed_total == 0
    store.snapshot()
    assert caplog.text.count("smaller_accepted short_read scope claude holds 0 concepts, at the last good read 1") == 1


@live
@pytest.mark.parametrize("name", ["salience", "confidence", "provenance_tier_rank"])
def test_falkor_with_a_renamed_ranking_property_is_said_to_be_flat(name, caplog) -> None:
    from orion.graph.falkor_client import RedisGraphQueryClient

    total = anchor_mod.NEW_GRAPH_NODES + 1
    graph_name, drop = _graph_of([_concept(f"f{i:03d}", "orion") for i in range(total)])
    try:
        client = RedisGraphQueryClient(uri=_FALKOR_URI, graph_name=graph_name)
        client.graph_query("MATCH (n:SubstrateNode {node_id: 'f000'}) SET n.provenance_tier_rank = 2", {})
        with caplog.at_level("INFO"):
            _anchor_store(graph_name).snapshot()
            client.graph_query(f"MATCH (n:SubstrateNode) SET n.moved = n.{name}, n.{name} = NULL", {})
            assert len(_anchor_store(graph_name).snapshot().nodes) == total    # nothing is blank, only the order is lost
        good, bad = [r for r in caplog.records if "falkor_anchor_unread_kinds" in r.message]
        assert good.levelname == "INFO" and good.message.endswith("flat=0 without={}")
        assert bad.levelname == "WARNING" and f"flat={total} without=" in bad.message and name in bad.message
    finally:
        drop()


@live
def test_falkor_sees_a_big_scope_lose_most_of_its_concepts() -> None:
    from orion.graph.falkor_client import RedisGraphQueryClient

    graph_name, drop = _graph_of([_concept(f"b{i:03d}", "orion") for i in range(300)])
    try:
        store, client = _anchor_store(graph_name), RedisGraphQueryClient(uri=_FALKOR_URI, graph_name=graph_name)
        good = store.snapshot()
        client.graph_query("MATCH (n:SubstrateNode) WHERE n.node_id >= 'b140' DELETE n", {})
        assert store.snapshot() is good and store.snapshot_short_total == 1    # the reads still name 128, as many as before
    finally:
        drop()


@live
@pytest.mark.parametrize("drift", [
    "SET n.title = n.label, n.label = NULL", "SET n.name = n.node_id, n.node_id = NULL", "SET n.scope = n.anchor_scope, n.anchor_scope = NULL",
    "SET n.kind = n.node_kind, n.node_kind = NULL", "SET n.node_kind = 'Concept'"])
def test_falkor_with_a_renamed_property_is_a_short_read(drift) -> None:
    from orion.graph.falkor_client import RedisGraphQueryClient

    graph_name, drop = _graph_of([_concept(f"d{i:03d}", "orion") for i in range(anchor_mod.NEW_GRAPH_NODES + 1)])
    try:
        store, client = _anchor_store(graph_name), RedisGraphQueryClient(uri=_FALKOR_URI, graph_name=graph_name)
        good = store.snapshot()
        assert len(good.nodes) == anchor_mod.NEW_GRAPH_NODES + 1
        client.graph_query(f"MATCH (n:SubstrateNode) {drift}", {})
        assert store.snapshot() is good and store.snapshot_short_total == 1
        with pytest.raises(anchor_mod.ShortSnapshotRead):
            _anchor_store(graph_name).snapshot()
        client.graph_query("MATCH (n) DELETE n", {})
        assert _anchor_store(graph_name).snapshot().nodes == {}    # a new graph: nothing in it at all
    finally:
        drop()


def test_read_error_with_no_good_snapshot_raises() -> None:
    read = _FailingAfterFirst({})
    read.fail = True
    with pytest.raises(ConnectionError):
        _store_with(read).snapshot()


def test_duplicate_identity_resolves_to_nothing_like_the_lookup() -> None:
    a, b = _row("o1", "orion", 1), _row("o2", "orion", 2)
    b["identity_key"] = a["identity_key"]
    store, _ = _store({ANCHOR_NODES_CYPHER: [a, b]})
    snap = store.snapshot()
    assert sorted(snap.nodes) == ["o1", "o2"]
    assert a["identity_key"] not in snap.node_identity_index


def test_writer_cache_does_not_grow() -> None:
    store, _ = _store()
    store.upsert_node(identity_key="concept:o9", node=_concept("o9", "orion"))
    assert store._writer._cache.get_node_by_id("o9") is None
