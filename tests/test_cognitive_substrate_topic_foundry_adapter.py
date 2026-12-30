from __future__ import annotations

from datetime import datetime, timezone

import pytest

from orion.core.activation_decay import decay_activation
from orion.core.schemas.cognitive_substrate import SubstrateGraphRecordV1
from orion.substrate.adapters.topic_foundry import map_topic_foundry_run_to_substrate


def _topics() -> list[dict]:
    return [
        {"topic_id": -1, "count": 411, "outlier_pct": 1.0, "label": None},
        {"topic_id": 0, "count": 200, "outlier_pct": 0.0, "label": None},
        {"topic_id": 1, "count": 39, "outlier_pct": 0.0, "label": None},
        {"topic_id": 2, "count": 2, "outlier_pct": 0.0, "label": None},  # below min_doc_count floor
    ]


def _keywords_by_topic() -> dict[int, list[str]]:
    return {
        0: ["like", "meow", "just", "user", "assistant", "juniper", "let", "hi"],
        1: ["memory", "recall", "context", "graph"],
        2: ["stray", "noise"],
    }


def test_outlier_bucket_never_produces_a_node() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
    )
    concept_ids = {n.metadata.get("topic_id") for n in out.nodes if n.node_kind == "concept"}
    assert -1 not in concept_ids


def test_thin_topic_below_floor_produces_no_node() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        min_doc_count=3,
    )
    concept_ids = {n.metadata.get("topic_id") for n in out.nodes if n.node_kind == "concept"}
    assert 2 not in concept_ids
    assert concept_ids == {0, 1}


def test_shared_segment_produces_co_occurs_with_edge() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        segment_topic_map={
            "window-a": [0, 1],
            "window-b": [0],
        },
    )
    cooccur_edges = [e for e in out.edges if e.predicate == "co_occurs_with"]
    assert len(cooccur_edges) == 1
    edge = cooccur_edges[0]
    assert {edge.source.node_id, edge.target.node_id} == {
        "sub-concept-topicfoundry-run-1-0",
        "sub-concept-topicfoundry-run-1-1",
    }
    assert edge.metadata["co_occurrence_count"] == 1


def test_cooccurrence_excludes_outlier_and_below_floor_topics() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        segment_topic_map={
            "window-a": [-1, 0, 2],  # outlier + below-floor topic must not form edges
        },
    )
    cooccur_edges = [e for e in out.edges if e.predicate == "co_occurs_with"]
    assert cooccur_edges == []


def test_every_concept_node_has_non_empty_evidence_ref() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
    )
    concept_nodes = [n for n in out.nodes if n.node_kind == "concept"]
    assert concept_nodes
    for node in concept_nodes:
        assert len(node.provenance.evidence_refs) > 0
        assert all(ref for ref in node.provenance.evidence_refs)


def test_evidence_node_and_supports_edge_emitted_per_concept() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
    )
    concept_nodes = [n for n in out.nodes if n.node_kind == "concept"]
    evidence_nodes = [n for n in out.nodes if n.node_kind == "evidence"]
    supports_edges = [e for e in out.edges if e.predicate == "supports"]
    assert len(evidence_nodes) == len(concept_nodes)
    assert len(supports_edges) == len(concept_nodes)


def test_promotion_state_proposed_and_anchor_scope_world_by_default() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
    )
    concept_nodes = [n for n in out.nodes if n.node_kind == "concept"]
    assert concept_nodes
    for node in concept_nodes:
        assert node.promotion_state == "proposed"
        assert node.anchor_scope == "world"


def test_label_falls_back_to_keywords_when_label_is_null() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
    )
    concept_nodes = {n.metadata["topic_id"]: n for n in out.nodes if n.node_kind == "concept"}
    assert concept_nodes[0].label == "like / meow / just"


def test_uses_label_field_when_non_null() -> None:
    topics = [{"topic_id": 5, "count": 10, "outlier_pct": 0.0, "label": "Explicit Label"}]
    out = map_topic_foundry_run_to_substrate(run_id="run-1", topics=topics, keywords_by_topic={})
    concept_nodes = [n for n in out.nodes if n.node_kind == "concept"]
    assert concept_nodes[0].label == "Explicit Label"


def test_concept_embedding_stored_in_metadata_when_provided() -> None:
    topics = [{"topic_id": 7, "count": 10, "outlier_pct": 0.0, "label": "vec topic"}]
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=topics,
        keywords_by_topic={},
        topic_embeddings={7: [0.1, 0.2, 0.3]},
    )
    concept_nodes = [n for n in out.nodes if n.node_kind == "concept"]
    assert concept_nodes[0].metadata["concept_embedding"] == [0.1, 0.2, 0.3]


def test_concept_embedding_omitted_when_not_provided() -> None:
    topics = [{"topic_id": 8, "count": 10, "outlier_pct": 0.0, "label": "no vec topic"}]
    out = map_topic_foundry_run_to_substrate(run_id="run-1", topics=topics, keywords_by_topic={})
    concept_nodes = [n for n in out.nodes if n.node_kind == "concept"]
    assert "concept_embedding" not in concept_nodes[0].metadata


def test_empty_topics_returns_empty_but_valid_record() -> None:
    out = map_topic_foundry_run_to_substrate(run_id="run-1", topics=[])
    assert isinstance(out, SubstrateGraphRecordV1)
    assert out.nodes == []
    assert out.edges == []

    out_none = map_topic_foundry_run_to_substrate(run_id="run-1", topics=None)
    assert isinstance(out_none, SubstrateGraphRecordV1)
    assert out_none.nodes == []


def test_malformed_topic_entries_are_skipped_not_raised() -> None:
    malformed = [
        {"topic_id": "not-an-int", "count": 10},
        {"topic_id": None, "count": 10},
        {"count": 10},  # missing topic_id entirely
        object(),  # no attributes at all
        {"topic_id": 3, "count": "also-not-an-int"},  # count coerces to 0, below floor
    ]
    out = map_topic_foundry_run_to_substrate(run_id="run-1", topics=malformed)
    assert isinstance(out, SubstrateGraphRecordV1)
    assert out.nodes == []
    assert out.edges == []


def test_malformed_segment_topic_map_degrades_gracefully() -> None:
    topics = [{"topic_id": 0, "count": 10, "outlier_pct": 0.0, "label": "ok"}]
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=topics,
        keywords_by_topic={},
        segment_topic_map={"bad-window": "not-iterable-of-ints"},
    )
    assert isinstance(out, SubstrateGraphRecordV1)
    # The single concept node still forms; the malformed window is simply skipped.
    assert len([n for n in out.nodes if n.node_kind == "concept"]) == 1


def test_concept_node_seeds_activation_and_half_life_from_salience() -> None:
    # Regression: ConceptNodeV1's signals.activation used to be left at the
    # schema default (activation=0.0, decay_half_life_seconds=None), which
    # made Hub's decay scheduler a permanent no-op for every concept node
    # (decay_activation() treats a falsy half_life as "don't decay").
    topics = [{"topic_id": 0, "count": 200, "outlier_pct": 0.0, "label": "hot topic"}]
    out = map_topic_foundry_run_to_substrate(run_id="run-1", topics=topics, keywords_by_topic={})
    concept_nodes = [n for n in out.nodes if n.node_kind == "concept"]
    assert concept_nodes
    node = concept_nodes[0]
    assert node.signals.activation.activation == node.signals.salience
    assert node.signals.activation.activation > 0.0
    assert node.signals.activation.decay_half_life_seconds is not None
    assert node.signals.activation.decay_half_life_seconds > 0


def test_seeded_activation_actually_decays_past_half_life() -> None:
    # End-to-end acceptance check: a seeded concept node's activation, fed
    # through the same decay_activation() Hub's scheduler calls, measurably
    # drops after real elapsed time -- not just "the fields are non-None."
    topics = [{"topic_id": 0, "count": 200, "outlier_pct": 0.0, "label": "hot topic"}]
    out = map_topic_foundry_run_to_substrate(run_id="run-1", topics=topics, keywords_by_topic={})
    activation_signal = [n for n in out.nodes if n.node_kind == "concept"][0].signals.activation

    decayed = decay_activation(
        current=activation_signal.activation,
        elapsed_seconds=activation_signal.decay_half_life_seconds,  # exactly one half-life
        half_life_seconds=activation_signal.decay_half_life_seconds,
        floor=activation_signal.decay_floor,
    )
    assert decayed == pytest.approx(activation_signal.activation / 2, rel=1e-6)
    assert decayed < activation_signal.activation


def test_observed_at_and_subject_ref_propagate() -> None:
    ts = datetime(2026, 7, 15, 12, 0, 0, tzinfo=timezone.utc)
    topics = [{"topic_id": 0, "count": 10, "outlier_pct": 0.0, "label": "ok"}]
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=topics,
        observed_at=ts,
        subject_ref="project:orion_sapienform",
    )
    assert out.subject_ref == "project:orion_sapienform"
    concept_nodes = [n for n in out.nodes if n.node_kind == "concept"]
    assert concept_nodes[0].subject_ref == "project:orion_sapienform"
    assert concept_nodes[0].temporal.observed_at == ts


# --- mention_edges -> EntityNodeV1 / associated_with, added 2026-07-28 ---


def test_mention_edge_produces_entity_node_and_associated_with_edge() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        mention_edges=[{"segment_id": "seg-a", "object": "Juniper Quill", "confidence": 0.6}],
        segment_topic_id_map={"seg-a": 0},
    )
    entity_nodes = [n for n in out.nodes if n.node_kind == "entity"]
    assert len(entity_nodes) == 1
    assert entity_nodes[0].label == "Juniper Quill"

    mention_edges = [e for e in out.edges if e.predicate == "associated_with"]
    assert len(mention_edges) == 1
    edge = mention_edges[0]
    assert edge.source.node_id == "sub-concept-topicfoundry-run-1-0"
    assert edge.target.node_id == entity_nodes[0].node_id
    assert edge.confidence == pytest.approx(0.6)


def test_mention_edge_deduplicates_entity_by_normalized_label() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        mention_edges=[
            {"segment_id": "seg-a", "object": "Juniper Quill", "confidence": 0.6},
            {"segment_id": "seg-a", "object": "  juniper quill  ", "confidence": 0.9},
        ],
        segment_topic_id_map={"seg-a": 0},
    )
    entity_nodes = [n for n in out.nodes if n.node_kind == "entity"]
    assert len(entity_nodes) == 1, "differently-cased/whitespaced same entity must dedupe to one node"
    mention_edges = [e for e in out.edges if e.predicate == "associated_with"]
    assert len(mention_edges) == 1, "duplicate (topic, entity) pair must not produce a second edge"


def test_mention_edge_for_outlier_or_below_floor_topic_is_skipped() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        mention_edges=[
            {"segment_id": "seg-outlier", "object": "should not appear", "confidence": 0.6},
            {"segment_id": "seg-thin", "object": "also should not appear", "confidence": 0.6},
        ],
        segment_topic_id_map={"seg-outlier": -1, "seg-thin": 2},  # -1 excluded, topic 2 below min_doc_count
    )
    assert not [n for n in out.nodes if n.node_kind == "entity"]
    assert not [e for e in out.edges if e.predicate == "associated_with"]


def test_mention_edge_with_unmapped_segment_is_skipped() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        mention_edges=[{"segment_id": "seg-unknown", "object": "orphan mention", "confidence": 0.6}],
        segment_topic_id_map={},  # no entry for seg-unknown
    )
    assert not [n for n in out.nodes if n.node_kind == "entity"]
    assert not [e for e in out.edges if e.predicate == "associated_with"]


def test_no_mention_edges_is_a_no_op() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
    )
    assert not [n for n in out.nodes if n.node_kind == "entity"]


def test_mention_edges_cap_bounds_worst_case_work() -> None:
    from orion.substrate.adapters.topic_foundry import MAX_MENTION_EDGES

    over_cap = MAX_MENTION_EDGES + 50
    mention_edges = [
        {"segment_id": "seg-a", "object": f"entity-{i}", "confidence": 0.5} for i in range(over_cap)
    ]
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        mention_edges=mention_edges,
        segment_topic_id_map={"seg-a": 0},
    )
    entity_nodes = [n for n in out.nodes if n.node_kind == "entity"]
    assert len(entity_nodes) == MAX_MENTION_EDGES


def test_malformed_mention_edge_is_skipped_not_raised() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        mention_edges=[
            {"segment_id": None, "object": "no segment id", "confidence": 0.5},
            {"segment_id": "seg-a", "object": "", "confidence": 0.5},
            {"segment_id": "seg-a", "object": "not a real number", "confidence": "garbage"},
        ],
        segment_topic_id_map={"seg-a": 0},
    )
    # The third item has a real entity string, just an unparseable confidence
    # (defaults to 0.5) -- it should still produce a node/edge; the first two
    # are genuinely unusable (no segment_id / empty object) and are skipped.
    entity_nodes = [n for n in out.nodes if n.node_kind == "entity"]
    assert len(entity_nodes) == 1
    assert entity_nodes[0].label == "not a real number"


def test_mention_edge_label_truncated_to_max_length() -> None:
    from orion.substrate.adapters.topic_foundry import MAX_ENTITY_LABEL_LENGTH

    over_length = "x" * (MAX_ENTITY_LABEL_LENGTH + 50)
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        mention_edges=[{"segment_id": "seg-a", "object": over_length, "confidence": 0.5}],
        segment_topic_id_map={"seg-a": 0},
    )
    entity_nodes = [n for n in out.nodes if n.node_kind == "entity"]
    assert len(entity_nodes) == 1
    assert len(entity_nodes[0].label) == MAX_ENTITY_LABEL_LENGTH


# --- landmark_concept_ids -> extra associated_with edge to a golden seed
# concept, added 2026-08-20 (see
# docs/superpowers/specs/2026-08-20-concept-graph-landmark-connection-design.md) ---


def test_landmark_match_produces_extra_edge_to_landmark_node_id() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        mention_edges=[{"segment_id": "seg-a", "object": "Orion", "confidence": 0.6}],
        segment_topic_id_map={"seg-a": 0},
        landmark_concept_ids={"orion": "sub-concept-seed-orion", "juniper": "sub-concept-seed-juniper"},
    )
    entity_nodes = [n for n in out.nodes if n.node_kind == "entity"]
    assert len(entity_nodes) == 1

    associated_edges = [e for e in out.edges if e.predicate == "associated_with"]
    assert len(associated_edges) == 2  # topic -> entity, entity -> landmark
    landmark_edges = [e for e in associated_edges if e.target.node_id == "sub-concept-seed-orion"]
    assert len(landmark_edges) == 1
    assert landmark_edges[0].source.node_id == entity_nodes[0].node_id
    assert landmark_edges[0].target.node_kind == "concept"


def test_landmark_match_is_case_insensitive() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        mention_edges=[{"segment_id": "seg-a", "object": "  ORION  ", "confidence": 0.6}],
        segment_topic_id_map={"seg-a": 0},
        landmark_concept_ids={"orion": "sub-concept-seed-orion"},
    )
    landmark_edges = [
        e for e in out.edges if e.predicate == "associated_with" and e.target.node_id == "sub-concept-seed-orion"
    ]
    assert len(landmark_edges) == 1


def test_no_landmark_match_produces_no_extra_edge() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        mention_edges=[{"segment_id": "seg-a", "object": "some other entity", "confidence": 0.6}],
        segment_topic_id_map={"seg-a": 0},
        landmark_concept_ids={"orion": "sub-concept-seed-orion", "juniper": "sub-concept-seed-juniper"},
    )
    associated_edges = [e for e in out.edges if e.predicate == "associated_with"]
    assert len(associated_edges) == 1  # topic -> entity only


def test_landmark_concept_ids_none_is_a_complete_no_op() -> None:
    # Absent (default None) must be zero behavior change vs. omitting the
    # param entirely -- regression guard for every existing caller.
    out_default = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        mention_edges=[{"segment_id": "seg-a", "object": "Orion", "confidence": 0.6}],
        segment_topic_id_map={"seg-a": 0},
    )
    out_explicit_none = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        mention_edges=[{"segment_id": "seg-a", "object": "Orion", "confidence": 0.6}],
        segment_topic_id_map={"seg-a": 0},
        landmark_concept_ids=None,
    )
    assert len(out_default.edges) == len(out_explicit_none.edges)
    assert [e.predicate for e in out_default.edges] == [e.predicate for e in out_explicit_none.edges]


def test_landmark_edge_deduplicated_across_repeated_mentions_of_same_entity() -> None:
    # Same entity mentioned via two different segments resolving to two
    # different (accepted) topics -- the landmark edge is topic-independent
    # and must still appear exactly once per run, not once per topic pairing.
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        mention_edges=[
            {"segment_id": "seg-a", "object": "Orion", "confidence": 0.6},
            {"segment_id": "seg-b", "object": "Orion", "confidence": 0.6},
        ],
        segment_topic_id_map={"seg-a": 0, "seg-b": 1},
        landmark_concept_ids={"orion": "sub-concept-seed-orion"},
    )
    landmark_edges = [
        e for e in out.edges if e.predicate == "associated_with" and e.target.node_id == "sub-concept-seed-orion"
    ]
    assert len(landmark_edges) == 1


def test_mention_edge_confidence_out_of_range_is_clamped() -> None:
    out = map_topic_foundry_run_to_substrate(
        run_id="run-1",
        topics=_topics(),
        keywords_by_topic=_keywords_by_topic(),
        mention_edges=[
            {"segment_id": "seg-a", "object": "too high", "confidence": 1.5},
            {"segment_id": "seg-a", "object": "too low", "confidence": -3.0},
        ],
        segment_topic_id_map={"seg-a": 0},
    )
    confidences = sorted(e.confidence for e in out.edges if e.predicate == "associated_with")
    assert confidences == [0.0, 1.0]


# ---------------------------------------------------------------------------
# Participation edges (2026-08-28 concept-induction rebuild, branch 2)
# docs/superpowers/specs/2026-08-28-concept-induction-topic-model-rebuild-design.md
#
# Who spoke in a topic is RECORDED on the segment (the source column is the
# speaker), not inferred from the text. On the real corpus Orion and Juniper
# each speak in 254/254 rows while being *named* in 28%/26%, so mention-based
# resolution had a ~28% ceiling on a fact that is already a foreign key -- and
# 0% actual recall, since topic_foundry_edges has never held a row.
# ---------------------------------------------------------------------------

SPEAKER_IDS = {"orion": "sub-concept-seed-orion", "juniper": "sub-concept-seed-juniper"}


def _participation_inputs():
    """Hand-built: topic 0 gets 3 segments (2 orion, 1 juniper), topic 1 gets
    1 segment (juniper). Topic 2 is below the min_doc_count floor and the
    outlier bucket is -1; segments on both must produce nothing."""
    segment_topic_id_map = {
        "s1": 0,
        "s2": 0,
        "s3": 0,
        "s4": 1,
        "s5": 2,  # below floor
        "s6": -1,  # outlier
    }
    segment_speakers = {
        "s1": ["orion"],
        "s2": ["orion"],
        "s3": ["juniper"],
        "s4": ["juniper"],
        "s5": ["orion"],
        "s6": ["orion"],
    }
    return segment_topic_id_map, segment_speakers


def _participation_record(**overrides):
    segment_topic_id_map, segment_speakers = _participation_inputs()
    kwargs = dict(
        run_id="run-p",
        topics=_topics(),
        segment_topic_id_map=segment_topic_id_map,
        segment_speakers=segment_speakers,
        speaker_concept_ids=SPEAKER_IDS,
    )
    kwargs.update(overrides)
    return map_topic_foundry_run_to_substrate(**kwargs)


def _participation_edges(record: SubstrateGraphRecordV1):
    return [
        e
        for e in record.edges
        if e.provenance.source_kind == "topic_foundry.participation"
    ]


def test_participation_edge_per_speaker_who_actually_spoke() -> None:
    edges = _participation_edges(_participation_record())

    # Hand-counted: topic 0 -> orion, topic 0 -> juniper, topic 1 -> juniper.
    assert len(edges) == 3
    pairs = {(e.source.node_id, e.target.node_id) for e in edges}
    assert pairs == {
        ("sub-concept-topicfoundry-run-p-0", "sub-concept-seed-orion"),
        ("sub-concept-topicfoundry-run-p-0", "sub-concept-seed-juniper"),
        ("sub-concept-topicfoundry-run-p-1", "sub-concept-seed-juniper"),
    }


def test_participation_salience_is_the_speakers_share_not_a_constant() -> None:
    """An edge that merely exists would be uninformative: every topic is
    expected to have both speakers, so uniform edges would connect the seeds to
    everything and say nothing. The share is the signal."""
    edges = _participation_edges(_participation_record())
    by_pair = {(e.source.node_id, e.target.node_id): e for e in edges}

    orion_t0 = by_pair[("sub-concept-topicfoundry-run-p-0", "sub-concept-seed-orion")]
    juniper_t0 = by_pair[("sub-concept-topicfoundry-run-p-0", "sub-concept-seed-juniper")]
    juniper_t1 = by_pair[("sub-concept-topicfoundry-run-p-1", "sub-concept-seed-juniper")]

    # Topic 0 has 3 segments: 2 orion, 1 juniper. Topic 1 has 1, all juniper.
    assert orion_t0.salience == pytest.approx(2 / 3)
    assert juniper_t0.salience == pytest.approx(1 / 3)
    assert juniper_t1.salience == pytest.approx(1.0)

    assert orion_t0.metadata["segment_count"] == 2
    assert orion_t0.metadata["topic_segment_total"] == 3
    assert orion_t0.metadata["speaker"] == "orion"


def test_participation_confidence_is_certain_because_it_is_recorded() -> None:
    """Not a model output and not an inference -- the column IS the speaker.
    There is nothing here to be uncertain about."""
    for edge in _participation_edges(_participation_record()):
        assert edge.confidence == 1.0


def test_participation_edges_survive_the_concept_atlas_filter() -> None:
    """Both endpoints must be node_kind='concept' or
    falkor_materialization.filter_concept_atlas_record drops them before they
    ever reach the durable graph."""
    from orion.spark.concept_induction.falkor_materialization import (
        filter_concept_atlas_record,
    )

    record = _participation_record()
    _concepts, kept_edges, _sn, _se = filter_concept_atlas_record(record)
    kept = [e for e in kept_edges if e.provenance.source_kind == "topic_foundry.participation"]
    assert len(kept) == 3


def test_no_participation_edge_for_outlier_or_below_floor_topics() -> None:
    edges = _participation_edges(_participation_record())
    sources = {e.source.node_id for e in edges}
    assert "sub-concept-topicfoundry-run-p-2" not in sources  # below min_doc_count
    assert "sub-concept-topicfoundry-run-p--1" not in sources  # outlier bucket


def test_unknown_speaker_never_fabricates_an_edge() -> None:
    """A speaker with no seed node is skipped, not guessed at."""
    _map, speakers = _participation_inputs()
    speakers = dict(speakers, s1=["someone-else"])
    edges = _participation_edges(_participation_record(segment_speakers=speakers))
    assert all(e.metadata["speaker"] in SPEAKER_IDS for e in edges)
    # Topic 0 now has 1 orion + 1 juniper of 3 segments; the third is unknown
    # and contributes to the denominator but gets no edge of its own.
    by_pair = {(e.source.node_id, e.target.node_id): e for e in edges}
    assert by_pair[
        ("sub-concept-topicfoundry-run-p-0", "sub-concept-seed-orion")
    ].salience == pytest.approx(1 / 3)


def test_participation_is_a_no_op_when_either_input_is_absent() -> None:
    """Every existing caller passes neither -- zero behavior change for them."""
    assert _participation_edges(_participation_record(segment_speakers=None)) == []
    assert _participation_edges(_participation_record(speaker_concept_ids=None)) == []
    assert _participation_edges(_participation_record(segment_speakers={})) == []
    assert _participation_edges(_participation_record(speaker_concept_ids={})) == []


def test_segments_with_no_recorded_speaker_do_not_break_the_share() -> None:
    """An empty speakers list still counts toward the topic's segment total --
    the share must describe the whole topic, not just the attributed part."""
    _map, speakers = _participation_inputs()
    speakers = dict(speakers, s3=[])  # was juniper
    edges = _participation_edges(_participation_record(segment_speakers=speakers))
    by_pair = {(e.source.node_id, e.target.node_id): e for e in edges}
    orion_t0 = by_pair[("sub-concept-topicfoundry-run-p-0", "sub-concept-seed-orion")]
    assert orion_t0.salience == pytest.approx(2 / 3)
    assert ("sub-concept-topicfoundry-run-p-0", "sub-concept-seed-juniper") not in by_pair


def test_repeated_speaker_in_one_segment_counts_once() -> None:
    """Upstream de-dup is case-SENSITIVE and the Hub lowercases only
    afterwards, so ["Orion", "orion"] can survive as two entries. Counting both
    would emit segment_count=2 on a topic whose total is 1 -- metadata that
    contradicts itself while looking like an exact recorded count."""
    edges = _participation_edges(
        _participation_record(
            segment_topic_id_map={"s1": 0},
            segment_speakers={"s1": ["orion", "orion"]},
        )
    )
    assert len(edges) == 1
    assert edges[0].metadata["segment_count"] == 1
    assert edges[0].metadata["topic_segment_total"] == 1
    assert edges[0].salience == pytest.approx(1.0)


def test_share_is_flagged_partial_only_when_the_caller_says_so() -> None:
    """salience reads as a share of the whole topic; that is only true when the
    caller supplied every segment."""
    assert all(
        e.metadata["share_is_partial"] is False for e in _participation_edges(_participation_record())
    )
    assert all(
        e.metadata["share_is_partial"] is True
        for e in _participation_edges(_participation_record(segments_truncated=True))
    )
