"""Unit tests for orion.experience_graph.refs (Layer A2 / R21)."""

from __future__ import annotations

import pytest

from orion import refs as base_refs
from orion.experience_graph.refs import (
    ExperienceRef,
    RefResolverRegistry,
    canonicalize_ref,
    format_ref,
    kind_spec,
    known_kinds,
    parse_ref,
)


def test_known_kinds_covers_temporal_sources_and_non_experience_nodes():
    kinds = known_kinds()
    for expected in (
        "memory_episode",
        "chat_turn",
        "reading_turn",
        "dream_day",
        "curiosity_run",
        "reading_concept",
        "referent",
        "concept",
        "prior",
        "act",
        "arc",
        "person",
        "prime_concern",
        "thought_episode",
        "body_state",
    ):
        assert expected in kinds
    assert kind_spec("memory_episode").is_experience is True
    assert kind_spec("reading_concept").is_experience is False
    assert kind_spec("act").store == "grammar_acts"
    assert kind_spec("arc").store == "temporal_self_arc"


def test_canonicalize_and_parse_ref_handles_aliases_and_r21_legacy_ids():
    # Standard kind:id
    assert canonicalize_ref("memory_episode:mem-1") == "memory_episode:mem-1"
    assert canonicalize_ref("experience:chat_turn:turn-42") == "chat_turn:turn-42"
    # Base aliases from orion.refs.REF_KIND_ALIASES
    assert canonicalize_ref("episode_memory:mem-1") == "memory_episode:mem-1"
    assert canonicalize_ref("chat_prompt:turn-42") == "chat_turn:turn-42"
    assert canonicalize_ref("chat_response:turn-43") == "chat_turn:turn-43"
    # Extra aliases in experience_graph
    assert canonicalize_ref("episode_memory_referent:n-7") == "referent:n-7"
    assert canonicalize_ref("curiosity_prior:p-3") == "prior:p-3"
    assert canonicalize_ref("entity:e-9") == "referent:e-9"

    # R21 legacy substrate ids stay valid as aliases
    assert canonicalize_ref("fenced|entity|referent-abc123") == "referent:abc123"
    assert canonicalize_ref("concept|orion|world_pulse|label:Active Inference!") == "reading_concept:active-inference"
    assert canonicalize_ref("concept|world||label:Bayesian Surprise") == "concept:bayesian-surprise"

    parsed = parse_ref("fenced|entity|referent-abc123", require_known_kind=True)
    assert parsed == ExperienceRef(kind="referent", id="abc123")
    assert str(parsed) == "referent:abc123"

    # RefV1 from orion.refs composes cleanly
    act_id = "act_0123456789abcdef01234567"
    assert canonicalize_ref(base_refs.RefV1(kind="act", id=act_id)) == f"act:{act_id}"


def test_parse_and_format_ref_rejects_malformed_or_unknown():
    assert canonicalize_ref("") is None
    assert canonicalize_ref("no-colon") is None
    assert canonicalize_ref("memory_episode:") is None
    assert canonicalize_ref(":only-id") is None
    assert canonicalize_ref("memory_episode:has space") is None
    assert canonicalize_ref("concept|orion|world_pulse|label:!!!") is None

    # Unknown kind allowed when require_known_kind=False, rejected when True
    assert parse_ref("mystery_kind:x1", require_known_kind=False) == ExperienceRef("mystery_kind", "x1")
    assert parse_ref("mystery_kind:x1", require_known_kind=True) is None

    assert format_ref("act", "act-1", require_known_kind=True) == "act:act-1"
    with pytest.raises(ValueError):
        format_ref("", "act-1")
    with pytest.raises(ValueError):
        format_ref("mystery_kind", "x1", require_known_kind=True)


def test_resolver_registry_resolves_any_two_refs_and_delegates_to_base_refs():
    experiences = {
        "memory_episode:mem-1": {"event_id": "memory_episode:mem-1", "summary": "remembered owls"},
        "reading_turn:r-9": {"event_id": "reading_turn:r-9", "summary": "read about owls"},
    }
    referents = {"owl-node": {"node_id": "owl-node", "name": "owl"}}
    act_id = "act_0123456789abcdef01234567"
    arc_id = "0123456789abcdef"

    def fake_get_json(url: str):
        if f"/acts/{act_id}" in url:
            return {"act_id": act_id, "verb": "make", "actor": "curiosity"}
        if f"/temporal-self/arcs/{arc_id}" in url:
            return {"arc_id": arc_id, "title": "owls"}
        raise KeyError(url)

    reg = RefResolverRegistry(
        resolvers={"referent": lambda ident: referents.get(ident)},
        experience_resolver=lambda ref_str: experiences.get(ref_str),
        durable_runs_base_url="http://durable-runs.test",
        durable_runs_get_json=fake_get_json,
    )

    assert reg.has_resolver("memory_episode") is True
    assert reg.has_resolver("referent") is True
    assert reg.has_resolver("act") is True
    assert reg.has_resolver("arc") is True
    assert reg.has_resolver("person") is False

    # Any two refs resolve through one resolver (A2 check), including base & R21 legacy aliases
    r1, r2 = reg.resolve_pair("episode_memory:mem-1", "fenced|entity|referent-owl-node")
    assert r1.ok and r1.ref == ExperienceRef("memory_episode", "mem-1")
    assert r1.alias_from == "episode_memory:mem-1"
    assert r1.store == "temporal_self_event"
    assert r2.ok and r2.ref == ExperienceRef("referent", "owl-node")
    assert r2.alias_from == "fenced|entity|referent-owl-node"
    assert r2.data["name"] == "owl"

    # Base arc/act delegation through orion.refs.resolve
    act_res, arc_res = reg.resolve_pair(f"act:{act_id}", f"arc:{arc_id}")
    assert act_res.ok and act_res.data["act_id"] == act_id
    assert arc_res.ok and arc_res.data["arc_id"] == arc_id

    # Unregistered, missing, invalid, and raising resolvers never return ok=True
    missing = reg.resolve("referent:not-there")
    assert not missing.ok and "not found" in (missing.error or "")

    unreg = reg.resolve("person:juniper")
    assert not unreg.ok and "no resolver" in (unreg.error or "")

    bad = reg.resolve("not a ref")
    assert not bad.ok and bad.ref is None

    def exploding(_ident: str):
        raise RuntimeError("db down")

    reg.register("person", exploding)
    err = reg.resolve("person:juniper")
    assert not err.ok and "RuntimeError" in (err.error or "")

    with pytest.raises(ValueError):
        reg.register("not_a_known_kind", lambda _i: None)
