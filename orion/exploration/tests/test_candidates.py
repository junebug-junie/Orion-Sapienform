"""C11 (issue #5157): what proposes a possible link, what confirms it, and when a rejected one is checked again."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from orion.exploration import candidates
from orion.exploration.trail import Opened, StoredLink
from orion.schemas.exploration import LinkCandidateV1

NOW = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)


def opened(ref, *ends, degree=None):
    return Opened(ref, links=[StoredLink(ref, e, ref) for e in ends], degree=degree or {})


def test_two_records_that_share_only_a_name_are_not_joined():
    names = {"referent:1": "person:taylor", "referent:2": "concept:tay", "referent:3": "person:juniper",
             "referent:4": "project:nes-zelda-i"}
    text = "I asked Taylor about Juniper and the NES Zelda I cart."
    found = candidates.names_in(text, names, {"referent:3": 464})
    assert found == ["referent:1", "referent:4"]           # too short, and a hub, are left out
    assert candidates.names_in("Taylorsville", names, {}) == []
    a, b = opened("orion_want:w"), opened("referent:1", "memory_episode:m")
    assert candidates.verdict(a, b) == ("rejected", [], None)


def test_the_records_confirm_it_and_the_words_do_not():
    a, b = opened("orion_want:w", "chat_turn:c"), opened("referent:1", "chat_turn:c")
    state, evidence, through = candidates.verdict(a, b)
    assert (state, evidence, through) == ("confirmed", ["orion_want:w", "referent:1"], "chat_turn:c")
    assert candidates.verdict(opened("a:1", "b:1"), opened("b:1"))[0] == "confirmed"
    hub = {"referent:juniper": 464}
    assert candidates.verdict(opened("a:1", "referent:juniper", degree=hub), opened("b:1", "referent:juniper"))[0] == "rejected"
    base = dict(candidate_id="k", a_ref="a:1", b_ref="b:1", proposed_by="name", proposed_from="a:1", proposed_at=NOW)
    with pytest.raises(ValidationError):
        LinkCandidateV1(**base, state="confirmed", work_id="w", checked_at=NOW, evidence_refs=["a:1"], opened_refs=["a:1"])


def test_a_rejected_candidate_waits_for_a_record_that_check_did_not_open():
    old = LinkCandidateV1(candidate_id="k", a_ref="a:1", b_ref="b:1", proposed_by="name", proposed_from="a:1", proposed_at=NOW,
                          state="rejected", work_id="w", checked_at=NOW, opened_refs=["a:1", "b:1", "c:1"])
    assert not candidates.reopens(old, "c:1", ["a:1", "b:1"])
    assert not candidates.reopens(old, "a:1", ["a:1", "b:1"])
    assert not candidates.reopens(old, "d:1", ["a:1"])
    assert candidates.reopens(old, "d:1", ["a:1", "b:1"])
    assert not candidates.reopens(old.model_copy(update={"state": "open"}), "d:1", ["a:1", "b:1"])


def test_a_vector_pair_must_be_each_others_nearest():
    assert candidates.mutual_nearest({"m:a": ["m:b"], "m:b": ["m:a", "m:c"], "m:c": ["m:a"], "m:d": []}) == [("m:a", "m:b")]
