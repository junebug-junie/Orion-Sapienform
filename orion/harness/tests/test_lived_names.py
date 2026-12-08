"""orion/harness/lived_names.py: capsule rewrite and the trace shape (Epic 1b)."""
from __future__ import annotations

import asyncio

from orion.harness import lived_names
from orion.memory.episode.name_aliases import AliasesUnavailable, NameAlias
from orion.schemas.thought import CorePageV1, GroundingCapsuleV1

ALIASES = [NameAlias("el Coco", "Arturo Sol")]


def _page(text):
    return CorePageV1.model_validate({"concept_id": "page:juniper", "version": 17, "text": text,
                                      "evidence_count": 3})


def test_core_page_and_digest_rewritten_and_counted():
    capsule = GroundingCapsuleV1(belief_digest="Arturo Sol's crate is by the door.",
                                 core_pages=[_page("We adopted Arturo Sol in November. She loves cats.")])
    new, digest = lived_names.rewrite_capsule(capsule, ALIASES)
    hits = digest["hits"]
    assert new.belief_digest == "el Coco's crate is by the door."
    assert new.core_pages[0].text == "We adopted Arturo Sol (now el Coco) in November. She loves cats."
    assert hits == [{"current": "el Coco", "former": "Arturo Sol", "count": 2, "annotated": 1}]
    assert {s["field"] for s in digest["spans"]} == {"belief_digest", "core_page:page:juniper"}
    assert capsule.belief_digest == "Arturo Sol's crate is by the door."   # the original is not mutated


def test_no_aliases_or_no_capsule_is_a_no_op():
    capsule = GroundingCapsuleV1(memory_digest="Arturo Sol")
    assert lived_names.rewrite_capsule(capsule, []) == (capsule, {"hits": [], "spans": []})
    assert lived_names.rewrite_capsule(None, ALIASES) == (None, {"hits": [], "spans": []})


def test_load_failure_reads_unavailable(monkeypatch):
    def boom(*a, **k):
        raise AliasesUnavailable("OperationalError")

    monkeypatch.setattr(lived_names, "load_aliases", boom)
    assert asyncio.run(lived_names.load_turn_aliases()) == ([], lived_names.UNAVAILABLE)


def test_a_slow_read_does_not_hold_the_turn(monkeypatch):
    import time

    monkeypatch.setattr(lived_names, "load_aliases", lambda: time.sleep(0.5) or ALIASES)

    async def timed():
        started = time.monotonic()
        out = await lived_names.load_turn_aliases(budget_sec=0.05)
        return out, time.monotonic() - started

    out, waited = asyncio.run(timed())   # asyncio.run itself joins the worker thread at exit; not timed
    assert out == ([], lived_names.UNAVAILABLE) and waited < 0.4


def test_trace_shape():
    t = lived_names.name_check_trace("ran", ALIASES, reply_before="I hope Arturo Sol's bowl is full. \"Arturo Sol\" she said. Arturo Sol is no more.")
    assert t["status"] == "ran" and t["aliases"] == 1 and t["fired"] is True
    assert t["reply_rewrites"] == [{"current": "el Coco", "former": "Arturo Sol", "count": 1, "annotated": 0}]
    assert t["reply_spans"] == [{"before": "I hope Arturo Sol's bowl is full.", "after": "I hope el Coco's bowl is full."}]
    assert t["left"] == {"quoted": 1, "name_subject": 1} and t["kept_name_subject"] == 1


def test_ran_with_no_pairs_is_empty():
    assert lived_names.name_check_trace("ran", [])["status"] == lived_names.EMPTY
    assert lived_names.name_check_trace("unavailable", [])["status"] == "unavailable"


def test_reply_aliases_are_none_when_the_user_says_the_old_name():
    assert lived_names.reply_aliases(ALIASES, "Arturo Sol is no more.") == []
    assert lived_names.reply_aliases(ALIASES, "How is the dog?") == ALIASES
    assert lived_names.name_check_trace("ran", ALIASES, user_named_former=True)["status"] == "user_named_former"
