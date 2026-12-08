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
    capsule = GroundingCapsuleV1(belief_digest="Arturo Sol likes the crate.",
                                 core_pages=[_page("We adopted Arturo Sol in November. She loves cats.")])
    new, hits = lived_names.rewrite_capsule(capsule, ALIASES)
    assert new.belief_digest == "el Coco likes the crate."
    assert new.core_pages[0].text == "We adopted el Coco in November. She loves cats."
    assert hits == [{"current": "el Coco", "former": "Arturo Sol", "count": 2}]
    assert capsule.belief_digest == "Arturo Sol likes the crate."   # the original is not mutated


def test_no_aliases_or_no_capsule_is_a_no_op():
    capsule = GroundingCapsuleV1(memory_digest="Arturo Sol")
    assert lived_names.rewrite_capsule(capsule, []) == (capsule, [])
    assert lived_names.rewrite_capsule(None, ALIASES) == (None, [])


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
    t = lived_names.name_check_trace("ran", ALIASES, reply=[{"current": "el Coco", "former": "Arturo Sol", "count": 1}])
    assert t == {"status": "ran", "aliases": 1, "digest_rewrites": [], "two_name_sentences": 0,
                 "reply_rewrites": [{"current": "el Coco", "former": "Arturo Sol", "count": 1}], "fired": True}


def test_reply_aliases_are_none_when_the_user_says_the_old_name():
    assert lived_names.reply_aliases(ALIASES, "Arturo Sol is no more.") == []
    assert lived_names.reply_aliases(ALIASES, "How is the dog?") == ALIASES
    assert lived_names.name_check_trace("ran", ALIASES, user_named_former=True)["status"] == "user_named_former"
