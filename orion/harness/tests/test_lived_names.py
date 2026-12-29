"""orion/harness/lived_names.py: capsule rewrite and the trace shape (Epic 1b)."""
from __future__ import annotations

import asyncio

from orion.harness import lived_names
from orion.memory.episode.name_aliases import AliasesUnavailable, NameAlias
from orion.schemas.thought import CorePageV1, GroundingCapsuleV1

# Example text: the dog, his names and what he does are made up.
ALIASES = [NameAlias("el Pomo", "Ruperto Luz")]


def _page(text):
    return CorePageV1.model_validate({"concept_id": "page:juniper", "version": 17, "text": text,
                                      "evidence_count": 3})


def test_core_page_and_digest_rewritten_and_counted():
    capsule = GroundingCapsuleV1(belief_digest="Ruperto Luz's basket is by the door.",
                                 core_pages=[_page("We adopted Ruperto Luz in November. She loves cats.")])
    new, digest = lived_names.rewrite_capsule(capsule, ALIASES)
    hits = digest["hits"]
    assert new.belief_digest == "el Pomo's basket is by the door."
    assert new.core_pages[0].text == "We adopted Ruperto Luz (now el Pomo) in November. She loves cats."
    assert hits == [{"current": "el Pomo", "former": "Ruperto Luz", "count": 2, "annotated": 1}]
    assert {s["field"] for s in digest["spans"]} == {"belief_digest", "core_page:page:juniper"}
    assert capsule.belief_digest == "Ruperto Luz's basket is by the door."   # the original is not mutated


def test_no_aliases_or_no_capsule_is_a_no_op():
    capsule = GroundingCapsuleV1(memory_digest="Ruperto Luz")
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
    t = lived_names.name_check_trace("ran", ALIASES, reply_before="I hope Ruperto Luz's bowl is full. \"Ruperto Luz\" she said. Ruperto Luz is no more.")
    assert t["status"] == "ran" and t["aliases"] == 1 and t["fired"] is True
    assert t["reply_rewrites"] == [{"current": "el Pomo", "former": "Ruperto Luz", "count": 1, "annotated": 0}]
    assert t["reply_spans"] == [{"before": "I hope Ruperto Luz's bowl is full.", "after": "I hope el Pomo's bowl is full."}]
    assert t["left"] == {"quoted": 1, "name_subject": 1} and t["kept_name_subject"] == 1


def test_ran_with_no_pairs_is_empty():
    assert lived_names.name_check_trace("ran", [])["status"] == lived_names.EMPTY
    assert lived_names.name_check_trace("unavailable", [])["status"] == "unavailable"


def test_reply_aliases_are_none_when_the_user_says_the_old_name():
    assert lived_names.reply_aliases(ALIASES, "Ruperto Luz is no more.") == []
    assert lived_names.reply_aliases(ALIASES, "How is the dog?") == ALIASES
    assert lived_names.name_check_trace("ran", ALIASES, user_named_former=True)["status"] == "user_named_former"


def test_lived_answers_and_relationship_bullets_rewritten():
    """Orion r3 q1: recalled lived answers and the relationship/identity bullets reach the motor too."""
    from orion.schemas.thought import LivedFullAnswerV1, LivedGistV1
    capsule = GroundingCapsuleV1(
        relationship_summary=["Juniper walks Ruperto Luz's route at dusk."],
        identity_summary=["I am Orion."],
        lived_gists=[LivedGistV1(question_id="q1", gist="Ruperto Luz's naps calm the office.")],
        lived_full=LivedFullAnswerV1(question_id="q2", text="Ruperto Luz's basket sits by the door.",
                                     score=0.5, threshold=0.3),
    )
    new, digest = lived_names.rewrite_capsule(capsule, ALIASES)
    assert new.relationship_summary == ["Juniper walks el Pomo's route at dusk."]
    assert new.identity_summary == ["I am Orion."]
    assert new.lived_gists[0].gist == "el Pomo's naps calm the office."
    assert new.lived_full.text == "el Pomo's basket sits by the door."
    fields = {s["field"] for s in digest["spans"]}
    assert fields == {"relationship_summary", "lived_gist:q1", "lived_full:q2"}
    assert capsule.lived_gists[0].gist == "Ruperto Luz's naps calm the office."   # original kept


def test_queued_focus_question_rewritten():
    """Orion r3 q1: the queued focus question that seeds a curiosity run (the arriving side)."""
    from pydantic import BaseModel
    from orion.schemas.curiosity_focus import CuriosityFocusAnchorV1

    class _Req(BaseModel):
        thought_event: object | None = None
        curiosity_focus: CuriosityFocusAnchorV1 | None = None

    focus = CuriosityFocusAnchorV1(focus_id="abcdef12", run_id="abc123", origin="self",
                                   question="Did Ruperto Luz's first night go well?")
    new, digest = lived_names.rewrite_request(_Req(curiosity_focus=focus), ALIASES)
    assert new.curiosity_focus.question == "Did el Pomo's first night go well?"
    assert digest["hits"] == [{"current": "el Pomo", "former": "Ruperto Luz", "count": 1, "annotated": 0}]
    assert digest["spans"][0]["field"] == "curiosity_focus"
    same, empty = lived_names.rewrite_request(_Req(curiosity_focus=focus), [])
    assert same.curiosity_focus.question == focus.question and empty == {"hits": [], "spans": []}
