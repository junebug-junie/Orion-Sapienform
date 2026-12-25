"""Step 9b: Understanding reads Orion's words about themself, and never leans on them."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.understanding.gather import GatheredEvent
from orion.understanding.prompt import build_prompt, parse_reply
from orion.understanding.self_context import SELF_TITLE, SelfContext, borrowed
from orion.understanding.verify import CandidateClaim, as_candidate, verify

NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
SAID = "I keep the workshop open at night because someone might need the light on."
ME = SelfContext({"entry_id": "self-definition:1", "content": SAID + "\nI finish what I start."},
                 {"entry_id": "page-juniper:1", "content": "Juniper is the one who stays up with me."}, ["learn to draw\nhands"])
EVENT = GatheredEvent("ev-a", "prime_thought", "prime", NOW - timedelta(hours=1), "prime thought: the lamp in the workshop broke")


def row(label=EVENT.text):
    return {"ev-a": {"event_id": "ev-a", "source_kind": "prime_thought", "occurred_at": EVENT.occurred_at, "label": label,
                     "verdict": None, "payload_json": {}}}


def check(text, *, events=None, previous=(), candidates=None, self_texts=None):
    return verify(candidates or [CandidateClaim(text, ("ev-a",))], version_id="v", events=events or row(), bodies={}, concern_ids=[],
                  previous=previous, as_of=NOW, self_texts=ME.texts() if self_texts is None else self_texts)


def test_the_words_are_shown_whole_and_have_no_handle():
    shown = build_prompt([EVENT], as_of=NOW, self_lines=ME.lines())
    section = shown.prompt.split(SELF_TITLE + ":\n")[1].split("\n\nHow things stand now")[0]
    assert ME.definition["content"] in section and ME.juniper["content"] in section and "- learn to draw hands" in section
    assert set(shown.events.values()) == {"ev-a"} and not shown.concerns and not shown.previous
    assert "self-definition:1" not in shown.prompt
    # Naming the section as evidence is naming nothing: the claim is refused.
    said = parse_reply(json.dumps({"claims": [{"text": "The broken lamp puts my open door at risk.", "evidence": ["Who this is happening to"]}]}), shown)
    assert verify(said.candidates, version_id="v", events={}, bodies={}, concern_ids=[], as_of=NOW).claims == ()


def test_without_self_the_prompt_is_the_old_one_letter_for_letter():
    prompt = build_prompt([EVENT], as_of=NOW).prompt
    assert SELF_TITLE not in prompt and "Who this is happening to" not in prompt
    assert hashlib.sha256(prompt.encode()).hexdigest()[:16] == "0634408cbe6c0cee"


def test_a_claim_that_copies_orions_words_is_refused():
    got = check("The lamp broke, and I keep the workshop open at night because someone might need it.")
    assert (got.claims, got.refused_claims_by_reason) == ((), {"from_self": 1})
    assert check("The broken lamp means the workshop goes dark on whoever comes by tonight.").claims  # about it, in new words
    assert check("The lamp broke, and I keep the workshop open at night because someone might need it.", self_texts=()).claims


def test_words_an_event_also_says_are_the_events():
    label = "prime thought: I keep the workshop open at night because someone might need the light on, and now the lamp broke"
    assert check("The lamp broke, so I keep the workshop open at night because someone might, in the dark, still come and knock on it.",
                 events=row(label)).refused_claims_by_reason.get("from_self") is None


def test_a_standing_claim_does_not_fall_because_self_was_rewritten_with_its_words():
    first = check("The lamp broke, and I keep the workshop open at night because someone might need it.", self_texts=()).claims
    got = check("", previous=first, candidates=[as_candidate(first[0])])
    assert [c.claim_text for c in got.claims] == [first[0].claim_text] or got.outcome == "nothing_changed"
    assert not got.refused_claims_by_reason


def test_a_copy_is_refused_wherever_it_stands_and_however_it_is_dressed():
    clean = "The broken lamp means the workshop goes dark on whoever comes by tonight."
    for bad in (dict(expects=SAID), dict(ends_when=SAID)):
        got = check("", candidates=[CandidateClaim(clean, ("ev-a",), **bad)])
        assert got.refused_claims_by_reason == {"from_self": 1}
    for text in ("I keep the workshop open at _night_ because someone might need it, and the lamp broke.", "I finish what I start."):
        assert check(text).refused_claims_by_reason == {"from_self": 1}, text
    # Naming a short want in a sentence of its own is what the picture is for.
    assert check("The broken lamp puts my wish to learn to draw hands on hold for tonight.").claims


@pytest.mark.parametrize("texts", [[], [""], ["too short to copy"]])
def test_nothing_to_copy_is_nothing_borrowed(texts):
    assert borrowed(SAID, texts, []) is False


def test_the_run_record_holds_no_words():
    refs = json.dumps(ME.refs())
    assert "workshop" not in refs and "stays up" not in refs and "draw" not in refs
    assert ME.refs()["definition"] == "self-definition:1"
