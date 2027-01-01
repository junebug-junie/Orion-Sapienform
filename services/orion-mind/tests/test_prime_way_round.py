"""Prime asks its now for linked rows only with WAY_ROUND_SEATS_ENABLED, and never by a claim of the standing picture (6b)."""
from __future__ import annotations

import asyncio
import urllib.parse
from datetime import timedelta

from app.settings import Settings
from orion.prime.state import PrimeConcernV1, PrimeStateV1
from orion.prime.thought import about_now_refs
from test_prime_loop import T0, runtime
from test_prime_now import EIDS, SECTION, _now_gets, answer, now_page


def state(*refs):
    return PrimeStateV1(pending_changes=["something"], last_thought_at=T0 - timedelta(hours=2), concerns=[
        PrimeConcernV1(concern_id=f"{i:016x}", text="a thing", event_ref=r, opened_at=T0, last_evidence_at=T0) for i, r in enumerate(refs)])


def think(on, *refs, page=None):
    rt = runtime(answer=answer(), now_page=page or now_page())
    if on is not None:
        rt.s.WAY_ROUND_SEATS_ENABLED = on
    rt.state = state(*refs)
    asyncio.run(rt.tick())
    [url] = _now_gets(rt)
    return urllib.parse.parse_qs(urllib.parse.urlsplit(url).query, keep_blank_values=True), rt.llm.calls[0]["user_prompt"]


def test_off_by_default_the_request_and_the_prompt_are_the_old_ones():
    assert Settings.model_fields["WAY_ROUND_SEATS_ENABLED"].default is False
    query, prompt = think(None, "want:want_aaaaaaaaaaaa")
    assert "about" not in query and "happened to something of yours" not in prompt
    assert think(True, "want:want_aaaaaaaaaaaa")[1] == prompt, "no item says what it is about: the prompt does not change"


def test_on_it_sends_what_it_is_about_and_never_a_claim():
    refs = ("want:want_aaaaaaaaaaaa", "understanding_claim:uc_1", "prior:self:a:b", "reading_turn:x")
    assert about_now_refs(state(*refs)) == ["want:want_aaaaaaaaaaaa", "prior:self:a:b"]
    assert think(True, *refs)[0]["about"] == ["want:want_aaaaaaaaaaaa", "prior:self:a:b"]
    assert think(True, "reading_turn:x")[0]["about"] == [""], "an empty about= still asks for the held wants and the live pursuits"


def test_the_line_says_what_it_is_about():
    page = now_page()
    page["items"][0]["about_refs"] = ["prior:self:a:b"]
    line = next(x for x in think(True, page=page)[1].split(SECTION, 1)[1].splitlines() if EIDS[0] in x)
    assert line.endswith(" -- it happened to something of yours: prior:self:a:b")
