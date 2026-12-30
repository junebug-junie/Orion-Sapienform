"""Issue #5328: a claim whose person fact was removed is not handed back to the nightly fold.

The stored page goes into the prompt as "my current page". Without this rule the model copied the claim
and cited live records that do not say it, and the page check passed.
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import timedelta

from tests.test_core_page_fold import DOG_VETO_ROW, NOW, OLD, QUOTE_ID, FakePool, Harness, _with_quote_source

STORED = ("Juniper uses she/her [person_fact:f-pron]. Rowan plays the cello [person_fact:f-cello, episode_memory:m-home]. "
          "She lives in Millbrook [episode_memory:m-home].")
CURRENT = {"version": 7, "content": STORED, "created_at": OLD}


def _fact(gone_at):
    return {"ref": "person_fact:f-cello", "text": "plays the cello", "created_at": OLD, "gone_at": gone_at,
            "corrects": False}


def _tick(records, content=STORED, pool_cls=FakePool):
    pool = pool_cls(current={**CURRENT, "content": content}, top=7, records=records)
    h = Harness(pool=pool)
    return h, pool, h.tick()


def test_a_sentence_citing_a_removed_fact_is_not_handed_back():
    h, pool, result = _tick([_fact(NOW - timedelta(hours=1))])
    assert result.decision == "folded" and result.removed_fact_sentences_dropped == 1
    assert "cello" not in h.calls[0]
    assert "She lives in Millbrook." in h.calls[0] and "version 7" in h.calls[0]
    assert pool.attempt_rows[-1]["error_kinds"] == ["removed_fact_sentences_dropped"]


def test_a_fact_whose_row_is_gone_counts_as_removed():
    h, _, result = _tick([])
    assert result.removed_fact_sentences_dropped == 1 and "cello" not in h.calls[0]


def test_a_fact_removed_after_the_tick_began_counts_as_removed():
    pool = FakePool(current=CURRENT, top=7, records=[_fact(NOW + timedelta(seconds=1))])
    h = Harness(pool=pool)
    times = iter([NOW])                             # the tick's start, then two seconds later for every other read
    h.folder.now = lambda: next(times, NOW + timedelta(seconds=2))
    result = h.tick()
    assert result.removed_fact_sentences_dropped == 1 and "cello" not in h.calls[0]
    # The guard judges by the same later clock: the dropped sentence is explained, not a loss.
    detail = json.loads(pool.guard_rows[-1]["detail"])
    assert result.decision == "folded" and detail["previous"]["claims_missing"] == []
    assert [e["why"] for e in detail["previous"]["claims_explained"]] == [["record_gone"]]


def test_a_live_fact_this_page_did_not_read_keeps_its_sentence():
    # Live means not removed AND on an active card: RECORD_SQL decides that (the Postgres test covers it).
    h, pool, result = _tick([_fact(None)])
    assert result.removed_fact_sentences_dropped == 0 and "plays the cello" in h.calls[0]
    assert pool.attempt_rows[-1]["error_kinds"] == []


def test_a_page_with_nothing_left_starts_from_the_records():
    h, pool, result = _tick([], content="Rowan plays the cello [person_fact:f-cello].")
    assert "My current page" not in h.calls[0] and "cello" not in h.calls[0]
    assert pool.attempt_rows[-1]["error_kinds"] == ["removed_fact_page_all_dropped", "removed_fact_sentences_dropped"]


class _FactReadFails(FakePool):
    @asynccontextmanager
    async def connection(self):
        async with FakePool.connection(self) as inner:
            class Conn:
                rollback = inner.rollback

                async def execute(self, sql, params=None):
                    if "'person_fact:'" in sql:
                        raise RuntimeError("db away")
                    return await inner.execute(sql, params)

            yield Conn()


def test_unreadable_facts_spend_no_attempt_and_call_no_model():
    h, pool, result = _tick([], pool_cls=_FactReadFails)
    assert result.decision == "db_unreadable"
    assert h.calls == [] and h.published == [] and pool.attempt_rows == []


# --- the veto fallback republishes the stored page: the same claim must not ride along

VETOED = ("Juniper uses she/her [person_fact:f-pron]. Our Biscuit is a dog [episode_memory:m-biscuit]. "
          "Rowan plays the cello [person_fact:f-cello, episode_memory:m-home]. "
          "She lives in Millbrook, Vermont [episode_memory:m-town].")


def _refused_night(content=VETOED, pool_cls=FakePool, records=()):
    pool = pool_cls(current={"version": 3, "content": content, "created_at": OLD}, top=3, vetoes=[DOG_VETO_ROW],
                    records=list(records) or [_fact(NOW - timedelta(hours=1))])
    h = Harness(pool=pool)                          # its answer keeps saying the vetoed claim
    assert [h.tick().decision for _ in range(3)] == ["rejected"] * 3
    return h, pool


def test_the_veto_fallback_drops_a_removed_facts_sentence_too():
    h, pool = _refused_night()
    result = h.tick()
    assert result.decision == "veto_fallback"
    assert (result.veto_fallback_dropped, result.removed_fact_sentences_dropped) == (1, 1)
    assert h.published[-1][2].content == ("Juniper uses she/her [person_fact:f-pron]. "
                                          "She lives in Millbrook, Vermont [episode_memory:m-town].")
    assert pool.attempt_rows[-1]["error_kinds"] == ["removed_fact_sentences_dropped", "veto_fallback"]
    detail = json.loads(pool.guard_rows[-1]["detail"])
    assert (detail["veto_fallback"], detail["veto_fallback_removed_facts"]) == (1, 1)


def test_the_veto_fallback_is_blocked_when_the_removed_fact_held_the_rest():
    h, pool = _refused_night("Our Biscuit is a dog [episode_memory:m-biscuit]. Rowan plays the cello [person_fact:f-cello].")
    result = h.tick()
    assert result.decision == "veto_fallback_blocked" and result.errors == ["veto_fallback_empty: 1"]
    assert h.published == []


def test_the_veto_fallback_waits_when_the_facts_cannot_be_read():
    h, pool = _refused_night()
    pool.__class__ = _FactReadFails
    result = h.tick()
    assert result.decision == "db_unreadable" and h.published == [] and len(pool.attempt_rows) == 3
    pool.__class__ = FakePool                       # the database is back: the same day still gets its fallback
    assert h.tick().decision == "veto_fallback" and "cello" not in h.published[-1][2].content


def test_a_pinned_quote_in_the_removed_facts_sentence_blocks_the_fallback_and_the_next_night_folds(monkeypatch):
    _with_quote_source(monkeypatch)
    quote = '"the garden is where I think best"'
    h, pool = _refused_night(VETOED.replace(
        "Rowan plays the cello [person_fact:f-cello, episode_memory:m-home].",
        f"Over Rowan's cello she says {quote} [person_fact:f-cello, episode_memory:{QUOTE_ID}]."))
    result = h.tick()
    assert result.decision == "veto_fallback_blocked" and result.errors == ["veto_fallback_pinned_quote: 1"]
    assert h.published == []
    # Next night the veto has had its tries (last_attempt), so only the removal makes the page due.
    pool.last_attempt_before, pool.newest = NOW, NOW - timedelta(hours=1)
    tomorrow = Harness(pool=pool, now=NOW + timedelta(days=1), answer=(
        f"Juniper uses she/her [S1]. She lives in Millbrook, Vermont [S2]. She says {quote} [S4]."))
    assert tomorrow.tick().decision == "folded"
    assert "cello" not in tomorrow.calls[0] and "cello" not in tomorrow.published[-1][2].content


# --- a memory Juniper took back ("Forget this" on a question card, orion/memory/episode/card_answer.py)

TAKEN = "0c0c0c0c-1111-4222-8333-444444444444"


def test_a_sentence_built_from_an_answer_she_took_back_is_not_handed_back():
    gone = {"ref": f"episode_memory:{TAKEN}", "text": "Juniper took this answer back.", "created_at": OLD,
            "gone_at": NOW - timedelta(hours=1), "corrects": False, "taken_back": True}
    h, pool, result = _tick([gone], content=(
        f"Juniper reaches for the tin kettle [episode_memory:{TAKEN}, episode_memory:m-home]. "
        "She lives in Millbrook [episode_memory:m-home]."))
    assert result.decision == "folded" and result.removed_fact_sentences_dropped == 1
    assert "kettle" not in h.calls[0] and "She lives in Millbrook." in h.calls[0]
    # The guard reads the lost sentence as explained, not as the page going flat.
    detail = json.loads(pool.guard_rows[-1]["detail"])
    assert detail["previous"]["claims_missing"] == []
