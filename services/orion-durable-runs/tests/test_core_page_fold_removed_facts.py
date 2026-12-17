"""Issue #5328: a claim whose person fact was removed is not handed back to the nightly fold.

The stored page goes into the prompt as "my current page". Without this rule the model copied the claim
and cited live records that do not say it, and the page check passed.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import timedelta

from tests.test_core_page_fold import NOW, OLD, FakePool, Harness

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


def test_a_live_fact_this_page_did_not_read_keeps_its_sentence():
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
