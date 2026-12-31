"""Issue #4428: the nightly fold refuses a page that names one referent as two, by the records.

The alias pairs come from ALIAS_PAIRS_SQL (a supersede successor next to the row it retired).
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from tests.test_core_page_fold import OLD, FakePool, Harness

ALIAS_ROWS = [{"old_statement": "Juniper told me that Pip chewed a shoe.",
               "new_statement": "Juniper told me that Biscuit (formerly Pip) chewed a shoe."}]
TWO_DOGS = ("Juniper uses she/her [S1]. She lives in Millbrook, Vermont [S2]. She adopted Pip, and they also have "
            "a dog named Biscuit [S3].")
ONE_DOG = "Juniper uses she/her [S1]. She lives in Millbrook, Vermont [S2]. Our Biscuit is a dog [S3]."
STORED = ("Juniper uses she/her [person_fact:f-pron]. She has a dog named Biscuit, formerly Pip, and a dog named "
          "Biscuit [episode_memory:m-biscuit]. She lives in Millbrook [episode_memory:m-home].")


class _Cur:
    def __init__(self, rows):
        self._rows = rows

    async def fetchall(self):
        return self._rows

    async def fetchone(self):
        return self._rows[0] if self._rows else None


class AliasPool(FakePool):
    def __init__(self, alias_rows=ALIAS_ROWS, alias_fails=False, **kw):
        super().__init__(**kw)
        self.alias_rows, self.alias_fails = alias_rows, alias_fails

    @asynccontextmanager
    async def connection(self):
        pool = self
        async with FakePool.connection(self) as inner:
            class Conn:
                async def rollback(self):
                    await inner.rollback()

                async def execute(self, sql, params=None):
                    if "new_statement" in sql:
                        if pool.alias_fails:
                            raise RuntimeError("permission denied")
                        return _Cur(pool.alias_rows)
                    return await inner.execute(sql, params)

            yield Conn()


def test_two_dog_page_is_refused_and_the_attempt_row_holds_the_kind():
    pool = AliasPool()
    h = Harness(pool=pool, answer=TWO_DOGS)
    result = h.tick()
    assert result.decision == "rejected" and h.published == []
    assert result.name_aliases == 1
    assert pool.attempt_rows[-1]["error_kinds"] == ["former_name_as_living", "one_referent_as_two"]
    assert "Biscuit (formerly Pip)" in h.calls[0]          # the alias note
    h.tick()
    assert "Biscuit (formerly Pip)" in h.calls[1].split("Now write the page.")[1]   # the retry note


def test_one_dog_page_folds():
    pool = AliasPool()
    h = Harness(pool=pool, answer=ONE_DOG)
    assert h.tick().decision == "folded"
    assert pool.attempt_rows[-1]["error_kinds"] == []


def test_stored_stale_sentence_is_not_handed_back():
    current = {"version": 7, "content": STORED, "created_at": OLD}
    pool = AliasPool(current=current, top=7)
    h = Harness(pool=pool, answer=ONE_DOG)
    result = h.tick()
    assert result.alias_sentences_dropped == 1
    assert "a dog named Biscuit" not in h.calls[0] and "She lives in Millbrook" in h.calls[0]


def test_unreadable_aliases_fold_anyway_and_say_so():
    pool = AliasPool(alias_fails=True)
    h = Harness(pool=pool, answer=TWO_DOGS)
    result = h.tick()
    assert result.decision == "folded"
    assert pool.attempt_rows[-1]["error_kinds"] == ["name_aliases_unreadable"]
