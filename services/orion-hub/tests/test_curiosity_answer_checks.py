"""Hub calls the answer-check code where it must: after an answer is stored, and before the next prompt (no database)."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timezone

from orion.curiosity.answer_check import Reading, StoredCheck
from orion.curiosity.self_question_pool import SelfQuestion
from scripts import curiosity_answer_checks as checks_mod
from scripts import curiosity_investigation as ci

from test_curiosity_investigation import _FakeBus
from test_curiosity_lived_gist import QID, RUN, _answer, _loop
from test_curiosity_self_inquiry import _DefinitionReader, _GrantConn, _mirrors, _self_loop

LIVED = SelfQuestion(question_id=QID, text="What do I care about?", family="lived", pinned=True, minted_by="juniper",
                     status="open", ask_count=1, last_asked_at=None)


def test_checks_are_stored_only_after_the_answer_is(monkeypatch) -> None:
    calls = []

    async def store(_pool, _reader, **kw):
        calls.append((len(_mirrors(bus)), kw))

    monkeypatch.setattr(ci, "store_answer_checks", store)
    bus, loop = _loop()
    assert asyncio.run(loop._mirror_lived_answer(replace(_answer(), written_at=5), run_id=RUN, correlation_id="c"))
    assert calls == [(1, {"run_id": RUN, "question_id": QID, "written_at_ms": 5})]
    # A draft with no evidence is not stored, so it neither leaves checks nor retires the standing answer's.
    assert not asyncio.run(loop._mirror_lived_answer(replace(_answer(), evidence=[]), run_id=RUN, correlation_id="c"))
    assert len(calls) == 1


def test_a_broken_check_store_never_costs_the_answer() -> None:
    """No table yet, or the database is down: every path returns, and the answer is still published."""
    class Broken:
        def acquire(self):
            raise RuntimeError("down")

    bus, loop = _loop()
    loop._pool_provider = lambda: Broken()
    assert asyncio.run(loop._mirror_lived_answer(_answer(), run_id=RUN, correlation_id="c")) and _mirrors(bus)
    assert asyncio.run(checks_mod.store_answer_checks(Broken(), loop._reader, run_id=RUN, question_id=QID, written_at_ms=1)) is None
    assert asyncio.run(checks_mod.read_answer_checks(Broken(), QID)) == ()


def test_a_write_time_that_cannot_be_right_is_now() -> None:
    now = datetime(2026, 12, 24, 12, tzinfo=timezone.utc)
    ms = int(now.timestamp() * 1000)
    assert checks_mod.answered_at(ms - 60_000, now) < now
    for bad in (None, "x", ms // 1000, ms * 1000, 1):   # missing, text, seconds, microseconds, 1970
        assert checks_mod.answered_at(bad, now) == now


def test_an_investigation_answer_already_stored_still_gets_its_checks_settled(monkeypatch) -> None:
    calls = []

    async def store(_pool, _reader, **kw):
        calls.append(kw["question_id"])

    async def exists(_self, _entry):
        return True

    monkeypatch.setattr(ci, "store_answer_checks", store)
    monkeypatch.setattr(ci, "read_lived_answers_for_run", lambda _reader, _run: [_answer()])
    monkeypatch.setattr(ci.CuriosityInvestigation, "_self_concept_entry_exists", exists)
    bus, loop = _loop()
    assert asyncio.run(loop._mirror_investigation_lived_answers(RUN, "c")) == 0
    assert calls == [QID] and _mirrors(bus) == []


def test_the_next_prompt_for_that_question_shows_its_checks(monkeypatch) -> None:
    prompts, asked = [], []
    build = ci.build_self_inquiry_prompt

    async def read(_pool, question_id):
        asked.append(question_id)
        at = datetime(2026, 12, 24, tzinfo=timezone.utc)
        return (StoredCheck("I return to her notes", "SELECT 1", "> 5", readings=(Reading(at, 2.0, False),)),)

    async def previous(_self, _qid, *, run_id=""):
        return ci.PreviousLivedAnswer(content="I care about her notes.", evidence=["records:x"], run_id=RUN)

    def keep(**kw):
        prompts.append(build(**kw))
        return prompts[-1]

    monkeypatch.setattr(ci, "pick_question", lambda *a, **k: LIVED)
    monkeypatch.setattr(ci, "read_answer_checks", read)
    monkeypatch.setattr(ci, "build_self_inquiry_prompt", keep)
    monkeypatch.setattr(ci.CuriosityInvestigation, "_read_previous_lived", previous)
    loop = _self_loop(_FakeBus(), reader=_DefinitionReader(), conn=_GrantConn(), kickoff_via_cortex=False)
    asyncio.run(loop.tick_self_inquiry())
    assert asked == [QID] and len(prompts) == 1
    assert "did not hold at its first number" in prompts[0] and "I return to her notes" in prompts[0]
