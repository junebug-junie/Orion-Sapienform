"""Recall by thread, with invented threads, a pool that answers from memory and a reranker that counts shared words."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app import worker
from app.lived_memory import LivedRecall, Scored, tokenize, trace_of
from app.lived_threads import NOT_LOOKED, LivedThreads
from orion.core.contracts.recall import MemoryBundleStatsV1, MemoryBundleV1
from orion.memory.lived_memory import LivedRecord
from orion.memory.threads.shown import MAX_CHARS
from orion.memory.threads.store import params
from orion.memory.threads.tests.helpers import fix, move, thread, tid
from orion.schemas.chat_thread import MessageRefV1, StorySentenceV1, ThreadTellingV1

NOW = datetime(2026, 3, 20, 12, 0, tzinfo=timezone.utc)
WHEN = NOW - timedelta(days=4)
MEMORY = "11111111-2222-4333-8444-555555555501"


def telling(name, text, version=1, when=WHEN + timedelta(hours=9)):
    return ThreadTellingV1(thread_id=tid(name), version=version, title=f"The {name}", gist=text, why_now="first", created_at=when,
                           story=[StorySentenceV1(id="s1", text=text, messages=[MessageRefV1(id=name, side="juniper")], basis="said")])


class Pool:
    """The tables, as asyncpg would hand them over."""

    def __init__(self, names=("dog", "bread", "garden")):
        words = {"dog": "the dog limps on the back left leg", "bread": "the bread was late at the market", "garden": "the garden gate squeaks in the wind"}
        self.threads = [thread(n, f"The {n}", WHEN) for n in names]
        self.moves = [move("opens", n, WHEN, n, words[n], seq=i + 1) for i, n in enumerate(names)]
        self.tellings = [telling(n, f"Juniper said {words[n]}.") for n in names]
        self.evidence, self.down, self.reads, self.slow = [], False, 0, 0.0

    def acquire(self):
        return self

    async def __aenter__(self):
        if self.down:
            raise ConnectionError("away")
        return self

    async def __aexit__(self, *a):
        return False

    async def fetchrow(self, sql):
        await asyncio.sleep(self.slow)
        return {"seq": max((m.seq for m in self.moves), default=None), "told": len(self.tellings)}

    async def fetch(self, sql, *args):
        if "episode_memory_evidence" in sql:
            return [r for r in self.evidence if r["memory_id"] in [str(i) for i in args[0]]]
        if "FROM chat_thread_move" in sql:
            self.reads += 1
            return [{**params(m), "seq": m.seq} for m in self.moves]
        return [params(r) for r in (self.tellings if "telling" in sql else self.threads)]


def reader(pool, *, rerank=None, embed=None, clock=lambda: NOW):
    async def by_words(query, docs, timeout):
        return [2.0 * len(set(tokenize(query)) & set(tokenize(d))) - 7 for d in docs]

    async def flat(text, timeout):
        return [1.0, 0.0]

    return LivedThreads(pool, embed_url="", rerank_url="", min_fit=0.05, embed=embed or flat, rerank=rerank or by_words, clock=clock)


def find(threads, query="how is the dog and its back leg", lived=None, seconds=2.0):
    async def run():
        await threads._warm_up()
        if threads._embedding is not None:
            await threads._embedding      # the vectors are made off the turn
        return await threads.find(query, lived or LivedRecall(), seconds)

    return asyncio.run(run())


def test_the_thread_that_fits_comes_back_with_its_story():
    got = find(reader(Pool()))
    assert [one.state.thread_id for one, _, _ in got.cards] == [tid("dog")] and "back left leg" in got.rendered and len(got.rendered) <= MAX_CHARS
    assert got.debug["outcome"] == "found" and len(got.debug["scored"]) == 3 and "leg" not in str(got.debug)
    assert got.items()[0]["id"] == f"chat_thread:{tid('dog')}:v1"


def test_an_open_question_that_says_a_cut_cause_is_owed_without_its_words():
    pool = Pool(["dog"])
    fell = move("adds", "dog", WHEN + timedelta(minutes=1), "fell", "he fell off the old wall", seq=2)
    asks = move("asks", "dog", WHEN + timedelta(minutes=2), "ask", "Does the leg hurt because he fell off the wall?", "juniper", owed_by="orion", seq=3)
    pool.moves += [fell, asks]
    assert "because he fell" in find(reader(pool)).rendered
    pool.moves.append(fix("cut_cause", "dog", WHEN + timedelta(minutes=3), "ask", responds_to=pool.moves[0].move_id, other_move=fell.move_id, seq=4))
    pool.tellings = [telling("dog", "Juniper said the dog limps on the back left leg.", 2, NOW - timedelta(hours=1))]
    after = find(reader(pool)).rendered
    assert "because" not in after and "You owe an answer" in after


def test_at_most_two_and_nothing_when_nothing_fits():
    async def all_fit(query, docs, timeout):
        return [3.0] * len(docs)

    assert len(find(reader(Pool(), rerank=all_fit)).cards) == 2
    none = find(reader(Pool()), "what is the capital of France today")
    assert (none.rendered, none.debug["outcome"]) == ("", "nothing")


def test_a_fix_made_a_second_ago_holds_and_nothing_new_is_not_read_twice():
    pool = Pool()
    threads = reader(pool)

    async def run():
        first = await threads.find("how is the dog and its back leg", LivedRecall(), 2)
        await threads.find("how is the dog and its back leg", LivedRecall(), 2)
        assert pool.reads == 1 and "back left leg." in first.rendered
        pool.moves.append(fix("cut", "dog", NOW, "dog", responds_to=pool.moves[0].move_id, right_place="none", seq=9))
        return await threads.find("how is the dog and its back leg", LivedRecall(), 2)

    assert tid("dog") not in [one.state.thread_id for one, _, _ in asyncio.run(run()).cards] and pool.reads == 2


def test_what_is_still_being_talked_about_is_left_to_the_conversation():
    pool = Pool()
    pool.moves.append(move("adds", "dog", NOW - timedelta(minutes=5), "now", "the dog again", seq=8))
    assert find(reader(pool)).cards == []


def test_a_database_that_is_away_and_a_search_with_no_time_say_so():
    pool = Pool()
    pool.down = True
    assert find(reader(pool)).rendered == NOT_LOOKED
    assert find(reader(Pool()), seconds=0.1).rendered == NOT_LOOKED

    async def slow(query, docs, timeout):
        await asyncio.sleep(5)

    assert find(reader(Pool(), rerank=slow), seconds=0.5).rendered == NOT_LOOKED


def test_small_talk_is_not_searched():
    assert find(reader(Pool()), lived=LivedRecall(debug={"skipped": "few_content_words"})).debug["outcome"] == "quiet"


def test_with_no_reranker_it_goes_by_words_and_says_so():
    async def broken(*a):
        raise ConnectionError

    got = find(reader(Pool(), rerank=broken, embed=broken))
    assert [one.state.thread_id for one, _, _ in got.cards] == [tid("dog")] and "exact words only" in got.rendered


def test_the_order_is_the_fit_and_not_how_vivid_it_is_or_how_often_it_came_back():
    pool = Pool(("dog", "bread"))
    pool.moves += [move("adds", "bread", NOW - timedelta(days=4 * n), f"b{n}", "bread again", seq=20 + n) for n in range(1, 4)]

    async def dog_first(query, docs, timeout):
        return [2.0 if "dog" in d else 1.0 for d in docs]

    assert [one.state.thread_id for one, _, _ in find(reader(pool, rerank=dog_first)).cards] == [tid("dog"), tid("bread")]


def test_a_reading_that_outlasts_one_turn_is_there_for_the_next():
    pool = Pool()
    pool.slow = 0.7
    threads = reader(pool)

    async def run():
        first = await threads.find("how is the dog and its back leg", LivedRecall(), 0.5)
        await asyncio.sleep(0.4)
        pool.slow = 0.0
        return first, await threads.find("how is the dog and its back leg", LivedRecall(), 0.5)

    first, second = asyncio.run(run())
    assert first.outcome == "no_time" and second.outcome == "found" and pool.reads == 1


def test_two_turns_at_once_never_mix_two_readings():
    pool = Pool()

    async def slow_flat(text, timeout):
        await asyncio.sleep(0.1)
        return [1.0, 0.0]

    threads = reader(pool, embed=slow_flat)

    async def run():
        await threads._load()
        one = asyncio.ensure_future(threads.find("how is the dog and its back leg", LivedRecall(), 2))
        await asyncio.sleep(0.03)
        pool.moves = [move("opens", "garden", WHEN, "garden", "the garden gate squeaks in the wind", seq=9)]
        await threads._load()
        return await one

    got = asyncio.run(run())
    assert got.outcome == "found" and [k.state.thread_id for k, _, _ in got.cards] == [tid("dog")]


def test_with_the_embedder_down_nothing_is_read_again():
    async def down(text, timeout):
        raise ConnectionError

    pool = Pool()
    threads = reader(pool, embed=down)

    async def run():
        for _ in range(4):
            await threads.find("how is the dog and its back leg", LivedRecall(), 2)

    asyncio.run(run())
    assert pool.reads == 1


def test_a_doubt_is_in_what_other_services_read_too():
    pool = Pool(("dog",))
    pool.moves.append(move("doubts", "dog", WHEN + timedelta(minutes=5), "c", "I am not sure that is right", seq=5))
    pool.tellings = [telling("dog", "Juniper said the dog limps on the back left leg. " * 12)]
    [item] = find(reader(pool)).items()
    assert "Juniper doubted this" in item["snippet"] and "in_doubt" in item["tags"]


# --- in the prompt -----------------------------------------------------------------------------


def memory(quoted):
    rec = LivedRecord(kind="episode_memory", record_id=MEMORY, purpose="happened", text="The dog hurt its leg.", occurred_at=WHEN, importance=0.5, is_correction=False,
                      confirmed=True)
    return LivedRecall(lines=[f"- (episode_memory · {rec.doc_id}) The dog hurt its leg."], chosen=[Scored(rec, 0.5, 0.5)], debug={"timings_ms": {}}, backend="hybrid")


async def _add(monkeypatch, pool, lived):
    class Memories:
        async def recall(self, query, **kw):
            return lived

    monkeypatch.setattr(worker, "_lived_memory", Memories())
    monkeypatch.setattr(worker, "_lived_threads", reader(pool) if pool else None)
    bundle = MemoryBundleV1(rendered="", items=[], stats=MemoryBundleStatsV1())
    task = worker._start_lived_recall("how is the dog and its back leg", budget_s=3.0)
    debug, count, _ = await worker._add_lived_memories(bundle, lived_task=task, remaining_s=3.0, corr_id="c")
    return bundle, debug, count


@pytest.mark.parametrize("same", [True, False])
def test_a_memory_of_that_thread_is_shown_under_it_once(monkeypatch, same):
    pool = Pool()
    pool.evidence = [{"memory_id": MEMORY, "source_id": "dog" if same else "elsewhere"}]
    bundle, debug, count = asyncio.run(_add(monkeypatch, pool, memory(same)))
    assert bundle.rendered.count("The dog hurt its leg.") == 1 and count == 1
    assert ("\n  - (episode_memory" in bundle.rendered) is same and ("[Lived memories" in bundle.rendered) is not same
    assert {i.source for i in bundle.items} == {"lived_memory", "chat_thread"} and debug["injected"][0]["id"].endswith(MEMORY)
    assert trace_of(debug)["threads"]["shown"][0]["memories"] == int(same)


def test_the_memories_are_the_same_with_threads_and_without(monkeypatch):
    on, d1, _ = asyncio.run(_add(monkeypatch, Pool(), memory(False)))
    off, d2, _ = asyncio.run(_add(monkeypatch, None, memory(False)))
    assert on.rendered.startswith(off.rendered) and d1["injected"] == d2["injected"] and "threads" not in d2
    assert [i for i in on.items if i.source == "lived_memory"] == off.items


def test_threads_that_hold_everything_up_cost_no_memory(monkeypatch):
    class Heavy:
        async def find(self, query, lived, seconds):
            time.sleep(0.6)
            await asyncio.sleep(5)

    async def run():
        class Memories:
            async def recall(self, query, **kw):
                return memory(False)

        monkeypatch.setattr(worker, "_lived_memory", Memories())
        monkeypatch.setattr(worker, "_lived_threads", Heavy())
        bundle = MemoryBundleV1(rendered="", items=[], stats=MemoryBundleStatsV1())
        task = worker._start_lived_recall("how is the dog", budget_s=0.5)
        return bundle, await worker._add_lived_memories(bundle, lived_task=task, remaining_s=0.5, corr_id="c")

    bundle, (debug, count, timed_out) = asyncio.run(run())
    assert (count, timed_out, debug["threads"]["outcome"]) == (1, False, "no_time") and "The dog hurt its leg." in bundle.rendered and NOT_LOOKED in bundle.rendered


def test_when_the_whole_search_runs_out_of_time_the_prompt_says_the_threads_were_not_looked_through(monkeypatch):
    class Slow:
        async def recall(self, query, **kw):
            raise asyncio.TimeoutError

        async def degraded_now(self, query, *, reason):
            return LivedRecall(debug={"backend": "degraded"}, backend="degraded", quiet_empty=True)

    async def run():
        monkeypatch.setattr(worker, "_lived_memory", Slow())
        monkeypatch.setattr(worker, "_lived_threads", SimpleNamespace())
        bundle = MemoryBundleV1(rendered="", items=[], stats=MemoryBundleStatsV1())
        await worker._add_lived_memories(bundle, lived_task=worker._start_lived_recall("the dog", budget_s=1.0), remaining_s=1.0, corr_id="c", query_text="the dog")
        return bundle.rendered

    assert asyncio.run(run()) == NOT_LOOKED
