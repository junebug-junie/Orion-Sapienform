"""Recall by thread: a whole subject comes back, not only one claim (conversation threads, design section 8).

It runs after the memory search, on the searches that one wrote and in the time it left, so the memories found are the same with it and
without it. By meaning and by words, then the same reranker and a bar. At most 2 threads, in at most 900 characters.

* The newest move and the number of tellings are read at each turn. When one is new, everything is read again: a cause Orion cut a
  second ago is not said. When they can not be read, no thread is given and the prompt says so.
* The order is how well a thread fits, and nothing else. How often it came back, and how vivid it is, are not in it.
* The vectors live in this process, by the hash of the words. No second copy of a telling is kept anywhere.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional, Sequence
from uuid import UUID, uuid4

import httpx

from orion.memory.threads.shown import HEADER, MAX_CHARS, Known, cards, known
from orion.memory.threads.store import SELECT_MOVES_SQL, SELECT_THREADS_SQL, columns, from_row
from orion.schemas.chat_thread import ChatThreadV1, ThreadMoveV1, ThreadTellingV1

from .lived_memory import BM25, NAME_WEIGHT, RERANK_DOC_CHARS, LivedRecall, name_tokens, rerank_query, rrf, sigmoid, tokenize

logger = logging.getLogger("orion-recall.lived_threads")

SOURCE = "chat_thread"
MAX_THREADS = 2
RERANK_AT_MOST = 8
STILL_TALKING = timedelta(hours=3)      # the conversation itself holds these
LEAST_SEC = 0.4
READ_SEC = 15.0
EMBED_AGAIN_SEC = 60.0
SHARED_WORDS = 2                        # with no reranker, a thread needs this many of the message's words
MARK_SQL = "SELECT (SELECT max(seq) FROM chat_thread_move) AS seq, (SELECT count(*) FROM chat_thread_telling) AS told"
TELLINGS_SQL = f"SELECT {', '.join(columns(ThreadTellingV1))} FROM chat_thread_telling ORDER BY thread_id, version"
EVIDENCE_SQL = "SELECT memory_id::text AS memory_id, source_id FROM episode_memory_evidence WHERE memory_id = ANY($1::uuid[])"
NOT_LOOKED = "[The subjects you followed with Juniper before could not be looked through this turn. That is not proof there is none.]"
BY_WORDS = "[Found by exact words only this turn, so these may fit loosely]"

Rerank = Callable[[str, list[str], float], Awaitable[list[float]]]
Embed = Callable[[str, float], Awaitable[Sequence[float]]]


@dataclass
class FoundThreads:
    outcome: str = "nothing"                    # found | nothing | failed | no_time | quiet
    cards: list[tuple[Known, str, str]] = field(default_factory=list)
    fits: dict[UUID, float] = field(default_factory=dict)
    by_words: bool = False
    under: dict[UUID, list[str]] = field(default_factory=dict)      # memory lines shown below their thread
    debug: dict[str, Any] = field(default_factory=dict)

    @property
    def rendered(self) -> str:
        if self.outcome in ("failed", "no_time"):
            return NOT_LOOKED
        if not self.cards:
            return ""
        lines = [HEADER] + ([BY_WORDS] if self.by_words else [])
        for one, text, _ in self.cards:
            lines += [text, *(f"  {line}" for line in self.under.get(one.state.thread_id, ()))]
        return "\n".join(lines)

    def items(self) -> list[dict[str, Any]]:
        return [{"id": one.ref, "source": SOURCE, "source_ref": form, "score": round(self.fits.get(one.state.thread_id, 0.0), 4), "ts": one.state.last_touched.timestamp(),
                 "title": one.title, "snippet": text[:320], "tags": [SOURCE, form] + (["in_doubt"] if one.in_doubt else []) + (["degraded"] if self.by_words else [])} for one, text, form in self.cards]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    size = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / size if size else 0.0


class LivedThreads:
    def __init__(self, pool: Any, *, embed_url: str, rerank_url: str, min_fit: float, embed: Optional[Embed] = None, rerank: Optional[Rerank] = None,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.pool, self.min_fit, self._clock = pool, min_fit, clock
        self.embed_url, self.rerank_url = embed_url, rerank_url
        self._embed, self._rerank = embed or self._embed_http, rerank or self._rerank_http
        self._mark: Optional[tuple] = None
        self._view: tuple[list[Known], BM25] = ([], BM25([]))      # changed whole, so a turn never mixes two readings
        self._vectors: dict[str, Sequence[float]] = {}
        self._embed_again_at = 0.0
        self._embedding: Optional[asyncio.Future] = None
        self._lock = asyncio.Lock()
        self._next: Optional[asyncio.Future] = None        # a reading that has not begun
        self._tasks: set[asyncio.Future] = set()

    def _run(self, work: Awaitable[Any]) -> asyncio.Future:
        task = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(lambda t: (self._tasks.discard(t), t.cancelled() or t.exception()))
        return task

    # --- reading -------------------------------------------------------------------------------

    async def _load(self) -> tuple[list[Known], BM25]:
        """The threads as they are now. The reading goes on when the turn that asked for it has no more time, so the next one has it.
        A reading that already began may have missed a fix, so this turn waits for one that begins after it came."""
        if self._next is None:
            self._next = self._run(self._read())
        await asyncio.shield(self._next)
        self._embed_missing()
        return self._view

    async def _read(self) -> None:
        async with self._lock:
            self._next = None
            await asyncio.wait_for(self._read_now(), timeout=READ_SEC)

    async def _read_now(self) -> None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(MARK_SQL)
            mark = (row["seq"], row["told"])
            if mark == self._mark:
                return
            moves, threads, told = [await conn.fetch(q) for q in (SELECT_MOVES_SQL, SELECT_THREADS_SQL, TELLINGS_SQL)]
        now = self._clock()

        def build() -> tuple[list[Known], BM25]:
            tellings: dict[UUID, list[ThreadTellingV1]] = {}
            for r in told:
                tellings.setdefault(r["thread_id"], []).append(from_row(ThreadTellingV1, r))
            every = known([from_row(ChatThreadV1, r) for r in threads], [from_row(ThreadMoveV1, r) for r in moves], tellings, now)
            return every, BM25([k.words for k in every])

        self._view = await asyncio.to_thread(build)
        self._mark = mark

    def _embed_missing(self) -> None:
        """Off the turn. Until a vector is there, its thread is found by its words."""
        keys = {_key(k.words): k.words for k in self._view[0]}
        if len(keys) == len(self._vectors) and keys.keys() == self._vectors.keys() or self._embedding or time.monotonic() < self._embed_again_at:
            return
        self._vectors = {k: v for k, v in self._vectors.items() if k in keys}
        self._embedding = self._run(self._embed_all({k: w for k, w in keys.items() if k not in self._vectors}))

    async def _embed_all(self, missing: dict[str, str]) -> None:
        try:
            for key, words in missing.items():
                self._vectors[key] = await self._embed(words[:2000], 10.0)
        except Exception as exc:  # noqa: BLE001 -- words still work, and it is tried again after a while
            logger.warning("lived_threads_embed_failed error=%s", type(exc).__name__)
            self._embed_again_at = time.monotonic() + EMBED_AGAIN_SEC
        finally:
            self._embedding = None

    def start(self) -> None:
        self._run(self._warm_up())

    async def _warm_up(self) -> None:
        """At the start of the service, so the first turn does not wait for it."""
        try:
            await self._load()
        except Exception as exc:  # noqa: BLE001 -- each turn reads the tables itself, and says when it can not
            logger.warning("lived_threads_warm_failed error=%s: %s", type(exc).__name__, str(exc)[:200])

    def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()

    async def _embed_http(self, text: str, timeout: float) -> Sequence[float]:
        async with httpx.AsyncClient(timeout=timeout) as client:
            got = await client.post(self.embed_url, json={"doc_id": f"lived-threads-{uuid4()}", "text": text})
            got.raise_for_status()
            return got.json()["embedding"]

    async def _rerank_http(self, query: str, docs: list[str], timeout: float) -> list[float]:
        async with httpx.AsyncClient(timeout=timeout) as client:
            got = await client.post(self.rerank_url, json={"query": query, "documents": docs})
            got.raise_for_status()
            scores = got.json()["scores"]
        if len(scores) != len(docs):
            raise ValueError("the reranker gave another number of scores")
        return [float(s) for s in scores]

    # --- one turn ------------------------------------------------------------------------------

    async def find(self, query: str, lived: LivedRecall, seconds: float) -> FoundThreads:
        """The threads that fit this message, and which of the memories found belong to them. It never raises."""
        started, out = time.perf_counter(), FoundThreads()
        if lived.debug.get("skipped") or not tokenize(query):      # small talk: the memory search did not look either
            out.outcome = "quiet"
        elif seconds < LEAST_SEC:
            out.outcome = "no_time"
        else:
            try:
                await asyncio.wait_for(self._find(query, lived, out, started + seconds), timeout=seconds)
            except asyncio.TimeoutError:
                out = FoundThreads("no_time")
            except Exception as exc:  # noqa: BLE001 -- the reply goes on, and the prompt says it was not looked through
                logger.warning("lived_threads_failed error=%s: %s", type(exc).__name__, str(exc)[:200])
                out = FoundThreads("failed", debug={"error": type(exc).__name__})
        out.debug |= {"outcome": out.outcome, "ms": int((time.perf_counter() - started) * 1000), "by_words": out.by_words,
                      "shown": [{"id": one.ref, "form": form, "fit": round(out.fits.get(one.state.thread_id, 0.0), 4), "memories": len(out.under.get(one.state.thread_id, ()))}
                                for one, _, form in out.cards]}
        return out

    async def _find(self, query: str, lived: LivedRecall, out: FoundThreads, deadline: float) -> None:
        all_known, bm25 = await self._load()
        now = self._clock()
        every = [(i, k) for i, k in enumerate(all_known) if now - k.state.last_touched >= STILL_TALKING]
        if not every:
            return
        searches = [query, *((lived.debug.get("rewrite") or {}).get("queries") or [])]
        tokens = list(dict.fromkeys(t for s in searches for t in tokenize(s)))
        scores = bm25.scores(tokens, {t: NAME_WEIGHT for t in name_tokens(query)})
        words = sorted(((str(i), scores[i]) for i, _ in every if scores[i] > 0), key=lambda x: -x[1])[:RERANK_AT_MOST]
        meaning: list[tuple[str, float]] = []
        try:
            vector = await self._embed(rerank_query(query, searches[1:]), max(0.05, min(1.0, deadline - time.perf_counter())))
            have = dict(self._vectors)
            near = await asyncio.to_thread(lambda: [(str(i), _cosine(vector, v)) for i, k in every if (v := have.get(_key(k.words))) is not None])
            meaning = sorted(near, key=lambda x: -x[1])[:RERANK_AT_MOST]
        except Exception as exc:  # noqa: BLE001 -- the words are still there
            out.debug["embed_error"] = type(exc).__name__
        merged = rrf([words, meaning])
        picked = [all_known[int(i)] for i in sorted(merged, key=lambda i: -merged[i])][:RERANK_AT_MOST]
        if not picked:
            return
        try:
            left = max(0.05, deadline - time.perf_counter() - 0.1)
            logits = await self._rerank(rerank_query(query, searches[1:]), [k.words[:RERANK_DOC_CHARS] for k in picked], left)
            fits = {k.state.thread_id: sigmoid(x) for k, x in zip(picked, logits)}
            good = sorted((k for k in picked if fits[k.state.thread_id] >= self.min_fit), key=lambda k: -fits[k.state.thread_id])
        except Exception as exc:  # noqa: BLE001
            out.debug["rerank_error"], out.by_words, fits = type(exc).__name__, True, {}
            good = [k for k in picked if len(set(tokens) & set(tokenize(k.words))) >= SHARED_WORDS]
        out.debug["scored"] = [{"id": k.ref, "fit": round(fits.get(k.state.thread_id, 0.0), 4)} for k in picked]
        out.fits, out.cards = fits, cards(good[:MAX_THREADS], now, MAX_CHARS - (len(BY_WORDS) + 1 if out.by_words else 0))
        out.outcome = "found" if out.cards else "nothing"
        await self._put_memories_under(lived, out)

    async def _put_memories_under(self, lived: LivedRecall, out: FoundThreads) -> None:
        """A memory that quotes a message of a thread found here is shown under that thread, once. The memories themselves do not change."""
        ids = {s.rec.record_id: n for n, s in enumerate(lived.chosen) if s.rec.kind == "episode_memory"}
        if not out.cards or not ids or lived.degraded or len(lived.lines) != len(lived.chosen):      # a degraded search keeps its own warning over its lines
            return
        try:
            async with self.pool.acquire() as conn:
                rows = await conn.fetch(EVIDENCE_SQL, [UUID(i) for i in ids])
        except Exception as exc:  # noqa: BLE001 -- then they stay in their own list
            out.debug["evidence_error"] = type(exc).__name__
            return
        turns: dict[str, set[str]] = {}
        for r in rows:
            turns.setdefault(r["memory_id"], set()).add(r["source_id"])
        for memory, n in ids.items():
            home = next((one.state.thread_id for one, _, _ in out.cards if one.turn_ids & turns.get(memory, set())), None)
            if home is not None:
                out.under.setdefault(home, []).append(lived.lines[n])


def _key(words: str) -> str:
    return hashlib.sha256(words.encode("utf-8", "replace")).hexdigest()


__all__ = ["FoundThreads", "LivedThreads", "MAX_THREADS", "NOT_LOOKED", "SOURCE"]
