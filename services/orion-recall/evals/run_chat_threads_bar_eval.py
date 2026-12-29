"""Which bar recall by thread needs (RECALL_CHAT_THREADS_MIN_FIT), read off Juniper's own chats. Prints counts, never a word.

    PYTHONPATH=. venv/bin/python services/orion-recall/evals/run_chat_threads_bar_eval.py --days 14 --embed-url http://127.0.0.1:8320/embedding --rerank-url http://127.0.0.1:8320/rerank
    PYTHONPATH=. venv/bin/python services/orion-recall/evals/run_chat_threads_bar_eval.py --from-telemetry

Run it on athena in the primary checkout: a worktree has no venv. The first way needs no switch: each message goes through the real search (app/lived_threads.py), with the threads and tellings as they were
when it was said, the local embedder and the local reranker. It reads the database read only. It searches with
the message alone, and live recall adds its own rewrites of it, so a live score can differ a little. The second way reads what recall wrote down
(recall_telemetry.lived_trace.threads), and needs recall by thread to be on.

**What counts as right.** The keeper, the night or Orion put this very message in that thread later. A thread that fits and got no move from
the message counts as wrong here, so the share is a floor.

**The number that decides** is ``share_right``: of the threads a bar would have shown, how many were right. The bar to take is the lowest one with
a share of at least 0.8 and at least 20 right threads. When there is none, ``take`` is null and recall by thread stays off.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

HERE = Path(__file__).resolve()
for p in (str(HERE.parents[1]), str(HERE.parents[3])):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.lived_memory import BM25, LivedRecall  # noqa: E402
from app.lived_threads import MAX_THREADS, LivedThreads  # noqa: E402
from orion.memory.low_info_social import is_low_info_social  # noqa: E402
from orion.memory.threads.checks import Turn  # noqa: E402
from orion.memory.threads.fold import RETURNS, fold  # noqa: E402
from orion.memory.threads.retell import family  # noqa: E402
from orion.memory.threads.shown import known  # noqa: E402
from orion.memory.threads.source import _META, Fetch, host_fetch, is_juniper_chat, turn_from_row  # noqa: E402
from orion.schemas.chat_thread import ChatThreadV1, ThreadMoveV1, ThreadTellingV1  # noqa: E402

BARS = (0.004, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
SHARE, LEAST_RIGHT = 0.8, 20
TURNS_SQL = """
SELECT {meta}, coalesce(prompt, '') AS prompt, coalesce(response, '') AS response FROM chat_history_log
WHERE created_at > (now() AT TIME ZONE 'UTC') - interval '{days} days' ORDER BY created_at, correlation_id
"""
TRACE_SQL = """
SELECT corr_id, lived_trace->'threads'->'scored' AS scored FROM recall_telemetry
WHERE created_at > now() - interval '{days} days' AND jsonb_typeof(lived_trace->'threads'->'scored') = 'array' ORDER BY created_at
"""

Scored = tuple[str, Sequence[tuple[str, float]]]      # a message, and each thread the reranker looked at with its fit


def right_threads(moves: Sequence[ThreadMoveV1], threads: Sequence[ChatThreadV1], now: datetime) -> tuple[dict[str, set[str]], dict[str, str]]:
    """For each message the threads it is in now, and for each thread id the thread it is part of now (two can have been joined)."""
    placed: dict[str, set[str]] = {}
    part_of: dict[str, str] = {}
    for state in fold(moves, now, threads).values():
        part_of |= {str(i): str(state.thread_id) for i in family(state)}
        for m in state.moves:
            if m.kind in RETURNS and m.turn_id and m.source_ref is None:
                placed.setdefault(m.turn_id, set()).add(str(state.thread_id))
    return placed, part_of


def figures(scored: Iterable[Scored], placed: Mapping[str, set[str]], part_of: Mapping[str, str], bars: Sequence[float] = BARS) -> dict[str, Any]:
    def as_now(found: Sequence[tuple[str, float]]) -> list[tuple[str, float]]:
        best: dict[str, float] = {}      # two threads that were joined later are one, with the better score
        for i, fit in found:
            best[part_of.get(i, i)] = max(fit, best.get(part_of.get(i, i), 0.0))
        return sorted(best.items(), key=lambda x: -x[1])

    scored = [(turn, as_now(found)) for turn, found in scored]
    could = sum(bool(placed.get(turn, set()) & {i for i, _ in found}) for turn, found in scored)
    rows = []
    for bar in bars:
        shown = [(turn, i) for turn, found in scored for i, fit in found[:MAX_THREADS] if fit >= bar]
        right = [(turn, i) for turn, i in shown if i in placed.get(turn, set())]
        rows.append({"bar": bar, "shown": len(shown), "right": len(right), "share_right": round(len(right) / len(shown), 3) if shown else None,
                     "messages_with_one": len({t for t, _ in shown}), "of_the_returns_found": round(len({t for t, _ in right}) / could, 3) if could else None})
    good = [r["bar"] for r in rows if r["right"] >= LEAST_RIGHT and r["share_right"] >= SHARE]
    return {"messages": len(scored), "messages_that_came_back_to_a_thread": could, "bars": rows, "take": min(good) if good else None,
            "rule": f"the lowest bar with share_right of at least {SHARE} and at least {LEAST_RIGHT} right. null: recall by thread stays off"}


class AsItWas(LivedThreads):
    """The real search over the threads as they were when one message was said."""

    def __init__(self, threads: Sequence[ChatThreadV1], moves: Sequence[ThreadMoveV1], tellings: Sequence[ThreadTellingV1], **kw: Any) -> None:
        self.when: Optional[datetime] = None
        super().__init__(None, min_fit=0.0, clock=lambda: self.when, **kw)
        self.tables = threads, moves, tellings
        self.seen: dict[str, Sequence[float]] = {}

    async def _load(self):
        threads, moves, tellings = ([r for r in rows if r.created_at < self.when] for rows in self.tables)
        by_thread: dict[Any, list[ThreadTellingV1]] = {}
        for t in tellings:
            by_thread.setdefault(t.thread_id, []).append(t)
        every = known(threads, moves, by_thread, self.when)
        self._view = every, BM25([k.words for k in every])
        self._vectors = self.seen
        from app.lived_threads import _key

        for one in every:
            if _key(one.words) not in self.seen:
                self.seen[_key(one.words)] = await self._embed(one.words[:2000], 10.0)
        return self._view

    async def _put_memories_under(self, lived: Any, out: Any) -> None:
        return None


async def replay(turns: Sequence[Turn], search: AsItWas) -> tuple[list[Scored], int]:
    out, failed = [], 0
    for turn in turns:
        if not turn.juniper.strip() or is_low_info_social(turn.juniper):
            continue
        search.when = turn.said_at
        got = await search.find(turn.juniper, LivedRecall(), 60.0)
        if got.outcome in ("failed", "no_time") or got.by_words:      # no score of the reranker: it says nothing of a bar
            failed += 1
        elif got.debug.get("scored"):
            out.append((turn.turn_id, [(s["id"].split(":")[1], s["fit"]) for s in got.debug["scored"]]))
    return out, failed


def run(fetch: Fetch, days: int, now: datetime, *, from_telemetry: bool = False, **kw: Any) -> dict[str, Any]:
    threads = [ChatThreadV1.model_validate(r) for r in fetch("SELECT * FROM chat_thread")]
    moves = [ThreadMoveV1.model_validate(r) for r in fetch("SELECT * FROM chat_thread_move ORDER BY seq")]
    placed, part_of = right_threads(moves, threads, now)
    if from_telemetry:
        rows = fetch(TRACE_SQL.format(days=days))
        scored, failed = [(r["corr_id"], [(s["id"].split(":")[1], float(s["fit"])) for s in r["scored"]]) for r in rows], 0
    else:
        tellings = [ThreadTellingV1.model_validate(r) for r in fetch("SELECT * FROM chat_thread_telling ORDER BY thread_id, version")]
        turns = [turn_from_row(r) for r in fetch(TURNS_SQL.format(meta=_META, days=days)) if is_juniper_chat(r)]
        scored, failed = asyncio.run(replay(turns, AsItWas(threads, moves, tellings, **kw)))
    return {"from": "telemetry" if from_telemetry else "replay of the messages alone, without the rewrites live recall adds", "days": days, "not_scored": failed, **figures(scored, placed, part_of)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--from-telemetry", action="store_true")
    parser.add_argument("--embed-url", default="")
    parser.add_argument("--rerank-url", default="")
    args = parser.parse_args(argv)
    if not args.from_telemetry and not (args.embed_url and args.rerank_url):
        parser.error("the replay needs --embed-url and --rerank-url of the local vector host")
    try:
        got = run(host_fetch(), args.days, datetime.now().astimezone(), from_telemetry=args.from_telemetry, embed_url=args.embed_url, rerank_url=args.rerank_url)
    except Exception as exc:      # its message can quote a row
        print(f"could not be read: {type(exc).__name__}", file=sys.stderr)
        return 2
    print(json.dumps(got, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
