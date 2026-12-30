"""The bar for recall by thread, on invented chats with an invented reranker."""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.lived_memory import tokenize
from orion.memory.threads.store import params
from orion.memory.threads.tests.helpers import fix, move, thread, tid
from orion.schemas.chat_thread import MessageRefV1, StorySentenceV1, ThreadTellingV1

spec = importlib.util.spec_from_file_location("run_chat_threads_bar_eval", Path(__file__).with_name("run_chat_threads_bar_eval.py"))
bar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bar)

START = datetime(2026, 3, 1, 16, 0, tzinfo=timezone.utc)
SAID = {"dog": "the dog limps on the back left leg", "bread": "the bread was late at the market"}


def _telling(name, when):
    return ThreadTellingV1(thread_id=tid(name), version=1, title=f"The {name}", gist=f"Juniper said {SAID[name]}.", why_now="first", created_at=when,
                           story=[StorySentenceV1(id="s1", text=f"Juniper said {SAID[name]}.", basis="said", messages=[MessageRefV1(id=name, side="juniper")])])


def _tables(turns, moves, trace=()):
    def rows(records):
        return [json.loads(json.dumps({k: json.loads(v) if k in ("story",) and isinstance(v, str) else v for k, v in params(r).items()}, default=str)) for r in records]

    def fetch(sql):
        if "FROM chat_thread_move" in sql:
            return [{**r, "seq": m.seq} for r, m in zip(rows(moves), moves)]
        if "FROM chat_thread_telling" in sql:
            return rows([_telling(n, START + timedelta(hours=12)) for n in SAID])
        if "FROM chat_thread" in sql:
            return rows([thread(n, f"The {n}", START) for n in SAID])
        return list(trace) if "recall_telemetry" in sql else turns

    return fetch


def _turn(n, text, when):
    return {"correlation_id": n, "source": "hub_ws", "session_id": "s", "turn_origin": None, "client_meta": {}, "created_at": when.isoformat(), "prompt": text, "response": "Noted."}


async def by_words(query, docs, timeout):
    return [2.0 * len(set(tokenize(query)) & set(tokenize(d))) - 7 for d in docs]


async def flat(text, timeout):
    return [1.0, 0.0]


def test_a_message_that_came_back_to_its_thread_is_right_and_the_threads_are_as_they_were():
    day = START + timedelta(days=2)
    moves = [move("opens", n, START, n, SAID[n], seq=i + 1) for i, n in enumerate(SAID)] + [move("adds", "dog", day, "back", "the leg of the dog is better", seq=3)]
    turns = [_turn("early", "how is the back left leg of the dog", START + timedelta(hours=5)),      # nothing was told yet
             _turn("back", "the back left leg of the dog is better", day), _turn("other", "is the market with late bread open for a dog", day + timedelta(hours=1))]
    got = bar.run(_tables(turns, moves), 14, day + timedelta(days=1), embed_url="", rerank_url="", embed=flat, rerank=by_words)
    assert (got["messages"], got["messages_that_came_back_to_a_thread"], got["not_scored"], got["take"]) == (2, 1, 0, None)
    low, high = got["bars"][0], next(b for b in got["bars"] if b["bar"] == 0.5)
    assert high["right"] == 1 and high["of_the_returns_found"] == 1.0 and low["shown"] > high["right"]
    assert not any(w in json.dumps(got) for w in ("leg of", "market"))      # counts, and no word of a chat


def test_the_lowest_bar_that_is_right_often_enough_is_the_one_to_take():
    placed = {f"t{n}": {"a"} for n in range(30)}
    scored = [(f"t{n}", [("a", 0.6), ("b", 0.03)]) for n in range(30)]
    got = bar.figures(scored, placed, {})
    assert got["take"] == 0.05 and [b["share_right"] for b in got["bars"] if b["bar"] in (0.02, 0.05, 0.7)] == [0.5, 1.0, None]
    assert bar.figures(scored[:19], placed, {})["take"] is None      # too few to say


def test_the_trace_gives_the_same_figures_and_a_joined_thread_counts_as_the_one_it_is_in():
    moves = [move("opens", n, START, n, SAID[n], seq=i + 1) for i, n in enumerate(SAID)]
    moves += [move("adds", "dog", START + timedelta(days=1), "back", "better", seq=3), fix("join", "dog", START + timedelta(days=2), "back", other_thread=tid("bread"), seq=4)]
    trace = [{"corr_id": "back", "scored": [{"id": f"chat_thread:{tid('bread')}:v1", "fit": 0.9}]}]
    got = bar.run(_tables([], moves, trace), 14, START + timedelta(days=3), from_telemetry=True)
    assert got["bars"][0]["right"] == 1 and got["from"] == "telemetry"


def test_two_threads_that_were_joined_later_count_once():
    placed = {f"t{n}": {"a"} for n in range(12)}
    got = bar.figures([(t, [("a", 0.6), ("b", 0.5)]) for t in placed], placed, {"b": "a"})
    assert (got["bars"][0]["right"], got["take"]) == (12, None)
