"""An invented day, a model that answers by script, and the thread tables in memory. For the tests of memory.thread_night."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

from app.admitted_graph import AdmissionDeps
from app.thread_night_graph import ThreadNightDeps, World as Tables, build_thread_night_graph
from orion.memory.threads.checks import Turn
from orion.memory.threads.tests.helpers import move, thread
from orion.schemas.chat_thread_night import THREAD_NIGHT_WORKFLOW

DAY = date(2026, 3, 2)
MORNING = datetime(2026, 3, 2, 16, 0, tzinfo=timezone.utc)
NIGHT = datetime(2026, 3, 3, 9, 30, tzinfo=timezone.utc)          # 02:30 in Denver
END = datetime(2026, 3, 3, 12, 0, tzinfo=timezone.utc)
TURNS = [Turn("a", "The oven ran hot on Monday. The dog limps.", "Noted.", MORNING), Turn("b", "The bread was late.", "I am sorry.", MORNING + timedelta(hours=1))]
THREADS = [thread("bread", "The bread", MORNING), thread("dog", "The dog", MORNING)]
MOVES = [move("opens", "bread", MORNING, "a", "The oven ran hot on Monday.", seq=1), move("opens", "dog", MORNING + timedelta(minutes=1), "a", "The dog limps.", seq=2)]
NOTHING = {"checks": [], "joins": [], "moves": []}
MISSED = {**NOTHING, "moves": [{"message": "m2", "half": "juniper", "quote": "The bread was late.", "thread": "t1", "kind": "adds"}]}


def story(words):
    return {"title": "A title", "gist": "They spoke of it.", "story": [{"text": words, "messages": ["m1.juniper"], "cause": None}]}


BREAD, DOG = story("Juniper said the oven ran hot."), story("Juniper said the dog limps.")


class Model:
    """Answers in order. An exception is raised."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    async def __call__(self, prompt, *, brief, run_id, correlation_id, gpu_lease, purpose, temperature):
        self.asked.append((purpose, prompt, brief))
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return {"text": json.dumps(answer) if isinstance(answer, dict) else answer, "finish_reason": "stop", "model": "local-model", "latency_ms": 5}


class Memory:
    def __init__(self, turns=TURNS, threads=THREADS, moves=MOVES, tellings=None, refused=(), chat=()):
        self.chat, self.looked = list(chat), 0      # what each look at "is a chat turn open" says. After the last: no
        self.day, self.threads, self.moves, self.tellings, self.refused, self.saved = list(turns), list(threads), list(moves), tellings or {}, list(refused), []

    def deps(self, model):
        async def day_turns(day):
            return self.day

        async def turns(ids):
            return [t for t in self.day if t.turn_id in ids]

        async def world(through):
            return Tables(self.threads, [m for m in self.moves if through is None or m.seq <= through], self.tellings)

        async def people():
            return []

        async def refused_before(day):
            return self.refused

        async def save(**kw):
            self.saved.append(kw)
            return {"saved": True, **kw["night"].model_dump(include={"outcome", "told", "waiting", "untold", "moves_added", "turns_read", "turns_skipped", "joins", "joins_doubted"})}

        async def chat_live():
            self.looked += 1
            answer = self.chat.pop(0) if self.chat else False
            if isinstance(answer, Exception):
                raise answer
            return answer

        return ThreadNightDeps(day_turns, turns, world, people, refused_before, save, model, chat_live)


def graph(pool, saver, memory, model, deps=None):
    return build_thread_night_graph(deps or memory.deps(model), AdmissionDeps(pool.register, pool.lease, pool.execute, pool.release, pool.event, now=lambda: pool.now, max_attempts=3), saver)


def initial(**brief):
    return {"run_id": "thread-night-2026-03-02", "correlation_id": "c", "workflow": THREAD_NIGHT_WORKFLOW, "attempt": 0, "admission": {"resource": "llm.route.memory_distill"},
            "brief": {"thread_night": THREAD_NIGHT_WORKFLOW, "day": DAY.isoformat(), "start_by": END.isoformat(), **brief}}
