"""MEMORY_SUPERSEDE_APPLY (#4101, #4147): the apply-only switch. Off by default; off = the supersede
check still runs and proposes, but its plan refuses apply with a reason naming the switch."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from app.admission_runtime import AdmissionRuntime
from app.settings import Settings


def _settings(**env):
    return Settings(_env_file=None, DURABLE_RUNS_GRAPH_HOST="", POSTGRES_URI="postgresql://unused", **env)


def test_apply_switch_defaults_off_and_reads_the_env_key():
    assert _settings().memory_supersede_apply is False
    assert _settings(MEMORY_SUPERSEDE_APPLY="true").memory_supersede_apply is True


def _plan_with(monkeypatch, settings):
    from orion.memory.episode import supersede as s

    seen = {}

    async def plan_for_new_rows(rows, corpus, ask, **kw):
        seen.update(kw)
        return {"links": [], "held_links": [], "asked": 0, "check_errors": 0, "dense": "off", "apply": "refused",
                "refused_because": []}

    async def gate(conn):
        return True, "eval_passed"

    async def load(conn):
        return s.Corpus([])

    async def undone(conn):
        return frozenset()

    monkeypatch.setattr(s, "plan_for_new_rows", plan_for_new_rows)
    monkeypatch.setattr(s, "eval_gate", gate)
    monkeypatch.setattr(s, "load_corpus", load)
    monkeypatch.setattr(s, "undone_pairs", undone)
    monkeypatch.setattr(s, "rows_from_validation", lambda result, **kw: [])

    class Pool:
        def connection(self):
            class C:
                async def __aenter__(self_inner):
                    return object()

                async def __aexit__(self_inner, *a):
                    return False
            return C()

    rt = AdmissionRuntime.__new__(AdmissionRuntime)
    rt.settings, rt.pool = settings, Pool()
    asyncio.run(rt._plan_supersede(SimpleNamespace(memories=[object()]), None, episode_id="ep"))
    return seen


def test_the_switch_reaches_the_plan(monkeypatch):
    off = _plan_with(monkeypatch, _settings(MEMORY_SUPERSEDE_CHROMA_URL=""))
    assert off["apply_switch"] == (False, "MEMORY_SUPERSEDE_APPLY") and off["apply_gate"] == (True, "eval_passed")
    on = _plan_with(monkeypatch, _settings(MEMORY_SUPERSEDE_APPLY="true", MEMORY_SUPERSEDE_CHROMA_URL=""))
    assert on["apply_switch"] == (True, "MEMORY_SUPERSEDE_APPLY")
