"""A reverie that starts from an open thread of Prime's agenda (mind design step 5)."""
from __future__ import annotations

import asyncio
import importlib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.prime import agenda as ag
from orion.schemas.agenda import AgendaFindingV1

NOW = datetime(2026, 12, 24, 15, tzinfo=timezone.utc)


def app(name):
    """conftest imports the service afresh for each test."""
    return importlib.import_module(f"app.{name}")


def finding(fid, things, at):
    return AgendaFindingV1(finding_id=fid, kind="connection", things=things, evidence_refs=[f"rec:{fid}"], upstream=f"rec:{fid}",
                           source_keys=[f"rec:{fid}"], linked_refs=[], hub_things=[], chain_id=f"c-{fid}", started_by_prime=False,
                           names_prime_act=None, measure=1.0, found_at=at, label=f"{things[0]} and x are joined", start_ref=things[0], domain="memory")


def agenda():
    held = {"orion_want:1", "orion_want:2"}
    a = ag.admit(ag.new_agenda(NOW), [finding("a", ["orion_want:1", "gpu_wait:9"], NOW)], held=held, now=NOW)
    return ag.admit(a, [finding("b", ["orion_want:2"], NOW + timedelta(hours=1))], held=held, now=NOW + timedelta(hours=1))


@pytest.fixture
def world(monkeypatch):
    a = agenda()
    asked = []
    words = {"orion_want:1": "I want a second look at the fan", "orion_want:2": "I want to read about owls"}
    monkeypatch.setattr(app("store"), "load_thread_words", lambda refs: asked.append(refs) or {r: words[r] for r in refs if r in words})

    async def get(key):
        return a.model_dump_json() if key == "orion:prime:agenda" else None

    return SimpleNamespace(agenda=a, asked=asked, bus=SimpleNamespace(redis=SimpleNamespace(get=get)))


def on(monkeypatch, value=True):
    reverie = app("reverie")
    monkeypatch.setattr(reverie, "settings", reverie.settings.model_copy(update={"reverie_agenda_threads_enabled": value}))
    return reverie


def test_off_the_readers_are_the_same_object_and_the_kind_is_never_picked(monkeypatch, world):
    from app.settings import ThoughtSettings

    monkeypatch.delenv("ORION_REVERIE_AGENDA_THREADS_ENABLED", raising=False)
    assert ThoughtSettings(_env_file=None).reverie_agenda_threads_enabled is False
    reverie = on(monkeypatch, False)
    assert reverie.seed_readers(world.bus) is reverie.SEED_READERS and "agenda_thread" not in reverie.SEED_READERS


def test_on_the_oldest_open_thread_becomes_a_seed_in_the_stored_words(monkeypatch, world):
    reverie = on(monkeypatch)
    old, new = world.agenda.threads
    readers = {"agenda_thread": reverie.seed_readers(world.bus)["agenda_thread"]}
    seed = asyncio.run(reverie.pick_seed_lazily(reverie.kinds_by_least_recent({}), readers, set()))
    assert seed.kind == "agenda_thread" and seed.thread_key == f"agenda_thread:{old.thread_id}"
    assert seed.refs == [f"thread:{old.thread_id}", "orion_want:1"]  # what has no words is not material
    assert seed.material == (f"An open thread on Prime's agenda since 2026-12-24, not settled yet. It is about:\n"
                             "- I want a second look at the fan (orion_want:1)")
    spent = asyncio.run(reverie.pick_seed_lazily(reverie.kinds_by_least_recent({}), readers, {f"thread:{old.thread_id}"}))
    assert spent.refs[0] == f"thread:{new.thread_id}"


def test_a_closed_or_answered_thread_and_one_without_words_are_no_seed(world):
    a, reverie_seeds = world.agenda, app("reverie_seeds")
    closed = a.model_copy(update={"threads": [t.model_copy(update={"state": "closed"}) for t in a.threads]})
    assert reverie_seeds.open_agenda_threads(closed) == []
    assert reverie_seeds.agenda_thread_seeds(reverie_seeds.open_agenda_threads(a), {}, spent_refs=set()) == []


def test_a_missing_agenda_is_a_logged_failure_not_an_empty_one(monkeypatch, world, caplog):
    reverie = on(monkeypatch)

    async def nothing(key):
        return None

    bus = SimpleNamespace(redis=SimpleNamespace(get=nothing))
    assert asyncio.run(reverie.pick_seed_lazily(reverie.kinds_by_least_recent({}), {"agenda_thread": reverie.seed_readers(bus)["agenda_thread"]}, set())) is None
    assert "reverie_seed_read_failed kind=agenda_thread" in caplog.text
